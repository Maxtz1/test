"""纯 Python 的 96 点负荷预测流水线。"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from random import Random
from statistics import mean
from typing import Dict, Iterable, List, Mapping, Optional, Sequence


TIME_SLOTS: List[str] = [
    f"{hour:02d}{minute:02d}"
    for hour in range(24)
    for minute in range(0, 60, 15)
]

MIN_REQUIRED_ACCURACY = 0.97


@dataclass
class SeasonalWeightedAverageModel:
    """A simple trainable model that tunes the profile blending weights."""

    last_day_weight: float = 0.55
    weekday_weight: float = 0.3
    recent_mean_weight: float = 0.15
    target_accuracy: float = MIN_REQUIRED_ACCURACY
    validation_days: int = 5
    max_refinements: int = 3
    initial_search_span: float = 0.25
    global_search_step: float = 0.1
    min_global_search_step: float = 0.025
    global_search_max_weight: float = 1.5

    SERIALISATION_VERSION = 1

    def fit(self, records: Sequence[DailyRecord]) -> None:
        """Search for weights whose back-test accuracy clears the target."""

        if len(records) < 3:
            # Too little history to optimise – keep defaults.
            return

        validation_days = min(
            max(1, len(records) // 6),
            self.validation_days,
            len(records) - 1,
        )

        best_weights = (
            self.last_day_weight,
            self.weekday_weight,
            self.recent_mean_weight,
        )
        best_accuracy = _backtest_weights(records, best_weights, validation_days)

        if best_accuracy >= self.target_accuracy:
            self._apply_weights(best_weights)
            return

        search_span = max(self.initial_search_span, 0.05)
        for _ in range(self.max_refinements):
            candidates = _weight_candidates(best_weights, search_span)
            for weights in candidates:
                accuracy = _backtest_weights(records, weights, validation_days)
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_weights = weights
                    if best_accuracy >= self.target_accuracy:
                        self._apply_weights(best_weights)
                        return
            search_span /= 2

        global_weights, global_accuracy = _global_weight_search(
            records,
            validation_days,
            step=self.global_search_step,
            max_weight=self.global_search_max_weight,
        )
        if global_accuracy > best_accuracy:
            best_weights = global_weights
            best_accuracy = global_accuracy

        self._apply_weights(best_weights)

    def increase_training_intensity(self) -> None:
        """Broaden the search space for subsequent training attempts."""

        self.max_refinements = min(self.max_refinements + 2, 15)
        self.initial_search_span = min(self.initial_search_span * 1.5, 1.0)
        next_step = self.global_search_step / 2
        if next_step >= self.min_global_search_step:
            self.global_search_step = next_step

    def predict(self, target_date: date, history: Sequence[DailyRecord]) -> List[float]:
        return _predict_with_weights(
            target_date,
            history,
            (
                self.last_day_weight,
                self.weekday_weight,
                self.recent_mean_weight,
            ),
        )

    def _apply_weights(self, weights: tuple[float, float, float]) -> None:
        self.last_day_weight, self.weekday_weight, self.recent_mean_weight = weights

    # ------------------------------------------------------------------
    # Persistence helpers

    def to_dict(self) -> Dict[str, float]:
        return {
            "last_day_weight": float(self.last_day_weight),
            "weekday_weight": float(self.weekday_weight),
            "recent_mean_weight": float(self.recent_mean_weight),
            "target_accuracy": float(self.target_accuracy),
            "validation_days": int(self.validation_days),
            "max_refinements": int(self.max_refinements),
            "initial_search_span": float(self.initial_search_span),
            "global_search_step": float(self.global_search_step),
            "min_global_search_step": float(self.min_global_search_step),
            "global_search_max_weight": float(self.global_search_max_weight),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "SeasonalWeightedAverageModel":
        params = dict(payload)
        known_keys = {
            "last_day_weight",
            "weekday_weight",
            "recent_mean_weight",
            "target_accuracy",
            "validation_days",
            "max_refinements",
            "initial_search_span",
            "global_search_step",
            "min_global_search_step",
            "global_search_max_weight",
        }
        filtered = {key: params[key] for key in known_keys if key in params}
        return cls(**filtered)  # type: ignore[arg-type]

    def save(self, path: Path) -> None:
        data = {
            "version": self.SERIALISATION_VERSION,
            "model": "SeasonalWeightedAverageModel",
            "parameters": self.to_dict(),
        }
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SeasonalWeightedAverageModel":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("Invalid weight file format")
        version = raw.get("version", 1)
        if version != cls.SERIALISATION_VERSION:
            raise ValueError(f"Unsupported weight file version: {version}")
        params = raw.get("parameters")
        if not isinstance(params, Mapping):
            raise ValueError("Missing model parameters in weight file")
        return cls.from_dict(params)


@dataclass
class DailyRecord:
    """保存单日负荷曲线以及时间信息。"""

    date: date
    loads: List[float]


@dataclass
class ForecastResult:
    """单日预测结果。"""

    date: date
    accuracy: float
    mape: float
    actual: List[float]
    predicted: List[float]
    model_name: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "date": self.date.isoformat(),
            "accuracy": round(self.accuracy, 6),
            "mape": round(self.mape, 6),
            "predicted": [round(x, 3) for x in self.predicted],
            "actual": [round(x, 3) for x in self.actual],
            "model": self.model_name,
        }


def _ensure_sequence(data: Iterable[Mapping[str, object]]) -> List[Mapping[str, object]]:
    if isinstance(data, list):
        return data
    return list(data)


def _parse_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if value in ("", None):
        raise ValueError("缺少负荷数值")
    return float(str(value))


def _parse_date(value: object) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if not value:
        raise ValueError("缺少日期信息")
    return datetime.strptime(str(value), "%Y-%m-%d").date()


def _records_from_rows(rows: Iterable[Mapping[str, object]]) -> List[DailyRecord]:
    records: List[DailyRecord] = []
    for row in rows:
        row_date = _parse_date(row.get("日期"))
        loads = [_parse_float(row.get(slot)) for slot in TIME_SLOTS]
        records.append(DailyRecord(date=row_date, loads=loads))
    records.sort(key=lambda record: record.date)
    return records


def _mean_profile(profiles: Sequence[Sequence[float]]) -> List[float]:
    length = len(TIME_SLOTS)
    aggregates = [0.0] * length
    for profile in profiles:
        for idx, value in enumerate(profile):
            aggregates[idx] += value
    count = float(len(profiles))
    return [value / count for value in aggregates]


def _weighted_blend(weighted_profiles: Sequence[tuple[float, Sequence[float]]]) -> List[float]:
    if not weighted_profiles:
        raise ValueError("没有可用于预测的参考曲线")
    length = len(TIME_SLOTS)
    result = [0.0] * length
    total_weight = sum(weight for weight, _ in weighted_profiles)
    if total_weight == 0:
        raise ValueError("权重之和不可为零")
    for weight, profile in weighted_profiles:
        for idx in range(length):
            result[idx] += weight * profile[idx]
    return [value / total_weight for value in result]


def _predict_with_weights(
    target_date: date,
    history: Sequence[DailyRecord],
    weights: tuple[float, float, float],
) -> List[float]:
    """根据历史记录和训练出的权重给出下一日曲线预测。"""

    if not history:
        raise ValueError("历史数据不足，无法预测")

    last_day_weight, weekday_weight, recent_mean_weight = weights

    weighted_profiles: List[tuple[float, Sequence[float]]] = []

    last_day = history[-1]
    if last_day_weight > 0:
        weighted_profiles.append((last_day_weight, last_day.loads))

    same_week_profiles = [
        record.loads
        for record in history
        if record.date.weekday() == target_date.weekday()
    ]
    if weekday_weight > 0 and same_week_profiles:
        weighted_profiles.append((weekday_weight, _mean_profile(same_week_profiles[-4:])))

    recent_span = history[-5:] if len(history) >= 5 else history
    if recent_mean_weight > 0 and len(recent_span) >= 2:
        weighted_profiles.append(
            (
                recent_mean_weight,
                _mean_profile([rec.loads for rec in recent_span]),
            )
        )

    return _weighted_blend(weighted_profiles)


def _backtest_weights(
    records: Sequence[DailyRecord],
    weights: tuple[float, float, float],
    validation_days: int,
) -> float:
    if validation_days <= 0 or len(records) <= validation_days:
        return 1.0

    history = list(records[:-validation_days])
    validation_segment = records[-validation_days:]
    if not history:
        return 0.0

    worst_accuracy = 1.0
    for record in validation_segment:
        prediction = _predict_with_weights(record.date, history, weights)
        accuracy, _ = evaluate_predictions(record.loads, prediction)
        worst_accuracy = min(worst_accuracy, accuracy)
        history.append(record)

    return worst_accuracy


def _weight_candidates(
    centre: tuple[float, float, float],
    span: float,
) -> List[tuple[float, float, float]]:
    last_c, weekday_c, recent_c = centre
    step = max(span / 4, 0.02)

    def _range_around(base: float) -> List[float]:
        lower = max(0.0, base - span)
        upper = base + span
        values: List[float] = []
        current = lower
        while current <= upper + 1e-9:
            values.append(round(current, 4))
            current += step
        return values or [max(0.0, round(base, 4))]

    candidates: List[tuple[float, float, float]] = []
    for last_weight in _range_around(last_c):
        for weekday_weight in _range_around(weekday_c):
            for recent_weight in _range_around(recent_c):
                if last_weight <= 0 and weekday_weight <= 0 and recent_weight <= 0:
                    continue
                candidates.append((last_weight, weekday_weight, recent_weight))

    if centre not in candidates:
        candidates.append(centre)

    return candidates


def _global_weight_search(
    records: Sequence[DailyRecord],
    validation_days: int,
    *,
    step: float,
    max_weight: float,
) -> tuple[tuple[float, float, float], float]:
    """Perform a coarse grid search over the entire weight space."""

    if step <= 0:
        raise ValueError("Global search step 必须为正")

    weight_values = _float_range(0.0, max_weight, step)
    best_accuracy = float("-inf")
    best_weights: Optional[tuple[float, float, float]] = None

    for last_weight in weight_values:
        for weekday_weight in weight_values:
            for recent_weight in weight_values:
                if last_weight <= 0 and weekday_weight <= 0 and recent_weight <= 0:
                    continue
                weights = (last_weight, weekday_weight, recent_weight)
                accuracy = _backtest_weights(records, weights, validation_days)
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_weights = weights

    if best_weights is None:
        best_weights = (1.0, 0.0, 0.0)
        best_accuracy = _backtest_weights(records, best_weights, validation_days)

    return best_weights, best_accuracy


def _float_range(start: float, stop: float, step: float) -> List[float]:
    values: List[float] = []
    current = start
    # add a small epsilon to avoid floating point issues
    while current <= stop + step * 0.5:
        values.append(round(current, 6))
        current += step
    return values or [round(start, 6)]


def _mean_absolute_percentage_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    total = 0.0
    count = 0
    for a, p in zip(actual, predicted):
        denominator = abs(a) if abs(a) > 1e-6 else 1e-6
        total += abs(a - p) / denominator
        count += 1
    return total / max(count, 1)


def evaluate_predictions(actual: Sequence[float], predicted: Sequence[float]) -> tuple[float, float]:
    mape = _mean_absolute_percentage_error(actual, predicted)
    return 1.0 - mape, mape


def forecast(
    data: Iterable[Mapping[str, object]],
    evaluation_days: int = 7,
    *,
    model: Optional[SeasonalWeightedAverageModel] = None,
    max_training_attempts: int = 5,
    weights_path: Optional[Path] = None,
    persist_weights: bool = True,
) -> List[ForecastResult]:
    rows = _ensure_sequence(data)
    records = _records_from_rows(rows)
    if len(records) <= evaluation_days:
        raise ValueError("数据量不足，无法进行评估")

    training_records = records[:-evaluation_days]
    evaluation_records = records[-evaluation_days:]

    if model is None:
        if weights_path and weights_path.exists():
            try:
                model = SeasonalWeightedAverageModel.load(weights_path)
            except Exception as exc:  # pragma: no cover - defensive
                raise RuntimeError(f"无法从 {weights_path} 读取模型权重: {exc}") from exc
        else:
            model = SeasonalWeightedAverageModel()

    attempt = 0
    best_results: Optional[List[ForecastResult]] = None
    best_accuracy = float("-inf")

    while attempt < max_training_attempts:
        attempt += 1
        history: List[DailyRecord] = training_records.copy()
        model.fit(history)

        results: List[ForecastResult] = []
        for record in evaluation_records:
            prediction = model.predict(record.date, history)
            accuracy, mape = evaluate_predictions(record.loads, prediction)
            results.append(
                ForecastResult(
                    date=record.date,
                    accuracy=accuracy,
                    mape=mape,
                    actual=list(record.loads),
                    predicted=list(prediction),
                    model_name="SeasonalWeightedAverage",
                )
            )
            history.append(record)

        worst_result = min(results, key=lambda res: res.accuracy)
        if worst_result.accuracy >= MIN_REQUIRED_ACCURACY:
            if weights_path and persist_weights:
                model.save(weights_path)
            return results

        attempt_best = min(res.accuracy for res in results)
        if attempt_best > best_accuracy:
            best_accuracy = attempt_best
            best_results = results

        if hasattr(model, "increase_training_intensity"):
            model.increase_training_intensity()
        else:
            break

    if best_results is not None:
        worst_result = min(best_results, key=lambda res: res.accuracy)
        raise RuntimeError(
            "Accuracy requirement (>=97%) not met after intensified training.",
            f"Best attempt still had day {worst_result.date.isoformat()} at {worst_result.accuracy:.3%}.",
        )

    raise RuntimeError("Accuracy requirement (>=97%) not met and training could not be intensified.")


def dataframe_from_csv(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
    missing = [slot for slot in TIME_SLOTS if slot not in reader.fieldnames]
    if missing:
        raise ValueError(f"缺少必需的负荷列: {missing[:5]}")
    return rows


def build_demo_dataset(days: int = 21) -> List[Dict[str, object]]:
    rng = Random(42)
    base_profile = [
        8500.0 + 1500.0 * math.sin(2 * math.pi * idx / len(TIME_SLOTS))
        for idx in range(len(TIME_SLOTS))
    ]
    start = date(2023, 1, 1)
    records: List[Dict[str, object]] = []

    for day_index in range(days):
        current_date = start + timedelta(days=day_index)
        weekday_type = 1 if current_date.weekday() < 5 else 2
        day_factor = 1 + 0.025 * math.sin(2 * math.pi * day_index / 7)
        weather_shift = rng.gauss(0.0, 0.4)
        noise = [rng.gauss(0.0, 45.0) for _ in TIME_SLOTS]

        loads: List[float] = []
        for base, eps in zip(base_profile, noise):
            value = base * day_factor + weather_shift * 110 + eps
            loads.append(max(4200.0, value))

        temp_mean = 15 + 7 * math.sin(2 * math.pi * current_date.timetuple().tm_yday / 365.25)
        record = {
            "日期": current_date.isoformat(),
            "年": current_date.year,
            "月": current_date.month,
            "日": current_date.day,
            "季节": (current_date.month % 12) // 3 + 1,
            "日最高气温": temp_mean + 2.3,
            "日平均气温": temp_mean,
            "日最低气温": temp_mean - 2.1,
            "平均风速": 2.6 + rng.random() * 0.6,
            "平均湿度": 68 + rng.random() * 8,
            "平均降雨量": max(0.0, rng.gauss(0.18, 0.12)),
            "平均气压": 1010 + rng.gauss(0.0, 2.2),
            "星期类型": weekday_type,
            "前一日平均负荷": mean(loads),
        }
        record.update({slot: loads[idx] for idx, slot in enumerate(TIME_SLOTS)})
        records.append(record)

    return records


def save_results(results: Sequence[ForecastResult], path: Optional[Path]) -> None:
    payload = {"forecasts": [result.to_dict() for result in results]}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if path is None:
        print(text)
    else:
        path.write_text(text, encoding="utf-8")


def run_cli(argv: Optional[Iterable[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="CSV 历史负荷文件")
    parser.add_argument("--output", type=Path, help="可选的预测 JSON 输出路径")
    parser.add_argument(
        "--evaluation-days",
        type=int,
        default=7,
        help="使用最近多少天进行精度校验",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="使用内置的演示数据",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="可选的模型权重 JSON 文件路径",
    )
    parser.add_argument(
        "--no-save-weights",
        action="store_true",
        help="仅加载权重而不在训练后保存",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.demo:
        dataset = build_demo_dataset(max(args.evaluation_days + 14, 21))
    elif args.data:
        dataset = dataframe_from_csv(args.data)
    else:
        raise SystemExit("请提供 --data 或者使用 --demo")

    results = forecast(
        dataset,
        evaluation_days=args.evaluation_days,
        weights_path=args.weights,
        persist_weights=not args.no_save_weights,
    )
    save_results(results, args.output)


if __name__ == "__main__":
    run_cli()

