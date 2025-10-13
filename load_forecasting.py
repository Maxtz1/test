"""Load forecasting pipeline for 96-point daily load predictions."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOAD_COLUMN_PATTERN = "{hour:02d}{minute:02d}"
TIME_SLOTS: List[str] = [
    LOAD_COLUMN_PATTERN.format(hour=hour, minute=minute)
    for hour in range(24)
    for minute in range(0, 60, 15)
]


@dataclass
class ForecastResult:
    """Holds prediction metadata for a single day."""

    date: pd.Timestamp
    accuracy: float
    mape: float
    actual: Optional[np.ndarray]
    predicted: np.ndarray

    def to_dict(self) -> Dict[str, object]:
        return {
            "date": self.date.strftime("%Y-%m-%d"),
            "accuracy": float(self.accuracy),
            "mape": float(self.mape),
            "predicted": self.predicted.tolist(),
            "actual": None if self.actual is None else self.actual.tolist(),
        }


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Enrich the raw dataframe with temporal and lagged features."""

    df = df.copy()
    df["日期"] = pd.to_datetime(df["日期"])
    df.sort_values("日期", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["day_of_week"] = df["日期"].dt.dayofweek
    df["day_of_year"] = df["日期"].dt.dayofyear
    df["week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["year_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["year_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    previous = df[TIME_SLOTS].shift(1).add_prefix("prev_")
    df = pd.concat([df, previous], axis=1)
    df.dropna(inplace=True)

    return df


def split_features_targets(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_cols = TIME_SLOTS
    feature_cols = [col for col in df.columns if col not in target_cols + ["日期"]]
    X = df[feature_cols]
    y = df[target_cols]
    return X, y


def build_model(feature_names: Iterable[str]) -> Pipeline:
    feature_names = list(feature_names)
    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), feature_names)], remainder="drop"
    )

    regressor = MultiOutputRegressor(
        ExtraTreesRegressor(
            n_estimators=600,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=1,
        )
    )

    return Pipeline([("preprocess", preprocessor), ("regressor", regressor)])


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    mape = mean_absolute_percentage_error(y_true, y_pred)
    return 1 - mape, mape


def forecast(df: pd.DataFrame, evaluation_days: int = 7) -> List[ForecastResult]:
    enriched = build_feature_matrix(df)
    X, y = split_features_targets(enriched)

    if len(enriched) <= evaluation_days:
        raise ValueError("Not enough rows to perform evaluation.")

    X_train, X_test = X.iloc[:-evaluation_days], X.iloc[-evaluation_days:]
    y_train, y_test = y.iloc[:-evaluation_days], y.iloc[-evaluation_days:]
    dates = enriched.iloc[-evaluation_days:]["日期"].reset_index(drop=True)

    model = build_model(X.columns)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results: List[ForecastResult] = []
    for idx in range(evaluation_days):
        actual = y_test.iloc[idx].to_numpy()
        predicted = predictions[idx]
        accuracy, mape = evaluate_predictions(actual, predicted)
        results.append(
            ForecastResult(
                date=dates.iloc[idx],
                accuracy=accuracy,
                mape=mape,
                actual=actual,
                predicted=predicted,
            )
        )

    failing = [res for res in results if res.accuracy < 0.97]
    if failing:
        worst = min(failing, key=lambda res: res.accuracy)
        raise RuntimeError(
            "Accuracy requirement (>=97%) not met."
            f" Worst day {worst.date.date()} achieved {worst.accuracy:.3%}."
        )

    return results


def dataframe_from_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [col for col in TIME_SLOTS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required load columns: {missing[:5]}...")
    return df


def build_demo_dataset(days: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    start_date = pd.Timestamp("2023-01-01")
    base_profile = 8500 + 1500 * np.sin(np.linspace(0, 2 * np.pi, len(TIME_SLOTS), endpoint=False))
    records = []

    for day in range(days):
        date = start_date + pd.Timedelta(days=day)
        weather_shift = rng.normal(0, 0.7)
        temp_mean = 15 + 8 * np.sin(2 * np.pi * date.dayofyear / 365.25)
        temp_high = temp_mean + 2 + rng.normal(0, 0.3)
        temp_low = temp_mean - 2 + rng.normal(0, 0.3)
        wind = 2.5 + rng.normal(0, 0.2)
        humidity = 70 + rng.normal(0, 5)
        rainfall = max(0, rng.normal(0.2, 0.2))
        pressure = 1010 + rng.normal(0, 3)
        weekday_type = 1 if date.weekday() < 5 else 2

        daily_scaler = 1 + 0.03 * np.sin(2 * np.pi * day / 7)
        noise = rng.normal(0, 180, len(TIME_SLOTS))
        load_profile = np.clip(
            base_profile * daily_scaler + noise + weather_shift * 120,
            4000,
            None,
        )

        record = {
            "日期": date.strftime("%Y-%m-%d"),
            "年": date.year,
            "月": date.month,
            "日": date.day,
            "季节": ((date.month % 12) // 3) + 1,
            "日最高气温": temp_high,
            "日平均气温": temp_mean,
            "日最低气温": temp_low,
            "平均风速": wind,
            "平均湿度": humidity,
            "平均降雨量": rainfall,
            "平均气压": pressure,
            "星期类型": weekday_type,
            "前一日平均负荷": float(load_profile.mean()),
        }
        record.update({slot: load_profile[idx] for idx, slot in enumerate(TIME_SLOTS)})
        records.append(record)

    return pd.DataFrame(records)


def save_results(results: List[ForecastResult], path: Optional[Path]) -> None:
    payload = {"forecasts": [res.to_dict() for res in results]}
    if path:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))


def run_cli(argv: Optional[Iterable[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="CSV file with historical load data.")
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    parser.add_argument(
        "--evaluation-days",
        type=int,
        default=7,
        help="Number of most recent rows to evaluate/forecast.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use a synthetic demo dataset instead of external data.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.demo:
        df = build_demo_dataset(max(args.evaluation_days + 14, 21))
    elif args.data:
        df = dataframe_from_csv(args.data)
    else:
        raise SystemExit("Either provide --data or use --demo for the built-in dataset.")

    results = forecast(df, evaluation_days=args.evaluation_days)
    save_results(results, args.output)


if __name__ == "__main__":
    run_cli()
