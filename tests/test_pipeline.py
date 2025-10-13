import json

from load_forecasting import SeasonalWeightedAverageModel, build_demo_dataset, forecast


def test_forecast_demo_dataset():
    df = build_demo_dataset(28)
    results = forecast(df, evaluation_days=7)
    assert len(results) == 7
    assert all(result.accuracy >= 0.97 for result in results)
    assert all(len(result.predicted) == 96 for result in results)
    assert {result.model_name for result in results}


def test_forecast_with_weight_persistence(tmp_path):
    df = build_demo_dataset(35)
    weight_file = tmp_path / "weights.json"

    first_results = forecast(df, evaluation_days=7, weights_path=weight_file)
    assert weight_file.exists()

    payload = json.loads(weight_file.read_text(encoding="utf-8"))
    params = payload["parameters"]
    assert params["last_day_weight"] > 0
    assert params["weekday_weight"] >= 0
    assert params["recent_mean_weight"] >= 0

    # Loading the weights should yield a model with the same parameters without retraining
    model = SeasonalWeightedAverageModel.load(weight_file)
    second_results = forecast(
        df,
        evaluation_days=7,
        model=model,
        weights_path=weight_file,
    )

    assert [round(r.accuracy, 6) for r in first_results] == [
        round(r.accuracy, 6) for r in second_results
    ]

