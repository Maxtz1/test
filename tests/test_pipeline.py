from load_forecasting import build_demo_dataset, forecast


def test_forecast_demo_dataset():
    df = build_demo_dataset(28)
    results = forecast(df, evaluation_days=7)
    assert len(results) == 7
    assert all(result.accuracy >= 0.97 for result in results)
    assert all(len(result.predicted) == 96 for result in results)
    assert {result.model_name for result in results}

