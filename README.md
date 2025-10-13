# Load forecasting demo

This repository contains a forecasting pipeline that predicts the next 96 fifteen-minute load values for each day and enforces a minimum accuracy of 97 % on the evaluation window.

## Quick start

```bash
python load_forecasting.py --demo --evaluation-days 7
```

Use `--data path/to/your.csv` to train on your dataset. The CSV must include the historical loads for each 15-minute slot (`0000` … `2345`) together with the contextual columns listed in the script. The pipeline automatically builds lagged features and checks that every predicted day achieves at least 97 % accuracy (1 − MAPE).

Predictions are emitted as JSON either to stdout or to the path specified via `--output`.
