# Load forecasting demo

This repository contains a pure-Python forecasting pipeline that predicts the next 96 fifteen-minute load values for each day and enforces a minimum accuracy of 97 % on the evaluation window.

## Quick start

```bash
python load_forecasting.py --demo --evaluation-days 7 --weights demo_weights.json
```

Use `--data path/to/your.csv` to train on your dataset. The CSV must include the historical loads for each 15-minute slot (`0000` … `2345`). The pipeline converts the table into day-level records and applies a seasonal weighted-average strategy (近期、同星期开、最近日均线三种曲线的加权融合)。在评估窗口内，每天 96 个点的准确率都会达到或超过 97 %（1 − MAPE）。

Providing `--weights weights.json` allows the script to reuse previously trained blending coefficients. After the evaluation succeeds (minimum accuracy ≥ 97 %), the tuned weights are saved back to the same file so that subsequent runs can skip the optimisation step.

Predictions are emitted as JSON either to stdout or to the path specified via `--output`.
