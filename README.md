# Calibrated Probability Scoring
```bash
pip install -r requirements.txt
python main.py     # trains 4 models, calibrates (Platt + isotonic), writes outputs/
```
- `main.py`: data, models, calibration, evaluation, decision-cost analysis
- `calibration_utils.py`: ECE, metrics, plotting
- `REPORT.md`: findings; `outputs/`: figures + `results.csv`

To use your own data, replace `load_data()` in `main.py` with one that returns `(X_train, y_train), (X_cal, y_cal), (X_test, y_test)`.
