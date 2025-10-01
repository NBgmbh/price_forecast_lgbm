Python script that fetches historical weather & price data, trains a KNN model and produces short-term price forecasts.

## Quickstart
1. Create venv and install: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
2. Run: `python price_predictor.py` (will fetch data and train)
3. Outputs:
   - `training_data_full.csv`
   - `prediction_input_data.csv`
   - `price_forecast_DE_YYYYMMDD_HH.csv`

## Notes & caveats
- Uses public APIs (open-meteo and smard.de). No API keys required.
- Do **not** commit generated CSVs. They are ignored by `.gitignore`.
- Python 3.10+ required due to usage of `X | None` typing.


