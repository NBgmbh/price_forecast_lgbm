# Energy Forecasting Pipelines (Germany)

This repository contains **7 independent forecasting scripts** for electricity prices and wind generation in Germany.
All scripts fetch weather (Open-Meteo) and market data (SMARD / Energy-Charts) and save forecast CSV outputs.

---

## Notes, caveats & tips

- Ridge is used only in the stacked pipeline as a linear meta-learner.

- Scripts use external APIs (Open-Meteo, SMARD); API responses and formats may change — watch for parsing errors.

- If you want a lighter install (no PyTorch / NeuralForecast), remove torch, pytorch-lightning, and neuralforecast from requirements.txt and only run LightGBM/KNN scripts.

- Models used across the repo: **KNN, Ridge, LightGBM, NHITS (NeuralForecast / PyTorch)**.

---

## Files / Scripts (overview)

**Price forecasting**
1. `price_forecast_knn.py`  
   - Model: `KNeighborsRegressor` (scikit-learn)  
   - Key points: weather + calendar features, linear-regression scaling of features, imputing, trains and generates a 60-hour forecast.  
   - Outputs: `training_data_full.csv`, `price_forecast_DE_<YYYYMMDD_HH>.csv`, `forecast_input_data.csv`

2. `price_forecast_laggedFeatures_lgbm.py` 
   - Model: `LightGBM` (LGBMRegressor)  
   - Key points: weathersum + price lags (1h, 24h) + weather lags, recursive prediction loop for the horizon (uses predicted lags), saves 60h forecast.  
   - Outputs: `price_forecast_de_<YYYYMMDDHHMM>.csv`

3. `price_forecast_lgbm_nhits_weightedAvg_ensemble.py` 
   - Models: `LightGBM` + `NHITS` (NeuralForecast)  
   - Key points: trains LGBM and NHITS independently, produces a weighted ensemble (w_nhits, w_lgbm) and saves ensemble CSV.  
   - Outputs: files under `input_data/YYYYMMDD` and `forecast_files/price_forecast_de_<YYYYMMDDHHMM>.csv`

4. `price_forecast_lgbm_nhits_stacked_ensemble.py` 
   - Base learners: `LightGBM`, `NHITS`  
   - Meta-learners: **Ridge** (sklearn) and `LightGBM` (as meta)  
   - Key points: TimeSeriesSplit OOF generation to build meta dataset, trains Ridge + LGBM meta learners on OOF predictions, applies stacking to horizon forecasts.  
   - **Note:** `Ridge` is used **only** here.  
   - Outputs: stacked forecast `forecast_files/price_forecast_de_stacked_<YYYYMMDDHHMM>.csv`, meta OOF diagnostics.

5. `price_forecast_nhits_weather.py`  
   - Model: `NHITS` (neuralforecast) with exogenous features  
   - Key points: calendar cyclic encodings (sin/cos), holiday flags, merges historical & forecast weather into futr_exog_list, trains NHITS and **saves forecast for next 60 hours** (from now).  
   - Outputs: `train_data_nhits.csv`, `test_data_nhits.csv`, `price_forecast_de_<YYYYMMDDHHMM>.csv`

**Wind forecasting**

6. `wind_forecast_lgbm.py` 
   - Model: `LightGBM` (two models) — simpler version of the wind model (no lag features)  
   - Key points: lighter pipeline, forecasts 48 hours and saves forecasts + inputs.  
   - Outputs: `wind_forecast_de_<YYYYMMDD>.csv`, `wind_forecast_data_<YYYYMMDD>.csv`


7. `wind_forecast_lagged_features_lgbm.py` 
   - Model: `LightGBM` (two models) — predicts **Wind onshore** and **Wind offshore**  
   - Key points: uses weather + wind production history, lag features (1h & 24h), rolling stats (24,48,168h), trains on historical data and produces a 48-hour forecast.  
   - Outputs: same-named CSV files as script 6.



---

## Data

- Historical German electricity market data: public_power_and_price_germany_iso8601.csv

- Weather features are fetched from Open-Meteo

- Price data fetched from SMARD in few scripts
 

 ---

## Quick start
1. Clone to this repository: `git clone https://github.com/NBgmbh/price_forecast_lgbm`

2. Create venv and install: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

3. For scripts that uses nhits either use public_power_and_price_germany_iso8601.csv file or first run:  `python fetch_energyCharts_API.py` (this way script will use the updated dataset till now)

---





