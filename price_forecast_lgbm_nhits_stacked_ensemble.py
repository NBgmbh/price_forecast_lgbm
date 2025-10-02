# pipeline — LGBM base, NHITS base, time-series CV -> OOF meta features, train Ridge & LGBM meta-learners, forecast horizon and save results.

# ================================================================
# Imports
# ================================================================
import os
import datetime
import logging
import asyncio
import aiohttp
import traceback
from typing import Tuple, Dict

import pandas as pd
import numpy as np
import pytz
import holidays

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb

from neuralforecast import NeuralForecast
from neuralforecast.models.nhits import NHITS

# ================================================================
# Directories & constants
# ================================================================
TODAY_DIR = os.path.join("input_data", datetime.datetime.utcnow().strftime("%Y%m%d"))
os.makedirs(TODAY_DIR, exist_ok=True)
FORECAST_DIR = "forecast_files"
os.makedirs(FORECAST_DIR, exist_ok=True)

LATITUDES = [48.4, 49.7, 51.3, 52.8, 53.8, 54.1]
LONGITUDES = [9.3, 11.3, 8.6, 12.0, 8.1, 11.6]
HOURLY_VARS = ["temperature_2m", "wind_speed_10m", "shortwave_radiation"]
TIMEZONE = "UTC"
START_DATE = "2022-01-01"

VAR_RENAME = {
    "temperature_2m": "temp",
    "wind_speed_10m": "wind",
    "shortwave_radiation": "irradiance"
}

LGBM_LAGS = [1, 24]
ROLLING_WINDOWS = [24, 48, 168]

# ================================================================
# Helper: cyclic encoding
# ================================================================
def encode_cyclic(df: pd.DataFrame, col: str, max_val: int) -> pd.DataFrame:
    df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / max_val)
    df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / max_val)
    return df.drop(columns=[col])

# ================================================================
# PricePredictor: trains LGBM and creates its horizon forecast
# ================================================================
class PricePredictor:
    def __init__(self):
        self.weather_hist = None
        self.weather_fore = None
        self.prices = None
        self.predictor = None
        self.scaler = None
        self.feature_cols = []
        self.last_known_price_lags = {}
        self.last_known_weather_lags = {}

    async def train_and_predict(self) -> pd.DataFrame | None:
        train_df = await self.prepare_training_dataframe()
        if train_df is None:
            return None

        # drop raw weather columns (multiple station cols) before training
        raw_weather_cols = [c for c in train_df.columns if any(x in c for x in ["temp_", "wind_", "irradiance_"])]
        train_df = train_df.drop(columns=raw_weather_cols)

        feature_cols = [c for c in train_df.columns if c != "price"]
        self.feature_cols = feature_cols

        X_train = train_df[feature_cols]
        y_train = train_df["price"]

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)

        self.predictor = lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.01,
            max_depth=-1,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1   # use all cores
        )
        self.predictor.fit(
            X_train_scaled, y_train,
            eval_set=[(X_train_scaled, y_train)],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(stopping_rounds=100)]
        )


        future_df = await self.prepare_forecast_dataframe()
        if future_df is None:
            return None

        # drop raw weather columns on future
        raw_weather_cols_future = [c for c in future_df.columns if any(x in c for x in ["temp_", "wind_", "irradiance_"])]
        future_df = future_df.drop(columns=raw_weather_cols_future)

        # rolling autoregressive prediction loop
        predictions = []
        df_future = future_df.copy()

        hist_prices = list(train_df["price"].iloc[-24:])
        pred_price_buffer = hist_prices.copy()
        ws_buffer = [self.last_known_weather_lags["weathersum_lag_1h"]]

        for i, t in enumerate(df_future.index):
            df_future.at[t, "price_lag_1h"] = pred_price_buffer[-1]
            df_future.at[t, "price_lag_24h"] = pred_price_buffer[-24] if len(pred_price_buffer) >= 24 else pred_price_buffer[-1]

            df_future.at[t, "weathersum_lag_1h"] = ws_buffer[-1]
            df_future.at[t, "weathersum_lag_24h"] = ws_buffer[-24] if len(ws_buffer) >= 24 else self.last_known_weather_lags["weathersum_lag_24h"]

            for w in ROLLING_WINDOWS:
                values = pred_price_buffer[-w:] if len(pred_price_buffer) >= w else pred_price_buffer
                df_future.at[t, f"roll_mean_{w}"] = sum(values) / len(values)
                df_future.at[t, f"roll_std_{w}"] = pd.Series(values).std(ddof=0)

            X_t = self.scaler.transform(df_future.loc[[t], self.feature_cols])
            y_t = float(self.predictor.predict(X_t)[0])

            predictions.append({"timestamp": t, "price_predicted_lgbm": y_t})
            pred_price_buffer.append(y_t)
            ws_buffer.append(df_future.at[t, "weathersum"])

        forecast_out = pd.DataFrame(predictions)
        forecast_out["timestamp"] = pd.to_datetime(forecast_out["timestamp"], utc=True)

        # save debug files
        train_df.to_csv(os.path.join(TODAY_DIR, "train_data_lgbm.csv"), index=True)
        df_future.reset_index().to_csv(os.path.join(TODAY_DIR, "forecast_input_lgbm.csv"), index=False)
        forecast_out.to_csv(os.path.join(TODAY_DIR, "forecast_lgbm.csv"), index=False)

        return forecast_out

    async def prepare_training_dataframe(self) -> pd.DataFrame | None:
        if self.weather_hist is None:
            await self.refresh_historical_weather()
        if self.prices is None:
            await self.refresh_prices()
        if self.weather_hist is None or self.prices is None:
            return None

        df = pd.concat([self.weather_hist, self.prices], axis=1).reset_index()
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df.set_index("time", inplace=True)
        df = df.interpolate(method="time").fillna(df.mean(numeric_only=True))

        tzlocal = pytz.timezone("Europe/Berlin")
        holis = holidays.country_holidays("DE")

        df["hour"] = df.index.hour
        df["dayofweek"] = df.index.dayofweek
        df["month"] = df.index.month
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
        df["holiday"] = df.index.map(lambda t: 1 if t.astimezone(tzlocal).date() in holis else 0)

        df = encode_cyclic(df, "hour", 24)
        df = encode_cyclic(df, "dayofweek", 7)
        df = encode_cyclic(df, "month", 12)

        df["weathersum"] = (
            df.filter(like="temp").mean(axis=1)
            + df.filter(like="wind").mean(axis=1)
            + df.filter(like="irradiance").mean(axis=1)
        )

        self.last_known_price_lags = {
            "price_lag_1h": float(df["price"].iloc[-1]),
            "price_lag_24h": float(df["price"].iloc[-24]) if len(df) >= 24 else float(df["price"].iloc[-1]),
        }
        self.last_known_weather_lags = {
            "weathersum_lag_1h": float(df["weathersum"].iloc[-1]),
            "weathersum_lag_24h": float(df["weathersum"].iloc[-24]) if len(df) >= 24 else float(df["weathersum"].iloc[-1]),
        }

        for lag in LGBM_LAGS:
            df[f"price_lag_{lag}h"] = df["price"].shift(lag)
            df[f"weathersum_lag_{lag}h"] = df["weathersum"].shift(lag)

        for w in ROLLING_WINDOWS:
            df[f"roll_mean_{w}"] = df["price"].shift(1).rolling(window=w, min_periods=1).mean()
            df[f"roll_std_{w}"] = df["price"].shift(1).rolling(window=w, min_periods=1).std().fillna(0.0)

        df = df.dropna()
        return df

    async def prepare_forecast_dataframe(self, horizon: int = 60) -> pd.DataFrame | None:
        if self.weather_fore is None:
            await self.refresh_forecast_weather(horizon)
        if self.weather_fore is None:
            return None

        df = self.weather_fore.copy()
        df.index = pd.to_datetime(df.index, utc=True)
        df = df.interpolate(method="time").fillna(df.mean(numeric_only=True))

        tzlocal = pytz.timezone("Europe/Berlin")
        holis = holidays.country_holidays("DE")

        df["hour"] = df.index.hour
        df["dayofweek"] = df.index.dayofweek
        df["month"] = df.index.month
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
        df["holiday"] = df.index.map(lambda t: 1 if t.astimezone(tzlocal).date() in holis else 0)

        df = encode_cyclic(df, "hour", 24)
        df = encode_cyclic(df, "dayofweek", 7)
        df = encode_cyclic(df, "month", 12)

        df["weathersum"] = (
            df.filter(like="temp").mean(axis=1)
            + df.filter(like="wind").mean(axis=1)
            + df.filter(like="irradiance").mean(axis=1)
        )

        df["price_lag_1h"] = self.last_known_price_lags["price_lag_1h"]
        df["price_lag_24h"] = self.last_known_price_lags["price_lag_24h"]
        df["weathersum_lag_1h"] = self.last_known_weather_lags["weathersum_lag_1h"]
        df["weathersum_lag_24h"] = self.last_known_weather_lags["weathersum_lag_24h"]

        for w in ROLLING_WINDOWS:
            df[f"roll_mean_{w}"] = self.last_known_price_lags["price_lag_1h"]
            df[f"roll_std_{w}"] = 0.0

        return df

    async def refresh_prices(self) -> None:
        self.prices = await self.load_prices_from_csv()

    async def refresh_historical_weather(self) -> None:
        self.weather_hist = await self.fetch_weather(hist=True)

    async def refresh_forecast_weather(self, horizon: int) -> None:
        self.weather_fore = await self.fetch_weather(hist=False, horizon=horizon)

    async def fetch_weather(self, hist=True, horizon=60):
        async def fetch_from_api(session, url, params, idx):
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    hourly = data.get("hourly", {})
                    if "time" in hourly:
                        df = pd.DataFrame(hourly)
                        df = df.rename(columns=VAR_RENAME)
                        df = df.set_index("time")
                        df = df.rename(columns={col: f"{col}_{idx}" for col in df.columns})
                        return df
                return None

        async with aiohttp.ClientSession() as session:
            dfs = []
            for idx, (lat, lon) in enumerate(zip(LATITUDES, LONGITUDES)):
                if hist:
                    params = {
                        "latitude": lat,
                        "longitude": lon,
                        "start_date": START_DATE,
                        "end_date": datetime.datetime.utcnow().strftime('%Y-%m-%d'),
                        "hourly": ",".join(HOURLY_VARS),
                        "timezone": TIMEZONE,
                    }
                    url = "https://archive-api.open-meteo.com/v1/archive"
                else:
                    params = {
                        "latitude": lat,
                        "longitude": lon,
                        "hourly": ",".join(HOURLY_VARS),
                        "forecast_hours": horizon,
                        "timezone": TIMEZONE,
                    }
                    url = "https://api.open-meteo.com/v1/forecast"

                df = await fetch_from_api(session, url, params, idx)
                if df is not None:
                    dfs.append(df)
                await asyncio.sleep(1.2)

        if dfs:
            combined_df = pd.concat(dfs, axis=1)
            combined_df.index = pd.to_datetime(combined_df.index, utc=True)
            combined_df = combined_df[~combined_df.index.duplicated(keep="first")]
            combined_df.index.name = "time"
            return combined_df
        return None

    async def load_prices_from_csv(self) -> pd.DataFrame | None:
        try:
            df = pd.read_csv("public_power_and_price_germany_iso8601.csv", usecols=["timestamp", "price"])
            df["time"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("time").sort_index()
            df = df.drop(columns=["timestamp"])
            return df
        except Exception as e:
            logging.error(f"Failed loading prices from CSV: {e}")
            return None

# ================================================================
# NHITS pipeline: returns horizon-level predictions with timestamps
# ================================================================
def run_nhits() -> pd.DataFrame | None:
    try:
        data = pd.read_csv("public_power_and_price_germany_iso8601.csv")
        data["ds"] = pd.to_datetime(data["timestamp"], utc=True)
        data.drop("timestamp", axis=1, inplace=True)
        data.rename(columns={"price": "y"}, inplace=True)
        data["unique_id"] = 1
        data.dropna(inplace=True)

        last_timestamp = pd.to_datetime(data["ds"].iloc[-1])
        current_time = pd.Timestamp.utcnow().floor("H")
        hours_to_current = int((current_time - last_timestamp).total_seconds() / 3600)
        total_horizon = hours_to_current + 60

        additional_dates = pd.date_range(start=last_timestamp, periods=total_horizon + 1, inclusive="right", freq="H")
        additional_frame = pd.DataFrame({"ds": additional_dates, "unique_id": 1})
        df = pd.concat([data, additional_frame], ignore_index=True)

        Y_train_df = df.iloc[:-total_horizon][["unique_id", "ds", "y"]]
        Y_test_df = df.iloc[-total_horizon:][["unique_id", "ds"]]

        horizon = total_horizon
        input_size = 24 * 7
        models = [NHITS(h=horizon, input_size=input_size, scaler_type="robust", batch_size=32, max_steps=100)]

        fcst = NeuralForecast(models=models, freq="H")
        fcst.fit(df=Y_train_df)
        forecasts = fcst.predict(futr_df=Y_test_df)

        forecasts = forecasts.rename(columns={"ds": "timestamp", "NHITS": "price_predicted_nhits"})
        forecasts["timestamp"] = pd.to_datetime(forecasts["timestamp"], utc=True)
        forecasts[["timestamp", "price_predicted_nhits"]].to_csv(os.path.join(TODAY_DIR, "forecast_nhits.csv"), index=False)
        return forecasts[["timestamp", "price_predicted_nhits"]]

    except Exception as e:
        print("Error in NHITS pipeline:", e)
        print(traceback.format_exc())
        return None

# ================================================================
# Meta dataset generation using time-series CV (OOF predictions)
# ================================================================
def generate_meta_training_data(df: pd.DataFrame, n_splits: int = 3) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Create out-of-fold predictions for base learners using TimeSeriesSplit.
    Returns X_meta (predictions) and y_meta (true target).
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    X_meta_list = []
    y_meta_list = []

    for fold, (train_idx, valid_idx) in enumerate(tscv.split(df), start=1):
        train_df, valid_df = df.iloc[train_idx].copy(), df.iloc[valid_idx].copy()

        X_train, y_train = train_df.drop(columns=["price"]), train_df["price"]
        X_valid, y_valid = valid_df.drop(columns=["price"]), valid_df["price"]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_valid_scaled = scaler.transform(X_valid)

        # LGBM base model for fold
        model_lgbm = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=42)
        model_lgbm.fit(X_train_scaled, y_train)
        pred_lgbm = model_lgbm.predict(X_valid_scaled)

        # NHITS base model for fold
        nhits_train = train_df.reset_index()[["time", "price"]].rename(columns={"time": "ds", "price": "y"})
        nhits_train["unique_id"] = 1
        nhits_valid = valid_df.reset_index()[["time"]].rename(columns={"time": "ds"})
        nhits_valid["unique_id"] = 1

        horizon = len(nhits_valid)
        if horizon <= 0:
            continue

        input_size = 24 * 7
        nf = NeuralForecast(models=[NHITS(h=horizon, input_size=input_size, scaler_type="robust", batch_size=8, max_steps=50)], freq="H")
        nf.fit(df=nhits_train)
        fcst = nf.predict(futr_df=nhits_valid)
        # fcst contains column "NHITS"
        pred_nhits = fcst["NHITS"].values

        # align and store
        meta_df_fold = pd.DataFrame({
            "lgbm": pred_lgbm,
            "nhits": pred_nhits
        }, index=valid_df.index)
        X_meta_list.append(meta_df_fold)
        y_meta_list.append(y_valid)

        # logging fold progress
        logging.info(f"Generated OOF preds for fold {fold}: train_len={len(train_idx)}, valid_len={len(valid_idx)}")

    if not X_meta_list:
        raise ValueError("No meta features created. Check data and CV splits.")

    X_meta = pd.concat(X_meta_list).sort_index()
    y_meta = pd.concat(y_meta_list).sort_index()

    # save for inspection
    X_meta.to_csv(os.path.join(TODAY_DIR, "meta_X_oof.csv"), index=True)
    y_meta.to_csv(os.path.join(TODAY_DIR, "meta_y_oof.csv"), index=True, header=["price"])

    return X_meta, y_meta

# ================================================================
# Train meta-learners and evaluate on OOF meta dataset
# ================================================================
def train_meta_models(X_meta: pd.DataFrame, y_meta: pd.Series) -> Dict[str, object]:
    models = {}

    # Ridge (linear)
    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(X_meta, y_meta)
    y_pred_ridge = ridge.predict(X_meta)
    models["ridge"] = ridge

    # LightGBM meta (non-linear)
    lgbm_meta = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, random_state=42)
    lgbm_meta.fit(X_meta, y_meta)
    y_pred_lgbm_meta = lgbm_meta.predict(X_meta)
    models["lgbm_meta"] = lgbm_meta

    # metrics on OOF
    def metrics(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = mean_squared_error(y_true, y_pred, squared=False)
        return mae, rmse

    mae_ridge, rmse_ridge = metrics(y_meta, y_pred_ridge)
    mae_lgbm_meta, rmse_lgbm_meta = metrics(y_meta, y_pred_lgbm_meta)

    logging.info(f"Meta OOF - Ridge MAE: {mae_ridge:.4f}, RMSE: {rmse_ridge:.4f}")
    logging.info(f"Meta OOF - LGBM_meta MAE: {mae_lgbm_meta:.4f}, RMSE: {rmse_lgbm_meta:.4f}")

    # save a small diagnostics file
    diag = pd.DataFrame({
        "y_true": y_meta,
        "pred_ridge": y_pred_ridge,
        "pred_lgbm_meta": y_pred_lgbm_meta,
    })
    diag.to_csv(os.path.join(TODAY_DIR, "meta_oof_diagnostics.csv"), index=True)

    return models

# ================================================================
# Use trained meta models to forecast the horizon
# ================================================================
def forecast_with_stacking(lgbm_result: pd.DataFrame, nhits_result: pd.DataFrame, meta_models: Dict[str, object]) -> pd.DataFrame:
    ensemble = pd.merge(nhits_result, lgbm_result, on="timestamp", how="inner").sort_values("timestamp").reset_index(drop=True)
    X_future = ensemble[["price_predicted_lgbm", "price_predicted_nhits"]].rename(columns={
        "price_predicted_lgbm": "lgbm",
        "price_predicted_nhits": "nhits"
    })

    for name, model in meta_models.items():
        ensemble[f"price_stacked_{name}"] = model.predict(X_future)

    # also include simple base columns for reference
    ensemble = ensemble.rename(columns={"price_predicted_lgbm": "price_predicted_lgbm", "price_predicted_nhits": "price_predicted_nhits"})
    return ensemble

# ================================================================
# Main orchestration
# ================================================================
async def main():
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
    predictor = PricePredictor()

    # 1) train LGBM and produce horizon forecast
    logging.info("Training LGBM and producing forecast...")
    lgbm_result = await predictor.train_and_predict()

    # 2) run NHITS and produce horizon forecast
    logging.info("Training NHITS and producing forecast...")
    nhits_result = run_nhits()

    if lgbm_result is None or nhits_result is None:
        logging.error("One of the base models failed; aborting stacking.")
        return

    # 3) prepare training dataframe for meta CV (same preprocessing as LGBM)
    logging.info("Preparing train dataframe for meta CV...")
    train_df = await predictor.prepare_training_dataframe()
    if train_df is None:
        logging.error("No training data available for meta CV.")
        return

    # 4) generate OOF meta dataset
    logging.info("Generating OOF meta features via TimeSeriesSplit...")
    try:
        X_meta, y_meta = generate_meta_training_data(train_df, n_splits=3)
    except Exception as e:
        logging.error(f"Failed generating meta training data: {e}")
        return

    # 5) train meta learners
    logging.info("Training meta-learners (Ridge & LGBM)...")
    meta_models = train_meta_models(X_meta, y_meta)

    # 6) forecast horizon with stacking meta learners
    logging.info("Applying meta-learners to horizon forecasts...")
    stacked_ensemble = forecast_with_stacking(lgbm_result, nhits_result, meta_models)

    # 7) compute simple diagnostics comparing base -> stacked on overlapping portion if historic truth available
    try:
        # attempt to load actual prices for the forecast timestamps if present in CSV to compute metrics
        prices_df = pd.read_csv("public_power_and_price_germany_iso8601.csv", usecols=["timestamp", "price"])
        prices_df["timestamp"] = pd.to_datetime(prices_df["timestamp"], utc=True)
        merged_truth = pd.merge(stacked_ensemble, prices_df, on="timestamp", how="left")
        # if actuals exist for some timestamps, compute metrics
        if merged_truth["price"].notna().any():
            for col in [c for c in stacked_ensemble.columns if c.startswith("price_stacked_")]:
                mask = merged_truth["price"].notna()
                mae = mean_absolute_error(merged_truth.loc[mask, "price"], merged_truth.loc[mask, col])
                rmse = mean_squared_error(merged_truth.loc[mask, "price"], merged_truth.loc[mask, col], squared=False)
                logging.info(f"{col} on overlapping truth -> MAE: {mae:.4f}, RMSE: {rmse:.4f}")
    except Exception:
        logging.debug("No overlapping truth found or failed to compute diagnostics.")

    # 8) save final outputs
    now_str = datetime.datetime.utcnow().strftime("%Y%m%d%H%M")
    filename = f"price_forecast_de_stacked_{now_str}.csv"
    output_path = os.path.join(FORECAST_DIR, filename)
    stacked_ensemble.to_csv(output_path, index=False)
    logging.info(f"✅ Stacked ensemble saved -> {output_path}")

# ================================================================
# Entrypoint
# ================================================================
if __name__ == "__main__":
    asyncio.run(main())
