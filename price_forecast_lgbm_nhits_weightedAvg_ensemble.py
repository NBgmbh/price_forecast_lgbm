# ================================================================
# Imports
# ================================================================
import pandas as pd
import datetime
import aiohttp
import logging
import asyncio
import pytz
import numpy as np
import holidays
import traceback
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from neuralforecast import NeuralForecast
from neuralforecast.models.nhits import NHITS
import os

# ================================================================
# Directory setup
# ================================================================
TODAY_DIR = os.path.join("input_data", datetime.datetime.utcnow().strftime("%Y%m%d"))
os.makedirs(TODAY_DIR, exist_ok=True)

FORECAST_DIR = "forecast_files"
os.makedirs(FORECAST_DIR, exist_ok=True)

# ================================================================
# Helper for cyclic time encoding
# ================================================================
def encode_cyclic(df: pd.DataFrame, col: str, max_val: int) -> pd.DataFrame:
    """Encode a cyclic time feature with sine and cosine."""
    df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / max_val)
    df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / max_val)
    df = df.drop(columns=[col])
    return df

# ================================================================
# Configs & Constants
# ================================================================
LATITUDES = [48.4, 49.7, 51.3, 52.8, 53.8, 54.1]
LONGITUDES = [9.3, 11.3, 8.6, 12.0, 8.1, 11.6]
HOURLY_VARS = ["temperature_2m", "wind_speed_10m", "shortwave_radiation"]
TIMEZONE = "UTC"
START_DATE = "2022-01-01"
w_nhits = 0.3
w_lgbm = 0.7

VAR_RENAME = {
    "temperature_2m": "temp",
    "wind_speed_10m": "wind",
    "shortwave_radiation": "irradiance"
}

LGBM_LAGS = [1, 24]
ROLLING_WINDOWS = [24, 48, 168]

# ================================================================
# Country config
# ================================================================
class Country(str):
    DE = 'DE'

class CountryConfig:
    def __init__(self, COUNTRY_CODE, FILTER, LATITUDES, LONGITUDES):
        self.COUNTRY_CODE = COUNTRY_CODE
        self.FILTER = FILTER
        self.LATITUDES = LATITUDES
        self.LONGITUDES = LONGITUDES

COUNTRY_CONFIG = {
    Country.DE: CountryConfig(
        COUNTRY_CODE='DE',
        FILTER='4169',
        LATITUDES=LATITUDES,
        LONGITUDES=LONGITUDES
    )
}

# ================================================================
# Helper for cyclic time encoding
# ================================================================
def encode_cyclic(df: pd.DataFrame, col: str, max_val: int) -> pd.DataFrame:
    df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / max_val)
    df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / max_val)
    df = df.drop(columns=[col])
    return df


# ================================================================
# LightGBM Price Predictor
# ================================================================
class PricePredictor:
    def __init__(self):
        self.config = COUNTRY_CONFIG[Country.DE]
        self.weather_hist = None
        self.weather_fore = None
        self.prices = None
        self.fulldata = None
        self.predictor = None
        self.scaler = None
        self.last_known_price_lags = {}
        self.last_known_weather_lags = {}

    async def train_and_predict(self) -> pd.DataFrame | None:
        train_df = await self.prepare_training_dataframe()
        if train_df is None:
            return None

        raw_weather_cols = [c for c in train_df.columns if any(x in c for x in ["temp_", "wind_", "irradiance_"])]
        train_df = train_df.drop(columns=raw_weather_cols)

        feature_cols = [c for c in train_df.columns if c != "price"]
        self.feature_cols = feature_cols

        X_train, y_train = train_df[feature_cols], train_df["price"]

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)

        self.predictor = lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.01,
            max_depth=-1,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        self.predictor.fit(X_train_scaled, y_train)

        future_df = await self.prepare_forecast_dataframe()
        if future_df is None:
            return None

        raw_weather_cols_future = [c for c in future_df.columns if any(x in c for x in ["temp_", "wind_", "irradiance_"])]
        future_df = future_df.drop(columns=raw_weather_cols_future)

        predictions = []
        df_future = future_df.copy()

        hist_prices = list(train_df["price"].iloc[-24:])
        pred_price_buffer = hist_prices.copy()
        ws_buffer = [self.last_known_weather_lags["weathersum_lag_1h"]]

        for i, t in enumerate(df_future.index):
            df_future.at[t, "price_lag_1h"] = pred_price_buffer[-1]
            df_future.at[t, "price_lag_24h"] = pred_price_buffer[-24]

            df_future.at[t, "weathersum_lag_1h"] = ws_buffer[-1]
            if len(ws_buffer) >= 24:
                df_future.at[t, "weathersum_lag_24h"] = ws_buffer[-24]
            else:
                df_future.at[t, "weathersum_lag_24h"] = self.last_known_weather_lags["weathersum_lag_24h"]

            for w in ROLLING_WINDOWS:
                values = pred_price_buffer[-w:] if len(pred_price_buffer) >= w else pred_price_buffer
                df_future.at[t, f"roll_mean_{w}"] = sum(values) / len(values)
                df_future.at[t, f"roll_std_{w}"] = pd.Series(values).std(ddof=0)

            X_t = self.scaler.transform(df_future.loc[[t], self.feature_cols])
            y_t = self.predictor.predict(X_t)[0]

            predictions.append({"timestamp": t, "price_predicted_lgbm": y_t})

            pred_price_buffer.append(y_t)
            ws_buffer.append(df_future.at[t, "weathersum"])

        forecast_out = pd.DataFrame(predictions)
        forecast_out["timestamp"] = pd.to_datetime(forecast_out["timestamp"], utc=True)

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
        holis = holidays.country_holidays(self.config.COUNTRY_CODE)

        df["hour"] = df.index.hour
        df["dayofweek"] = df.index.dayofweek
        df["month"] = df.index.month
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
        df["holiday"] = df.index.map(lambda t: 1 if t.astimezone(tzlocal).date() in holis else 0)

        # Cyclic encodings
        df = encode_cyclic(df, "hour", 24)
        df = encode_cyclic(df, "dayofweek", 7)
        df = encode_cyclic(df, "month", 12)

        df["weathersum"] = (
            df.filter(like="temp").mean(axis=1)
            + df.filter(like="wind").mean(axis=1)
            + df.filter(like="irradiance").mean(axis=1)
        )

        # Save last known lags
        self.last_known_price_lags = {
            "price_lag_1h": df["price"].iloc[-1],
            "price_lag_24h": df["price"].iloc[-24] if len(df) >= 24 else df["price"].iloc[-1],
        }
        self.last_known_weather_lags = {
            "weathersum_lag_1h": df["weathersum"].iloc[-1],
            "weathersum_lag_24h": df["weathersum"].iloc[-24] if len(df) >= 24 else df["weathersum"].iloc[-1],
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
        holis = holidays.country_holidays(self.config.COUNTRY_CODE)

        df["hour"] = df.index.hour
        df["dayofweek"] = df.index.dayofweek
        df["month"] = df.index.month
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
        df["holiday"] = df.index.map(lambda t: 1 if t.astimezone(tzlocal).date() in holis else 0)

        # Cyclic encodings
        df = encode_cyclic(df, "hour", 24)
        df = encode_cyclic(df, "dayofweek", 7)
        df = encode_cyclic(df, "month", 12)

        df["weathersum"] = (
            df.filter(like="temp").mean(axis=1)
            + df.filter(like="wind").mean(axis=1)
            + df.filter(like="irradiance").mean(axis=1)
        )

        # Initialize with last known lags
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

    async def fetch_weather(self, hist=True, horizon=60) -> pd.DataFrame | None:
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
# NHITS Forecasting Pipeline
# ================================================================
def run_nhits() -> pd.DataFrame | None:
    try:
        data = pd.read_csv("public_power_and_price_germany_iso8601.csv")
        data["ds"] = pd.to_datetime(data["timestamp"], utc=True)
        data.drop("timestamp", axis=1, inplace=True)
        data.rename(columns={"price": "y"}, inplace=True)
        data["unique_id"] = 1

        data.drop(["Nuclear", "Other renewables", "Fossil coal-derived gas"], axis=1, inplace=True, errors="ignore")
        data.dropna(inplace=True)

        last_timestamp = pd.to_datetime(data["ds"].iloc[-1])
        current_time = pd.Timestamp.utcnow().floor("H")
        hours_to_current = int((current_time - last_timestamp).total_seconds() / 3600)
        total_horizon = hours_to_current + 60

        additional_dates = pd.date_range(start=last_timestamp, periods=total_horizon + 1, inclusive="right", freq="H")
        additional_frame = pd.DataFrame({"ds": additional_dates, "unique_id": 1})
        df = pd.concat([data, additional_frame], ignore_index=True)

        Y_train_df = df.iloc[:-total_horizon][["unique_id", "ds", "y"]]
        Y_test_df = df.iloc[-total_horizon:][["unique_id", "ds", "y"]] if "y" in df.columns else df.iloc[-total_horizon:][["unique_id", "ds"]]

        Y_train_df.to_csv(os.path.join(TODAY_DIR, "train_data_nhits.csv"), index=False)
        Y_test_df.to_csv(os.path.join(TODAY_DIR, "forecast_input_nhits.csv"), index=False)

        horizon = total_horizon
        input_size = 24 * 7
        models = [NHITS(h=horizon, input_size=input_size, scaler_type="robust", batch_size=8, max_steps=100)]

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
# Main Orchestration
# ================================================================
async def main():
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)

    predictor = PricePredictor()
    lgbm_result = await predictor.train_and_predict()
    nhits_result = run_nhits()

    if lgbm_result is not None and nhits_result is not None:
        ensemble = pd.merge(nhits_result, lgbm_result, on="timestamp", how="inner")
        ensemble["price_ensemble"] = w_nhits * ensemble["price_predicted_nhits"] + w_lgbm * ensemble["price_predicted_lgbm"]

        now_str = datetime.datetime.utcnow().strftime("%Y%m%d%H%M")
        filename = f"price_forecast_de_{now_str}.csv"
        output_path = os.path.join(FORECAST_DIR, filename)

        ensemble.to_csv(output_path, index=False)
        print(f"✅ Ensemble forecast saved -> {output_path}")
    else:
        print("⚠️ One of the models did not produce forecasts.")

# ================================================================
# Entrypoint
# ================================================================
if __name__ == "__main__":
    asyncio.run(main())

