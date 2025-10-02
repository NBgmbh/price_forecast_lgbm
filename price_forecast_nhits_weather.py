# ================================================================
# NHITS Forecasting Pipeline with Weather + Calendar Exogenous Features
# Strictly saving only the 60h forecast from "now"
# Saves training and test datasets
# Cyclic (sin/cos) encoding for time features
# ================================================================
import pandas as pd
import numpy as np
import pytz
import datetime
import asyncio
import aiohttp
import holidays
import traceback
import torch

from neuralforecast import NeuralForecast
from neuralforecast.models.nhits import NHITS

# ================================================================
# Config
# ================================================================
LATITUDES = [48.4, 49.7, 51.3, 52.8, 53.8, 54.1]
LONGITUDES = [9.3, 11.3, 8.6, 12.0, 8.1, 11.6]
HOURLY_VARS = ["temperature_2m", "wind_speed_10m", "shortwave_radiation"]
TIMEZONE = "UTC"
START_DATE = "2022-01-01"
FORECAST_HOURS = 60

VAR_RENAME = {
    "temperature_2m": "temp",
    "wind_speed_10m": "wind",
    "shortwave_radiation": "irradiance"
}

# ================================================================
# Weather fetch helpers
# ================================================================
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


async def fetch_weather_historical():
    async with aiohttp.ClientSession() as session:
        dfs = []
        for idx, (lat, lon) in enumerate(zip(LATITUDES, LONGITUDES)):
            hist_params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": START_DATE,
                "end_date": datetime.datetime.utcnow().strftime('%Y-%m-%d'),
                "hourly": ",".join(HOURLY_VARS),
                "timezone": TIMEZONE
            }
            hist_df = await fetch_from_api(
                session,
                "https://archive-api.open-meteo.com/v1/archive",
                hist_params, idx
            )
            if hist_df is not None:
                dfs.append(hist_df)
            await asyncio.sleep(1.2)

    if dfs:
        combined_df = pd.concat(dfs, axis=1)
        combined_df.index = pd.to_datetime(combined_df.index, utc=True)
        combined_df = combined_df[~combined_df.index.duplicated(keep="first")]
        combined_df.index.name = "ds"
        return combined_df
    return None


async def fetch_weather_forecast():
    async with aiohttp.ClientSession() as session:
        dfs = []
        for idx, (lat, lon) in enumerate(zip(LATITUDES, LONGITUDES)):
            fut_params = {
                "latitude": lat,
                "longitude": lon,
                "hourly": ",".join(HOURLY_VARS),
                "timezone": TIMEZONE
            }
            fut_df = await fetch_from_api(
                session,
                "https://api.open-meteo.com/v1/forecast",
                fut_params, idx
            )
            if fut_df is not None:
                dfs.append(fut_df)
            await asyncio.sleep(1.2)

    if dfs:
        combined_df = pd.concat(dfs, axis=1)
        combined_df.index = pd.to_datetime(combined_df.index, utc=True)
        combined_df = combined_df[~combined_df.index.duplicated(keep="first")]
        combined_df.index.name = "ds"
        return combined_df
    return None

# ================================================================
# Feature engineering helpers
# ================================================================
def add_time_features(df: pd.DataFrame, tzlocal, holis):
    """Add cyclic-encoded time features and binary calendar features."""
    df["hour"] = df["ds"].dt.hour
    df["dayofweek"] = df["ds"].dt.dayofweek
    df["month"] = df["ds"].dt.month

    # Cyclic encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)

    # Binary features
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["holiday"] = df["ds"].map(
        lambda t: 1 if t.astimezone(tzlocal).date() in holis else 0
    )

    # Drop raw cyclic bases
    df.drop(["hour", "dayofweek", "month"], axis=1, inplace=True)
    return df

# ================================================================
# NHITS Pipeline
# ================================================================
def run_nhits() -> pd.DataFrame | None:
    try:
        # Load power/price CSV
        data = pd.read_csv("public_power_and_price_germany_iso8601.csv")
        data["ds"] = pd.to_datetime(data["timestamp"], utc=True)
        data.rename(columns={"price": "y"}, inplace=True)
        data["unique_id"] = 1
        data.drop(["timestamp"], axis=1, inplace=True)
        data.drop(["Nuclear", "Other renewables", "Fossil coal-derived gas"],
                  axis=1, inplace=True, errors="ignore")
        data.dropna(inplace=True)

        # Weather
        hist_weather = asyncio.get_event_loop().run_until_complete(fetch_weather_historical())
        fut_weather = asyncio.get_event_loop().run_until_complete(fetch_weather_forecast())
        if hist_weather is not None:
            data = data.merge(hist_weather, left_on="ds", right_index=True, how="left")

        # Calendar + cyclic encoding
        tzlocal = pytz.timezone("Europe/Berlin")
        holis = holidays.country_holidays("DE")
        data = add_time_features(data, tzlocal, holis)

        # Horizon setup
        last_timestamp = pd.to_datetime(data["ds"].iloc[-1])
        now = pd.Timestamp.utcnow().floor("H").tz_convert("UTC")
        hours_to_current = int((now - last_timestamp).total_seconds() / 3600)
        total_horizon = hours_to_current + FORECAST_HOURS

        additional_dates = pd.date_range(
            start=last_timestamp,
            periods=total_horizon + 1,
            inclusive="right",
            freq="H",
        )
        fut_frame = pd.DataFrame({"ds": additional_dates, "unique_id": 1})
        if fut_weather is not None:
            fut_frame = fut_frame.merge(fut_weather, left_on="ds", right_index=True, how="left")

        fut_frame = add_time_features(fut_frame, tzlocal, holis)

        # Align exogenous
        train_exog_cols = [c for c in data.columns if c not in ["unique_id", "ds", "y"]]
        test_exog_cols = [c for c in fut_frame.columns if c not in ["unique_id", "ds"]]
        all_exog_cols = list(set(train_exog_cols).intersection(set(test_exog_cols)))
        print("✅ Exogenous features used:", all_exog_cols)

        Y_train_df = data[["unique_id", "ds", "y"] + all_exog_cols]
        Y_test_df = fut_frame[["unique_id", "ds"] + all_exog_cols]
        Y_train_df[all_exog_cols] = Y_train_df[all_exog_cols].fillna(method="ffill").fillna(method="bfill")
        Y_test_df[all_exog_cols] = Y_test_df[all_exog_cols].fillna(method="ffill").fillna(method="bfill")

        # Save training and test sets
        Y_train_df.to_csv("train_data_nhits.csv", index=False)
        Y_test_df.to_csv("test_data_nhits.csv", index=False)
        print("✅ Training and test datasets saved.")

        # Train NHITS
        input_size = 24 * 7
        nhits_model = NHITS(
            h=total_horizon,
            input_size=input_size,
            scaler_type="robust",
            batch_size=8,
            max_steps=500,
            futr_exog_list=all_exog_cols,
            accelerator="gpu",
            devices=1,
        )
        fcst = NeuralForecast(models=[nhits_model], freq="H")
        fcst.fit(df=Y_train_df)
        forecasts = fcst.predict(futr_df=Y_test_df)

        forecasts = forecasts.rename(columns={"ds": "timestamp", "NHITS": "price_predicted_nhits"})
        forecasts["timestamp"] = pd.to_datetime(forecasts["timestamp"], utc=True)

        # Keep strictly the next 60 hours from now
        forecast_60h = forecasts[forecasts["timestamp"] > now].iloc[:FORECAST_HOURS]

        # Save forecast
        timestamp_str = pd.Timestamp.utcnow().strftime("%Y%m%d%H%M")
        forecast_filename = f"price_forecast_de_{timestamp_str}.csv"
        forecast_60h.to_csv(forecast_filename, index=False)
        print(f"✅ 60h Forecast saved to {forecast_filename}")

        return forecast_60h

    except Exception as e:
        print("Error in NHITS pipeline:", e)
        print(traceback.format_exc())
        return None

# ================================================================
# Entrypoint
# ================================================================
if __name__ == "__main__":
    out = run_nhits()
    if out is not None:
        print("✅ Forecast generated:", out.head())
    else:
        print("⚠️ NHITS did not produce forecasts.")
