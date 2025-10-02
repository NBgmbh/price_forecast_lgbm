import pandas as pd
import datetime
import aiohttp
import logging
import asyncio
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb

# ===== CONFIG =====
LATITUDES = [48.4, 49.7, 51.3, 52.8, 53.8, 54.1]
LONGITUDES = [9.3, 11.3, 8.6, 12.0, 8.1, 11.6]
TIMEZONE = "UTC"
START_DATE = "2022-01-01"
ENERGYCHARTS_URL = "https://api.energy-charts.info/public_power"

HOURLY_VARS = [
    "temperature_2m",
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_10m",
    "surface_pressure",
    "relative_humidity_2m",
    "shortwave_radiation"
]
VAR_RENAME = {var: var for var in HOURLY_VARS}


# ===== MAIN CLASS =====
class WindRegressor:
    def __init__(self):
        self.weather = None
        self.winddata = None
        self.fulldata = None
        self.scaler = None
        self.models = {}

    async def train(self):
        self.fulldata = await self.prepare_dataframe()
        if self.fulldata is None:
            logging.error("No data available for training.")
            return

        data = self.fulldata.dropna()
        features = data.drop(columns=["Wind onshore", "Wind offshore"])

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(features)

        for target in ["Wind onshore", "Wind offshore"]:
            print(f"🔹 Training model for {target} on ALL data...")
            y = data[target].values.ravel()

            model = lgb.LGBMRegressor(
                n_estimators=2000,
                learning_rate=0.01,
                num_leaves=128,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                force_col_wise=True
            )
            model.fit(X_scaled, y)
            self.models[target] = model

            preds = model.predict(X_scaled)
            rmse = np.sqrt(mean_squared_error(y, preds))
            mae = mean_absolute_error(y, preds)
            r2 = r2_score(y, preds)
            print(f"✅ {target}: RMSE={rmse:.2f}, MAE={mae:.2f}, R²={r2:.3f}")

        await self.forecast_next_48h()

    async def forecast_next_48h(self):
        print("🔮 Forecasting next 48 hours...")
        weather_forecast = await self.fetch_weather_forecast()
        if weather_forecast is None or weather_forecast.empty:
            logging.error("❌ Could not fetch weather forecast")
            return

        last_known = self.fulldata.iloc[-1].copy()

        forecast_rows = []
        feature_rows = []
        for ts, row in weather_forecast.iterrows():
            features = row.copy()
            features["hour"] = ts.hour
            features["month"] = ts.month

            # wind onshore and offshore, 1h and 24h lags
            for lag in [1, 24]:
                for col in ["Wind onshore", "Wind offshore"]:
                    features[f"{col}_lag{lag}h"] = last_known[col]

            try:
                X = self.scaler.transform([features])
            except Exception as e:
                logging.error(f"Scaling error: {e}")
                continue

            preds = {target: self.models[target].predict(X)[0] for target in self.models}
            preds["timestamp"] = ts
            forecast_rows.append(preds)

            features["timestamp"] = ts
            feature_rows.append(features)

            last_known["Wind onshore"] = preds["Wind onshore"]
            last_known["Wind offshore"] = preds["Wind offshore"]

        forecast_df = pd.DataFrame(forecast_rows).set_index("timestamp")
        features_df = pd.DataFrame(feature_rows).set_index("timestamp")

        today_str = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")
        forecast_fname = f"wind_forecast_de_{today_str}.csv"
        features_fname = f"wind_forecast_data_{today_str}.csv"

        forecast_df.to_csv(forecast_fname)
        features_df.to_csv(features_fname)

        print(f"✅ Forecast saved to {forecast_fname}")
        print(f"✅ Features used for predictions saved to {features_fname}")


    async def prepare_dataframe(self):
        if self.weather is None:
            await self.refresh_weather()
        if self.winddata is None:
            await self.refresh_wind()

        if self.weather is None or self.winddata is None:
            return None

        df = self.winddata.copy()
        df = df.join(self.weather, how="inner")

        df["hour"] = df.index.hour
        df["month"] = df.index.month

        lagged = []
        for lag in [1, 24]:
            lagged.append(
                df[["Wind onshore", "Wind offshore"]].shift(lag).add_suffix(f"_lag{lag}h")
            )

        lagged_df = pd.concat(lagged, axis=1)
  

        df = pd.concat([df, lagged_df], axis=1)
        df = df.dropna()
        df.to_csv("training_data.csv")
        return df

    async def refresh_weather(self):
        self.weather = await self.fetch_weather()

    async def refresh_wind(self):
        self.winddata = await self.fetch_wind_energy()

    async def fetch_weather(self):
        async def fetch_with_retry(session, url, params, idx):
            async with session.get(url, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()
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
                params = {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": START_DATE,
                    "end_date": datetime.datetime.now(datetime.UTC).strftime('%Y-%m-%d'),
                    "hourly": ",".join(HOURLY_VARS),
                    "timezone": TIMEZONE
                }
                df_loc = await fetch_with_retry(session, "https://archive-api.open-meteo.com/v1/archive", params, idx)
                if df_loc is not None:
                    dfs.append(df_loc)
                await asyncio.sleep(1.2)

        if dfs:
            combined_df = pd.concat(dfs, axis=1)
            combined_df.index = pd.to_datetime(combined_df.index, utc=True)
            combined_df = combined_df[~combined_df.index.duplicated(keep="first")]
            return combined_df
        return None

    async def fetch_weather_forecast(self):
        async with aiohttp.ClientSession() as session:
            dfs = []
            for idx, (lat, lon) in enumerate(zip(LATITUDES, LONGITUDES)):
                params = {
                    "latitude": lat,
                    "longitude": lon,
                    "forecast_days": 3,
                    "hourly": ",".join(HOURLY_VARS),
                    "timezone": TIMEZONE
                }
                async with session.get("https://api.open-meteo.com/v1/forecast", params=params) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        hourly = data.get("hourly", {})
                        if "time" in hourly:
                            df = pd.DataFrame(hourly)
                            df = df.rename(columns=VAR_RENAME)
                            df["time"] = pd.to_datetime(df["time"], utc=True)
                            df = df.set_index("time")
                            df = df.rename(columns={col: f"{col}_{idx}" for col in df.columns})
                            dfs.append(df)
                    else:
                        logging.error(f"❌ Forecast fetch failed for {lat},{lon}: HTTP {resp.status}")
                    await asyncio.sleep(1.2)

            if dfs:
                forecast_df = pd.concat(dfs, axis=1)
                forecast_df = forecast_df[~forecast_df.index.duplicated(keep="first")]

                now = pd.Timestamp.now(datetime.UTC).replace(minute=0, second=0, microsecond=0)
                end = now + pd.Timedelta(hours=47)
                forecast_df = forecast_df.loc[now:end]

                return forecast_df

        return None

    async def fetch_wind_energy(self):
        async with aiohttp.ClientSession() as session:
            params = {
                "country": "de",
                "start": f"{START_DATE}T00:00Z",
                "end": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            async with session.get(ENERGYCHARTS_URL, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if "unix_seconds" not in data or "production_types" not in data:
                        return None

                    timestamps = pd.to_datetime(data["unix_seconds"], unit="s", utc=True)
                    df = pd.DataFrame({"timestamp": timestamps})
                    for prod in data["production_types"]:
                        if prod["name"] in ["Wind onshore", "Wind offshore"]:
                            df[prod["name"]] = prod["data"]

                    df = df.set_index("timestamp").resample("h").mean().reset_index()
                    df = df.set_index("timestamp")
                    return df
        return None


# ===== RUN SCRIPT =====
async def main():
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)
    reg = WindRegressor()
    await reg.train()

if __name__ == "__main__":
    asyncio.run(main())
