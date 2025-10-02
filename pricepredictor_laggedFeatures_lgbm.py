# file: price_forecast.py
#!/usr/bin/python3
from __future__ import annotations
import math
import pandas as pd
import datetime
import aiohttp
import logging
import asyncio
import holidays
import pytz
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

log = logging.getLogger(__name__)

# Germany coordinates only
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

class PricePredictor:
    def __init__(self):
        self.config = COUNTRY_CONFIG[Country.DE]
        self.weather = None
        self.prices = None
        self.fulldata = None
        self.predictor = None
        self.scaler = None

    async def train(self) -> None:
        self.fulldata = await self.prepare_dataframe()
        if self.fulldata is None:
            log.error("No data available for training.")
            return

        clean_data = self.fulldata.dropna()

        selected_features = [
            "weathersum",
            "price_lag_1h",
            "price_lag_24h",
            "weathersum_lag_1h",
            "weathersum_lag_24h",
            "price"
        ]
        clean_data = clean_data[selected_features]

        X = clean_data.drop(columns=["price"])
        y = clean_data["price"]

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.predictor = lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.01,
            max_depth=-1,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )

        self.predictor.fit(X_scaled, y)

        forecast_hours = 60
        forecast_df = await self.make_forecast_recursive(forecast_hours)
        now = datetime.datetime.utcnow().strftime("%Y%m%d%H%M")
        filename = f"price_forecast_de_{now}.csv"
        forecast_df.to_csv(filename, index=True)
        print(f"✅ Forecast saved -> {filename}")

    async def make_forecast_recursive(self, hours: int) -> pd.DataFrame:
        future_weather = await self.fetch_future_weather(hours + 6)
        if future_weather is None or len(future_weather) == 0:
            raise RuntimeError("Unable to fetch future weather for forecasting.")

        now_utc = datetime.datetime.utcnow().replace(minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_ts = now_utc + pd.Timedelta(hours=1)
        end_ts = now_utc + pd.Timedelta(hours=hours)

        future_weather.index = pd.to_datetime(future_weather.index, utc=True)
        future_weather = future_weather.loc[start_ts:end_ts]
        if len(future_weather) < hours:
            raise RuntimeError(f"Not enough forecast weather data. Got {len(future_weather)}, expected {hours}.")

        future_weather["weathersum"] = (
            future_weather.filter(like="temp").mean(axis=1)
            + future_weather.filter(like="wind").mean(axis=1)
            + future_weather.filter(like="irradiance").mean(axis=1)
        )

        hist_prices = self.fulldata["price"]
        hist_weathersum = self.fulldata["weathersum"]

        preds = {}
        feature_rows = []

        for ts in future_weather.index:
            lag1_ts = ts - pd.Timedelta(hours=1)
            lag24_ts = ts - pd.Timedelta(hours=24)

            price_lag_1h = preds.get(lag1_ts, hist_prices.asof(lag1_ts))
            price_lag_24h = preds.get(lag24_ts, hist_prices.asof(lag24_ts))

            weathersum_lag_1h = future_weather["weathersum"].get(lag1_ts, hist_weathersum.asof(lag1_ts))
            weathersum_lag_24h = future_weather["weathersum"].get(lag24_ts, hist_weathersum.asof(lag24_ts))

            X_row = pd.DataFrame([[
                future_weather.loc[ts, "weathersum"],
                price_lag_1h,
                price_lag_24h,
                weathersum_lag_1h,
                weathersum_lag_24h
            ]], columns=[
                "weathersum",
                "price_lag_1h",
                "price_lag_24h",
                "weathersum_lag_1h",
                "weathersum_lag_24h"
            ])

            X_scaled = self.scaler.transform(X_row)
            pred = float(self.predictor.predict(X_scaled)[0])

            preds[ts] = pred
            feature_rows.append({"time": ts, "price_forecast": pred})

        res_df = pd.DataFrame(feature_rows).set_index("time")
        res_df.index = pd.to_datetime(res_df.index, utc=True)
        return res_df

    async def prepare_dataframe(self) -> pd.DataFrame | None:
        if self.weather is None:
            await self.refresh_forecasts()
        if self.prices is None:
            await self.refresh_prices()
        if self.weather is None or self.prices is None:
            return None

        df = pd.concat([self.weather.dropna(), self.prices], axis=1).reset_index()
        datacols = df.columns.difference(["price"])
        df = df.dropna(subset=datacols).copy()

        tzlocal = pytz.timezone("Europe/Berlin")
        holis = holidays.country_holidays(self.config.COUNTRY_CODE)
        df["holiday"] = df["time"].apply(
            lambda t: 1 if t.astimezone(tzlocal).weekday() == 6 or t.astimezone(tzlocal).date() in holis else 0
        )

        for i in range(6):
            df[f"day_{i}"] = df["time"].apply(lambda t: 1 if t.astimezone(tzlocal).weekday() == i else 0)
        for h in range(24):
            df[f"h_{h}"] = df["time"].apply(lambda t: 1 if t.astimezone(tzlocal).hour == h else 0)

        df["weathersum"] = (
            df.filter(like="temp").mean(axis=1)
            + df.filter(like="wind").mean(axis=1)
            + df.filter(like="irradiance").mean(axis=1)
        )

        df["price_lag_1h"] = df["price"].shift(1)
        df["price_lag_24h"] = df["price"].shift(24)
        df["weathersum_lag_1h"] = df["weathersum"].shift(1)
        df["weathersum_lag_24h"] = df["weathersum"].shift(24)

        df["time"] = pd.to_datetime(df["time"], utc=True)
        df.set_index("time", inplace=True)
        return df

    async def refresh_prices(self) -> None:
        self.prices = await self.fetch_prices()

    async def refresh_forecasts(self) -> None:
        self.weather = await self.fetch_weather()

    async def fetch_weather(self) -> pd.DataFrame | None:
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
                hist_params = {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": START_DATE,
                    "end_date": datetime.datetime.utcnow().strftime('%Y-%m-%d'),
                    "hourly": ",".join(HOURLY_VARS),
                    "timezone": TIMEZONE
                }
                hist_df = await fetch_from_api(session, "https://archive-api.open-meteo.com/v1/archive", hist_params, idx)
                if hist_df is not None:
                    dfs.append(hist_df)
                await asyncio.sleep(1.2)

        if dfs:
            combined_df = pd.concat(dfs, axis=1)
            combined_df.index = pd.to_datetime(combined_df.index, utc=True)
            combined_df = combined_df[~combined_df.index.duplicated(keep="first")]
          
            return combined_df
        return None

    async def fetch_future_weather(self, hours: int) -> pd.DataFrame | None:
        async with aiohttp.ClientSession() as session:
            dfs = []
            for idx, (lat, lon) in enumerate(zip(LATITUDES, LONGITUDES)):
                params = {
                    "latitude": lat,
                    "longitude": lon,
                    "forecast_days": max(3, math.ceil(hours / 24) + 1),
                    "hourly": ",".join(HOURLY_VARS),
                    "timezone": TIMEZONE
                }
                async with session.get("https://api.open-meteo.com/v1/forecast", params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        hourly = data.get("hourly", {})
                        if "time" in hourly:
                            df = pd.DataFrame(hourly)
                            df = df.rename(columns=VAR_RENAME)
                            df = df.set_index("time")
                            df = df.rename(columns={col: f"{col}_{idx}" for col in df.columns})
                            dfs.append(df)
                await asyncio.sleep(1.2)

        if dfs:
            combined_df = pd.concat(dfs, axis=1)
            combined_df.index = pd.to_datetime(combined_df.index, utc=True)
            combined_df = combined_df[~combined_df.index.duplicated(keep="first")]
            return combined_df
        return None

    async def fetch_prices(self) -> pd.DataFrame | None:
        region = self.config.COUNTRY_CODE
        filter_code = self.config.FILTER
        url = f"https://www.smard.de/app/chart_data/{filter_code}/{region}/index_hour.json"

        async with aiohttp.ClientSession() as session:
            async with session.get(url) as resp:
                index_data = await resp.json()
                timestamps = sorted(index_data["timestamps"])

            start_dt = datetime.datetime(2022, 1, 1)
            start_ts = int(start_dt.timestamp() * 1000)
            timestamps = [ts for ts in timestamps if ts >= start_ts]

            prices_dict = {}
            for ts in timestamps:
                detail_url = f"https://www.smard.de/app/chart_data/{filter_code}/{region}/{filter_code}_{region}_hour_{ts}.json"
                async with session.get(detail_url) as resp:
                    try:
                        series = (await resp.json()).get("series", [])
                        for entry in series:
                            if entry[1] is not None:
                                dt = datetime.datetime.fromtimestamp(entry[0] / 1000, tz=pytz.timezone("Europe/Berlin"))
                                prices_dict[dt.astimezone(pytz.UTC)] = entry[1]
                    except Exception as e:
                        log.warning(f"Failed to parse {detail_url}: {e}")

            df = pd.DataFrame.from_dict(prices_dict, orient="index", columns=["price"])
            df.index.name = "time"
            df = df[df.index >= pd.Timestamp("2022-01-01", tz="UTC")]
            return df

async def main():
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)
    predictor = PricePredictor()
    await predictor.train()

if __name__ == "__main__":
    asyncio.run(main())
