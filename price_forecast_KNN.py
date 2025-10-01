#!/usr/bin/python3

import math
from typing import List
from enum import Enum
import pandas as pd
import datetime
import aiohttp
import logging
import asyncio
import holidays
import pytz
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.impute import SimpleImputer

log = logging.getLogger(__name__)

LATITUDES = [48.4, 49.7, 51.3, 52.8, 53.8, 54.1]
LONGITUDES = [9.3, 11.3, 8.6, 12.0, 8.1, 11.6]
TIMEZONE = "UTC"
START_DATE = "2022-01-01"
HOURLY_VARS = [
    "temperature_2m",
    "wind_speed_80m",
    "global_tilted_irradiance"
]
VAR_RENAME = {
    "temperature_2m": "temp",
    "wind_speed_80m": "wind",
    "global_tilted_irradiance": "irradiance"
}

class Country(str, Enum):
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
    def __init__(self, country: Country = Country.DE):
        self.config = COUNTRY_CONFIG[country]
        self.weather: pd.DataFrame | None = None
        self.prices: pd.DataFrame | None = None
        self.fulldata: pd.DataFrame | None = None
        self.predictor: KNeighborsRegressor | None = None
        self.imputer: SimpleImputer | None = None
        self.param_scaling_factors: np.ndarray | None = None
        self.feature_columns: List[str] | None = None

    async def train(self) -> None:
        self.fulldata = await self.prepare_dataframe()
        if self.fulldata is None:
            return

        # Fill NaNs before training
        self.fulldata = self.fulldata.ffill().bfill()

        # Keep only rows where price is available
        learnset = self.fulldata.dropna(subset=["price"]).copy()
        print(f"Training samples available: {len(learnset)}")
        if learnset.empty:
            raise RuntimeError("No training samples available after merging weather and prices")

        params = learnset.drop(columns=["price"])
        output = learnset["price"]

        # Drop columns that are entirely NaN
        params = params.dropna(axis=1, how="all")

        # --- Weather aggregation BEFORE imputation ---
        windcols = [col for col in params.columns if col.startswith("wind")]
        irradiancecols = [col for col in params.columns if col.startswith("irradiance")]
        tempcols = [col for col in params.columns if col.startswith("temp")]
        weathercols = windcols + irradiancecols + tempcols

        params["weathersum"] = params[weathercols].sum(axis=1)
        params.drop(columns=weathercols, inplace=True)
        self.fulldata["weathersum"] = self.fulldata[weathercols].sum(axis=1)
        self.fulldata.drop(columns=weathercols, inplace=True)

        # --- Impute missing values ---
        self.imputer = SimpleImputer(strategy="mean")
        params = pd.DataFrame(self.imputer.fit_transform(params), columns=params.columns, index=params.index)

        # Fit linear regression to get scaling factors
        linreg = LinearRegression().fit(params, output)
        self.param_scaling_factors = linreg.coef_
        params *= self.param_scaling_factors

        # Apply same preprocessing to full dataset
        orig_price = self.fulldata["price"]
        self.fulldata.drop(columns=["price"], inplace=True)
        self.fulldata = self.fulldata.dropna(axis=1, how="all")
        self.fulldata = pd.DataFrame(self.imputer.transform(self.fulldata), columns=self.fulldata.columns, index=self.fulldata.index)
        self.fulldata *= self.param_scaling_factors
        self.fulldata["price"] = orig_price

        # Train final model
        self.predictor = KNeighborsRegressor(n_neighbors=3).fit(params, output)
        self.feature_columns = list(params.columns)
        self.fulldata.to_csv("training_data_full.csv")

        print("model trained successfully")
        print(f"Training data ends at {self.fulldata.index.max()}")

    async def forecast_next_hours(self, hours: int) -> pd.DataFrame:
        assert self.predictor is not None, "Model not trained"
        assert self.fulldata is not None, "No training data available"

        # --- fetch forecast weather ---
        async with aiohttp.ClientSession() as session:
            dfs = []
            for idx, (lat, lon) in enumerate(zip(LATITUDES, LONGITUDES)):
                params = {
                    "latitude": lat,
                    "longitude": lon,
                    "forecast_days": 7,
                    "hourly": ",".join(HOURLY_VARS),
                    "timezone": TIMEZONE
                }
                async with session.get("https://api.open-meteo.com/v1/forecast", params=params) as resp:
                    data = await resp.json()
                    hourly = data.get("hourly", {})
                    if "time" in hourly:
                        df = pd.DataFrame(hourly)
                        df = df.rename(columns=VAR_RENAME)
                        df = df.set_index("time")
                        df = df.rename(columns={col: f"{col}_{idx}" for col in df.columns})
                        dfs.append(df)
            weather_future = pd.concat(dfs, axis=1)
            weather_future.index = pd.to_datetime(weather_future.index, utc=True).floor("h")
            weather_future = weather_future[~weather_future.index.duplicated(keep="first")]

        # --- forecast strictly from now ---
        now = pd.Timestamp.utcnow().floor("h")
        df = weather_future[weather_future.index >= now].head(hours).copy()
        print(f"Forecast window: {df.index.min()} → {df.index.max()}")

        # --- add calendar features ---
        tzlocal = pytz.timezone("UTC")
        holis = holidays.country_holidays(self.config.COUNTRY_CODE)
        df["holiday"] = df.index.map(lambda t: 1 if t.astimezone(tzlocal).weekday() == 6 or t.astimezone(tzlocal).date() in holis else 0)
        for i in range(6):
            df[f"day_{i}"] = df.index.map(lambda t: 1 if t.astimezone(tzlocal).weekday() == i else 0)
        for h in range(0, 24):
            df[f"h_{h}"] = df.index.map(lambda t: 1 if t.astimezone(tzlocal).hour == h else 0)

        # --- mirror training preprocessing ---
        windcols = [c for c in df.columns if c.startswith("wind")]
        irradiancecols = [c for c in df.columns if c.startswith("irradiance")]
        tempcols = [c for c in df.columns if c.startswith("temp")]
        weathercols = windcols + irradiancecols + tempcols

        df["weathersum"] = df[weathercols].sum(axis=1)
        df.drop(columns=weathercols, inplace=True)

        # align with training features
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_columns]

        # impute + scale
        df = pd.DataFrame(self.imputer.transform(df), columns=df.columns, index=df.index)
        df *= self.param_scaling_factors

        # predict
        preds = self.predictor.predict(df)
        forecast = pd.DataFrame({"forecast_price": preds}, index=df.index)

        # save results
        forecast.to_csv(f"price_forecast_{self.config.COUNTRY_CODE}_{now.strftime('%Y%m%d_%H')}.csv")
        df.to_csv("prediction_input_data.csv")

        print("forecast generated successfully")
        return forecast

    async def prepare_dataframe(self) -> pd.DataFrame | None:
        if self.weather is None:
            await self.refresh_forecasts()
        if self.prices is None:
            await self.refresh_prices()
        if self.weather is None or self.prices is None:
            return None

        self.weather.index = pd.to_datetime(self.weather.index, utc=True).floor("h")
        self.prices.index = pd.to_datetime(self.prices.index, utc=True).floor("h")

        common_index = self.weather.index.intersection(self.prices.index)
        print(f"Weather rows: {len(self.weather)}, Prices rows: {len(self.prices)}, Common rows: {len(common_index)}")

        if len(common_index) == 0:
            raise RuntimeError("No overlapping timestamps between weather and prices")

        weather = self.weather.loc[common_index]
        prices = self.prices.loc[common_index]
        df = pd.concat([weather, prices], axis=1).reset_index()

        df = df.ffill().bfill()
        df = df.dropna(subset=["price"]).copy()

        tzlocal = pytz.timezone("UTC")
        holis = holidays.country_holidays(self.config.COUNTRY_CODE)
        df["holiday"] = df["time"].apply(lambda t: 1 if t.astimezone(tzlocal).weekday() == 6 or t.astimezone(tzlocal).date() in holis else 0)
        for i in range(6):
            df[f"day_{i}"] = df["time"].apply(lambda t: 1 if t.astimezone(tzlocal).weekday() == i else 0)
        for h in range(0, 24):
            df[f"h_{h}"] = df["time"].apply(lambda t: 1 if t.astimezone(tzlocal).hour == h else 0)

        df.set_index("time", inplace=True)

        # --- keep only history strictly before now ---
        now = pd.Timestamp.utcnow().floor("h")
        df = df[df.index < now]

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
                    "end_date": datetime.datetime.now(datetime.UTC).strftime('%Y-%m-%d'),
                    "hourly": ",".join(HOURLY_VARS),
                    "timezone": TIMEZONE
                }
                hist_df = await fetch_from_api(session, "https://archive-api.open-meteo.com/v1/archive", hist_params, idx)
                if hist_df is not None:
                    dfs.append(hist_df)
                await asyncio.sleep(1.2)
        if dfs:
            combined_df = pd.concat(dfs, axis=1)
            combined_df.index = pd.to_datetime(combined_df.index, utc=True).floor("h")
            combined_df = combined_df[~combined_df.index.duplicated(keep="first")]
            combined_df.to_csv("fetch_weather.csv")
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
                                prices_dict[dt.astimezone(pytz.UTC).replace(minute=0, second=0, microsecond=0)] = entry[1] / 10
                    except Exception as e:
                        log.warning(f"Failed to parse {detail_url}: {e}")

            df = pd.DataFrame.from_dict(prices_dict, orient="index", columns=["price"])
            df.index.name = "time"
            df = df[df.index >= pd.Timestamp("2022-01-01", tz="UTC")]
            df.index = pd.to_datetime(df.index, utc=True).floor("h")
            df.to_csv("fetch_prices.csv")
            return df

async def main():
    logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)
    predictor = PricePredictor()
    await predictor.train()
    forecast = await predictor.forecast_next_hours(60)

if __name__ == "__main__":
    asyncio.run(main())
