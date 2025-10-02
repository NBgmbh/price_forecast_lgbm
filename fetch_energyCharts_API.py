# -*- coding: utf-8 -*-
"""Clean script to fetch data from the energy-charts API and save to CSV."""

import requests
from datetime import datetime, timedelta
import pandas as pd
import os
import pytz
from enum import Enum
from typing import Any

# Country code mappings
POWER_COUNTRY_CODES = {
    'de': 'de', 'ch': 'ch', 'at': 'at', 'be': 'be', 'fr': 'fr',
    'es': 'es', 'nl': 'nl', 'pl': 'pl', 'pt': 'pt', 'it': 'it',
    'dk': 'dk', 'no': 'no', 'se': 'se', 'fi': 'fi', 'ee': 'ee',
    'lv': 'lv', 'lt': 'lt', 'uk': 'uk', 'ie': 'ie', 'gr': 'gr',
    'cz': 'cz'
}

PRICE_BIDDING_ZONES = {
    'de': 'DE-LU', 'ch': 'CH', 'at': 'AT', 'be': 'BE', 'fr': 'FR',
    'es': 'ES', 'nl': 'NL', 'pl': 'PL', 'pt': 'PT', 'it': 'IT-North',
    'dk': 'DK1', 'no': 'NO1', 'se': 'SE1', 'fi': 'FI', 'ee': 'EE',
    'lv': 'LV', 'lt': 'LT', 'gr': 'GR', 'cz': 'CZ'
}

class ValidationError(TypeError):
    pass

class DataType(Enum):
    PUBLIC_POWER = 'public_power'
    PUBLIC_POWER_FORECAST = 'public_power_forecast'
    PRICE = 'price'

class EnergyChartsAPI:
    def __init__(self):
        self.base_url = 'https://api.energy-charts.info'

    def _join_string(self, symbol: str, first_string: str, second_string: str) -> str:
        return symbol.join([first_string, second_string])

    def download_data(self, data_type: DataType, parameters: dict) -> dict[str, Any]:
        url = self._join_string('/', self.base_url, data_type.value)
        response = requests.get(url, params=parameters)
        if response.status_code == 200:
            return response.json()
        else:
            raise ValidationError(f'Error {response.status_code}: {response.text}')

def _get(data_type: DataType, parameters: dict) -> dict[str, Any]:
    api = EnergyChartsAPI()
    return api.download_data(data_type, parameters)

def get_public_power(country: str, start: str, end: str) -> dict[str, Any]:
    power_country = POWER_COUNTRY_CODES.get(country.lower())
    if not power_country:
        raise ValidationError(f"Invalid country code for power data: {country}")
    return _get(DataType.PUBLIC_POWER, {
        'country': power_country,
        'start': start,
        'end': end
    })

def get_price(country: str, start: str, end: str) -> dict[str, Any]:
    bidding_zone = PRICE_BIDDING_ZONES.get(country.lower())
    if not bidding_zone:
        raise ValidationError(f"Invalid country code or no bidding zone mapping for: {country}")
    return _get(DataType.PRICE, {
        'bzn': bidding_zone,
        'start': start,
        'end': end
    })

def load_existing_data(filename: str) -> pd.DataFrame:
    if os.path.exists(filename):
        return pd.read_csv(filename, parse_dates=['timestamp'])
    return pd.DataFrame()

if __name__ == '__main__':
    try:
        filename = 'public_power_and_price_germany_iso8601.csv'
        existing_data = load_existing_data(filename)

        if not existing_data.empty:
            existing_data['timestamp'] = pd.to_datetime(existing_data['timestamp'])
            existing_data['timestamp'] = existing_data['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S%z')

        if not existing_data.empty:
            start_date = (pd.to_datetime(existing_data['timestamp'].max()) + timedelta(seconds=1)).strftime('%Y-%m-%dT%H:%M:%SZ')
        else:
            start_date = '2022-01-01T00:00Z'

        germany_tz = pytz.timezone('Europe/Berlin')
        end_date = datetime.now(germany_tz).strftime('%Y-%m-%dT%H:%M:%SZ')

        public_power_data = get_public_power(country='de', start=start_date, end=end_date)
        timestamps = public_power_data['unix_seconds']
        production_types = public_power_data['production_types']

        price_data = get_price(country='de', start=start_date, end=end_date)
        price_timestamps = price_data['unix_seconds']
        prices = price_data['price']

        df_list = []
        for production_type in production_types:
            df = pd.DataFrame({
                'timestamp': pd.to_datetime(timestamps, unit='s'),
                production_type['name']: production_type['data']
            })
            df_list.append(df)

        combined_df = df_list[0]
        for df in df_list[1:]:
            combined_df = pd.merge(combined_df, df, on='timestamp')

        combined_df.set_index('timestamp', inplace=True)
        combined_df = combined_df.resample('H').mean().reset_index()

        price_df = pd.DataFrame({
            'timestamp': pd.to_datetime(price_timestamps, unit='s'),
            'price': prices
        })

        final_df = pd.merge(combined_df, price_df, on='timestamp', how='left')
        final_df['timestamp'] = final_df['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S%z')

        if not existing_data.empty:
            new_data = final_df[~final_df['timestamp'].isin(existing_data['timestamp'])]
            combined_data = pd.concat([existing_data, new_data])
        else:
            combined_data = final_df

        print(combined_data.tail())
        combined_data.to_csv(filename, index=False)

    except ValidationError as e:
        print(f"Validation error: {e}")
    except KeyError as e:
        print(f"Key error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
