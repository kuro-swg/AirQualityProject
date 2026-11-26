"""Почасовые концентрации Open-Meteo, отдельно от индексов AQI."""

from pathlib import Path

import numpy as np
import pandas as pd

from archive_storage import save_observations
from weather_http import fetch_json

OUTPUT = Path(__file__).resolve().parent / "data" / "open_meteo_hourly.csv"


def main():
    payload = fetch_json(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": 43.2389,
            "longitude": 76.8897,
            "hourly": "pm2_5,pm10",
            "past_days": 1,
            "forecast_days": 0,
            "timezone": "Asia/Almaty",
        },
        timeout=30,
    )
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not {"time", "pm2_5", "pm10"}.issubset(hourly):
        raise ValueError("В ответе отсутствуют почасовые концентрации")
    df = pd.DataFrame(hourly, columns=["time", "pm2_5", "pm10"])
    dates = pd.to_datetime(df["time"], format="%Y-%m-%dT%H:%M", errors="raise")
    df["time"] = dates.dt.strftime("%Y-%m-%dT%H:%M")
    for column in ["pm2_5", "pm10"]:
        df[column] = pd.to_numeric(df[column], errors="raise")
        valid = df[column].dropna()
        if valid.lt(0).any() or not np.isfinite(valid).all():
            raise ValueError(f"Некорректная концентрация {column}")
    df["city"] = "Almaty"
    df["source"] = "Open-Meteo"
    df = df.dropna(subset=["pm2_5", "pm10"], how="all")
    df = save_observations(df, OUTPUT, ["time", "city", "source"])
    print("Сохранено наблюдений:", len(df), OUTPUT)


if __name__ == "__main__":
    main()
