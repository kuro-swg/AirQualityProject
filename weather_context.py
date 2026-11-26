"""Погодные снимки и признаки для экспериментальной модели PM."""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

TZ = ZoneInfo("Asia/Qyzylorda")
DAILY = {"temperature_2m_mean": "temp_mean_c", "precipitation_sum": "precipitation_mm",
         "wind_speed_10m_max": "wind_max_ms"}
HOURLY = {"relative_humidity_2m": "humidity_pct", "pressure_msl": "pressure_hpa"}
FEATURE_NAMES = ["pm_lag1", "pm_mean3", "temp_mean_c", "precipitation_mm",
                 "wind_max_ms", "humidity_pct", "pressure_hpa", "heating_proxy",
                 "heating_degree_c", "last_year_temp_c", "last_year_rain_mm", "last_year_pm"]


def parse_weather(payload):
    frame = pd.DataFrame(payload["daily"]).rename(columns={"time": "date", **DAILY})
    frame["date"] = pd.to_datetime(frame.date)
    if "hourly" in payload:
        hourly = pd.DataFrame(payload["hourly"]).rename(columns={"time": "date", **HOURLY})
        hourly["date"] = pd.to_datetime(hourly.date)
        hourly = hourly.set_index("date")[list(HOURLY.values())].resample("D").mean()
        frame = frame.merge(hourly, left_on="date", right_index=True, how="left")
    frame = frame.set_index("date").sort_index()
    if frame.index.duplicated().any() or not set(DAILY.values()).issubset(frame.columns):
        raise ValueError("Некорректная структура погодного снимка")
    for column in ["precipitation_mm", "wind_max_ms"]:
        if frame[column].dropna().lt(0).any():
            raise ValueError(f"Отрицательные значения погоды: {column}")
    return frame


def request_weather(url, start, end):
    response = requests.get(url, params={"latitude": 43.2389, "longitude": 76.8897,
        "timezone": "Asia/Almaty", "start_date": str(start.date()), "end_date": str(end.date()),
        "daily": ",".join(DAILY), "hourly": ",".join(HOURLY), "wind_speed_unit": "ms"}, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if payload.get("error"):
        raise ValueError(payload.get("reason", "Ошибка погодного API"))
    return payload


def refresh_weather(base, issue, horizon):
    """Снимок помечается реальным временем получения; прошлые выпуски не подделываются."""
    now = datetime.now(TZ)
    if issue.date() != now.date():
        raise ValueError("Свежую погоду можно скачать только для сегодняшней даты выпуска. Для прошлого нужен сохранённый снимок.")
    folder = base / "data" / "weather_forecasts"
    folder.mkdir(parents=True, exist_ok=True)
    start = issue - pd.Timedelta(days=15)
    payload = request_weather("https://api.open-meteo.com/v1/forecast", start, issue + pd.Timedelta(days=horizon))
    parse_weather(payload)  # Проверяем структуру до записи.
    snapshot = {"fetched_at": now.isoformat(), "source": "Open-Meteo Forecast API",
                "latitude": 43.2389, "longitude": 76.8897, "payload": payload}
    path = folder / (now.strftime("%Y-%m-%d_%H%M%S_%f") + ".json")
    path.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    print("Погодный снимок:", path)
    return path


def refresh_history(base, issue):
    weather = pd.read_csv(base / "data" / "almaty_weather_year.csv", parse_dates=["date"])
    # Включаем предыдущий год, чтобы модель могла учить годовые аналоги.
    start = weather.date.min() - pd.DateOffset(years=1)
    end = min(weather.date.max(), issue - pd.Timedelta(days=5))
    payload = request_weather("https://archive-api.open-meteo.com/v1/archive", start, end)
    frame = parse_weather(payload)
    frame["source"] = "Open-Meteo historical reanalysis"
    frame.to_csv(base / "data" / "weather_model_history.csv", encoding="utf-8-sig")


def load_context(base, issue):
    historical = pd.read_csv(base / "data" / "almaty_weather_year.csv", parse_dates=["date"]).set_index("date")
    model_path = base / "data" / "weather_model_history.csv"
    if model_path.exists():
        # Дополняем, не перезаписывая исходный архив станции.
        model_history = pd.read_csv(model_path, parse_dates=["date"]).set_index("date")
        historical = model_history.combine_first(historical)
    historical = historical.loc[historical.index <= issue].sort_index()
    if historical.index.duplicated().any():
        raise ValueError("Повторяющиеся даты погодной истории")
    snapshots = []
    for path in (base / "data" / "weather_forecasts").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        fetched = pd.Timestamp(record["fetched_at"])
        if fetched.tz is None:
            raise ValueError(f"Нет часового пояса fetched_at: {path}")
        local = fetched.tz_convert("Asia/Qyzylorda")
        if local.date() == issue.date():
            snapshots.append((fetched, path, record))
    if not snapshots:
        return historical, None, None
    _, path, record = max(snapshots, key=lambda x: x[0])
    return historical, parse_weather(record["payload"]), path


def feature_row(pm, date, row, history, heating_threshold=8., annual_pm=None):
    previous = date - pd.DateOffset(years=1)
    prior = history.loc[previous] if previous in history.index else pd.Series(dtype=float)
    temp = row.get("temp_mean_c", np.nan)
    return np.array([pm.iloc[-1], pm.iloc[-3:].mean(), temp,
        row.get("precipitation_mm", np.nan), row.get("wind_max_ms", np.nan),
        row.get("humidity_pct", np.nan), row.get("pressure_hpa", np.nan),
        float(temp < heating_threshold) if pd.notna(temp) else np.nan,
        max(0., 18. - temp) if pd.notna(temp) else np.nan,
        prior.get("temp_mean_c", np.nan), prior.get("precipitation_mm", np.nan),
        (annual_pm.get(previous, np.nan) if annual_pm is not None else pm.get(previous, np.nan))], dtype=float)


def weather_pm_forecast(series, history, future, issue, horizon, heating_threshold=8., annual_pm=None):
    """Ridge с погодой на день цели; рекурсивный прогноз от последнего наблюдения.

    Обучение на наблюдавшейся погоде — приближение, не backtest с архивными
    выпусками NWP. Поэтому оценки качества базовых моделей не приписываются этой.
    """
    x, y = [], []
    for end in range(3, len(series)):
        date = series.index[end]
        if date not in history.index:
            continue
        row = history.loc[date]
        if row[["temp_mean_c", "precipitation_mm"]].isna().any():
            continue
        x.append(feature_row(series.iloc[:end], date, row, history, heating_threshold, annual_pm))
        y.append(series.iloc[end])
    if len(y) < 10:
        raise ValueError("Нужно минимум 10 обучающих примеров PM с погодой")
    x, y = np.asarray(x), np.asarray(y)
    means = np.array([np.nanmean(c) if np.isfinite(c).any() else 0. for c in x.T])
    filled = np.where(np.isfinite(x), x, means)
    scales = filled.std(axis=0)
    active = (scales > 1e-8) & (np.isfinite(x).sum(axis=0) >= 5)
    if not active.any():
        raise ValueError("Нет изменяющихся обучающих признаков")
    design = np.column_stack([np.ones(len(y)), (filled[:, active] - means[active]) / scales[active]])
    penalty = np.eye(design.shape[1]) * 20.
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    path = series.copy()
    rows = []
    required = pd.date_range(series.index[-1] + pd.Timedelta(days=1), issue + pd.Timedelta(days=horizon))
    if not required.isin(future.index).all():
        raise ValueError("Погодный снимок не покрывает весь разрыв от последнего PM до конца прогноза")
    for date in required:
        row = future.loc[date]
        if not np.isfinite(row[["temp_mean_c", "precipitation_mm"]].to_numpy(dtype=float)).all():
            raise ValueError("Пропущены температура/осадки в погодном снимке")
        raw = feature_row(path, date, row, history, heating_threshold, annual_pm)
        filled_row = np.where(np.isfinite(raw), raw, means)
        value = max(0., float(np.r_[1., (filled_row[active] - means[active]) / scales[active]] @ coefficients))
        path.loc[date] = value
        if date > issue:
            record = dict(zip(FEATURE_NAMES, raw))
            record.update(date=date, weather_pm_prediction=value)
            rows.append(record)
    diagnostics = pd.DataFrame({"feature": FEATURE_NAMES, "active": active,
        "training_nonmissing": np.isfinite(x).sum(axis=0),
        "standardized_coefficient": np.full(len(FEATURE_NAMES), np.nan)})
    diagnostics.loc[active, "standardized_coefficient"] = coefficients[1:]
    return pd.DataFrame(rows).set_index("date"), diagnostics
