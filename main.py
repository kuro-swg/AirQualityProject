"""Единая точка запуска; по умолчанию анализ локальных данных."""
import argparse
from pathlib import Path
import runpy

BASE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description="Анализ воздуха и погоды Алматы")
    parser.add_argument("command", nargs="?", default="analyze", choices=["analyze", "check", "collect", "forecast"])
    parser.add_argument("--horizon", type=int, default=7, help="Число будущих дней, от 1 до 14")
    parser.add_argument("--as-of", help="Дата выпуска прогноза YYYY-MM-DD; по умолчанию сегодня")
    parser.add_argument("--offline", action="store_true", help="Не скачивать погоду; использовать сохранённый снимок")
    parser.add_argument("--refresh-weather", action="store_true", help="Обновить погодный прогноз и историю прошлого года")
    parser.add_argument("--heating-threshold", type=float, default=8., help="Температурный порог признака отопления, °C (эвристика)")
    scripts = {"open-meteo": "open_meteo_parser.py", "aqicn": "selenium_parser.py",
               "cerns": "history_parser.py", "pollution-alert": "pollution_alert_parser.py",
               "weather-month": "weather_archive_parser.py", "weather-year": "weather_year_parser.py"}
    parser.add_argument("--source", choices=list(scripts))
    args = parser.parse_args()
    if args.command == "collect":
        if not args.source:
            parser.error("Для collect укажите --source")
        runpy.run_path(str(BASE / scripts[args.source]), run_name="__main__")
    elif args.command == "forecast":
        from forecasting import run_forecast
        if args.offline and args.refresh_weather:
            parser.error("--offline и --refresh-weather несовместимы")
        run_forecast(horizon=args.horizon, as_of=args.as_of, offline=args.offline,
                     refresh=args.refresh_weather, heating_threshold=args.heating_threshold)
    else:
        from analysis import analyze, check_data
        if args.command == "check":
            print(check_data())
        else:
            analyze()

if __name__ == "__main__":
    main()
