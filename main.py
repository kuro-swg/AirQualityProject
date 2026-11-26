"""Единая точка запуска; по умолчанию анализ локальных данных."""

import argparse
from importlib import import_module

COLLECTORS = {
    "open-meteo": "open_meteo_parser",
    "aqicn": "selenium_parser",
    "cerns": "history_parser",
    "pollution-alert": "pollution_alert_parser",
    "weather-month": "weather_archive_parser",
    "weather-year": "weather_year_parser",
}


def main():
    parser = argparse.ArgumentParser(description="Анализ воздуха и погоды Алматы")
    parser.add_argument(
        "command",
        nargs="?",
        default="analyze",
        choices=["analyze", "check", "collect", "forecast"],
    )
    parser.add_argument(
        "--horizon", type=int, default=7, help="Число будущих дней, от 1 до 14"
    )
    parser.add_argument(
        "--as-of", help="Дата выпуска прогноза YYYY-MM-DD; по умолчанию сегодня"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Не скачивать погоду; использовать сохранённый снимок",
    )
    parser.add_argument(
        "--refresh-weather",
        action="store_true",
        help="Обновить погодный прогноз и историю прошлого года",
    )
    parser.add_argument(
        "--heating-threshold",
        type=float,
        default=8.0,
        help="Температурный порог признака отопления, °C (эвристика)",
    )
    parser.add_argument("--source", choices=list(COLLECTORS))
    args = parser.parse_args()
    if args.command == "collect":
        if not args.source:
            parser.error("Для collect укажите --source")
        import_module(COLLECTORS[args.source]).main()
    elif args.command == "forecast":
        from forecasting import run_forecast

        if args.offline and args.refresh_weather:
            parser.error("--offline и --refresh-weather несовместимы")
        try:
            run_forecast(
                horizon=args.horizon,
                as_of=args.as_of,
                offline=args.offline,
                refresh=args.refresh_weather,
                heating_threshold=args.heating_threshold,
            )
        except ValueError as error:
            parser.exit(2, f"Прогноз не построен. {error}\n")
    else:
        from analysis import analyze, check_data

        if args.command == "check":
            print(check_data())
        else:
            analyze()


if __name__ == "__main__":
    main()
