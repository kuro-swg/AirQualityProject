"""Экспериментальные прогнозы с последовательной проверкой во времени.

Концентрации CERNS и осадки моделируются раздельно. Модель не использует
фактическую погоду будущего и не подменяет наблюдения прогнозами.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

from weather_context import (
    load_context,
    refresh_history,
    refresh_weather,
    weather_pm_forecast,
)

BASE = Path(__file__).resolve().parent
TARGETS = {
    "pm25_ug_m3": ("almaty_october_2026.csv", "PM2.5, мкг/м³"),
    "pm10_ug_m3": ("almaty_october_2026.csv", "PM10, мкг/м³"),
    "precipitation_mm": ("almaty_weather_year.csv", "Осадки, мм/сутки"),
}


def load_series(path, target, as_of):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.loc[df.date.le(as_of)].copy()
    if "hours" in df:
        df = df.loc[df.hours.eq(24)]
    if df.date.duplicated().any():
        raise ValueError(f"Повторяющиеся даты в {path}")
    series = df.set_index("date")[target].sort_index()
    if len(series) < 8:
        raise ValueError(f"Для {target} требуется хотя бы 8 полных суток")
    if series.isna().any() or not np.isfinite(series).all() or series.lt(0).any():
        raise ValueError(f"Пропущенные или некорректные значения {target}")
    if not series.index.equals(pd.date_range(series.index.min(), series.index.max())):
        raise ValueError(
            f"Разрывы дат в {target}: сначала дополните историю; автоматического заполнения нет"
        )
    return series.astype(float)


def features(values, date):
    angle = 2 * np.pi * date.day_of_year / 365.25
    return np.r_[values[-7:], np.sin(angle), np.cos(angle)]


def predict(train, lead, method):
    """Прямой прогноз на lead суток: используются только данные train."""
    values = train.to_numpy()
    if method == "persistence":
        return float(values[-1])
    if method.startswith("mean_"):
        return float(values[-int(method.split("_")[1]) :].mean())
    if method != "ridge":
        raise ValueError(method)
    # Для каждой дальности своя линейная модель; фиксированная регуляризация.
    # Первая цель идёт через lead дней после первых семи наблюдений.
    target_start = 6 + lead
    y = values[target_start:]
    if len(y) < 30:
        raise ValueError("Недостаточно обучающих примеров для ridge")
    windows = np.lib.stride_tricks.sliding_window_view(values, 7)[: len(y)]
    angles = 2 * np.pi * train.index[target_start:].day_of_year.to_numpy() / 365.25
    x = np.column_stack((windows, np.sin(angles), np.cos(angles)))
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    x = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    penalty = np.eye(x.shape[1]) * 10.0
    penalty[0, 0] = 0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    future = features(values, train.index[-1] + pd.Timedelta(days=lead))
    result = np.r_[1.0, (future - mean) / scale] @ weights
    return float(max(0, result))


def backtest(series, methods, max_lead, minimum, stride):
    rows = []
    # Не более 12 последних точек выпуска; обучение расширяется с каждой датой.
    origins = list(range(minimum, len(series), stride))[-12:]
    for end in origins:
        train = series.iloc[:end]
        for lead in range(1, min(max_lead, len(series) - end) + 1):
            for method in methods:
                estimate = predict(train, lead, method)
                actual = float(series.iloc[end + lead - 1])
                rows.append(
                    {
                        "origin": train.index[-1],
                        "date": series.index[end + lead - 1],
                        "lead_days": lead,
                        "method": method,
                        "actual": actual,
                        "prediction": estimate,
                        "error": actual - estimate,
                    }
                )
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Недостаточно данных для временной проверки")
    return result


def prepare_weather(base, issue, horizon, offline, refresh):
    history, weather_future, snapshot = load_context(base, issue)
    weather_notes = []
    today = datetime.now(ZoneInfo("Asia/Qyzylorda")).date()
    if not offline and (refresh or (weather_future is None and issue.date() == today)):
        try:
            refresh_weather(base, issue, horizon)
            if refresh or not (base / "data" / "weather_model_history.csv").exists():
                try:
                    refresh_history(base, issue)
                except (requests.RequestException, ValueError) as error:
                    weather_notes.append(
                        f"Не удалось дополнить погодную историю: {error}"
                    )
            history, weather_future, snapshot = load_context(base, issue)
        except (requests.RequestException, ValueError) as error:
            weather_notes.append(f"Не удалось обновить погодный снимок: {error}")
    return history, weather_future, snapshot, weather_notes


def evaluate_baselines(series, target, max_lead, gap):
    metrics = []
    rain = target == "precipitation_mm"
    methods = (
        ["persistence", "mean_7", "mean_30", "ridge"]
        if rain and len(series) >= 120
        else ["persistence", "mean_3", "mean_7"]
    )
    tests = backtest(
        series, methods, max_lead, 90 if "ridge" in methods else 7, 7 if rain else 1
    )
    # Выбор по MAE именно на доступных дальностях выпускаемого прогноза.
    evaluation = tests.loc[tests.lead_days.gt(gap)]
    extrapolated = evaluation.empty
    if extrapolated:
        evaluation = tests
    scores = evaluation.groupby("method").error.apply(lambda x: x.abs().mean())
    best = str(scores.idxmin())
    for method in methods:
        subset = evaluation.loc[evaluation.method.eq(method)]
        errors = subset.error
        wet = subset.loc[subset.actual.gt(0), "error"]
        metrics.append(
            {
                "target": target,
                "method": method,
                "mae": errors.abs().mean(),
                "rmse": np.sqrt((errors**2).mean()),
                "n_predictions": len(errors),
                "mae_on_positive_actuals": wet.abs().mean(),
                "n_positive_actuals": len(wet),
                "n_origins": evaluation.loc[
                    evaluation.method.eq(method), "origin"
                ].nunique(),
                "selected": method == best,
            }
        )
    return tests, best, scores[best], extrapolated, metrics


def run_forecast(
    horizon=7,
    as_of=None,
    base=BASE,
    offline=False,
    refresh=False,
    heating_threshold=8.0,
):
    if not 1 <= horizon <= 14:
        raise ValueError("Горизонт должен быть от 1 до 14 дней")
    issue = pd.Timestamp(as_of or datetime.now(ZoneInfo("Asia/Qyzylorda")).date())
    if issue.tz is not None or issue != issue.normalize():
        raise ValueError("Дата выпуска должна быть календарной датой без времени")
    if not np.isfinite(heating_threshold):
        raise ValueError("Порог отопления должен быть конечным числом")
    observations = {}
    for target, (filename, _) in TARGETS.items():
        series = load_series(base / "data" / filename, target, issue)
        gap = (issue - series.index[-1]).days
        if gap + horizon > 30:
            raise ValueError(
                f"Последнее наблюдение {target} за {series.index[-1]:%Y-%m-%d}. "
                f"До конца прогноза {gap + horizon} дней при пределе 30. Нужны свежие наблюдения."
            )
        observations[target] = series

    history, weather_future, snapshot, weather_notes = prepare_weather(
        base, issue, horizon, offline, refresh
    )
    output = base / "forecasts" / issue.strftime("%Y-%m-%d")
    output.mkdir(parents=True, exist_ok=True)
    for note in weather_notes:
        print(note)
    if weather_future is None:
        print(
            "Погодного снимка для даты выпуска нет: используется только базовый прогноз."
        )
    snapshot_label = snapshot.relative_to(base).as_posix() if snapshot else ""
    forecast_rows, test_frames, score_rows = [], [], []
    report = [
        "# Экспериментальный прогноз",
        "",
        f"Дата выпуска: {issue:%Y-%m-%d}; горизонт: {horizon} дней.",
        "",
        "Это исследовательский прогноз, а не предупреждение о качестве воздуха.",
        f"Погодный снимок: {snapshot_label or 'отсутствует; погодная модель отключена'}.",
        f"Признак возможного отопления: температура ниже {heating_threshold:g} °C. Это эвристика, а не подтверждение включения отопления. Дополнительно используются градусо-сутки относительно 18 °C.",
        *weather_notes,
        "",
    ]
    feature_frames, diagnostics_frames = [], []
    fig, axes = plt.subplots(3, 1, figsize=(12, 11))
    for ax, (target, (filename, label)) in zip(axes, TARGETS.items()):
        series = observations[target]
        gap = (issue - series.index[-1]).days
        max_lead = gap + horizon
        rain = target == "precipitation_mm"
        tests, best, baseline_mae, extrapolated, metrics = evaluate_baselines(
            series, target, max_lead, gap
        )
        score_rows.extend(metrics)
        tests["target"] = target
        test_frames.append(tests)
        chosen_errors = tests.loc[tests.method.eq(best)]
        weather_predictions = None
        if not rain and weather_future is not None:
            try:
                annual_pm = None
                archive_path = base / "data" / "air_quality_history.csv"
                if archive_path.exists():
                    archive = pd.read_csv(archive_path, parse_dates=["date"])
                    archive = archive.loc[
                        archive.date.le(issue)
                        & archive.hours.eq(24)
                        & archive.source.eq("CERNS")
                        & archive.city.eq("Almaty")
                    ]
                    if archive.date.duplicated().any():
                        raise ValueError("Повторяющиеся даты годового архива PM")
                    annual_pm = archive.set_index("date")[target].sort_index()
                    if (
                        annual_pm.dropna().lt(0).any()
                        or not np.isfinite(annual_pm.dropna()).all()
                    ):
                        raise ValueError("Некорректные значения годового архива PM")
                weather_predictions, diagnostic = weather_pm_forecast(
                    series,
                    history,
                    weather_future,
                    issue,
                    horizon,
                    heating_threshold,
                    annual_pm,
                )
                diagnostic["target"] = target
                diagnostics_frames.append(diagnostic)
                saved_features = weather_predictions.reset_index()
                saved_features["target"] = target
                feature_frames.append(saved_features)
                inactive = diagnostic.loc[~diagnostic.active, "feature"].tolist()
                report.append(
                    f"{label}: экспериментальная ridge с погодой включена; неактивные признаки (нет вариации или истории): {', '.join(inactive) or 'нет'}.\n"
                )
            except ValueError as error:
                report.append(
                    f"{label}: погодная модель отключена: {error}. Используется базовый метод.\n"
                )
        for step in range(1, horizon + 1):
            lead = gap + step
            value = predict(series, lead, best)
            baseline_value = value
            date = issue + pd.Timedelta(days=step)
            method = best
            external = False
            if weather_predictions is not None:
                value = float(weather_predictions.loc[date, "weather_pm_prediction"])
                method, external = "weather_ridge_experimental", True
            elif rain and weather_future is not None and date in weather_future.index:
                candidate = weather_future.loc[date, "precipitation_mm"]
                if pd.notna(candidate) and np.isfinite(candidate) and candidate >= 0:
                    value = float(candidate)
                    method, external = "Open-Meteo weather forecast", True
            errors = chosen_errors.loc[chosen_errors.lead_days.eq(lead), "error"]
            # Эмпирический разброс ошибок, не калиброванный доверительный интервал.
            enough = len(errors) >= 5 and not external
            low, high = np.quantile(errors, [0.1, 0.9]) if enough else (np.nan, np.nan)
            forecast_rows.append(
                {
                    "issued_on": issue,
                    "date": issue + pd.Timedelta(days=step),
                    "target": target,
                    "prediction": value,
                    "baseline_prediction": baseline_value,
                    "error_band_low": max(0, value + low) if enough else np.nan,
                    "error_band_high": max(0, value + high) if enough else np.nan,
                    "backtest_n_at_lead": 0 if external else len(errors),
                    "method": method,
                    "weather_snapshot": snapshot_label if external else "",
                    "last_observation": series.index[-1],
                    "lead_days": lead,
                    "source": (
                        "Open-Meteo Forecast API"
                        if rain and external
                        else "Pogoda i Klimat"
                        if rain
                        else "CERNS"
                    ),
                }
            )
        future = pd.DataFrame([r for r in forecast_rows if r["target"] == target])
        recent = series.tail(45)
        ax.plot(recent.index, recent.values, label="Наблюдения")
        ax.plot(
            future.date,
            future.prediction,
            marker="o",
            linestyle="--",
            label=f"Прогноз: {future.method.iloc[0]}",
        )
        if future.error_band_low.notna().any():
            ax.fill_between(
                future.date,
                future.error_band_low,
                future.error_band_high,
                alpha=0.2,
                label="Разброс прошлых ошибок (10–90%)",
            )
        ax.axvline(issue, color="gray", linestyle=":", label="Дата выпуска")
        ax.set(ylabel=label, title=label)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        report.extend(
            [
                f"## {label}",
                "",
                f"История: {series.index[0]:%Y-%m-%d} — {series.index[-1]:%Y-%m-%d}, {len(series)} суток. Разрыв до даты выпуска: {gap} дней.",
                f"Базовый метод {best}; его MAE при временной проверке: {baseline_mae:.2f}. Эта оценка НЕ относится к погодной ridge или прогнозу Open-Meteo. Основной метод выпуска: {future.method.iloc[0]}.",
                "Для загрязнения данных крайне мало: прогноз и выбор метода нестабильны."
                if not rain
                else "Осадки — ожидаемое суточное количество, а не обещание дождя. Без атмосферных прогнозных признаков точные даты осадков ненадёжны.",
                "Нет проверки на нужных дальностях: метод выбран по более коротким прогнозам."
                if extrapolated
                else "Выбор метода и оценка выполнены на одних исторических окнах; независимой финальной оценки пока нет.",
                "",
            ]
        )
        unsupported = future.loc[future.backtest_n_at_lead.eq(0), "date"]
        if len(unsupported):
            report.append(
                "Нет исторических проверок на дальности следующих дат: "
                + ", ".join(unsupported.dt.strftime("%Y-%m-%d"))
                + ". Эти значения — экстраполяция выбранного метода.\n"
            )
        if rain:
            report.append(
                "Низкая общая MAE может объясняться преобладанием сухих дней. В metrics.csv отдельно приведены ошибки для дней с фактическими осадками. Нулевой прогноз не доказывает отсутствие дождя.\n"
            )
    if feature_frames:
        pd.concat(feature_frames).to_csv(
            output / "weather_features.csv", index=False, encoding="utf-8-sig"
        )
        pd.concat(diagnostics_frames).to_csv(
            output / "weather_model_diagnostics.csv", index=False, encoding="utf-8-sig"
        )
    else:
        for filename in ["weather_features.csv", "weather_model_diagnostics.csv"]:
            (output / filename).unlink(missing_ok=True)
    pd.DataFrame(forecast_rows).to_csv(
        output / "forecast.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(test_frames).to_csv(
        output / "backtest.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(score_rows).to_csv(
        output / "metrics.csv", index=False, encoding="utf-8-sig"
    )
    report.extend(
        [
            "Модель ridge: последние 7 значений и календарные sin/cos, регуляризация 10; стандартизация только по обучающей части. Простые методы: последнее значение или среднее последних суток.",
            "",
            "Погодная ridge: PM предыдущего дня и среднее 3 суток, температура, осадки, ветер, влажность, давление, отопительная эвристика и показатели той же даты прошлого года. Регуляризация 20. Признаки без вариации/истории отключены; их влияние не выдумывается. Фактические показатели отопления пока не подключены.",
            "Погодная ridge обучается на наблюдавшейся погоде (в т.ч. реанализе), а применяется к прогнозу погоды; это дополнительный источник ошибки. Независимой проверки на сохранённых прошлых выпусках погоды пока нет. Прошлые даты требуют снимка, действительно полученного в ту дату; текущая погода не подставляется задним числом. Промежуток от последнего PM до даты выпуска прогнозируется рекурсивно, а не считается наблюдением.",
            "Пропуски не заполняются. AQI и модельные данные других источников не используются как концентрации CERNS. Отсутствие полосы означает менее 5 прошлых ошибок на данной дальности. Полосы — описательный разброс ошибок выбранного метода, их покрытие не гарантировано. Пересекающиеся окна проверки зависимы.",
            "",
            "Исходные CSV не изменяются. Выпуски сохраняются в отдельных папках по дате; повторный выпуск на ту же дату обновляет файлы. Для надёжного развития нужны свежие наблюдения, более длинная история PM, ветер, влажность и прогнозные метеоданные с временем их выпуска.",
            "",
        ]
    )
    (output / "README.md").write_text("\n".join(report), encoding="utf-8")
    fig.tight_layout()
    fig.savefig(output / "forecast.png", dpi=150)
    plt.close(fig)
    print("Прогноз сохранён:", output)
    return output
