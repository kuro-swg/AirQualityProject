import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from weather_context import feature_row, load_context, weather_pm_forecast


class WeatherContextTests(unittest.TestCase):
    def fixture(self):
        dates = pd.date_range("2025-01-01", periods=100)
        t = np.arange(100)
        weather = pd.DataFrame({"temp_mean_c": 8 + np.sin(t / 3) * 6,
                                "precipitation_mm": t % 4,
                                "wind_max_ms": 1 + t % 7}, index=dates)
        prior = weather.copy()
        prior.index = prior.index - pd.DateOffset(years=1)
        history = pd.concat([prior, weather])
        pm = pd.Series(30 - weather.temp_mean_c.values - 2 * weather.precipitation_mm.values, index=dates)
        return pm, history

    def test_weather_changes_prediction_and_future_observations_are_ignored(self):
        pm, history = self.fixture()
        train = pm.iloc[:60]
        issue = train.index[-1]
        future = history.loc[[issue + pd.Timedelta(days=1)]].copy()
        first, diag = weather_pm_forecast(train, history, future, issue, 1)
        rainy = future.copy()
        rainy.precipitation_mm += 10
        second, _ = weather_pm_forecast(train, history, rainy, issue, 1)
        self.assertNotAlmostEqual(first.weather_pm_prediction.iloc[0], second.weather_pm_prediction.iloc[0])
        altered = history.copy()
        altered.loc[altered.index > issue, "temp_mean_c"] = 9999
        third, _ = weather_pm_forecast(train, altered, future, issue, 1)
        np.testing.assert_allclose(first.weather_pm_prediction, third.weather_pm_prediction)
        self.assertTrue(diag.set_index("feature").loc["last_year_temp_c", "active"])

    def test_heating_and_previous_year_features(self):
        pm, history = self.fixture()
        date = pm.index[20]
        row = pd.Series({"temp_mean_c": 5., "precipitation_mm": 1.})
        features = feature_row(pm.iloc[:20], date, row, history, 8.)
        self.assertEqual(features[7], 1.)
        self.assertEqual(features[8], 13.)
        self.assertEqual(features[9], history.loc[date - pd.DateOffset(years=1), "temp_mean_c"])

    def test_incomplete_weather_bridge_rejected(self):
        pm, history = self.fixture()
        with self.assertRaisesRegex(ValueError, "разрыв"):
            weather_pm_forecast(pm.iloc[:60], history, history.iloc[:1], pm.index[62], 1)

    def test_future_snapshot_not_used_for_historical_issue(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "data" / "weather_forecasts").mkdir(parents=True)
            pd.DataFrame({"date": ["2026-01-01"], "temp_mean_c": [0.]}).to_csv(base / "data" / "almaty_weather_year.csv", index=False)
            (base / "data" / "weather_forecasts" / "future.json").write_text(json.dumps({"fetched_at": "2026-01-03T12:00:00+05:00"}), encoding="utf-8")
            _, forecast, path = load_context(base, pd.Timestamp("2026-01-02"))
            self.assertIsNone(forecast)
            self.assertIsNone(path)


if __name__ == "__main__":
    unittest.main()
