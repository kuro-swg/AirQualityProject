"""Проверки временных границ и отсутствия утечки будущих значений."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting import backtest, load_series, predict, run_forecast


class ForecastTests(unittest.TestCase):
    def test_future_changes_do_not_change_earlier_predictions(self):
        dates = pd.date_range("2025-01-01", periods=130)
        series = pd.Series(np.arange(130) % 9, index=dates, dtype=float)
        altered = series.copy()
        altered.iloc[110:] = 999
        original = backtest(series, ["ridge", "persistence"], 7, 90, 7)
        changed = backtest(altered, ["ridge", "persistence"], 7, 90, 7)
        mask = original.origin.lt(dates[110])
        np.testing.assert_allclose(original.loc[mask, "prediction"], changed.loc[mask, "prediction"])
        self.assertTrue((original.date - original.origin).dt.days.eq(original.lead_days).all())

    def test_direct_ridge_alignment_and_nonnegative_output(self):
        series = pd.Series(np.full(120, 2.), index=pd.date_range("2025-01-01", periods=120))
        for lead in [1, 7, 14]:
            self.assertAlmostEqual(predict(series, lead, "ridge"), 2., places=7)

    def test_historical_issue_excludes_future_and_partial_days(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "air.csv"
            frame = pd.DataFrame({"date": pd.date_range("2026-10-01", periods=12),
                                  "pm25_ug_m3": range(12), "hours": [11] + [24] * 11})
            frame.to_csv(path, index=False)
            result = load_series(path, "pm25_ug_m3", pd.Timestamp("2026-10-10"))
            self.assertEqual(len(result), 9)
            self.assertEqual(result.index.min(), pd.Timestamp("2026-10-02"))
            self.assertEqual(result.index.max(), pd.Timestamp("2026-10-10"))
            frame.drop(index=4).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Разрывы"):
                load_series(path, "pm25_ug_m3", pd.Timestamp("2026-10-12"))

    def test_invalid_horizon(self):
        for horizon in [0, 15]:
            with self.assertRaises(ValueError):
                run_forecast(horizon=horizon)


if __name__ == "__main__":
    unittest.main()
