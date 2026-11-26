import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from archive_storage import save_observations
from weather_context import parse_weather


class ArchiveTests(unittest.TestCase):
    def test_partial_collection_preserves_history_and_complete_days(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            old = pd.DataFrame(
                {
                    "date": ["2026-10-01", "2026-10-02"],
                    "hours": [24, 24],
                    "pm": [11.0, 16.0],
                }
            )
            save_observations(old, path, ["date"])
            partial = pd.DataFrame(
                {
                    "date": ["2026-10-02", "2026-10-03"],
                    "hours": [4, 24],
                    "pm": [9.0, 13.0],
                }
            )
            for _ in range(2):
                result = save_observations(partial, path, ["date"])
            self.assertEqual(result.pm.tolist(), [11.0, 16.0, 13.0])

    def test_failed_write_leaves_original_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weather.csv"
            frame = pd.DataFrame({"date": ["2026-10-01"], "rain": [1.0]})
            save_observations(frame, path, ["date"])
            original = path.read_bytes()
            with patch.object(
                pd.DataFrame, "to_csv", side_effect=OSError("Запись прервана")
            ), self.assertRaises(OSError):
                save_observations(frame, path, ["date"])
            self.assertEqual(original, path.read_bytes())
            self.assertEqual(list(path.parent.glob("*.aqtmp")), [])

    def test_importing_collectors_does_not_open_browser(self):
        from importlib import import_module, reload

        from main import COLLECTORS

        with patch(
            "selenium.webdriver.Firefox",
            side_effect=AssertionError("Браузер открыт при импорте"),
        ):
            for name in [*COLLECTORS.values(), "airdata_parser"]:
                reload(import_module(name))

    def test_api_rejects_missing_fields_and_infinite_rain(self):
        with self.assertRaises(ValueError):
            parse_weather({"daily": {}})
        with self.assertRaises(ValueError):
            parse_weather(
                {
                    "daily": {
                        "time": ["2026-11-01"],
                        "temperature_2m_mean": [5.0],
                        "precipitation_sum": [float("inf")],
                        "wind_speed_10m_max": [4.0],
                    }
                }
            )
