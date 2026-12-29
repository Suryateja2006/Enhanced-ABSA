from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.model_registry import load_benchmarks
from src.results import save_result


class SavedBenchmarkTest(TestCase):
    def test_latest_saved_evaluation_is_visible_without_losing_previous_runs(self):
        with TemporaryDirectory() as directory:
            report_dir = Path(directory)
            save_result(report_dir, "benchmarks_specialists.json", {
                "laptop_3way": {"overall": {"accuracy": 0.1, "macro_f1": 0.1}},
            })
            metrics = {
                "accuracy": 0.2, "macro_f1": 0.3, "loss": 0.5, "num_targets": 10,
                "report": {"neutral": {"recall": 0.3, "support": 6}},
                "timestamp": "2026-12-29T08:00:00+00:00",
            }
            save_result(report_dir, "evaluation_laptop_3way.json", metrics)
            latest = dict(metrics, accuracy=0.4, timestamp="2026-12-29T09:00:00+00:00")
            archive = save_result(report_dir, "evaluation_laptop_3way.json", latest)

            with patch("src.model_registry.REPORTS_DIR", report_dir):
                saved = load_benchmarks()["laptop_3way"]
            self.assertEqual(saved["overall"]["accuracy"], latest["accuracy"])
            self.assertEqual(saved["timestamp"], latest["timestamp"])
            self.assertIn(metrics["timestamp"], archive.read_text(encoding="utf-8"))
