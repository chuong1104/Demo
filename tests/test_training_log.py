import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wildlife12.training_log import PROGRESS_PREFIX, duration, format_progress, log_message


class TrainingLogTests(unittest.TestCase):
    def test_notebook_progress_is_streamed_but_file_stays_plain(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "training.log"
            stdout = io.StringIO()
            with patch.dict(os.environ, {"WILDLIFE12_NOTEBOOK": "1"}), contextlib.redirect_stdout(stdout):
                log_message(path, "Train 1/4", progress=True)
                log_message(path, "Epoch saved")
            lines = stdout.getvalue().splitlines()
            self.assertEqual(lines[0], PROGRESS_PREFIX + "Train 1/4")
            self.assertIn("Epoch saved", lines[1])
            saved = path.read_text(encoding="utf-8")
            self.assertNotIn(PROGRESS_PREFIX, saved)
            self.assertIn("Train 1/4", saved)
            self.assertIn("Epoch saved", saved)

    def test_cli_progress_remains_readable_without_notebook(self):
        with tempfile.TemporaryDirectory() as folder:
            stdout = io.StringIO()
            with patch.dict(os.environ, {"WILDLIFE12_NOTEBOOK": "0"}), contextlib.redirect_stdout(stdout):
                log_message(Path(folder) / "training.log", "Train 1/4", progress=True)
            self.assertNotIn(PROGRESS_PREFIX, stdout.getvalue())
            self.assertIn("Train 1/4", stdout.getvalue())

    def test_completed_phase_has_zero_eta(self):
        line = format_progress("Train", 4, 4, 125, "acc 75.00%")
        self.assertIn("100%", line)
        self.assertIn("02:05 < 00:00", line)
        self.assertIn("acc 75.00%", line)
        self.assertEqual(duration(3661), "01:01:01")


if __name__ == "__main__":
    unittest.main()
