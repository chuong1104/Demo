import contextlib
import io
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from wildlife12.colab import progress_content, run_cli
from wildlife12.training_log import PROGRESS_PREFIX, STATUS_PREFIX, duration, format_progress, log_message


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

    def test_initial_copy_progress_has_unknown_eta_and_html_bar(self):
        line = format_progress("Copy ảnh", 0, 4326, 2, "Đọc nguồn: image.jpg", unit="ảnh")
        phase, content = progress_content(line)
        self.assertEqual(phase, "Copy ảnh")
        self.assertIn("ETA --:--", content["text/html"])
        self.assertIn('value="0" max="4326"', content["text/html"])
        self.assertIn("image.jpg", content["text/html"])

    def test_details_stay_in_file_and_status_updates_are_streamed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "training.log"
            stdout = io.StringIO()
            with patch.dict(os.environ, {"WILDLIFE12_NOTEBOOK": "1"}), contextlib.redirect_stdout(stdout):
                log_message(path, "Full configuration", detail=True)
                log_message(path, "Saving", status=True)
            self.assertEqual(stdout.getvalue(), STATUS_PREFIX + "Saving\n")
            self.assertIn("Full configuration", path.read_text(encoding="utf-8"))
            self.assertNotIn(STATUS_PREFIX, path.read_text(encoding="utf-8"))

    def test_html_bar_shows_loss_and_escapes_metrics(self):
        phase, content = progress_content(format_progress("Train", 2, 4, 10, "loss 0.42 <script>"))
        self.assertEqual(phase, "Train")
        self.assertIn('<progress aria-label="Train" value="2" max="4"', content["text/html"])
        self.assertIn("loss 0.42 &lt;script&gt;", content["text/html"])
        self.assertNotIn("<script>", content["text/html"])

    def test_validation_does_not_overwrite_training_loss(self):
        from unittest.mock import MagicMock

        display = MagicMock()
        train = format_progress("Train", 1, 2, 1, "loss 1.20")
        train_done = format_progress("Train", 2, 2, 2, "loss 1.10")
        valid = format_progress("Valid", 1, 1, 1, "loss 1.05")
        process = MagicMock()
        process.stdout = io.StringIO("".join(PROGRESS_PREFIX + line + "\n" for line in [train, train_done, valid]))
        process.wait.return_value = 0
        popen = MagicMock()
        popen.return_value.__enter__.return_value = process
        with patch.dict("sys.modules", {"IPython.display": types.SimpleNamespace(display=display)}), \
                patch("wildlife12.colab.subprocess.Popen", popen):
            run_cli("train")
        self.assertEqual(display.call_count, 2)
        self.assertEqual(display.return_value.update.call_count, 1)
        self.assertIn("loss 1.10", display.return_value.update.call_args.args[0]["text/html"])
        self.assertIn("loss 1.05", display.call_args.args[0]["text/html"])

    def test_terminal_progress_updates_in_place(self):
        with tempfile.TemporaryDirectory() as folder:
            stdout = io.StringIO()
            with patch.dict(os.environ, {"WILDLIFE12_NOTEBOOK": "0"}), \
                    contextlib.redirect_stdout(stdout), patch.object(stdout, "isatty", return_value=True):
                path = Path(folder) / "training.log"
                log_message(path, "Train loss 1.10", progress=True)
                log_message(path, "Done")
            self.assertEqual(stdout.getvalue(), "\rTrain loss 1.10\nDone\n")
            self.assertNotIn("\r", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
