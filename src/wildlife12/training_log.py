import os
import time


PROGRESS_PREFIX = "@@PROGRESS@@"


def duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def format_progress(phase, step, total, elapsed, metrics="", unit="batch"):
    fraction = step / total
    filled = int(12 * fraction)
    bar = "#" * filled + "-" * (12 - filled)
    eta = elapsed / step * (total - step)
    line = (f"{phase:<10} [{bar}] {step:>4}/{total} {unit} ({fraction:>4.0%})"
            f" | {duration(elapsed)} < {duration(eta)}")
    return f"{line} | {metrics}" if metrics else line


def log_message(path, message, progress=False):
    """File luôn là text; notebook nhận dòng tiến độ riêng để cập nhật tại chỗ."""
    line = f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {message}"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if progress and os.environ.get("WILDLIFE12_NOTEBOOK") == "1":
        print(PROGRESS_PREFIX + message, flush=True)
    else:
        print(line, flush=True)
