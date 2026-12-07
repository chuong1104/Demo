import os
import sys
import time


PROGRESS_PREFIX = "@@PROGRESS@@"
STATUS_PREFIX = "@@STATUS@@"
_progress_width = 0


def duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def format_progress(phase, step, total, elapsed, metrics="", unit="batch"):
    fraction = step / total
    filled = int(12 * fraction)
    bar = "#" * filled + "-" * (12 - filled)
    eta = duration(elapsed / step * (total - step)) if step else "--:--"
    line = (f"{phase:<10} [{bar}] {step:>4}/{total} {unit} ({fraction:>4.0%})"
            f" | {duration(elapsed)} < {eta}")
    return f"{line} | {metrics}" if metrics else line


def log_message(path, message, progress=False, *, detail=False, status=False):
    """File luôn là text; notebook nhận dòng tiến độ riêng để cập nhật tại chỗ."""
    line = f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {message}"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if detail:
        return
    if os.environ.get("WILDLIFE12_NOTEBOOK") == "1":
        prefix = PROGRESS_PREFIX if progress else STATUS_PREFIX if status else ""
        print(prefix + message, flush=True)
    elif sys.stdout.isatty():
        global _progress_width
        if progress or status:
            print("\r" + message.ljust(_progress_width), end="", flush=True)
            _progress_width = len(message)
        else:
            if _progress_width:
                print(flush=True)
                _progress_width = 0
            print(message, flush=True)
    else:
        print(message, flush=True)
