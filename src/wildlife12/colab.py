import os
import re
from html import escape
from pathlib import Path
import subprocess
import sys

from wildlife12.training_log import PROGRESS_PREFIX, STATUS_PREFIX


def progress_content(message):
    """Native notebook bar; keep text as a fallback for non-HTML viewers."""
    match = re.fullmatch(
        r"(.+?)\s+\[[#-]+\]\s+(\d+)/(\d+)\s+(.+?)\s+\(\s*\d+%\)"
        r" \| ([\d:]+) < ([\d:]+)(?: \| (.*))?", message)
    if not match:
        return message, {"text/plain": message}
    phase, step, total, unit, elapsed, eta, metrics = match.groups()
    color = "#16a34a" if phase == "Train" else "#2563eb"
    html = (
        '<div style="font:13px monospace;max-width:900px;margin:6px 0">'
        f'<div><b>{escape(phase)}</b> &nbsp; <b>{escape(metrics or "")}</b></div>'
        f'<progress aria-label="{escape(phase)}" value="{step}" max="{total}" '
        f'style="width:100%;height:14px;accent-color:{color}"></progress>'
        f'<div style="opacity:.65">{step}/{total} {escape(unit)} &nbsp; '
        f'{int(step) / int(total):.0%} &nbsp; {elapsed} · ETA {eta}</div></div>'
    )
    return phase, {"text/plain": message, "text/html": html}


def run_cli(*args):
    """Chạy CLI và cập nhật log trực tiếp trong notebook đang mở."""
    from IPython.display import display

    project = Path(__file__).resolve().parents[2]
    source = str(project / "src")
    env = {**os.environ, "WILDLIFE12_NOTEBOOK": "1"}
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    progress_display = None
    progress_phase = None
    command = [sys.executable, "-u", "-m", "wildlife12.cli", *map(str, args)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1,
                          cwd=project, env=env) as process:
        try:
            for line in process.stdout:
                if line.startswith((PROGRESS_PREFIX, STATUS_PREFIX)):
                    if line.startswith(PROGRESS_PREFIX):
                        phase, content = progress_content(line[len(PROGRESS_PREFIX):].rstrip())
                    else:
                        phase = "status"
                        content = {"text/plain": line[len(STATUS_PREFIX):].rstrip()}
                    if progress_display is None or phase != progress_phase:
                        progress_display = display(content, raw=True, display_id=True)
                    else:
                        progress_display.update(content, raw=True)
                    progress_phase = phase
                else:
                    progress_display = None
                    print(line, end="", flush=True)
            returncode = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
