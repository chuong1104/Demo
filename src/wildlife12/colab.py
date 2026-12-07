import os
from pathlib import Path
import subprocess
import sys


def run_cli(*args):
    """Chạy CLI và cập nhật log trực tiếp trong notebook đang mở."""
    from IPython.display import display

    project = Path(__file__).resolve().parents[2]
    source = str(project / "src")
    env = {**os.environ, "WILDLIFE12_NOTEBOOK": "1"}
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    progress_display = None
    progress_prefix = "@@PROGRESS@@"
    command = [sys.executable, "-u", "-m", "wildlife12.cli", *map(str, args)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1,
                          cwd=project, env=env) as process:
        try:
            for line in process.stdout:
                if line.startswith(progress_prefix):
                    content = {"text/plain": line[len(progress_prefix):].rstrip()}
                    if progress_display is None:
                        progress_display = display(content, raw=True, display_id=True)
                    else:
                        progress_display.update(content, raw=True)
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
