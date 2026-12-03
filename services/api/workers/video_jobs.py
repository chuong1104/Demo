from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np


class VideoJobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create(self) -> str:
        jid = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[jid] = {
                "job_id": jid,
                "status": "queued",
                "progress": 0.0,
                "fps_video": None,
                "sampled_frames": 0,
                "aggregated_top1": None,
                "frames": [],
                "error": None,
            }
        return jid

    def update(self, jid: str, **kwargs: Any) -> None:
        with self._lock:
            if jid in self._jobs:
                self._jobs[jid].update(kwargs)

    def get(self, jid: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(jid)
            return dict(j) if j is not None else None


job_store = VideoJobStore()


def process_video_file(
    job_id: str,
    video_path: Path,
    predictor,
    fps_sample: float = 1.0,
    max_frames: int = 120,
    batch_size: int = 32,
    topk: int = 5,
) -> None:
    try:
        import cv2
    except ImportError:
        job_store.update(
            job_id,
            status="failed",
            error="Chưa cài đặt opencv-python-headless trong môi trường Python. Hãy chạy: pip install -r requirements/serve.txt",
        )
        return

    try:
        job_store.update(job_id, status="processing", progress=0.05)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError("Không mở được file video đầu vào.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0 or np.isnan(fps):
            fps = 25.0
        step = max(1, int(round(fps / max(0.2, fps_sample))))

        frames_rgb: list[np.ndarray] = []
        stamps: list[float] = []
        raw_idx = 0
        while len(frames_rgb) < max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if raw_idx % step == 0:
                frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                stamps.append(round(raw_idx / fps, 2))
            raw_idx += 1
        cap.release()

        if not frames_rgb:
            raise RuntimeError("Video không có frame hợp lệ.")

        D_chunks: list[np.ndarray] = []
        n = len(frames_rgb)
        for k in range(0, n, batch_size):
            D_chunks.append(predictor.distances(frames_rgb[k : k + batch_size]))
            job_store.update(job_id, progress=round(0.1 + 0.8 * min(1.0, (k + batch_size) / n), 3))

        D_all = np.concatenate(D_chunks, axis=0)  # [F, C]
        frame_items = []
        for fi, (ts, d_row) in enumerate(zip(stamps, D_all)):
            fmt = predictor.format_distances_row(d_row, topk=topk)
            frame_items.append(
                {
                    "frame_index": fi,
                    "timestamp_sec": ts,
                    "top1": fmt["top1"],
                    "topk": fmt["topk"],
                }
            )

        # [Mở rộng demo] Tổng hợp mức toàn video bằng median khoảng cách Mahalanobis qua các frame
        median_d = np.median(D_all, axis=0)
        agg = predictor.format_distances_row(median_d, topk=1)["top1"]

        job_store.update(
            job_id,
            status="done",
            progress=1.0,
            fps_video=round(fps, 2),
            sampled_frames=n,
            aggregated_top1=agg,
            frames=frame_items,
        )
    except Exception as exc:
        job_store.update(job_id, status="failed", error=str(exc))
    finally:
        try:
            if video_path.exists():
                video_path.unlink()
        except Exception:
            pass

