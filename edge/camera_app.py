from __future__ import annotations

"""Ứng dụng Camera AI ở thiết bị biên (Jetson Orin / Raspberry Pi 5 / Mini PC + IPC RTSP).
Đọc trực tiếp Model Bundle (ONNX + Mahalanobis R_inv tính sẵn), làm mượt EMA theo thời gian,
phát hiện đối tượng lạ (Unknown) và gửi sự kiện về Cloud API / MQTT.
"""

import argparse
import json
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efcil.bundle.runtime import Predictor  # noqa: E402


def post_event_webhook(api_url: str, payload: dict) -> None:
    try:
        req = urllib.request.Request(
            f"{api_url.rstrip('/')}/api/cameras/events",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=2.0).read()
    except Exception as exc:
        print(f"[Edge Warn] Không gửi được sự kiện về server: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="EFCIL Edge Camera AI Runner")
    parser.add_argument("--bundle-dir", type=str, required=True, help="Đường dẫn tới thư mục bundle task_XX")
    parser.add_argument("--source", type=str, default="0", help="0 (USB cam), đường dẫn video, hoặc rtsp://...")
    parser.add_argument("--runtime", choices=["auto", "onnx", "torch", "mock"], default="auto")
    parser.add_argument("--camera-id", type=str, default="cam-edge-local")
    parser.add_argument("--api-url", type=str, default="", help="URL FastAPI trung tâm để báo sự kiện (tùy chọn)")
    parser.add_argument("--ema-alpha", type=float, default=0.3)
    parser.add_argument("--interval-sec", type=float, default=0.5)
    args = parser.parse_args()

    import cv2

    predictor = Predictor(args.bundle_dir, runtime=args.runtime, variant="proposed")
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn hình ảnh camera: {args.source}")

    print(f"[Edge AI] Đã nạp bundle {args.bundle_dir} (runtime={predictor.runtime.name}) | Nguồn={args.source}")
    ema_d = None
    last_infer = 0.0

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            if now - last_infer < args.interval_sec:
                continue
            last_infer = now

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            t0 = time.perf_counter()
            d_cur = predictor.distances([frame_rgb])[0]
            ema_d = d_cur if ema_d is None else (1.0 - args.ema_alpha) * ema_d + args.ema_alpha * d_cur
            res = predictor.format_distances_row(ema_d, topk=3, latency_ms=(time.perf_counter() - t0) * 1000)

            status_tag = "UNKNOWN" if res["is_unknown"] else "KNOWN"
            print(
                f"[{status_tag}] {res['top1']['name']} | D={res['top1']['distance']:.4f} | "
                f"{res['latency_ms']:.1f} ms"
            )

            if args.api_url:
                post_event_webhook(
                    args.api_url,
                    {
                        "event_id": f"evt-{uuid.uuid4().hex[:8]}",
                        "camera_id": args.camera_id,
                        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                        "top1_name": res["top1"]["name"],
                        "class_id": res["top1"]["class_id"],
                        "distance": res["top1"]["distance"],
                        "is_unknown": res["is_unknown"],
                    },
                )
    except KeyboardInterrupt:
        print("\n[Edge AI] Đã dừng ứng dụng camera.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()

