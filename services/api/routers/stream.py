from __future__ import annotations

import io
import json
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from PIL import Image
from starlette.concurrency import run_in_threadpool

from ..deps import registry

router = APIRouter(tags=["stream"])


@router.websocket("/predict")
async def ws_live_predict(ws: WebSocket) -> None:
    """WebSocket suy luận webcam thời gian thực có backpressure + làm mượt EMA."""
    await ws.accept()
    try:
        init_msg = await ws.receive_text()
        cfg = json.loads(init_msg)
        bundle = cfg.get("bundle", "cub200_demo")
        task = int(cfg.get("task", 10))
        variant = cfg.get("variant", "proposed")
        ema_alpha = float(cfg.get("ema_alpha", 0.35))
        predictor = registry.get(bundle, task, variant)
    except Exception as exc:
        await ws.send_json({"error": f"Cấu hình khởi tạo không hợp lệ: {exc}"})
        await ws.close()
        return

    ema_dist = None
    frame_id = 0
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "text" in msg and msg["text"]:
                # Cho phép đổi cấu hình nóng (task/variant) ngay khi đang mở webcam
                cfg = json.loads(msg["text"])
                bundle = cfg.get("bundle", bundle)
                task = int(cfg.get("task", task))
                variant = cfg.get("variant", variant)
                predictor = registry.get(bundle, task, variant)
                ema_dist = None
                continue

            raw_bytes = msg.get("bytes")
            if not raw_bytes:
                continue

            t0 = time.perf_counter()

            def _infer_bytes(b: bytes):
                im = Image.open(io.BytesIO(b)).convert("RGB")
                return predictor.distances([im])[0]

            d_cur = await run_in_threadpool(_infer_bytes, raw_bytes)
            if ema_dist is None or ema_dist.shape != d_cur.shape:
                ema_dist = d_cur
            else:
                ema_dist = (1.0 - ema_alpha) * ema_dist + ema_alpha * d_cur

            dt = (time.perf_counter() - t0) * 1000.0
            formatted = predictor.format_distances_row(ema_dist, topk=5, latency_ms=dt)
            formatted["frame_id"] = frame_id
            await ws.send_json(formatted)
            frame_id += 1
    except WebSocketDisconnect:
        pass

