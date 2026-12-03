from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from ..deps import PredictorRegistry, get_registry
from ..schemas import AssignUnknownRequest, CameraDevice, CameraEvent

router = APIRouter(tags=["cameras"])

# Trạng thái mô phỏng quản trị thiết bị biên (Edge Fleet + OTA + Unknown Queue) cho lộ trình Camera AI
_CAMERAS: dict[str, CameraDevice] = {
    "cam-edge-01": CameraDevice(
        camera_id="cam-edge-01",
        name="Jetson Orin Nano – Khu bảo tồn A",
        source="rtsp://192.168.1.50:8554/bird_cam_01",
        location="Trạm quan trắc phía Bắc",
        bundle="cub200_demo",
        task=10,
        runtime="tensorrt-fp16",
        status="online",
        last_seen=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    ),
    "cam-edge-02": CameraDevice(
        camera_id="cam-edge-02",
        name="Raspberry Pi 5 + Hailo-8L – Khu B",
        source="/dev/video0",
        location="Hồ sinh thái trung tâm",
        bundle="cub200_demo",
        task=9,
        runtime="onnx-cpu",
        status="online",
        last_seen=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    ),
}

_EVENTS: list[CameraEvent] = [
    CameraEvent(
        event_id="evt-001",
        camera_id="cam-edge-01",
        timestamp="2026-12-03 21:40:12",
        top1_name="Black_footed_Albatross",
        class_id=12,
        distance=0.412,
        is_unknown=False,
    ),
    CameraEvent(
        event_id="evt-002",
        camera_id="cam-edge-02",
        timestamp="2026-12-03 21:42:05",
        top1_name="Unknown (Out-of-Distribution)",
        class_id=-1,
        distance=2.345,
        is_unknown=True,
    ),
]


@router.get("/cameras", response_model=list[CameraDevice])
def list_cameras() -> list[CameraDevice]:
    return list(_CAMERAS.values())


@router.post("/cameras/register", response_model=CameraDevice)
def register_camera(cam: CameraDevice) -> CameraDevice:
    _CAMERAS[cam.camera_id] = cam
    return cam


@router.get("/cameras/events", response_model=list[CameraEvent])
def list_camera_events() -> list[CameraEvent]:
    return list(reversed(_EVENTS[-50:]))


@router.post("/cameras/events", response_model=CameraEvent)
def push_camera_event(evt: CameraEvent) -> CameraEvent:
    _EVENTS.append(evt)
    if evt.camera_id in _CAMERAS:
        _CAMERAS[evt.camera_id].last_seen = evt.timestamp
    return evt


@router.post("/cameras/events/{event_id}/assign-label", response_model=CameraEvent)
def assign_label_for_unknown(event_id: str, req: AssignUnknownRequest) -> CameraEvent:
    """Gán nhãn cho mẫu Unknown để xếp hàng cho Task học tăng dần tiếp theo trên Cloud/Colab."""
    for evt in _EVENTS:
        if evt.event_id == event_id:
            evt.assigned_new_label = req.new_class_name.strip()
            return evt
    raise HTTPException(status_code=404, detail=f"Không tìm thấy sự kiện {event_id}")


@router.get("/cameras/ota/manifest")
def get_ota_manifest(
    bundle: str = "cub200_demo",
    task: int = 10,
    reg: PredictorRegistry = Depends(get_registry),
) -> dict[str, Any]:
    """Thiết bị Camera biên gọi định kỳ để kiểm tra bundle mới và đối chiếu SHA-256."""
    try:
        tdir = reg.resolve_task_dir(bundle, task)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    with open(tdir / "manifest.json", "r", encoding="utf-8") as f:
        return json.load(f)


@router.post("/cameras/{camera_id}/ota-push", response_model=CameraDevice)
def trigger_ota_update(
    camera_id: str,
    bundle: str,
    task: int,
    reg: PredictorRegistry = Depends(get_registry),
) -> CameraDevice:
    if camera_id not in _CAMERAS:
        raise HTTPException(status_code=404, detail="Không tìm thấy thiết bị camera")
    reg.resolve_task_dir(bundle, task)
    cam = _CAMERAS[camera_id]
    cam.bundle = bundle
    cam.task = task
    cam.last_seen = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return cam

