from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ClassScore(BaseModel):
    class_id: int
    name: str
    learned_at_task: int
    distance: float = Field(..., description="Khoảng cách Mahalanobis chuẩn hóa (nhỏ hơn = khớp hơn)")


class BundleInfo(BaseModel):
    name: str
    dataset: str
    num_tasks: int
    available_tasks: list[int]
    variants: list[str]
    is_simulated: bool = False
    has_onnx: bool = False
    has_pt: bool = False
    git_commit: str = "unknown"


class ImagePredictionResponse(BaseModel):
    bundle: str
    task: int
    variant: str
    runtime: str
    top1: ClassScore
    topk: list[ClassScore]
    is_unknown: bool = False
    threshold: float = 2.0
    latency_ms: float


class CompareCell(BaseModel):
    task: int
    variant: str
    top1: ClassScore
    correct: bool | None = None


class CompareMatrixResponse(BaseModel):
    bundle: str
    true_class_id: int | None = None
    tasks: list[int]
    variants: list[str]
    cells: list[CompareCell]
    latency_ms: float


class FramePrediction(BaseModel):
    frame_index: int
    timestamp_sec: float
    top1: ClassScore
    topk: list[ClassScore]


class VideoJobResponse(BaseModel):
    job_id: str
    status: str  # queued | processing | done | failed
    progress: float = 0.0
    fps_video: float | None = None
    sampled_frames: int = 0
    aggregated_top1: ClassScore | None = None
    frames: list[FramePrediction] = Field(default_factory=list)
    error: str | None = None


class CameraDevice(BaseModel):
    camera_id: str
    name: str
    source: str
    location: str = "Edge Node"
    bundle: str
    task: int
    runtime: str = "onnx"
    status: str = "online"
    last_seen: str


class CameraEvent(BaseModel):
    event_id: str
    camera_id: str
    timestamp: str
    top1_name: str
    class_id: int
    distance: float
    is_unknown: bool
    assigned_new_label: str | None = None


class AssignUnknownRequest(BaseModel):
    new_class_name: str


class HealthResponse(BaseModel):
    status: str
    default_runtime: str
    device: str
    bundle_root: str
    run_root: str
    available_bundles: list[str]
    extra: dict[str, Any] = Field(default_factory=dict)

