"""MegaDetector animal crops followed by the Task 0 Gaussian classifier."""

import csv
import math
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image

from wildlife12.training_log import format_progress


def animal_crops(image, result, threshold):
    """Convert MD's normalized xywh boxes to clipped PIL crops (animal category 1)."""
    if result.get("failure"):
        raise RuntimeError(f"MegaDetector: {result['failure']}")
    crops = []
    width, height = image.size
    for detection in result.get("detections", []):
        confidence = float(detection["conf"])
        if str(detection["category"]) != "1" or not math.isfinite(confidence) or confidence < threshold:
            continue
        x, y, w, h = map(float, detection["bbox"])
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            continue
        left, top = max(0, math.floor(x * width)), max(0, math.floor(y * height))
        right, bottom = min(width, math.ceil((x + w) * width)), min(height, math.ceil((y + h) * height))
        if right <= left or bottom <= top:
            continue
        box = (left, top, right, bottom)
        crops.append((box, confidence, image.crop(box)))
    return crops


def label_prediction(class_names, class_index, distance, unknown_threshold):
    if not math.isfinite(distance):
        raise ValueError("Khoảng cách phân loại chứa NaN/Inf")
    candidate = class_names[class_index]
    needs_verification = distance > unknown_threshold
    label = f"can xac minh ({candidate}?)" if needs_verification else candidate
    return label, candidate, needs_verification


def render_video(input_video, output_dir, detect, classify, threshold=0.2, progress=print):
    """Stream frames; callbacks allow testing without model weights. Returns the H.264 MP4."""
    import cv2

    if not 0 <= threshold <= 1:
        raise ValueError("Ngưỡng MegaDetector phải nằm trong [0, 1]")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Cần ffmpeg để xuất MP4 H.264 xem được trong Colab")
    input_video, output_dir = Path(input_video), Path(output_dir)
    if not input_video.is_file():
        raise FileNotFoundError(input_video)
    # Mỗi lần demo dùng thư mục mới, giữ nguyên video/kết quả lần trước.
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_video = output_dir / "annotated_raw.mp4"
    output_video = output_dir / "annotated.mp4"
    capture = cv2.VideoCapture(str(input_video))
    writer = None
    frames = 0
    detections_count = 0
    begin = time.perf_counter()
    try:
        if not capture.isOpened():
            raise ValueError(f"Không mở được video: {input_video}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video không có FPS hợp lệ; hãy chuyển sang MP4 trước")
        reported_total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(reported_total) if math.isfinite(reported_total) and reported_total > 0 else 0
        with (output_dir / "detections.csv").open("w", encoding="utf-8", newline="") as f:
            fields = ["frame", "seconds", "left", "top", "right", "bottom", "detector_confidence",
                      "label", "candidate", "distance", "needs_verification"]
            log = csv.DictWriter(f, fieldnames=fields)
            log.writeheader()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                height, width = frame.shape[:2]
                if writer is None:
                    frame_size = (width, height)
                    # H.264 yuv420p cần kích thước chẵn; pad thay vì cắt mất pixel.
                    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (width + width % 2, height + height % 2))
                    if not writer.isOpened():
                        raise RuntimeError("Không tạo được VideoWriter MP4")
                elif frame_size != (width, height):
                    raise ValueError("Kích thước frame thay đổi giữa video")
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                try:
                    crops = animal_crops(image, detect(image), threshold)
                    predictions = classify([crop for _, _, crop in crops]) if crops else []
                    if len(predictions) != len(crops):
                        raise RuntimeError("Số dự đoán không khớp số vùng con vật")
                except Exception as exc:
                    raise RuntimeError(f"Lỗi tại frame {frames} ({frames / fps:.2f}s): {exc}") from exc
                # Chạy detection mới ở mỗi frame, không giữ khung cũ khi con vật di chuyển.
                for (box, confidence, _), prediction in zip(crops, predictions):
                    label, candidate, distance, rejected = prediction
                    left, top, right, bottom = box
                    color = (0, 165, 255) if rejected else (0, 210, 0)
                    cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
                    text = f"{label} | det {confidence:.2f} | d {distance:.3f}"
                    # Viền chữ đen giúp đọc trên nền sáng và tối.
                    location = (left, max(18, top - 8))
                    cv2.putText(frame, text, location, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, text, location, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                color, 1, cv2.LINE_AA)
                    log.writerow(dict(zip(fields, [frames, frames / fps, *box, confidence,
                                                    label, candidate, distance, rejected])))
                detections_count += len(crops)
                if width % 2 or height % 2:
                    frame = cv2.copyMakeBorder(frame, 0, height % 2, 0, width % 2,
                                               cv2.BORDER_CONSTANT, value=(0, 0, 0))
                writer.write(frame)
                frames += 1
                if progress and (frames == 1 or frames % 30 == 0):
                    if total >= frames:
                        progress(format_progress("Video", frames, total, time.perf_counter() - begin,
                                                 f"{detections_count} vùng con vật", unit="frame"))
                    else:
                        progress(f"Video: {frames} frame | {detections_count} vùng con vật")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if frames == 0:
        raise ValueError(f"Video không có frame đọc được: {input_video}")
    if total > frames + 1:
        raise RuntimeError(f"Video dừng đọc sớm: {frames}/{total} frame; kiểm tra file đầu vào")
    # Lấy hình đã vẽ và âm thanh gốc (nếu có); xuất CFR theo FPS đã đọc.
    if progress:
        progress("Đang mã hóa video H.264…")
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                    "-i", str(raw_video), "-i", str(input_video),
                    "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "fast",
                    "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-movflags", "+faststart", "-t", f"{frames / fps:.9f}", str(output_video)], check=True)
    raw_video.unlink()
    if progress:
        progress(f"Hoàn tất: {frames} frame | {detections_count} vùng con vật | {output_video}")
    return output_video


def predict_video(checkpoint, input_video, output_dir, detector_model="MDV5A", threshold=0.2, progress=print):
    import torch

    from wildlife12.cli import load_model
    from wildlife12.data import make_transform

    try:
        from megadetector.detection import run_detector
    except ImportError as exc:
        raise RuntimeError("Cài thư viện demo: pip install -r requirements-video.txt") from exc
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if progress:
        progress(f"Nạp checkpoint Task 0: {checkpoint}")
    state, model, classifier = load_model(checkpoint, device)
    if state.get("method") == "ce_smoke":
        raise ValueError("Demo cần checkpoint train Task 0 hoàn tất; không dùng checkpoint smoke")
    unknown_threshold = float(state["unknown_threshold"])
    if not math.isfinite(unknown_threshold) or unknown_threshold < 0:
        raise ValueError("Ngưỡng validation không hợp lệ trong checkpoint")
    transform = make_transform()
    if progress:
        progress(f"Nạp MegaDetector {detector_model} trên {device}; lần đầu có thể cần tải weights…")
    detector = run_detector.load_detector(detector_model, force_cpu=device.type == "cpu")

    def detect(image):
        return detector.generate_detections_one_image(image, detection_threshold=threshold)

    @torch.inference_mode()
    def classify(crops):
        predictions = []
        # Giới hạn batch crop để video đông con vật không làm đầy VRAM.
        for start in range(0, len(crops), 32):
            images = torch.stack([transform(crop) for crop in crops[start:start + 32]]).to(device)
            _, z = model(images)
            distances, indices = classifier.distances(z).min(1)
            for distance, index in zip(distances.tolist(), indices.tolist()):
                label, candidate, rejected = label_prediction(
                    state["class_names"], index, distance, unknown_threshold)
                predictions.append((label, candidate, distance, rejected))
        return predictions

    return render_video(input_video, output_dir, detect, classify, threshold, progress)
