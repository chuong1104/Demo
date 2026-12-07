import argparse
import csv
import json
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageOps

from wildlife12.data import make_transform, read_manifest, stage_images, summary, task_rows
from wildlife12.gaussian import GaussianClassifier
from wildlife12.model import Representation
from wildlife12.storage import sha256, write_json
from wildlife12.train import AccessLog, make_loader, train_task0


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["class_ids"] != [0, 1, 2] or state["task_id"] != 0:
        raise ValueError("CLI hiện chỉ hỗ trợ checkpoint Task 0")
    model = Representation().to(device)
    model.load_state_dict(state["model_state"])
    model.eval()
    config = state["config"]
    classifier = GaussianClassifier(state["stats"], config["gamma"], config["covariance_jitter"], device)
    return state, model, classifier


def evaluate(checkpoint, data_root, output_dir):
    checkpoint = Path(checkpoint)
    marker = json.loads((checkpoint.parent / "COMPLETE.json").read_text(encoding="utf-8"))
    if marker["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("Checkpoint không khớp COMPLETE.json")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise ValueError("Đã có kết quả test; chọn thư mục đánh giá mới nếu cần chạy lại")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state, model, classifier = load_model(checkpoint, device)
    config = state["config"]
    manifest = Path(data_root) / config["manifest"]
    if sha256(manifest) != state["split_hash"]:
        raise ValueError("Split test khác split đã train")
    rows = task_rows(read_manifest(manifest), "test")
    stage = output / "staged_test"
    stage_images(rows, data_root, stage, verify_images=config.get("verify_images", False))
    loader = make_loader(rows, stage, "test", config)
    access = AccessLog()
    confusion = torch.zeros(3, 3, dtype=torch.long)
    rejected = 0
    with open(output / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "true_id", "predicted_id", "distance", "needs_verification"])
        with torch.no_grad():
            for images, labels, ids in loader:
                access("test", labels, ids)
                _, z = model(images.to(device))
                distance, pred = classifier.distances(z).min(1)
                for sample_id, target, p, d in zip(ids, labels.tolist(), pred.tolist(), distance.tolist()):
                    reject = d > state["unknown_threshold"]
                    confusion[target, p] += 1
                    rejected += int(reject)
                    writer.writerow([sample_id, target, p, d, reject])
    metrics = {"accuracy": float(confusion.diag().sum() / confusion.sum()),
               "per_class_accuracy": {name: float(confusion[i, i] / confusion[i].sum())
                                      for i, name in enumerate(state["class_names"])},
               "false_rejection_rate": rejected / int(confusion.sum()),
               "num_test": int(confusion.sum()), "method": state["method"],
               "checkpoint_sha256": sha256(checkpoint)}
    with open(output / "confusion.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred", *state["class_names"]])
        for name, values in zip(state["class_names"], confusion.tolist()):
            writer.writerow([name, *values])
    write_json(output / "metrics.json", metrics)
    write_json(output / "data_access.json", access.report())
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Wildlife12 Task 0 trên Colab")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Kiểm tra schema, nhóm và hash trong manifest")
    audit.add_argument("--manifest", required=True)
    check = commands.add_parser("check-images", help="Kiểm tra SHA/giải mã ảnh train/validation T0, sửa cache lỗi")
    check.add_argument("--config", default="configs/task0.yaml")
    train = commands.add_parser("train", help="Train Task 0, chưa mở ảnh test")
    train.add_argument("--config", default="configs/task0.yaml")
    train.add_argument("--resume")
    train.add_argument("--smoke", action="store_true")
    for option in ["data-root", "output-dir", "persist-dir", "stage-dir"]:
        train.add_argument("--" + option)
    train.add_argument("--batch-size", type=int)
    test = commands.add_parser("evaluate", help="Chấm test sau khi đã khóa checkpoint")
    test.add_argument("--checkpoint", required=True)
    test.add_argument("--data-root", required=True)
    test.add_argument("--output-dir", required=True)
    predict = commands.add_parser("predict", help="Nhận diện một ảnh, trả top-3 khoảng cách")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--image", required=True)
    predict.add_argument("--unknown", action="store_true")
    video = commands.add_parser("video", help="MegaDetector + Task 0: xuất video có khung và nhãn loài")
    video.add_argument("--checkpoint", required=True)
    video.add_argument("--input", required=True)
    video.add_argument("--output-dir", required=True)
    video.add_argument("--detector", default="MDV5A")
    video.add_argument("--threshold", type=float, default=0.2)
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(summary(read_manifest(args.manifest)), ensure_ascii=False, indent=2))
    elif args.command == "check-images":
        with open(args.config, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        rows = read_manifest(Path(config["data_root"]) / config["manifest"])
        selected = task_rows(rows, "train") + task_rows(rows, "validation")
        stage_images(selected, config["data_root"], config["stage_dir"],
                     progress=lambda message: print(message, flush=True), verify_images=True)
        print(f"Đã kiểm tra {len(selected)} ảnh train/validation Task 0.")
    elif args.command == "train":
        with open(args.config, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        for key in ["data_root", "output_dir", "persist_dir", "stage_dir", "batch_size"]:
            value = getattr(args, key)
            if value is not None:
                config[key] = value
        train_task0(config, args.resume, args.smoke)
    elif args.command == "evaluate":
        evaluate(args.checkpoint, args.data_root, args.output_dir)
    elif args.command == "video":
        from wildlife12.video import predict_video
        predict_video(args.checkpoint, args.input, args.output_dir, args.detector, args.threshold)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state, model, classifier = load_model(args.checkpoint, device)
        with Image.open(args.image) as image:
            image = make_transform()(ImageOps.exif_transpose(image).convert("RGB"))
        with torch.no_grad():
            _, z = model(image.unsqueeze(0).to(device))
            values, indices = classifier.distances(z)[0].sort()
        result = {"top3": [{"class_id": i, "label": state["class_names"][i], "distance": d}
                           for i, d in zip(indices.tolist(), values.tolist())],
                  "needs_verification": args.unknown and values[0].item() > state["unknown_threshold"],
                  "note": "Khoảng cách nhỏ hơn là gần hơn; không phải xác suất"}
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
