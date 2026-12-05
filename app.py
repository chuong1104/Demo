"""Launch from notebooks/04_colab_phase1.ipynb; all compute runs inside Colab."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


def create_app(config_path="configs/quick_t4.yaml"):
    os.environ.setdefault("GRADIO_TEMP_DIR", "/content/phase1_gradio_temp")
    import gradio as gr
    import numpy as np
    from PIL import Image
    from efcil.phase1.plots import all_plots, empty
    from efcil.phase1.service import METHODS, RunManager, read_json, signature

    service = RunManager(config_path)

    def choices():
        if service.data is None:
            return []
        return [(f"{c}: {name.replace('_', ' ')}", str(c)) for c, name in service.data.names.items()
                if c not in service.learned]

    def snapshot():
        manifest = service.manifest
        status = {"state": service.status, "run_id": service.run_id,
                  "version": manifest["latest"] if manifest else 0,
                  "learned": service.learned,
                  "gpu": service.manifest["environment"]["gpu"] if manifest else None,
                  "historical_train_images_in_learner": 0}
        if manifest:
            status["protocol"] = manifest["protocol"]
            status["config"] = manifest["config"]
            status["draft"] = service.draft
            status["metrics"] = service.evaluations()[-1:] or "Chưa có dữ liệu"
            if manifest["latest"]:
                last = read_json(service.checkpoint()[0] / "details.json")
                status["transport_diagnostics"] = last["diagnostics"]
                status["memory"] = {"stats_bytes_per_method": last["stats_bytes"],
                                    "peak_vram_bytes": last["peak_vram"]}
        table = []
        if service.data:
            for cid, name in service.data.names.items():
                introduced = next((i + 1 for i, g in enumerate(manifest["tasks"]) if cid in g), None) if manifest else None
                table.append([cid, name, "cifar100" if cid < 100 else "custom",
                              "Learned" if cid in service.learned else "Pending" if cid in service.draft else "Unseen",
                              introduced, len(service.data.uploads.get(cid, []))])
        checkpoint_rows = []
        if manifest:
            for index in range(1, manifest["latest"] + 1):
                path, meta = service.checkpoint(index)
                checkpoint_rows.append([index, (path / "weights.pt").stat().st_size,
                                        meta["checksums"]["weights.pt"], "verified"])
        figures = all_plots(service) if manifest else [empty("Chưa có dữ liệu") for _ in range(15)]
        return [status, table, gr.update(choices=choices(), value=[str(c) for c in service.draft]),
                gr.update(choices=service.run_list()), "\n".join(service.logs), checkpoint_rows,
                gr.update(choices=service.run_list()),
                *figures]

    def refresh():
        with service.lock:
            return snapshot()

    def create(mode, tasks):
        service.create_run(mode, int(tasks))
        return refresh()

    def open_existing(run):
        service.open_run(run)
        return refresh()

    def set_draft(selected):
        service.set_draft(selected or [])
        return refresh()

    def custom(name):
        with service.lock:
            if not service.manifest or service.manifest["config"]["mode"] != "sandbox":
                raise gr.Error("Custom class chỉ dùng trong Sandbox")
            cid = service.data.custom_class(name, service.learned)
            service.draft.append(cid)
            service.save_draft()
        return refresh()

    def upload(cid, files):
        with service.lock:
            if not service.manifest or service.manifest["config"]["mode"] != "sandbox":
                raise gr.Error("Upload training chỉ dùng trong Sandbox")
            if int(cid) not in service.draft:
                raise gr.Error("ID lớp phải thuộc draft mới, với nhãn đã xác nhận")
            report = service.data.upload(int(cid), files, service.learned)
            service.save_draft()
            # Clean only Gradio-owned ingress copies, after copying validated RGB pixels to draft.
            temp_root = Path(os.environ.get("GRADIO_TEMP_DIR", "/content/phase1_gradio_temp")).resolve()
            for file in files or []:
                path = Path(file).resolve()
                if path.is_relative_to(temp_root):
                    path.unlink(missing_ok=True)
            previews = [Image.fromarray(a).resize((128, 128), Image.Resampling.NEAREST)
                        for a in service.data.uploads.get(int(cid), [])[:20]]
            return report, previews, None

    def train():
        errors = []
        def work():
            try:
                service.train_next_task()
            except Exception as exc:
                errors.append(str(exc))
        job = threading.Thread(target=work, daemon=True)
        job.start()
        while job.is_alive():
            yield "\n".join(service.logs)
            time.sleep(0.5)
        job.join()
        if errors:
            gr.Warning(errors[0])
        yield "\n".join(service.logs)

    def clear_training_previews():
        # Gallery outputs are cached by Gradio. Remove matching training pixels after commit.
        import hashlib
        temp_root = Path(os.environ["GRADIO_TEMP_DIR"]).resolve()
        if service.manifest and service.data and temp_root.exists():
            for path in temp_root.rglob("*"):
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                    try:
                        with Image.open(path) as im:
                            rgb = im.convert("RGB")
                            hashes = {hashlib.sha256(np.asarray(rgb.resize((32, 32), resample)).tobytes()).hexdigest()
                                      for resample in (Image.Resampling.BICUBIC, Image.Resampling.NEAREST)}
                        if hashes & service.data.hashes:
                            path.unlink(missing_ok=True)
                    except OSError:
                        continue
        return [], None

    def evaluate():
        service.evaluate()
        return refresh()

    def browse(cid, split):
        data = service.ensure_data()
        cid = int(cid)
        if cid >= 100:
            arrays = data.uploads.get(cid, [])[:12]
            return [Image.fromarray(a).resize((128, 128), Image.Resampling.NEAREST) for a in arrays]
        ds = data.test if split == "test" else data.train
        ids = np.flatnonzero(np.asarray(ds.targets) == cid)[:12]
        return [Image.fromarray(ds.data[i]).resize((128, 128), Image.Resampling.NEAREST) for i in ids]

    def sample(cid):
        data = service.ensure_data()
        ids = np.flatnonzero(np.asarray(data.test.targets) == int(cid))
        if not len(ids):
            raise gr.Error("Lớp không có test độc lập")
        index = int(np.random.default_rng().choice(ids))
        return Image.fromarray(data.test.data[index]), {
            "source": "CIFAR100 original test", "ground_truth": int(cid),
            "name": data.names[int(cid)], "test_index": index,
            "unseen": int(cid) not in service.learned}

    def predict(image, method, version):
        return service.predict(image, method, int(version) or None)

    def compare(runs):
        if not service.manifest:
            raise gr.Error("Tạo hoặc mở run trước")
        target = service.manifest
        ignored = {"data_root", "run_root", "device", "precision", "tf32", "workers", "batch_size"}
        def key(m):
            return signature({"config": {k: v for k, v in m["config"].items() if k not in ignored},
                              "tasks": m["tasks"], "preprocessing": m["preprocessing"],
                              "registry": m["registry"]})
        rows = []
        for rid in runs or [service.run_id]:
            if rid not in service.run_list():
                raise gr.Error("Run không hợp lệ")
            path = service.root / rid
            other = read_json(path / "manifest.json")
            if key(other) != key(target):
                rows.append([rid, "incompatible plan/seed/config/classes", None, None, None])
                continue
            files = sorted((path / "metrics").glob("task_*.json"))
            if not files:
                rows.append([rid, "Not evaluated", None, None, None])
                continue
            for m, v in read_json(files[-1])["methods"].items():
                rows.append([rid, m, v["accuracy"], v["a_inc_to_date"], v["forgetting"]])
        return rows

    with gr.Blocks(title="Continual Vision · Phase 1", delete_cache=(300, 600)) as demo:
        gr.Markdown("# Continual Vision · Phase 1\nCIFAR-100 · Colab T4/L4 · supervised exemplar-free CIL")
        gr.Markdown("**Cấu hình thử nghiệm, chưa xác minh tái lập paper.** Ba phương pháp dùng chung Stage I, bank lịch sử riêng. "
                    "Mọi metric xuất phát từ run thật; trước khi chạy hiển thị chưa có dữ liệu.")
        with gr.Row():
            mode = gr.Dropdown(["quick", "sandbox", "benchmark"], value="quick", label="Run mode")
            tasks = gr.Dropdown([10, 20], value=10, label="Benchmark T (experimental protocol)")
            create_btn = gr.Button("New Run (giữ các run cũ)")
            refresh_btn = gr.Button("Refresh")
        with gr.Row():
            existing = gr.Dropdown(service.run_list(), label="Run đã lưu")
            load_btn = gr.Button("Load / Resume Run")
        with gr.Tabs():
            with gr.Tab("Dashboard"):
                state = gr.JSON(label="Run / model version / cấu hình thực tế")
                accuracy = gr.Plot()
                old_new = gr.Plot()
                forget = gr.Plot()
            with gr.Tab("Dataset & Classes"):
                class_table = gr.Dataframe(headers=["ID", "Name", "Source", "State", "Introduced task", "Draft uploads"], interactive=False)
                selected = gr.Dropdown(choices=[], multiselect=True, label="Các lớp mới trong draft (Sandbox)")
                draft_btn = gr.Button("Save / Replace Draft")
                with gr.Row():
                    custom_name = gr.Textbox(label="Tên custom class mới")
                    custom_btn = gr.Button("Create Custom Class + Add to Draft")
                with gr.Row():
                    class_id = gr.Number(value=0, precision=0, label="Class ID để upload / browse")
                    split = gr.Radio(["test", "train"], value="test", label="Browser split (không đưa vào learner)")
                    browse_btn = gr.Button("Browse")
                gallery = gr.Gallery(label="Ảnh 32×32 phóng nearest-neighbor", columns=6)
                upload_files = gr.File(file_count="multiple", file_types=[".png", ".jpg", ".jpeg", ".webp"],
                                      type="filepath", label="Ảnh có nhãn cho class ID trong draft")
                upload_btn = gr.Button("Xác nhận nhãn và thêm ảnh vào draft")
                upload_report = gr.JSON(label="Upload validation")
                validate_btn = gr.Button("Validate Draft / Next Planned Task")
                validation = gr.JSON()
                gr.Markdown("Custom class: tối thiểu 20 train + 5 validation; khuyến nghị 100–300 ảnh đa dạng. "
                            "Chia theo hash ảnh (80/20); hãy tách nguồn/phiên chụp trước khi upload. "
                            "Custom class chưa có test độc lập sẽ có accuracy N/A.")
            with gr.Tab("Train"):
                gr.Markdown("Quick: 4×5 lớp; Benchmark: 10×10 / 20×5, **protocol thử nghiệm**. "
                            "Stage I: CE + MSE distillation qua MLP + Cholesky AC. "
                            "Chỉnh YAML trước khi tạo run; không chọn hyperparameter bằng test.")
                with gr.Row():
                    train_btn = gr.Button("Train Next Task", variant="primary")
                    cancel_btn = gr.Button("Cancel Request")
                logs = gr.Textbox(label="Live job log", lines=14, max_lines=30)
                loss = gr.Plot()
                timing = gr.Plot()
            with gr.Tab("Predict"):
                gr.Markdown("**Closed-set:** luôn chọn trong toàn bộ lớp đã học, kể cả khi ảnh thuộc lớp chưa học. "
                            "Không có Unknown detection. Khoảng cách nhỏ hơn tốt hơn; không phải confidence đã hiệu chuẩn.")
                image = gr.Image(type="pil", label="Ảnh suy luận (không tự đưa vào train)")
                sample_class = gr.Number(value=0, precision=0, label="CIFAR test class ID (có thể chưa học)")
                sample_btn = gr.Button("Random CIFAR Test Image")
                ground_truth = gr.JSON(label="Ground truth chỉ từ dataset; upload không có nhãn tự động")
                method = gr.Dropdown(METHODS, value="ours", label="Gaussian bank")
                version = gr.Number(value=0, precision=0, label="Checkpoint task (0 = latest); giữ cùng ảnh để so trước/sau")
                predict_btn = gr.Button("Predict")
                prediction = gr.JSON()
            with gr.Tab("Evaluation"):
                eval_btn = gr.Button("Evaluate Seen Classes / Retry")
                task_matrix = gr.Plot()
                confusion = gr.Plot()
                per_class = gr.Plot()
            with gr.Tab("Feature Lab"):
                gr.Markdown("PCA dùng cùng basis test reference sau commit. Hình chiếu 2D không thay metric 64D; "
                            "stale statistics chỉ được đặt lên cùng basis để quan sát mismatch. Hiển thị tối đa 5 lớp.")
                pca = gr.Plot()
                feature_id = gr.Number(value=0, precision=0, label="Class ID để xem covariance / eigenvalues")
                feature_btn = gr.Button("Inspect Class")
                covariance = gr.Plot()
                drift = gr.Plot()
                lambdas = gr.Plot()
                eigen = gr.Plot()
            with gr.Tab("Adversarial Lab"):
                gr.Markdown("Tối ưu pixel [0,1], clamp mỗi bước, NCM trên tất cả prototype lớp cũ. "
                            "Sau task chỉ giữ aggregate; không lưu ảnh candidate/adversarial.")
                acceptance = gr.Plot()
            with gr.Tab("Compare"):
                compare_runs = gr.Dropdown(service.run_list(), multiselect=True, label="Run tương thích (để trống = run hiện tại)")
                compare_btn = gr.Button("Compare measured results")
                comparison = gr.Dataframe(headers=["Run", "Method / status", "Latest accuracy %", "A_inc %", "Forgetting pp"], interactive=False)
                gr.Markdown("AdaGauss adapter/sampling và fine-tuning baseline chưa tích hợp; không có kết quả giả. "
                            "Không lấy bảng paper làm kết quả model đang chạy.")
            with gr.Tab("Memory & Checkpoints"):
                memory = gr.Plot()
                checkpoints = gr.Dataframe(headers=["Task", "Weights bytes", "SHA256 weights", "Status"], interactive=False)
                export_btn = gr.Button("Export CSV / JSON / Report")
                download = gr.File(label="Report ZIP (không chứa ảnh train / adversarial)")
                gr.Markdown("Gaussian FP32: 18.688 bytes/lớp/method, không gồm weights/cache/VRAM. "
                            "Dataset CIFAR còn trong cache của DatasetManager, learner không replay ảnh cũ. "
                            "Checkpoint tải bằng weights_only=True, kiểm tra checksum; chỉ mở từ run_root tin cậy.")

        plot_outputs = [accuracy, old_new, forget, task_matrix, confusion, per_class, loss, pca,
                        covariance, drift, lambdas, acceptance, memory, timing, eigen]
        outputs = [state, class_table, selected, existing, logs, checkpoints, compare_runs, *plot_outputs]
        create_btn.click(create, [mode, tasks], outputs)
        refresh_btn.click(refresh, outputs=outputs)
        load_btn.click(open_existing, existing, outputs)
        draft_btn.click(set_draft, selected, outputs)
        custom_btn.click(custom, custom_name, outputs)
        upload_btn.click(upload, [class_id, upload_files], [upload_report, gallery, upload_files])
        browse_btn.click(browse, [class_id, split], gallery)
        validate_btn.click(service.validate_draft, outputs=validation)
        train_btn.click(train, outputs=logs).then(refresh, outputs=outputs).then(
            clear_training_previews, outputs=[gallery, upload_files])
        cancel_btn.click(lambda: (service.cancel.set(), "Đã yêu cầu hủy; chờ điểm an toàn.")[1],
                         outputs=logs, queue=False)
        sample_btn.click(sample, sample_class, [image, ground_truth])
        # Uploading a new image clears old dataset provenance.
        image.upload(lambda: None, outputs=ground_truth)
        predict_btn.click(predict, [image, method, version], prediction)
        eval_btn.click(evaluate, outputs=outputs)
        compare_btn.click(compare, compare_runs, comparison)
        export_btn.click(service.export_report, outputs=download)
        def inspect_feature(c):
            plots = all_plots(service, c)
            return [plots[i] for i in (8, 14)]
        feature_btn.click(inspect_feature,
                          feature_id, [covariance, eigen])
    demo.phase1_service = service
    return demo
