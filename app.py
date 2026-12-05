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
        learned_names = [service.data.names[c].replace('_', ' ') for c in service.learned] if service.data else []
        latest = manifest["latest"] if manifest else 0
        records = service.evaluations() if manifest else []
        metric = records[-1]["methods"]["ours"] if records else None
        acc = f"{metric['accuracy']:.1f}%" if metric else "Chưa đo"
        heading = (f"### Đã học {len(learned_names)} lớp · Hoàn thành {latest} lượt · Độ chính xác: {acc}\n"
                   + ("**Các lớp đã học:** " + ", ".join(learned_names) if learned_names else
                      "Mô hình chưa học lớp nào. Bắt đầu ở bước 1, sau đó sang bước 2 để huấn luyện."))
        next_text = "### Chưa có phiên học\nVào **1. Bắt đầu** và bấm **Tạo phiên học**."
        can_train = False
        if manifest:
            try:
                ids = service.next_classes()
                names = [service.data.names[c].replace('_', ' ') for c in ids]
                if len(ids) >= 2:
                    detail = service.validate_draft()
                    next_text = (f"### Lượt học tiếp theo: {latest + 1}\n"
                                 f"**Sẽ học thêm:** {', '.join(names)}\n\n"
                                 f"{detail['train']:,} ảnh huấn luyện · {detail['val']:,} ảnh kiểm tra trong lúc học.\n\n"
                                 "Bấm **Bắt đầu học lượt này**. Khi hoàn tất, sang **3. Thử nhận dạng**.")
                    can_train = True
                else:
                    next_text = "### Chưa đủ lớp mới\nTrong phần tự chọn bên dưới, thêm ít nhất **2 lớp mới** và lưu danh sách."
            except ValueError as exc:
                next_text = f"### Chưa thể học tiếp\n{exc}"
        all_classes = [(name.replace('_', ' '), str(c)) for c, name in service.data.names.items()] if service.data else []
        sample_value = str(service.learned[0]) if service.learned else (all_classes[0][1] if all_classes else None)
        draft_choices = [(service.data.names[c].replace('_', ' '), str(c)) for c in service.draft] if service.data else []
        return [status, table, gr.update(choices=choices(), value=[str(c) for c in service.draft]),
                gr.update(choices=service.run_list()), "\n".join(service.logs), checkpoint_rows,
                gr.update(choices=service.run_list()),
                heading, next_text, gr.update(interactive=can_train),
                gr.update(choices=all_classes, value=sample_value),
                gr.update(choices=draft_choices, value=draft_choices[0][1] if draft_choices else None),
                gr.update(choices=all_classes, value=sample_value),
                gr.update(interactive=bool(service.model)),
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
            gr.Info(f"Đã thêm lớp '{service.data.names[cid]}'. Chọn lớp này bên dưới để tải ảnh lên.")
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
        if cid is None:
            raise gr.Error("Tạo hoặc mở phiên học trước, rồi chọn tên lớp ảnh mẫu.")
        data = service.ensure_data()
        ids = np.flatnonzero(np.asarray(data.test.targets) == int(cid))
        if not len(ids):
            raise gr.Error("Lớp không có test độc lập")
        index = int(np.random.default_rng().choice(ids))
        name = data.names[int(cid)].replace('_', ' ')
        learned = int(cid) in service.learned
        return Image.fromarray(data.test.data[index]), (
            f"**Nhãn thật:** {name} · " + ("Lớp đã học." if learned else
            "**Lớp chưa học** — mô hình vẫn phải chọn một lớp đã biết, nên có thể trả lời sai."))

    def predict(image, method, version):
        result = service.predict(image, method, int(version) or None)
        top = result["topk"][0]
        text = f"### Dự đoán: {top['name'].replace('_', ' ')}\n"
        text += f"Mô hình sau lượt {result['model_version']} · {result['latency_ms']:.0f} ms\n\n"
        text += "| Lớp ứng viên | Khoảng cách (nhỏ hơn tốt hơn) |\n|---|---:|\n"
        for row in result["topk"]:
            text += f"| {row['name'].replace('_', ' ')} | {row['squared_mahalanobis_distance']:.4f} |\n"
        text += "\nKhoảng cách không phải phần trăm tin cậy."
        return text, result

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
                label = {"ours": "Có hiệu chỉnh thống kê", "ours_adv": "Hiệu chỉnh + ảnh đối kháng",
                         "no_adapt": "Không hiệu chỉnh thống kê"}.get(m, m)
                rows.append([rid, label, v["accuracy"], v["a_inc_to_date"], v["forgetting"]])
        return rows

    css = """
    .gradio-container {max-width: 1160px !important; margin: auto;}
    #welcome {background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 16px; padding: 20px;}
    #learning-summary {background: #f0fdf4; border-radius: 12px; padding: 16px;}
    """
    with gr.Blocks(title="Continual Vision · Học và nhận dạng ảnh", css=css,
                   delete_cache=(300, 600)) as demo:
        gr.Markdown("# Continual Vision\nHọc thêm các nhóm đồ vật, rồi thử xem mô hình nhận dạng được những gì.", elem_id="welcome")
        overview = gr.Markdown("### Chưa có phiên học\nChọn **1. Bắt đầu** để tạo phiên mới hoặc mở lại phiên đã lưu.", elem_id="learning-summary")
        with gr.Row():
            refresh_btn = gr.Button("Cập nhật trạng thái", size="sm")
            gr.Markdown("**Cách dùng:** 1. Tạo phiên → 2. Học một lượt → 3. Thử ảnh → 4. Xem kết quả")
        with gr.Tabs():
            with gr.Tab("1. Bắt đầu"):
                gr.Markdown("## Tạo phiên học\nLần đầu sử dụng, giữ **Demo có sẵn** rồi bấm nút bên dưới. "
                            "Ứng dụng chuẩn bị 4 lượt, mỗi lượt 5 lớp. Bạn chủ động bấm học từng lượt ở bước 2.")
                mode = gr.Radio(choices=[("Demo có sẵn — dễ bắt đầu", "quick"),
                                        ("Tự chọn lớp và tải ảnh của bạn", "sandbox"),
                                        ("Thực nghiệm 100 lớp — nâng cao", "benchmark")],
                                value="quick", label="Bạn muốn học theo cách nào?")
                with gr.Accordion("Tùy chọn thực nghiệm 100 lớp", open=False):
                    tasks = gr.Dropdown([10, 20], value=10, label="Số lượt học (chỉ áp dụng chế độ 100 lớp)")
                    gr.Markdown("Cấu hình thử nghiệm, chưa xác minh tái lập paper. Không cần chỉnh khi dùng demo.")
                create_btn = gr.Button("Tạo phiên học", variant="primary")
                gr.Markdown("Phiên cũ vẫn được lưu. Sau khi tạo, mở **2. Học thêm**.")
                with gr.Accordion("Tiếp tục phiên đã lưu trên Drive", open=False):
                    existing = gr.Dropdown(service.run_list(), label="Chọn phiên đã lưu")
                    load_btn = gr.Button("Mở phiên và tiếp tục")
                    gr.Markdown("Nếu danh sách trống, kiểm tra đã mount Drive trong notebook rồi bấm Cập nhật trạng thái.")

            with gr.Tab("2. Học thêm"):
                next_step = gr.Markdown("### Chưa có phiên học\nTạo hoặc mở một phiên ở **1. Bắt đầu**.")
                with gr.Row():
                    train_btn = gr.Button("Bắt đầu học lượt này", variant="primary", interactive=False)
                    cancel_btn = gr.Button("Yêu cầu dừng")
                activity = gr.Markdown("Chưa bắt đầu. Tiến trình sẽ hiện ở đây khi bạn bấm học.")
                gr.Markdown("Học xong một lượt, bạn có thể thử nhận dạng ngay. "
                            "Muốn thêm nhóm lớp tiếp theo, quay lại đây và bấm học lần nữa. "
                            "Yêu cầu dừng sẽ có hiệu lực tại điểm an toàn; mô hình đã lưu vẫn được giữ.")
                with gr.Accordion("Tự chọn lớp / tải ảnh — chỉ dùng cho phiên tự chọn", open=False):
                    gr.Markdown("**A. Chọn lớp có sẵn:** chọn ít nhất 2 lớp mới rồi lưu danh sách. "
                                "Nếu đang dùng demo có sẵn, ứng dụng đã chọn sẵn và bạn bỏ qua phần này.")
                    selected = gr.Dropdown(choices=[], multiselect=True, label="Các lớp muốn học thêm")
                    draft_btn = gr.Button("Lưu danh sách lớp sẽ học")
                    gr.Markdown("**B. Lớp của bạn:** tạo tên lớp, chọn lớp nhận ảnh rồi tải ảnh có nhãn. "
                                "Mỗi lớp cần ít nhất 25 ảnh hợp lệ để tách thành 20 ảnh học và 5 ảnh kiểm tra. "
                                "Vẫn cần ít nhất 2 lớp mới trong một lượt.")
                    with gr.Row():
                        custom_name = gr.Textbox(label="Tên lớp mới", placeholder="Ví dụ: cốc của tôi")
                        custom_btn = gr.Button("Thêm lớp mới vào danh sách")
                    class_id = gr.Dropdown(choices=[], label="Ảnh tải lên thuộc lớp nào?")
                    upload_files = gr.File(file_count="multiple", file_types=[".png", ".jpg", ".jpeg", ".webp"],
                                          type="filepath", label="Chọn ảnh để huấn luyện (JPG / PNG / WebP)")
                    upload_btn = gr.Button("Xác nhận nhãn và thêm các ảnh này")
                    gallery = gr.Gallery(label="Xem trước ảnh", columns=6)
                    with gr.Accordion("Chi tiết kiểm tra ảnh tải lên", open=False):
                        upload_report = gr.JSON(label="Ảnh hợp lệ / trùng / lỗi")
                    validate_btn = gr.Button("Kiểm tra danh sách trước khi học")
                    validation = gr.JSON(label="Số ảnh học và kiểm tra theo lớp")
                    gr.Markdown("Khuyến nghị 100–300 ảnh đa dạng/lớp. Tách theo nguồn hoặc phiên chụp trước khi tải. "
                                "Lớp riêng chưa có tập test độc lập sẽ hiển thị chưa có số liệu đánh giá.")
                with gr.Accordion("Nhật ký kỹ thuật của lượt học", open=False):
                    logs = gr.Textbox(label="Nhật ký", lines=12, max_lines=30)
                    loss = gr.Plot()
                    timing = gr.Plot()

            with gr.Tab("3. Thử nhận dạng"):
                gr.Markdown("## Mô hình đoán ảnh này là gì?\nHọc xong ít nhất một lượt ở bước 2, "
                            "sau đó chọn một ảnh mẫu hoặc tải ảnh của bạn lên.")
                with gr.Row():
                    with gr.Column():
                        sample_class = gr.Dropdown(choices=[], label="Chọn tên lớp để lấy ảnh mẫu")
                        sample_btn = gr.Button("Lấy một ảnh mẫu")
                        image = gr.Image(type="pil", label="Ảnh cần nhận dạng — có thể tải ảnh của bạn vào đây")
                        ground_truth = gr.Markdown("")
                        predict_btn = gr.Button("Nhận dạng ảnh", variant="primary", interactive=False)
                    with gr.Column():
                        prediction_text = gr.Markdown("### Chưa có dự đoán\nChọn ảnh bên trái rồi bấm **Nhận dạng ảnh**.")
                        gr.Markdown("**Lưu ý:** mô hình luôn chọn trong các lớp đã học. "
                                    "Nếu ảnh thuộc lớp chưa học, mô hình vẫn trả lời bằng một lớp đã biết; "
                                    "chưa có chức năng tự nhận ra đối tượng lạ.")
                with gr.Accordion("So sánh mô hình trước / sau và chi tiết dự đoán", open=False):
                    method = gr.Dropdown([("Có hiệu chỉnh thống kê (mặc định)", "ours"),
                                          ("Có hiệu chỉnh và ảnh đối kháng", "ours_adv"),
                                          ("Không hiệu chỉnh thống kê", "no_adapt")],
                                         value="ours", label="Phương pháp dùng để nhận dạng")
                    version = gr.Number(value=0, precision=0, label="Mô hình sau lượt nào? (0 = mới nhất)")
                    gr.Markdown("Giữ nguyên ảnh, đổi số lượt rồi bấm Nhận dạng ảnh để so kết quả trước/sau.")
                    prediction = gr.JSON(label="Chi tiết khoảng cách và phiên bản mô hình")

            with gr.Tab("4. Kết quả"):
                gr.Markdown("## Mô hình học được đến đâu?\nĐộ chính xác được đo trên ảnh test độc lập sau mỗi lượt học. "
                            "Chưa học hoặc chưa đo thì chưa có biểu đồ. Số liệu dưới đây đến từ phiên đang mở.")
                accuracy = gr.Plot()
                with gr.Row():
                    eval_btn = gr.Button("Đánh giá lại mô hình hiện tại")
                    export_btn = gr.Button("Tải báo cáo kết quả")
                download = gr.File(label="Báo cáo ZIP: bảng số liệu, biểu đồ và cấu hình")
                with gr.Accordion("Mô hình có quên lớp đã học không?", open=False):
                    gr.Markdown("So độ chính xác lớp cũ và lớp mới. Mức quên dùng điểm phần trăm; "
                                "lượt đầu chưa có lớp cũ để so sánh.")
                    old_new = gr.Plot()
                    forget = gr.Plot()
                    task_matrix = gr.Plot()
                    confusion = gr.Plot()
                    per_class = gr.Plot()
                with gr.Accordion("So sánh các phương pháp", open=False):
                    gr.Markdown("Ba phương pháp dùng chung mô hình huấn luyện, giữ thống kê lịch sử riêng. "
                                "Để trống danh sách để so ba phương pháp của phiên đang mở.")
                    compare_runs = gr.Dropdown(service.run_list(), multiselect=True, label="Các phiên tương thích muốn so")
                    compare_btn = gr.Button("Hiện bảng so sánh")
                    comparison = gr.Dataframe(headers=["Phiên", "Phương pháp / trạng thái", "Độ chính xác %", "Trung bình qua các lượt %", "Mức quên (pp)"], interactive=False)
                with gr.Accordion("Phân tích đặc trưng và ảnh đối kháng — nâng cao", open=False):
                    gr.Markdown("PCA dùng chung một hệ chiếu để so trước/sau; đây là hình chiếu 2D, "
                                "không thay thế metric 64D. Chỉ giữ số liệu ảnh đối kháng sau lượt học.")
                    pca = gr.Plot()
                    feature_id = gr.Number(value=0, precision=0, label="ID lớp cần xem thống kê chi tiết")
                    feature_btn = gr.Button("Xem thống kê lớp")
                    covariance = gr.Plot()
                    drift = gr.Plot()
                    lambdas = gr.Plot()
                    eigen = gr.Plot()
                    acceptance = gr.Plot()
                with gr.Accordion("Dữ liệu và các lớp trong phiên", open=False):
                    class_table = gr.Dataframe(headers=["ID", "Tên lớp", "Nguồn", "Trạng thái", "Lượt học đầu tiên", "Ảnh tải lên đang chờ"], interactive=False)
                    browse_class = gr.Dropdown(choices=[], label="Chọn lớp để xem ảnh trong dataset")
                    split = gr.Radio(choices=[("Ảnh test", "test"), ("Ảnh train", "train")], value="test", label="Tập ảnh")
                    browse_btn = gr.Button("Xem ảnh dataset")
                    browse_gallery = gr.Gallery(label="Ảnh dataset (không tự thêm vào lượt học)", columns=6)
                with gr.Accordion("Thông tin kỹ thuật, bộ nhớ và bản lưu mô hình", open=False):
                    state = gr.JSON(label="Cấu hình và chẩn đoán")
                    memory = gr.Plot()
                    checkpoints = gr.Dataframe(headers=["Lượt", "Dung lượng weights (byte)", "SHA256", "Trạng thái"], interactive=False)
                    gr.Markdown("Chỉ giữ model và thống kê trong learner, không replay ảnh train cũ. "
                                "Dataset CIFAR gốc còn trong cache của DatasetManager. "
                                "Preset đang thử nghiệm, chưa xác minh tái lập paper. "
                                "Baseline AdaGauss/fine-tuning chưa tích hợp.")

        plot_outputs = [accuracy, old_new, forget, task_matrix, confusion, per_class, loss, pca,
                        covariance, drift, lambdas, acceptance, memory, timing, eigen]
        outputs = [state, class_table, selected, existing, logs, checkpoints, compare_runs,
                   overview, next_step, train_btn, sample_class, class_id, browse_class, predict_btn,
                   *plot_outputs]
        create_btn.click(create, [mode, tasks], outputs)
        refresh_btn.click(refresh, outputs=outputs)
        load_btn.click(open_existing, existing, outputs)
        draft_btn.click(set_draft, selected, outputs)
        custom_btn.click(custom, custom_name, outputs)
        upload_btn.click(upload, [class_id, upload_files], [upload_report, gallery, upload_files]).then(refresh, outputs=outputs)
        browse_btn.click(browse, [browse_class, split], browse_gallery)
        validate_btn.click(service.validate_draft, outputs=validation).then(refresh, outputs=outputs)

        def live_train():
            for log in train():
                yield log, "**Đang xử lý:** " + service.status
        train_btn.click(live_train, outputs=[logs, activity]).then(refresh, outputs=outputs).then(
            clear_training_previews, outputs=[gallery, upload_files])
        cancel_btn.click(lambda: (service.cancel.set(), "Đã yêu cầu dừng; đợi đến điểm an toàn.")[1],
                         outputs=activity, queue=False)
        sample_btn.click(sample, sample_class, [image, ground_truth])
        image.upload(lambda: "Ảnh bạn tải lên; ứng dụng chưa biết nhãn thật.", outputs=ground_truth)
        image.change(lambda: ("### Chưa nhận dạng ảnh này\nBấm **Nhận dạng ảnh** để xem kết quả.", None),
                     outputs=[prediction_text, prediction])
        predict_btn.click(predict, [image, method, version], [prediction_text, prediction])
        eval_btn.click(evaluate, outputs=outputs)
        compare_btn.click(compare, compare_runs, comparison)
        export_btn.click(service.export_report, outputs=download)
        def inspect_feature(c):
            plots = all_plots(service, c)
            return [plots[i] for i in (8, 14)]
        feature_btn.click(inspect_feature, feature_id, [covariance, eigen])
    demo.phase1_service = service
    return demo
