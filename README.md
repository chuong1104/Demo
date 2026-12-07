# Wildlife12 — Task 0

Bản đầu tiên để chạy trên **Colab Pro T4/L4**, dữ liệu nằm trên Google Drive.
Task 0 học `0 zebra`, `1 wildebeest`, `2 giraffe` bằng ResNet-18 khởi tạo ngẫu nhiên → affine 512→64 → head 3 lớp.
Sau train, dùng thống kê Gaussian và khoảng cách Mahalanobis để nhận diện ảnh.

## Chạy trên Colab

Mở [notebooks/Wildlife12_Task0.ipynb](notebooks/Wildlife12_Task0.ipynb), chọn runtime GPU rồi chạy lần lượt.
Notebook có sẵn các bước mount Drive, clone code từ GitHub, kiểm tra môi trường, kiểm tra dữ liệu, smoke, train, resume, test và nhận diện ảnh.

### Mã nguồn từ GitHub

Notebook đã cấu hình repository của dự án:

```python
REPO_URL = 'https://github.com/chuong1104/Demo.git'
```

Ô thiết lập clone repository vào `/content/Demo`; nếu đã clone thì chạy `git pull --ff-only`. Repository cần có `pyproject.toml`, `src/`, `configs/`, `tests/` ở thư mục gốc. Đẩy các thay đổi code lên GitHub trước khi chạy notebook trên Colab.
Nếu cập nhật code trong cùng phiên, chạy lại ô cài đặt; nếu đã import package trong Python của notebook, khởi động lại phiên để tránh giữ module cũ trong bộ nhớ.
Repo public không cần đăng nhập; repo private cần xác thực Git riêng, không ghi token vào URL hoặc notebook. Dữ liệu vẫn ở `MyDrive/Wildlife12`, checkpoint vẫn ở `MyDrive/Wildlife12_runs`; không đưa dataset/checkpoint lên GitHub. Notebook không còn luồng tải ZIP hoặc tìm thư mục code trên Drive.

Không cần cài lại torch/torchvision trên Colab nếu import đang hoạt động. Notebook lưu phiên bản thực tế vào run; chưa có lockfile được xác nhận trên Colab.

## Dữ liệu trên Drive

```text
MyDrive/
├── Wildlife12/
│   ├── images/
│   │   ├── zebra/
│   │   ├── wildebeest/
│   │   └── giraffe/
│   ├── splits_v1/
│   │   ├── dataset.csv
│   │   ├── train.csv, validation.csv, test.csv
│   │   ├── dataset_config.json, split_summary.csv
│   │   └── tasks/task_0/       # train.csv, validation.csv, test.csv, config.json
│   ├── manifest.jsonl
│   ├── review_results.csv
│   └── duplicate_candidates.csv
└── Wildlife12_runs/            # checkpoint và log
```

CSV hiện tại trên Drive, UTF-8, một hàng mỗi ảnh:

```csv
path,label,class_id,task_id,split,sha256,width,height
```

- `path`: `images/{label}/{sha256}.jpg`, tính từ `/content/drive/MyDrive/Wildlife12`. Không ghép thêm `images/` lần nữa.
- `split`: đúng một trong `train`, `validation`, `test`; dùng split có sẵn đã kiểm duyệt, không tự chia lại.
- `class_id`, `label`, `task_id`: theo lịch trong `configs/classes.yaml`, ID là thứ tự từ 0.
- `width`, `height`: giữ nguyên metadata kích thước, không cần đổi tên cột.
- `sha256`: mã băm thật của nội dung ảnh, đủ 64 ký tự hex. Không dùng giá trị giả.
- Các cột bổ sung như `source`, `source_id`, `license`, `group_id` được giữ nguyên nếu có.

Loader ánh xạ `path → relative_path`, `task_id → introduced_task` ở đầu vào; dùng `path` làm `sample_id` khi CSV chưa có ID riêng. Schema cũ vẫn đọc được, không cần sửa CSV trên Drive.
Khi thiếu `group_id`, loader dùng SHA-256 làm nhóm ảnh trùng byte và phát cảnh báo. Cách này chưa kiểm chứng ảnh gần trùng/chuỗi quan sát; `duplicate_candidates.csv` là danh sách ứng viên, chưa tự động coi là nhóm đã duyệt.

Trainer đọc `splits_v1/dataset.csv`, lọc train/validation của lớp 0–2 (`task_id=0`). Evaluator lọc test T0 riêng sau khi có checkpoint hoàn tất. Không cần ghép thêm các CSV trong `tasks/task_0/`, không chia lại hoặc cắt xuống 1.300 ảnh/lớp.
Theo thống kê bạn cung cấp: 17.639 ảnh, gồm 14.109 train, 1.762 validation, 1.768 test; code đếm số thực tế từ CSV mỗi lần chạy.
Các đường dẫn sai hoặc ảnh lỗi sẽ dừng sớm. `audit` kiểm tra metadata; lúc stage kiểm tra thêm hash thật và giải mã ảnh được phép đọc.
Chưa có rà pHash tự động hoặc tự động đọc `manifest.jsonl`/kết quả review. Cần duyệt ảnh gần trùng và bổ sung `group_id` trước lần chạy báo cáo nếu muốn xác nhận chia theo nhóm. Chưa có dữ liệu thực trong repository.

## Cấu trúc code

```text
configs/                    # cấu hình Task 0 và lịch 12 lớp
src/wildlife12/
├── manifest.py             # đọc schema CSV trên Drive, kiểm tra nhãn và split
├── data.py                 # copy ảnh, Dataset, transforms
├── model.py                # ResNet-18, projector và anti-collapse
├── gaussian.py             # thống kê cộng gộp, classifier
├── train.py                # train/validation, AMP, resume cuối epoch
├── storage.py              # checkpoint và copy Drive có kiểm tra hash
└── cli.py                  # audit, train, evaluate, predict
notebooks/Wildlife12_Task0.ipynb
tests/test_core.py
docs/method_decisions.md
```

Chỉ tạo module đang dùng cho Task 0. Task 1–3, detector, video, API và frontend sẽ bổ sung sau theo kế hoạch.

## Lệnh chính

```bash
pip install -e . --no-deps
python -m wildlife12.cli audit --manifest /content/drive/MyDrive/Wildlife12/splits_v1/dataset.csv
python -m wildlife12.cli train --config configs/task0.yaml
python -m wildlife12.cli train --config configs/task0.yaml --resume /content/wildlife12_runtime/runs/task0_pilot/resume.pt
python -m wildlife12.cli evaluate --checkpoint /content/drive/MyDrive/Wildlife12_runs/task0_pilot/checkpoint.pt --data-root /content/drive/MyDrive/Wildlife12 --output-dir /content/drive/MyDrive/Wildlife12_runs/task0_pilot/evaluation
python -m wildlife12.cli predict --checkpoint /content/drive/MyDrive/Wildlife12_runs/task0_pilot/checkpoint.pt --image /content/example.jpg --unknown
python -m unittest discover -s tests -v
```

Chạy smoke bằng notebook trước. `--smoke` dùng CE, một epoch, chọn nguyên nhóm với mục tiêu tối thiểu 16 ảnh/lớp/split; nếu nhóm lớn có thể lấy nhiều hơn. Smoke phải dùng output/persist/stage riêng.

## Cấu hình và đầu ra

`configs/task0.yaml` là **pilot**, chưa phải cấu hình tái lập paper hay kết quả báo cáo. Bắt đầu batch 16 trên T4; thử 32 trên L4 nếu đủ VRAM. Epoch 30 và LR 0.01 là giá trị để thử bằng train/validation, chưa được đo trên dataset này.
AMP chỉ bật trên CUDA; covariance/Cholesky tính FP32, thống kê cộng gộp FP64 trên CPU. Không dùng `torch.compile`, framework trainer hoặc dịch vụ ngoài.

Run lưu `resume.pt`, `checkpoint.pt`, cấu hình, môi trường, hash manifest, log loss/accuracy/thời gian/VRAM, log lượt đọc thực, metric validation và `COMPLETE.json`.
Log hiển thị trực tiếp trên Colab và lưu vào `training.log`: tiến độ copy/kiểm tra ảnh, thiết bị, epoch, batch, loss tổng, CE, AC, accuracy, tốc độ ảnh/giây, thời gian còn lại của lượt train và VRAM cực đại. Các metric batch là trung bình từ đầu epoch; AC có thể âm theo công thức loss. Validation ghi CE và accuracy của head; accuracy Gaussian được ghi khi chốt model.
Đặt `log_every: 20` trong cấu hình để in mỗi 20 batch; batch đầu/cuối luôn được in. `train_log.jsonl` giữ metric từng epoch, có thêm `train_loss`; trường `seconds` đo train + validation, chưa gồm lưu checkpoint/đồng bộ Drive. Hai file log được đồng bộ về thư mục run trên Drive sau mỗi epoch.
Thống kê gồm count, mean backbone 512, mean chiếu 64, covariance gốc 64×64; không lưu embedding từng ảnh trong checkpoint.
Chọn **epoch cuối**. Accuracy validation theo head được ghi mỗi epoch; accuracy Gaussian được tính khi chốt model.
Ngưỡng tùy chọn là phân vị 95% khoảng cách validation; đây là heuristic, chưa chứng minh nhận biết lớp lạ.

Checkpoint và log được copy về Drive sau mỗi epoch, kiểm tra SHA-256 ở đích. Khi mất phiên, copy các file run từ Drive về đúng `output_dir` cũ trong notebook rồi resume với nguyên config. Không resume run đã có `COMPLETE.json`.
Ổ `/content` là tạm. Lỗi đồng bộ sẽ dừng và giữ bản local để xử lý; hãy kiểm tra thông báo “Đã kiểm tra và lưu”.

Đánh giá test là lệnh riêng, lưu accuracy tổng/từng lớp, confusion, predictions và tỷ lệ từ chối nhầm của ngưỡng đã khóa. Không chọn hyperparameter bằng test.

## Trạng thái kiểm tra

Đã chuẩn bị test toán Gaussian, gradient anti-collapse batch nhỏ, chặn rò rỉ split và lớp ngoài Task 0. Các test này phải chạy được trong Colab trước khi train.
Hai test schema CSV thực tế và chặn SHA-256 trùng xuyên split đã chạy thành công bằng `python -m unittest discover -s tests -p test_manifest.py -v`.
Môi trường máy phát triển hiện không import được torch và không tải được wheel qua proxy, nên chưa chạy được test tensor hoặc train thực tại đây. Không có checkpoint hay accuracy thực được công bố.
