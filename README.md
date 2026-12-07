# Wildlife12 — Task 0

Bản đầu tiên để chạy trên **Colab Pro T4/L4**, dữ liệu nằm trên Google Drive.
Task 0 học `0 zebra`, `1 wildebeest`, `2 giraffe` bằng cách fine-tune toàn bộ ResNet-18 pretrained ImageNet `IMAGENET1K_V1` → affine 512→64 → head 3 lớp. Backbone được cập nhật bằng gradient; projector/head được khởi tạo mới.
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
Notebook thêm `/content/Demo/src` vào `sys.path` của kernel và `PYTHONPATH` cho tiến trình CLI/test, nên import package hoạt động ngay trong phiên hiện tại. Nếu gặp `ModuleNotFoundError: wildlife12`, chạy lại ô GitHub và ô cấu hình của notebook cập nhật; ô cấu hình sẽ báo rõ nếu repository chưa có `performance.py`.
Nếu cập nhật code trong cùng phiên, chạy lại ô cài đặt; nếu đã import package trong Python của notebook, khởi động lại phiên để tránh giữ module cũ trong bộ nhớ.
Riêng luồng train/CLI và hiển thị log, có thể cập nhật ngay trong notebook cũ mà không tải lại file: push code lên GitHub, rồi chạy một ô mới:

```python
import importlib
import subprocess
import sys

subprocess.run(['git', '-C', '/content/Demo', 'pull', '--ff-only'], check=True)
sys.path.insert(0, '/content/Demo/src')
importlib.invalidate_caches()
from wildlife12 import colab
importlib.reload(colab)
run_cli = colab.run_cli
```

Sau đó gọi lại train/resume bằng các biến CONFIG_PATH và đường dẫn run hiện tại. Mỗi lần gọi CLI tạo tiến trình mới đọc code vừa pull. Tiến trình train đang chạy vẫn dùng code cũ; cập nhật này áp dụng cho lần gọi kế tiếp. Không chạy lại ô cũ định nghĩa `run_cli` sau ô cập nhật vì sẽ ghi đè hàm vừa nạp.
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
`audit` kiểm tra metadata CSV. Mặc định `verify_images: false` để bỏ tính lại SHA-256 và bỏ giải mã kiểm tra toàn bộ ảnh trước train; stage chỉ copy ảnh chưa có về local, ảnh được giải mã khi Dataset đọc batch. Vì vậy ảnh lỗi có thể chỉ được phát hiện khi train gặp ảnh đó.
Muốn kiểm tra lại nội dung ảnh, bật `VERIFY_IMAGES=True` trong notebook hoặc `verify_images: true` trong YAML. Kiểm tra nhãn/task, đường dẫn, nhóm/hash đã ghi trong CSV vẫn được giữ vì không cần đọc nội dung từng ảnh. Hash manifest và checkpoint vẫn được dùng để kiểm tra resume/lưu Drive.

Nếu train báo `PIL.UnidentifiedImageError` với `BytesIO`, PIL không giải mã được một ảnh trong cache RAM. Cập nhật code rồi chạy ô sau trước khi train lại:

```python
run_cli('check-images', '--config', CONFIG_PATH)
```

Lệnh này luôn kiểm tra SHA-256 và giải mã toàn bộ ảnh train/validation Task 0, kể cả khi `verify_images: false`; không đọc ảnh test hoặc thay đổi cấu hình/run. Cache local lỗi được copy lại từ nguồn và chỉ thay thế khi bản mới vượt qua kiểm tra. Nếu nguồn cũng lỗi hoặc khác SHA trong manifest, lệnh dừng với đường dẫn nguồn và sample ID để khôi phục đúng ảnh; không bỏ mẫu hoặc tự sửa manifest. Kiểm tra dừng ở lỗi đầu tiên, nên chạy lại sau khi sửa nguồn. Dataset cũng báo đường dẫn và sample ID khi đọc lỗi, kể cả khi dùng RAM cache. Sau khi kiểm tra thành công, gọi train mới để tạo lại cache RAM. Nếu lần chạy dừng ở epoch 1 và chưa có `resume.pt`, đổi `RUN_NAME`, chạy lại ô thiết lập/cấu hình rồi train từ đầu.

Nếu dừng lâu ở **Copy ảnh**: đây là bước đọc nguồn sang local, chưa chạy GPU. Code cập nhật mỗi 2 giây kể cả khi một thao tác đọc bị chậm, kèm đường dẫn và bước đang xử lý. Số đếm là ảnh đã xử lý xong; nếu số đếm giữ nguyên nhưng thời gian tăng thì thao tác hiện tại chưa xong. ETA chưa có khi chưa xong ảnh nào, và còn dao động lúc mới bắt đầu. Cảnh báo thiếu `group_id` không chặn copy. Bản cũ chỉ báo ảnh đầu rồi mỗi 200 ảnh nên dễ trông như bị đơ; cần cập nhật code trong Colab theo hướng dẫn phía trên. Bản mới copy nội dung vào file tạm rồi đổi tên khi hoàn tất, tránh dùng nhầm cache đang copy dở, và không truy cập đường dẫn nguồn nếu đã có cache local. Nếu đã ngắt lần chạy bằng bản cũ, dùng `RUN_NAME` mới để tránh tái sử dụng cache có thể bị dở; giữ lại thư mục run cũ để kiểm tra.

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
├── video.py                # MegaDetector animal crops → Gaussian → video có khung/nhãn
└── cli.py                  # audit, check-images, train, evaluate, predict, video
notebooks/Wildlife12_Task0.ipynb
tests/test_core.py
docs/method_decisions.md
```

Đã có demo video MegaDetector + classifier Task 0. Task 1–3, API và frontend sẽ bổ sung sau theo kế hoạch.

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

## Demo video trên Colab

Sau khi có `checkpoint.pt` từ train Task 0 hoàn tất, chạy cell **7. Tải video lên — MegaDetector + nhận diện loài** ở cuối notebook. Cell cài `requirements-video.txt`, cho chọn một video, xử lý rồi hiển thị và tải `annotated.mp4`. Mỗi lần chạy có thư mục riêng dưới `/content/wildlife12_runtime/video_demo/`, kèm `detections.csv` theo từng frame. Kết quả demo lưu local Colab; tải về trước khi ngắt runtime.

Dùng API chính thức của [MegaDetector](https://megadetector.readthedocs.io/en/latest/) với model `MDV5A`, tự tải weights lần đầu. Chỉ lấy category `1` (animal) với confidence ≥0.2, đổi bbox chuẩn hóa `xywh` thành crop rồi đưa qua transform và Gaussian classifier của checkpoint. Nhãn hiển thị loài, `det` là confidence detector và `d` là khoảng cách Gaussian, không phải xác suất loài. Khung cam/`can xac minh (loai?)` khi vượt ngưỡng validation; khung xanh khi trong ngưỡng. Ngưỡng chưa được kiểm chứng trên crop/video hoặc loài lạ. Hiện chỉ phân loại zebra/wildebeest/giraffe, không dùng checkpoint smoke.

Chạy detection/phân loại mới trên từng frame; chưa có tracking hoặc ID xuyên frame. Xuất MP4 H.264 bằng FFmpeg, kích thước lẻ được pad, FPS cố định theo metadata đầu vào và giữ âm thanh nếu có. Video VFR được xuất thành CFR. Video demo không đọc CSV dataset và không thay đổi split/metric test. Nên bắt đầu bằng clip ngắn. Thư viện video được cài riêng; cell giữ phiên bản torch/torchvision/numpy hiện có qua pip constraints.

**Notebook đang mở không tự thêm cell sau `git pull`.** Sau khi push bản sửa lên GitHub, cập nhật code trong Colab rồi mở lại notebook mới, hoặc thêm một cell vào notebook cũ và dán nội dung cell 7 từ file đã cập nhật. Không cần train lại nếu đã có checkpoint hoàn tất của run hiện tại.

CLI tương đương (cần FFmpeg và thư viện video):

```bash
pip install -r requirements-video.txt
python -m wildlife12.cli video --checkpoint /path/to/checkpoint.pt --input /path/to/input.mp4 --output-dir /path/to/new_video_demo --detector MDV5A --threshold 0.2
```

## Cấu hình và đầu ra

Mặc định `backbone_weights: IMAGENET1K_V1`, `backbone_lr: 0.001`, `lr: 0.01` cho projector/head. SGD và cosine scheduler cập nhật cả hai nhóm; không đóng băng backbone. Lần train mới đầu tiên cần tải weights từ [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) vào cache PyTorch. Khi resume, evaluate, predict hoặc demo video, code nạp toàn bộ trọng số từ checkpoint và không tải lại ImageNet. Cấu hình khởi điểm này cần được đánh giá bằng validation.

Các run cũ dùng `weights=None` đã train từ khởi tạo ngẫu nhiên. Để chuyển sang fine-tune ImageNet, cập nhật code, dùng `RUN_NAME='task0_finetune_01'` (hoặc tên mới chưa có), chạy lại ô thiết lập/cấu hình rồi train; không resume run cũ để đổi phương pháp. Notebook đọc hai trường mới từ `configs/task0.yaml` và ghi vào `task0_colab.yaml`. Muốn tiếp tục run cũ, dùng nguyên `resolved_config.json` và `resume.pt` cũ; config không có `backbone_lr` giữ optimizer một nhóm để tương thích. Checkpoint cũ vẫn dùng được cho nhận diện/video.

`configs/task0.yaml` là **pilot**, chưa phải cấu hình tái lập paper hay kết quả báo cáo. CLI mặc định dùng batch 16. Notebook tự nhận GPU/RAM/CPU đang kết nối, chọn cấu hình tăng tốc và ghi vào `task0_colab.yaml`, không có ô chọn phần cứng hoặc batch:

| GPU nhận được | Batch khởi điểm | DataLoader | Cache ảnh nén trên RAM |
|---|---:|---|---|
| T4 | 64 | Tối đa 4 worker, không vượt số CPU; prefetch 2 batch/worker | Bật khi RAM ≥20 GiB, tối đa 2.048 MiB/Dataset |
| L4 | 128 | Như trên; giữ worker train giữa các epoch | Như trên |

Kết nối T4 + High RAM hoặc L4 trong cài đặt runtime Colab rồi chạy notebook. RAM mở rộng giúp cache/nạp dữ liệu, không tăng VRAM của T4. Nếu thiếu RAM, code tắt cache; nếu Dataset vượt giới hạn cache, code đọc ảnh từ local SSD. Cache chỉ giữ byte ảnh gốc, augmentation vẫn sinh mới mỗi lần đọc.
Nếu CUDA OOM, có thể thêm `config['batch_size'] = 32` trên T4 hoặc `64` trên L4 trước dòng ghi CONFIG_PATH, dùng RUN_NAME mới. Smoke tự giảm batch xuống số ảnh thực tế nếu cần.

Các profile bật AMP FP16, channels-last cho model/ảnh train, cuDNN benchmark, copy GPU non-blocking và gom metric trên GPU đến lúc in log. Các lựa chọn này tham khảo [hướng dẫn tối ưu PyTorch](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html). Không thay LR hoặc số epoch tự động; đổi batch làm thay đổi số bước optimizer/epoch, BatchNorm và ước lượng AC, vì vậy cần xem lại validation. Epoch 30 và LR 0.01 vẫn là giá trị pilot.
Log JSON mỗi epoch có `train_images_per_second`, `train_seconds`, `data_wait_seconds` để đo trên GPU thực được cấp. `data_wait_seconds` đo thời gian tiến trình train đợi DataLoader; chưa phải thời gian decode tổng của các worker. Epoch đầu có chi phí khởi động/cache/cuDNN nên so sánh tốc độ các epoch tiếp theo. Chưa có benchmark để cam kết mức tăng tốc T4/L4.
AMP chỉ bật trên CUDA; covariance/Cholesky tính FP32, thống kê cộng gộp FP64 trên CPU. Không dùng `torch.compile`, framework trainer hoặc dịch vụ ngoài.

Run lưu `resume.pt`, `checkpoint.pt`, cấu hình, môi trường, hash manifest, log loss/accuracy/thời gian/VRAM, log lượt đọc thực, metric validation và `COMPLETE.json`.
Trên Colab, Train và Valid có thanh tiến trình HTML riêng, cập nhật tại chỗ; loss và accuracy nằm ngay trên thanh. Thanh Valid giữ nguyên loss cuối của Train trên màn hình. Mỗi epoch có tiêu đề ngắn (epoch/LR), một dòng tổng kết loss/accuracy/best validation và trạng thái lưu cập nhật tại chỗ. Bảng từng lớp, đường dẫn cấu hình và thông báo kỹ thuật được ghi vào `training.log` để giao diện gọn hơn. Cảnh báo và lỗi vẫn hiển thị.
Metric là trung bình từ đầu epoch; loss train = CE + lambda × AC, loss validation là CE của head. AC có thể âm. CE, AC, tốc độ và VRAM vẫn có trong `train_log.jsonl`. Best validation dùng để theo dõi, **không đổi chính sách chọn checkpoint epoch cuối**. Accuracy Gaussian được ghi riêng sau khi chốt model.
Mặc định `log_every: 5` để cập nhật sau mỗi 5 batch; batch đầu/cuối luôn cập nhật. Đặt `log_every: 1` nếu muốn xem mỗi batch, có thể tăng chi phí cập nhật giao diện. `training.log` lưu thông báo và các mốc tiến độ dạng text, không có mã điều khiển giao diện. `train_log.jsonl` giữ metric từng epoch và best validation; `seconds` đo train + validation, chưa gồm lưu checkpoint/đồng bộ Drive. Log được đồng bộ về thư mục run trên Drive sau mỗi epoch.
Notebook dùng Python `-u`, `Popen` và display handle để cập nhật tiến độ ngay khi nhận stdout. CLI trong terminal cập nhật thanh tại chỗ; khi chuyển hướng output sang file, tiến độ được in thành các dòng text. Khi cập nhật notebook cũ, chạy ô cập nhật `colab.run_cli` ở phần đầu README trước lần train kế tiếp.
Thống kê gồm count, mean backbone 512, mean chiếu 64, covariance gốc 64×64; không lưu embedding từng ảnh trong checkpoint.
Chọn **epoch cuối**. Accuracy validation theo head được ghi mỗi epoch; accuracy Gaussian được tính khi chốt model.
Ngưỡng tùy chọn là phân vị 95% khoảng cách validation; đây là heuristic, chưa chứng minh nhận biết lớp lạ.

Checkpoint và log được copy về Drive sau mỗi epoch, kiểm tra SHA-256 ở đích. Khi mất phiên, copy các file run từ Drive về đúng `output_dir` cũ trong notebook rồi resume với nguyên config. Không resume run đã có `COMPLETE.json`. Khi đổi profile/batch cho thí nghiệm mới, dùng RUN_NAME mới.
Profile tăng tốc giữ worker train qua các epoch và bật cuDNN benchmark. Resume khôi phục model/optimizer/scheduler/RNG chính, nhưng không khôi phục RNG bên trong worker đang chạy; augmentation và kết quả số có thể khác run liên tục. Nếu cần so sánh tái lập nghiêm ngặt, tắt `persistent_workers` và `cudnn_benchmark` trước khi bắt đầu run mới.
Ổ `/content` là tạm. Lỗi đồng bộ sẽ dừng và giữ bản local để xử lý; hãy kiểm tra thông báo “Đã kiểm tra và lưu”.

Đánh giá test là lệnh riêng, lưu accuracy tổng/từng lớp, confusion, predictions và tỷ lệ từ chối nhầm của ngưỡng đã khóa. Không chọn hyperparameter bằng test.

## Trạng thái kiểm tra

Đã chuẩn bị test toán Gaussian, gradient anti-collapse batch nhỏ, chặn rò rỉ split và lớp ngoài Task 0. Các test này phải chạy được trong Colab trước khi train.
Hai test schema CSV thực tế và chặn SHA-256 trùng xuyên split đã chạy thành công bằng `python -m unittest discover -s tests -p test_manifest.py -v`.
Môi trường máy phát triển hiện không import được torch và không tải được wheel qua proxy, nên chưa chạy được test tensor hoặc train thực tại đây. Không có checkpoint hay accuracy thực được công bố.
