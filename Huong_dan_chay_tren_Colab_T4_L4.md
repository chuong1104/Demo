# Hướng dẫn chạy thực nghiệm & Demo EFCIL trên Google Colab (GPU T4 / L4)

> **Mục tiêu:** Hướng dẫn từng bước (có sẵn lệnh copy-paste) để bạn dùng GPU **T4 (16 GB)** hoặc **L4 (24 GB)** trên Google Colab huấn luyện bài báo EFCIL, lưu toàn bộ dữ liệu/checkpoint/bundle lên **Google Drive**, và đồng bộ trực tiếp về giao diện **Next.js + FastAPI** ở máy local.
>
> Các file liên quan trong repo:
> - Script huấn luyện chính: `scripts/train_incremental.py`
> - Cấu hình phần cứng: `configs/hardware/t4.yaml` và `configs/hardware/l4.yaml`
> - Bộ 3 Notebook dựng sẵn: `notebooks/01_colab_train_cifar100.ipynb`, `notebooks/02_colab_train_cub200.ipynb`, `notebooks/03_colab_serve_tunnel.ipynb`

---

## 1. Chuẩn bị 1 lần duy nhất trước khi mở Colab

### 1.1. Kiểm tra siêu tham số & Đẩy code từ Local lên GitHub

1. Mở file `configs/method/proposed.yaml` ở máy local, kiểm tra lại các siêu tham số thực nghiệm của bài báo (`epochs_first_task`, `epochs_incremental`, `lr`, `lambda_kd`, `r`, `K`, `eta`, `gamma`) cho khớp với protocol AdaGauss bạn dùng.
2. Đẩy toàn bộ code từ `d:\Demo` lên GitHub:

```powershell
cd d:\Demo
git init
git add .
git commit -m "feat: ready for Colab T4/L4 training"
git branch -M main
git remote add origin https://github.com/<TEN_USER_CUA_BAN>/efcil-demo.git
git push -u origin main
```

> **Nguyên tắc vàng:** Mọi chỉnh sửa code chỉ làm ở máy local rồi `git push`. Trên Colab chỉ `git pull` để chạy, tránh mất code khi Colab reset phiên.

### 1.2. Thiết lập Token nếu Repo GitHub ở chế độ Private

Nếu bạn để repo là **Private** (nên dùng trước khi bài báo công bố):

1. Trên GitHub: **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Chọn **Only select repositories → `efcil-demo`**, cấp quyền **Repository permissions → Contents: Read-only** → copy token.
3. Trên Google Colab: bấm biểu tượng **Chìa khóa (Secrets)** ở thanh công cụ bên trái → bấm **Add new secret**:
   - **Name:** `GH_TOKEN`
   - **Value:** dán token GitHub vừa tạo
   - Bật công tắc **Notebook access**.

### 1.3. Chuẩn bị Google Drive

Trên Google Drive của bạn, tạo (hoặc để notebook tự tạo) thư mục gốc `MyDrive/efcil/` với cấu trúc:

```text
MyDrive/efcil/
├── datasets/
│   └── CUB_200_2011.tgz         # (Tùy chọn tải sẵn; nếu chưa có, Notebook 02 sẽ tự tải về đây)
├── runs/                        # Colab tự lưu checkpoint, metrics_summary.json, transport.npz, pca_points.npz
└── bundles/                     # Colab tự xuất Model Bundle (model.onnx, model.pt, stats.npz) sau mỗi Task
```

---

## 2. Chọn GPU T4 hay L4 trên Google Colab

1. Vào menu trên Colab: **Runtime → Change runtime type**.
2. Chọn **Hardware accelerator**:
   - **T4 GPU (16 GB VRAM)** — miễn phí hoặc gói cơ bản.
   - **L4 GPU (24 GB VRAM)** — Colab Pro / Compute Units, tốc độ nhanh hơn đáng kể cho CUB-200 ảnh 224×224.

Hệ thống trong repo tự động nhận diện GPU và áp dụng cấu hình tối ưu tương ứng:

| Thông số | T4 (`configs/hardware/t4.yaml`) | L4 (`configs/hardware/l4.yaml`) |
|---|---|---|
| Mixed Precision (Stage I) | `fp16` + `GradScaler` | `bf16` (ổn định hơn, không cần `GradScaler`) |
| TF32 Matrix Multiply | Tắt (`false`) | Bật (`true`) |
| `train_batch_size` | `64` | `128` |
| `adv_batch_size` (Stage II) | `128` | `256` |
| `num_workers` | `2` | `4` |
| Đại số tuyến tính Stage II (`solve`, `cholesky`, covariance) | **Luôn chạy `float32/float64` ngoài `autocast`** | **Luôn chạy `float32/float64` ngoài `autocast`** |

---

## 3. Cách chạy nhanh nhất: Mở trực tiếp Notebook có sẵn từ GitHub

Trên Google Colab, chọn **File → Open notebook → tab GitHub** → dán link repo `efcil-demo` của bạn và mở theo đúng thứ tự khuyến nghị:

1. **`notebooks/01_colab_train_cifar100.ipynb`** — Chạy kiểm chứng toàn bộ pipeline trên CIFAR-100 ($T=10$) trước (nhẹ, tải tự động, nhanh phát hiện sai lệch nếu có).
2. **`notebooks/02_colab_train_cub200.ipynb`** — Huấn luyện bộ dữ liệu demo chính **CUB-200-2011** ($T=10$, 200 loài chim) và xuất sẵn Model Bundle lên Drive.
3. **`notebooks/03_colab_serve_tunnel.ipynb`** — (Tùy chọn) Bật trực tiếp FastAPI + Web Next.js trên GPU của Colab qua đường link HTTPS tạm thời (`*.trycloudflare.com`).

> Trong Cell 2 của mỗi notebook, nhớ thay `<TEN_USER_CUA_BAN>` bằng tên tài khoản GitHub của bạn.

---

## 4. Các Cell chuẩn (nếu bạn tự tạo Notebook mới trên Colab)

Bạn có thể tạo một Notebook mới trên Colab và chạy tuần tự 6 cell dưới đây:

### Cell 1 – Kiểm tra GPU & Mount Google Drive

```python
!nvidia-smi --query-gpu=name,memory.total --format=csv

from google.colab import drive
drive.mount('/content/drive')

DRIVE_ROOT = '/content/drive/MyDrive/efcil'
!mkdir -p {DRIVE_ROOT}/datasets {DRIVE_ROOT}/runs {DRIVE_ROOT}/bundles /content/data
```

### Cell 2 – Clone / Cập nhật code mới nhất từ GitHub

```python
import os
from google.colab import userdata

GH_REPO = 'github.com/<TEN_USER_CUA_BAN>/efcil-demo.git'  # <-- Sửa lại
BRANCH = 'main'

try:
    token = userdata.get('GH_TOKEN')
    clone_url = f'https://{token}@{GH_REPO}'
except Exception:
    clone_url = f'https://{GH_REPO}'  # Repo public

if not os.path.exists('/content/efcil-demo'):
    !git clone -b {BRANCH} {clone_url} /content/efcil-demo
else:
    !cd /content/efcil-demo && git fetch && git checkout {BRANCH} && git pull

%cd /content/efcil-demo
!git log -1 --oneline
```

### Cell 3 – Cài đặt package `efcil` & Tự nhận diện T4/L4

> **Lưu ý:** Không cài đè `torch` / `torchvision` vì Colab đã tối ưu sẵn phiên bản khớp với CUDA driver.

```python
!pip install -q -e . -r requirements/train.txt onnxruntime

import torch
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
HW = 'l4' if 'L4' in gpu_name else 't4'
print(f'GPU: {gpu_name}  |  Hardware config: configs/hardware/{HW}.yaml')

# Chạy 9 bài unit test kiểm chứng toán học trước khi train
!python tests/run_all.py
```

### Cell 4 – Chuẩn bị Dataset vào ổ SSD `/content/data` (QUAN TRỌNG)

> [!IMPORTANT]
> **Tuyệt đối không để `EFCIL_DATA_ROOT` trỏ thẳng vào thư mục chứa hàng nghìn ảnh nhỏ trên Google Drive.** Tốc độ đọc file nhỏ qua FUSE của Drive rất chậm, khiến GPU phải chờ dữ liệu 80–90% thời gian. Luôn chép **1 file nén `.tgz`** từ Drive sang `/content/data` rồi giải nén ở ổ đĩa local của Colab.

**Dành cho CUB-200-2011:**

```python
import os
tgz_drive = f'{DRIVE_ROOT}/datasets/CUB_200_2011.tgz'

if not os.path.exists(tgz_drive):
    print('Tải CUB_200_2011.tgz về Google Drive (chỉ cần 1 lần duy nhất)...')
    !wget -q --show-progress https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz -O {tgz_drive}

if not os.path.exists('/content/data/CUB_200_2011'):
    !cp {tgz_drive} /content/data/CUB_200_2011.tgz
    !tar -xzf /content/data/CUB_200_2011.tgz -C /content/data/
    print('Đã giải nén xong vào /content/data/CUB_200_2011')
```

*(Với CIFAR-100 thì không cần cell này, script tự tải trực tiếp vào `/content/data`).*

### Cell 5 – Chạy thử nhanh 2 Task (`--max-tasks 2`) trước khi train dài

Luôn kiểm tra một vòng ngắn (Task 1 + Task 2) để chắc chắn Stage I, Stage II (Adversarial + NCM + $\Phi_h, \Phi_z$), xuất ONNX và ghi Drive đều chạy trơn tru:

```python
import os
os.environ['EFCIL_DATA_ROOT']   = '/content/data'
os.environ['EFCIL_RUN_ROOT']    = f'{DRIVE_ROOT}/runs'
os.environ['EFCIL_BUNDLE_ROOT'] = f'{DRIVE_ROOT}/bundles'

!python scripts/train_incremental.py \
    --config configs/base.yaml configs/data/cub200.yaml configs/method/proposed.yaml configs/hardware/{HW}.yaml \
    --split splits/cub200_T10_seed1993.json \
    --run-name cub200_T10_proposed_seed1993 \
    --max-tasks 2 \
    --resume auto
```

### Cell 6 – Chạy đủ toàn bộ 10 Task (tự động tiếp tục từ Task 3!)

Sau khi 2 Task đầu đã OK, chỉ cần bỏ cờ `--max-tasks 2` và chạy lại — `--resume auto` sẽ **bỏ qua Task 1 & Task 2** đã xong trên Drive và chạy tiếp từ Task 3 đến Task 10:

```python
!python scripts/train_incremental.py \
    --config configs/base.yaml configs/data/cub200.yaml configs/method/proposed.yaml configs/hardware/{HW}.yaml \
    --split splits/cub200_T10_seed1993.json \
    --run-name cub200_T10_proposed_seed1993 \
    --resume auto
```

**Với CIFAR-100 ($T=10$), đổi 3 tham số:**

```python
!python scripts/train_incremental.py \
    --config configs/base.yaml configs/data/cifar100.yaml configs/method/proposed.yaml configs/hardware/{HW}.yaml \
    --split splits/cifar100_T10_seed1993.json \
    --run-name cifar100_T10_proposed_seed1993 \
    --resume auto
```

---

## 5. Xử lý khi Colab ngắt kết nối (Resume) & Xem kết quả ngay trên Colab

### 5.1. Cơ chế chống mất tiến trình

`scripts/train_incremental.py` tự động lưu liên tục lên Google Drive theo kiểu ghi atomic (`*.tmp` → đổi tên):

- **Trong lúc đang train Stage I:** lưu `runs/<run_name>/task_XX/stage1_last.pt` sau **mỗi epoch**. Nếu Colab ngắt ở epoch 42/60, lần chạy sau sẽ nối tiếp từ epoch 43.
- **Khi hoàn tất 1 Task:** ghi file đánh dấu `runs/<run_name>/task_XX/DONE`, cập nhật `metrics_summary.json` và xuất hoàn chỉnh `bundles/<run_name>/task_XX/` (gồm `model.onnx`, `model.pt`, `stats.npz`, `stats_real_only.npz`, `stats_no_adapt.npz`, `manifest.json`).

**Khi bị ngắt phiên Colab:** chỉ cần mở lại notebook → chạy lại Cell 1 → Cell 2 → Cell 3 → Cell 4 → Cell 6 (`--resume auto`).

### 5.2. Xem nhanh bảng kết quả trên Colab

```python
import json
with open(f'{DRIVE_ROOT}/runs/cub200_T10_proposed_seed1993/metrics_summary.json') as f:
    m = json.load(f)
print('Summary:', json.dumps(m['summary'], indent=2))
for t in m['tasks']:
    v = t['variants']
    print(f"Task {t['task']:02d} ({t['num_seen_classes']:3d} cls) | "
          f"Proposed={v['proposed']['overall_acc']:5.2f}% | "
          f"RealOnly={v['real_only']['overall_acc']:5.2f}% | "
          f"NoAdapt={v['no_adapt']['overall_acc']:5.2f}%")
```

---

## 6. Đưa Checkpoint từ Colab về Giao diện Web Local

Sau khi Colab xuất xong bundle (hoặc mới xong vài Task đầu tiên), bạn không cần tải tay từng file:

1. Cài **Google Drive for Desktop** trên Windows → thư mục Drive sẽ đồng bộ tự động về `G:\My Drive\efcil\`.
2. Tạo file `d:\Demo\.env` (copy từ `.env.example`) và trỏ vào Drive:

```ini
EFCIL_RUN_ROOT=G:/My Drive/efcil/runs
EFCIL_BUNDLE_ROOT=G:/My Drive/efcil/bundles
EFCIL_RUNTIME=auto
EFCIL_DEVICE=cpu
```

3. Chạy FastAPI + Next.js ở máy local (hoặc bấm nút **Refresh ↻** trên thanh Header nếu web đang mở):
   - Ở ô **Bundle** góc trên bên phải, chọn **`cub200_T10_proposed_seed1993`**.
   - Huy hiệu trạng thái tự động chuyển sang màu xanh lá **"Checkpoint Thực nghiệm (Colab GPU)"**.
   - Toàn bộ 9 trang (Learning Process, Forgetting Comparison, Adversarial & NCM, Transport & Gaussian, Image/Video/Webcam) sẽ chạy trực tiếp bằng mô hình ONNX thật đã huấn luyện trên Colab!

---

## 7. (Tùy chọn) Mở Demo Web trực tiếp từ Colab bằng Cloudflare Tunnel

Nếu bạn muốn gửi link HTTPS công khai chạy trực tiếp trên GPU của Colab cho hội đồng/GVHD xem thử:

1. Mở `notebooks/03_colab_serve_tunnel.ipynb` trên Colab.
2. Chạy hết các cell → cell cuối in ra đường dẫn dạng `https://xxxx-xxxx.trycloudflare.com`.
3. Vì có sẵn **HTTPS**, cả tính năng **Live Webcam** (`/live/`) trên trình duyệt đều hoạt động bình thường.

*(Lưu ý: URL tunnel này sẽ tắt khi phiên Colab kết thúc. Khi bảo vệ trước hội đồng, luôn chạy bản **Offline 1 cổng trên Laptop** theo hướng dẫn ở [README.md](file:///d:/Demo/README.md) để không phụ thuộc mạng).*

---

## 8. Bảng xử lý sự cố thường gặp trên Colab T4 / L4

| Sự cố | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `CUDA out of memory` trên T4 | `train_batch_size` hoặc `adv_batch_size` hơi lớn với ảnh 224×224 | Giảm `train_batch_size: 32` và `adv_batch_size: 64` trong `configs/hardware/t4.yaml`, push lên GitHub rồi `git pull` trên Colab |
| Train rất chậm, GPU Utilization < 15% | Đang đọc ảnh trực tiếp từ `/content/drive/...` | Đảm bảo `EFCIL_DATA_ROOT=/content/data` (ổ local SSD của Colab), không trỏ vào `/content/drive` |
| `Permission denied` khi `git clone` | Chưa bật `GH_TOKEN` trong Colab Secrets hoặc sai tên repo | Kiểm tra lại mục 1.2; đảm bảo công tắc *Notebook access* đã bật màu xanh |
| `FileNotFoundError: CUB_200_2011` | Chưa chạy Cell 4 giải nén `.tgz` sau khi Colab reset runtime | Chạy lại Cell 4 (ổ `/content/data` bị xóa mỗi khi đổi runtime, còn `/content/drive` thì giữ nguyên) |
| `[Warn] Không xuất được ONNX` | Thiếu gói `onnx` trong runtime | Chạy `!pip install -q onnx onnxruntime` rồi chạy `python scripts/export_onnx.py --bundle-dir <path>` |
| Acceptance Rate của Adversarial thấp (< 10%) | Bước nhảy `eta` hoặc số bước `K` chưa phù hợp với dữ liệu đã normalize | Kiểm tra `eta`, `K` trong `configs/method/proposed.yaml` và xem quỹ đạo `loss_trace` trong `stage2_log.json` |
| Muốn chạy lại sạch từ đầu (không resume) | Đã có thư mục run cũ trên Drive | Đổi `--run-name` mới (ví dụ thêm `_v2`) hoặc truyền `--resume none` |

