# Hướng dẫn xây dựng Demo EFCIL – Identity-Regularized Transport

> **Mục tiêu tài liệu:** hướng dẫn từng bước xây dựng một demo hoàn chỉnh cho bài báo (Paper4) để trình bày trước hội đồng, với các ràng buộc:
>
> - **Code** viết và quản lý trên máy local → đẩy lên **GitHub**.
> - **Huấn luyện** trên **Google Colab GPU T4 / L4** (clone repo từ GitHub).
> - **Dữ liệu, checkpoint, log** lưu trên **Google Drive**.
> - **Giao diện web đầy đủ: Next.js (React + TypeScript) + backend FastAPI**, chạy được local, Colab và **deploy** public.
> - Kiến trúc sẵn sàng để sau này **tích hợp vào phần cứng camera** (Camera AI / Edge AI).
>
> Tài liệu dựa trên `Paper4_full.md` và `Phan_tich_Paper4_va_de_xuat_demo.md`. Các phần đánh dấu **[Mở rộng demo]** là đề xuất kỹ thuật của đồ án, **không phải** nội dung phương pháp của bài báo.

---

## Mục lục

1. [Tổng quan kiến trúc](#1-tổng-quan-kiến-trúc)
2. [Quy trình làm việc Local – GitHub – Colab – Drive](#2-quy-trình-làm-việc-local--github--colab--drive)
3. [Cấu trúc repository](#3-cấu-trúc-repository)
4. [Thiết lập môi trường](#4-thiết-lập-môi-trường)
5. [Dữ liệu trên Google Drive](#5-dữ-liệu-trên-google-drive)
6. [Hệ thống cấu hình](#6-hệ-thống-cấu-hình)
7. [Cài đặt lõi thuật toán (package `efcil`)](#7-cài-đặt-lõi-thuật-toán-package-efcil)
8. [Huấn luyện trên Colab T4/L4](#8-huấn-luyện-trên-colab-t4l4)
9. [Checkpoint, log và Model Bundle](#9-checkpoint-log-và-model-bundle)
10. [Đánh giá, baseline và ablation](#10-đánh-giá-baseline-và-ablation)
11. [Backend API (FastAPI)](#11-backend-api-fastapi)
12. [Frontend Web (Next.js)](#12-frontend-web-nextjs)
13. [Deploy](#13-deploy)
14. [Lộ trình tích hợp Camera AI](#14-lộ-trình-tích-hợp-camera-ai)
15. [Kịch bản trình bày trước hội đồng](#15-kịch-bản-trình-bày-trước-hội-đồng)
16. [Lộ trình thực hiện và checklist](#16-lộ-trình-thực-hiện-và-checklist)
17. [Rủi ro thường gặp và cách xử lý](#17-rủi-ro-thường-gặp-và-cách-xử-lý)
18. [Phụ lục: file mẫu](#18-phụ-lục-file-mẫu)

---

## 1. Tổng quan kiến trúc

### 1.1. Nguyên tắc thiết kế

| Nguyên tắc | Ý nghĩa thực tế |
|---|---|
| **Một lõi thuật toán duy nhất** | Package `efcil/` được dùng chung bởi training, API, dashboard và chương trình chạy trên camera. Không copy code thuật toán sang nhiều nơi. |
| **Tách Training và Serving** | Training (nặng, cần GPU) chạy trên Colab; Serving (nhẹ, chỉ inference) chạy ở bất cứ đâu: laptop, server CPU, Jetson. |
| **Frontend chỉ giao tiếp qua API** | Next.js không chứa logic ML; mọi chức năng đi qua REST/WebSocket của FastAPI → cùng một API phục vụ web, camera và app mobile sau này. |
| **Model Bundle độc lập** | Sau mỗi Task xuất ra một "bundle" gồm model + thống kê Gaussian + metadata. API, dashboard, camera chỉ cần đọc bundle. |
| **Cấu hình bằng YAML** | Không hard-code đường dẫn hay hyperparameter. Cùng một code chạy local / Colab / server chỉ bằng đổi config hoặc biến môi trường. |
| **Tái lập được** | Seed cố định, task split lưu JSON trong git, mỗi run lưu lại config + git commit hash. |
| **Đúng EFCIL** | Không bao giờ lưu ảnh train cũ hay adversarial samples để dùng lại ở Task sau. |

### 1.2. Sơ đồ tổng thể

```mermaid
flowchart LR
    subgraph LOCAL["Máy local"]
        A[VS Code / IDE] --> B[Git repo]
        B --> T[Unit test CPU]
    end
    subgraph GH["GitHub"]
        C[Repository]
        CI[GitHub Actions CI]
        REL[Releases / HF Hub: model bundle]
    end
    subgraph COLAB["Google Colab T4/L4"]
        D[Notebook bootstrap] --> E[Stage I: Representation Learning]
        E --> F[Stage II: Candidate + Adversarial + Transport]
        F --> G[Evaluation + Export bundle]
    end
    subgraph DRIVE["Google Drive"]
        H[datasets/*.zip]
        I[runs/: checkpoints, logs]
        J[bundles/]
    end
    subgraph SERVE["Serving"]
        K[FastAPI Inference Service]
        L["Next.js Web App"]
        M[Camera Edge App]
    end
    B -- git push --> C
    C -- git clone/pull --> D
    H -- copy to /content --> E
    G --> I
    G --> J
    J --> REL
    REL --> K
    K --> L
    REL --> M
```

### 1.3. Ba lớp phần mềm

```text
┌────────────────────────────────────────────────────────────┐
│  Lớp 3 – Ứng dụng: Next.js Web App     │ Camera Edge App    │
├────────────────────────────────────────────────────────────┤
│  Lớp 2 – Backend: FastAPI (REST + WebSocket), Runtime       │
│          (PyTorch / ONNX Runtime / TensorRT)               │
├────────────────────────────────────────────────────────────┤
│  Lớp 1 – Lõi efcil: model, Stage I, Stage II, Gaussian      │
│          statistics, Mahalanobis classifier, metrics       │
└────────────────────────────────────────────────────────────┘
```

---

## 2. Quy trình làm việc Local – GitHub – Colab – Drive

### 2.1. Vòng lặp phát triển hằng ngày

```mermaid
sequenceDiagram
    participant L as Local (IDE)
    participant G as GitHub
    participant C as Colab GPU
    participant D as Google Drive
    L->>L: Viết code + pytest (CPU, dữ liệu nhỏ)
    L->>G: git push (nhánh dev)
    C->>G: git pull
    C->>D: Mount Drive, copy dataset về /content
    C->>C: Train / Stage II / Eval
    C->>D: Lưu checkpoint, log, bundle
    L->>D: Tải bundle về (Drive for Desktop)
    L->>L: Chạy FastAPI + Next.js local với bundle
```

**Quy tắc quan trọng:**

1. **Chỉ sửa code ở local.** Colab chỉ `git pull` và chạy. Tránh sửa code trực tiếp trên Colab rồi quên commit.
2. **Không commit dữ liệu, checkpoint, ảnh** vào git (dùng `.gitignore`, xem Phụ lục).
3. **Mỗi lần chạy thí nghiệm** ghi lại `git commit hash` vào thư mục run để biết kết quả thuộc phiên bản code nào.
4. Cài **Google Drive for Desktop** trên máy local để thư mục `runs/` và `bundles/` trên Drive đồng bộ về máy → API local đọc trực tiếp.

### 2.2. Chiến lược nhánh Git (đơn giản)

| Nhánh / Tag | Mục đích |
|---|---|
| `main` | Code ổn định, đã chạy được trên Colab |
| `dev` | Phát triển hằng ngày |
| `feat/<tên>` | Tính năng lớn (ví dụ `feat/video`, `feat/edge`) |
| Tag `v0.1-cifar`, `v0.2-cub`, `v1.0-defense` | Mốc quan trọng; bản `v1.0-defense` là bản dùng để bảo vệ |

---

## 3. Cấu trúc repository

```text
efcil-demo/
├── README.md
├── pyproject.toml              # khai báo package efcil (pip install -e .)
├── requirements/
│   ├── base.txt                # torch, torchvision, numpy, pyyaml...
│   ├── train.txt               # tensorboard, tqdm, pandas
│   ├── serve.txt               # fastapi, uvicorn, onnxruntime, opencv-python-headless
│   └── edge.txt                # onnxruntime / tensorrt, paho-mqtt
├── .gitignore
├── .env.example                # EFCIL_DATA_ROOT, EFCIL_RUN_ROOT, ...
├── Makefile                    # lệnh tắt: make test, make api, make web
│
├── configs/
│   ├── base.yaml               # mặc định chung
│   ├── data/cifar100.yaml
│   ├── data/cub200.yaml
│   ├── method/proposed.yaml    # r, K, eta, lambda grid, gamma
│   ├── hardware/t4.yaml        # batch size, precision fp16
│   └── hardware/l4.yaml        # batch size, precision bf16
│
├── splits/                     # task split JSON (NHỎ → commit vào git)
│   ├── cifar100_T10_seed1993.json
│   └── cub200_T10_seed1993.json
│
├── src/efcil/                  # ===== LỚP 1: LÕI THUẬT TOÁN =====
│   ├── __init__.py
│   ├── config.py               # load + merge YAML, đọc biến môi trường
│   ├── utils/                  # seed, logging, io, git hash, device/precision
│   ├── data/
│   │   ├── transforms.py       # preprocessing DÙNG CHUNG train/serve/edge
│   │   ├── cifar100.py
│   │   ├── cub200.py
│   │   └── task_split.py
│   ├── models/
│   │   ├── backbone.py         # ResNet-18 → 512-d
│   │   ├── projector.py        # Affine 512 → 64
│   │   └── efcil_net.py        # trả về (h, z)
│   ├── stage1/                 # Representation Learning (theo AdaGauss)
│   │   ├── losses.py           # CE, KD (distiller), Anti-collapse
│   │   └── trainer.py
│   ├── stage2/                 # Statistical Adaptation (đóng góp của paper)
│   │   ├── candidate.py
│   │   ├── adversarial.py
│   │   ├── ncm.py
│   │   ├── transport.py
│   │   └── adaptation.py       # orchestrator Stage II
│   ├── stats/
│   │   └── gaussian.py         # tính / cập nhật (m, mu, Sigma)
│   ├── classifier/
│   │   └── mahalanobis.py
│   ├── eval/
│   │   ├── metrics.py          # A_inc, A_last, old/new acc, forgetting
│   │   └── viz_export.py       # xuất dữ liệu cho dashboard
│   └── bundle/
│       ├── export.py           # xuất bundle (pt + onnx + npz + json)
│       └── runtime.py          # TorchRuntime / OnnxRuntime / TrtRuntime
│
├── scripts/                    # entrypoint dòng lệnh
│   ├── make_split.py
│   ├── train_incremental.py    # chạy Task 1..T, có resume
│   ├── evaluate.py
│   ├── export_bundle.py
│   └── export_onnx.py
│
├── notebooks/
│   ├── 00_colab_bootstrap.ipynb
│   ├── 01_train_cifar100.ipynb
│   ├── 02_train_cub200.ipynb
│   └── 03_demo_on_colab.ipynb  # chạy API + web tĩnh trên Colab qua tunnel
│
├── services/api/               # ===== LỚP 2: BACKEND FastAPI (chi tiết mục 11) =====
│   ├── main.py                 # app, CORS, routers, phục vụ web tĩnh
│   ├── settings.py
│   ├── deps.py                 # PredictorRegistry
│   ├── schemas.py              # Pydantic → OpenAPI → TypeScript types
│   ├── routers/                # health, bundles, predict, video, stream, research, cameras
│   └── workers/                # video jobs
│
├── web/                        # ===== LỚP 3: FRONTEND Next.js (chi tiết mục 12) =====
│   ├── package.json
│   ├── next.config.ts          # output: "export" → web/out
│   ├── src/app/                # các trang: learning, adversarial, transport, recognize,
│   │                           #   forgetting, video, live, cameras
│   ├── src/components/         # ui (shadcn), charts, media, layout
│   ├── src/lib/api/            # client + type sinh từ OpenAPI
│   └── tests/e2e/              # Playwright
│
├── edge/                       # ===== CAMERA AI =====
│   ├── camera_app.py           # capture → infer → smoothing → event
│   ├── sources.py              # USB / CSI / RTSP / file
│   ├── detector.py             # (tùy chọn) detector crop đối tượng
│   ├── publisher.py            # MQTT / webhook
│   └── ota.py                  # tải bundle mới, hot-reload
│
├── docker/
│   ├── app.Dockerfile          # multi-stage: build Next.js → FastAPI phục vụ API + web
│   ├── jetson.Dockerfile
│   ├── Caddyfile               # HTTPS + WebSocket khi deploy VPS
│   └── docker-compose.yml
│
├── tests/
│   ├── test_transport.py
│   ├── test_gaussian.py
│   ├── test_mahalanobis.py
│   ├── test_adversarial.py
│   └── test_no_replay.py       # đảm bảo không rò rỉ dữ liệu Task cũ
│
└── .github/workflows/
    ├── ci.yml                  # Python: ruff + pytest │ Web: lint + typecheck + build
    └── release.yml             # build Docker image, đẩy GHCR khi tạo tag
```

---

## 4. Thiết lập môi trường

### 4.1. Máy local (Windows)

```powershell
# 1. Python 3.11 (khớp với phiên bản Colab hiện hành – kiểm tra bằng !python --version trên Colab)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. PyTorch: bản CPU là đủ để viết code + test (huấn luyện để Colab)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Cài package ở chế độ editable + các nhóm phụ thuộc
pip install -e .
pip install -r requirements/train.txt -r requirements/serve.txt

# 4. Công cụ chất lượng code
pip install ruff pytest pre-commit nbstripout
pre-commit install
nbstripout --install          # tự xóa output notebook khi commit
```

Frontend (Node.js 20 LTS):

```powershell
# Cài Node.js 20 LTS (winget hoặc tải từ nodejs.org), kiểm tra:
node -v; npm -v

# Tạo project Next.js trong thư mục web/ (chỉ làm 1 lần)
npx create-next-app@latest web --typescript --tailwind --eslint --app --src-dir --import-alias "@/*"
cd web
npx shadcn@latest init
npm install @tanstack/react-query zustand openapi-fetch react-plotly.js plotly.js recharts react-dropzone
npm install -D openapi-typescript @types/react-plotly.js prettier vitest @playwright/test
```

Biến môi trường (file `.env`, KHÔNG commit; commit `.env.example`):

```ini
# Local: trỏ vào thư mục Drive đã đồng bộ bằng Drive for Desktop
EFCIL_DATA_ROOT=G:/My Drive/efcil/datasets
EFCIL_RUN_ROOT=G:/My Drive/efcil/runs
EFCIL_BUNDLE_DIR=G:/My Drive/efcil/bundles/cub200_T10/task_10
EFCIL_DEVICE=cpu
```

### 4.2. GitHub

1. Tạo repo `efcil-demo` (khuyến nghị **private** cho đến khi bài báo công bố).
2. Push code từ local:

```powershell
git init; git add .; git commit -m "init project skeleton"
git branch -M main
git remote add origin https://github.com/<user>/efcil-demo.git
git push -u origin main
```

3. Nếu repo private, tạo **Fine-grained Personal Access Token** chỉ có quyền `Contents: Read` cho repo này → lưu vào **Colab Secrets** với tên `GH_TOKEN` (biểu tượng chìa khóa ở thanh bên trái Colab). Tuyệt đối không dán token vào notebook.

### 4.3. Google Colab – notebook bootstrap

Mọi notebook đều bắt đầu bằng các cell sau (`notebooks/00_colab_bootstrap.ipynb`):

```python
# Cell 1 – Kiểm tra GPU
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

```python
# Cell 2 – Mount Drive
from google.colab import drive
drive.mount('/content/drive')
DRIVE_ROOT = '/content/drive/MyDrive/efcil'
```

```python
# Cell 3 – Clone / cập nhật code từ GitHub
import os
from google.colab import userdata
REPO = 'github.com/<user>/efcil-demo.git'
BRANCH = 'dev'
token = userdata.get('GH_TOKEN')          # bỏ qua nếu repo public
if not os.path.exists('/content/efcil-demo'):
    !git clone -b {BRANCH} https://{token}@{REPO} /content/efcil-demo
else:
    !cd /content/efcil-demo && git fetch && git checkout {BRANCH} && git pull
%cd /content/efcil-demo
!git log -1 --oneline
```

```python
# Cell 4 – Cài đặt (Colab đã có sẵn torch/torchvision, KHÔNG cài lại torch)
!pip install -q -e . -r requirements/train.txt
```

```python
# Cell 5 – Copy dataset từ Drive về ổ local của Colab (NHANH hơn rất nhiều)
import os
os.makedirs('/content/data', exist_ok=True)
!cp {DRIVE_ROOT}/datasets/CUB_200_2011.tgz /content/data/
!tar -xzf /content/data/CUB_200_2011.tgz -C /content/data/
os.environ['EFCIL_DATA_ROOT'] = '/content/data'
os.environ['EFCIL_RUN_ROOT']  = f'{DRIVE_ROOT}/runs'
```

```python
# Cell 6 – Chọn cấu hình phần cứng tự động
import torch
gpu = torch.cuda.get_device_name(0)
HW = 'l4' if 'L4' in gpu else 't4'
print(gpu, '->', HW)
```

> [!IMPORTANT]
> **Không đọc trực tiếp hàng nghìn ảnh nhỏ từ Drive** trong lúc train – I/O của Drive rất chậm và có thể làm GPU chờ dữ liệu phần lớn thời gian. Luôn lưu dataset dạng **một file nén** trên Drive và giải nén vào `/content/data` ở đầu mỗi phiên.

### 4.4. Khác biệt T4 và L4

| Mục | T4 (16 GB, Turing) | L4 (24 GB, Ada Lovelace) |
|---|---|---|
| Mixed precision | `fp16` + `GradScaler` | `bf16` (không cần GradScaler) |
| TF32 | Không hỗ trợ | Bật `torch.backends.cuda.matmul.allow_tf32 = True` |
| Batch size gợi ý (CUB 224px, ResNet-18) | bắt đầu 64 | bắt đầu 128 |
| Batch adversarial (Stage II) | 64–128 ảnh | 128–256 ảnh |
| `torch.compile` | Thường không đáng | Có thể thử |

Các con số trên chỉ là **điểm xuất phát**; đo thực tế và chỉnh trong `configs/hardware/*.yaml`.

> [!WARNING]
> Các phép đại số tuyến tính của Stage II (`solve`, `cholesky`, `inv`, covariance) phải chạy ở **float32/float64**, **ngoài** vùng `autocast`. Chạy bằng fp16 sẽ gây sai số lớn hoặc NaN.

```python
# efcil/utils/device.py
import torch
from contextlib import nullcontext

def autocast_ctx(precision: str):
    if precision == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    if precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()

def resolve_precision(precision: str) -> str:
    if precision != "auto" or not torch.cuda.is_available():
        return precision if torch.cuda.is_available() else "fp32"
    return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
```

---

## 5. Dữ liệu trên Google Drive

### 5.1. Cấu trúc thư mục Drive

```text
MyDrive/efcil/
├── datasets/                      # dữ liệu gốc dạng nén (chỉ đọc)
│   ├── CUB_200_2011.tgz
│   ├── cifar-100-python.tar.gz
│   └── videos/                    # video chim dùng cho demo video
│       ├── demo_bird_01.mp4
│       └── ...
├── runs/                          # mỗi lần chạy 1 thư mục
│   └── cub200_T10_proposed_seed1993_20261210-1430/
│       ├── config.yaml            # config đã merge
│       ├── git_commit.txt
│       ├── tb/                    # TensorBoard
│       ├── task_01/ ... task_10/  # checkpoint từng task (mục 9)
│       └── metrics.csv
├── bundles/                       # bundle đã xuất cho serving
│   └── cub200_T10/
│       ├── task_01/ ... task_10/
└── demo_assets/                   # ảnh/video mẫu cho dashboard
```

### 5.2. Bộ dữ liệu

| Dataset | Vai trò trong demo | Ghi chú |
|---|---|---|
| **CIFAR-100** | Debug pipeline, đối chiếu số liệu với Table 1 | `torchvision.datasets.CIFAR100(download=True)` hoặc file `.tar.gz` lưu sẵn trên Drive |
| **CUB-200-2011** | **Bộ dữ liệu demo chính** (nhận diện loài chim) | Tải từ trang Caltech, lưu `.tgz` lên Drive. Dùng `train_test_split.txt` chính thức. Backbone pretrained theo đúng protocol |
| **Video chim** | Demo video / camera | Tự quay hoặc lấy video có giấy phép phù hợp; chỉ dùng các loài thuộc 200 lớp CUB |

### 5.3. Task split

```powershell
python scripts/make_split.py --dataset cub200 --tasks 10 --seed 1993 --out splits/cub200_T10_seed1993.json
```

```json
{
  "dataset": "cub200",
  "num_tasks": 10,
  "seed": 1993,
  "class_order": [12, 87, 3, "..."],
  "tasks": [[12, 87, 3, "... 20 class"], ["..."]],
  "class_names": {"0": "Black_footed_Albatross", "...": "..."}
}
```

File split rất nhỏ → **commit vào git**. Mọi lần chạy, mọi máy đều dùng chung thứ tự lớp. Nếu bài báo dùng thứ tự lớp cụ thể của AdaGauss/FACIL thì dùng đúng thứ tự đó để so sánh công bằng.

---

## 6. Hệ thống cấu hình

Config được merge theo thứ tự: `base.yaml` → `data/*.yaml` → `method/*.yaml` → `hardware/*.yaml` → tham số dòng lệnh.

```yaml
# configs/base.yaml
seed: 1993
paths:
  data_root: ${env:EFCIL_DATA_ROOT}
  run_root: ${env:EFCIL_RUN_ROOT}
model:
  backbone: resnet18
  feat_dim: 512          # d
  proj_dim: 64           # S
eval:
  batch_size: 256
logging:
  tensorboard: true
  save_viz_samples: 16   # số ảnh adversarial lưu để HIỂN THỊ (không dùng train)
```

```yaml
# configs/method/proposed.yaml
stage1:                       # theo protocol AdaGauss – điền đúng giá trị gốc
  epochs_first_task: ???
  epochs_incremental: ???
  lr: ???
  lambda_kd: ???
  optimizer: ???
stage2:
  use_adversarial: true
  r: ???                      # số candidate / lớp cũ
  K: ???                      # số bước adversarial
  eta: ???                    # step size
  lambda_grid: [1.0e-2, 1.0e-1, 1, 10, 100, 1000, 1.0e4]
  holdout_ratio: 0.2          # chọn lambda trên cặp đặc trưng ảnh thật held-out
classifier:
  gamma: ???                  # covariance shrinkage
variants:                     # tính song song để so sánh trên dashboard
  - proposed                  # real + adversarial
  - real_only                 # chỉ ảnh thật
  - no_adapt                  # không cập nhật thống kê lớp cũ
```

> [!NOTE]
> Các ô `???` là **giá trị của bài báo / protocol AdaGauss** – bạn là tác giả nên điền đúng giá trị đã dùng. Script sẽ báo lỗi nếu còn ô `???` để tránh vô tình chạy với giá trị tự chế rồi báo cáo như kết quả của bài báo.

```yaml
# configs/hardware/t4.yaml
precision: fp16
train_batch_size: 64
adv_batch_size: 128
num_workers: 2
# configs/hardware/l4.yaml
precision: bf16
train_batch_size: 128
adv_batch_size: 256
num_workers: 4
```

---

## 7. Cài đặt lõi thuật toán (package `efcil`)

Phần này đưa ra code tham chiếu cho các module quan trọng. Quy ước **vector hàng** giống bài báo: đặc trưng có shape `[N, q]`.

### 7.1. Model: Backbone + Affine Projector

```python
# src/efcil/models/efcil_net.py
import torch
import torch.nn as nn
import torchvision

class EFCILNet(nn.Module):
    """h = backbone(x) ∈ R^{512};  z = h P^T + b ∈ R^{64}."""

    def __init__(self, feat_dim=512, proj_dim=64, pretrained=False, cifar_stem=False):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        if cifar_stem:                       # ảnh 32x32: conv3x3, bỏ maxpool
            net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
            net.maxpool = nn.Identity()
        net.fc = nn.Identity()
        self.backbone = net
        self.projector = nn.Linear(feat_dim, proj_dim)   # weight = P (S×d), bias = b

    def forward(self, x):
        h = self.backbone(x)
        z = self.projector(h)                # = h @ P.T + b
        return h, z

    @property
    def P(self):  return self.projector.weight
    @property
    def b(self):  return self.projector.bias
```

> Kiến trúc chi tiết (stem cho CIFAR, có/không ReLU trước projector, pretrained weights cho CUB) phải **khớp với AdaGauss** nếu muốn tái hiện số liệu.

### 7.2. Stage I – Representation Learning (khung)

Bài báo kế thừa toàn bộ Stage I từ AdaGauss. Khung dưới đây chỉ để định hình code; **chi tiết loss, distiller, optimizer, scheduler cần đối chiếu mã nguồn chính thức của AdaGauss** (NeurIPS 2024, Rypeść et al.).

```python
# src/efcil/stage1/losses.py
import torch
import torch.nn.functional as F

def anti_collapse_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Phác thảo L_AC: khuyến khích các phần tử đường chéo của Cholesky(cov(z)) >= 1.
    ĐỐI CHIẾU với cài đặt gốc của AdaGauss trước khi dùng."""
    z = z.float()
    cov = torch.cov(z.T) + eps * torch.eye(z.shape[1], device=z.device)
    L = torch.linalg.cholesky(cov)
    return -torch.clamp(torch.diagonal(L), max=1.0).mean()

def kd_loss(distiller, z_new, z_old):
    """KD qua learnable distiller: căn chỉnh biểu diễn mới với mô hình cũ."""
    return F.mse_loss(distiller(z_new), z_old.detach())
```

```python
# src/efcil/stage1/trainer.py (rút gọn)
def train_task(model, old_model, head, distiller, loader, cfg, task_id):
    params = list(model.parameters()) + list(head.parameters())
    if task_id > 0:
        params += list(distiller.parameters())
    opt = build_optimizer(params, cfg)              # theo protocol AdaGauss
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.precision == "fp16"))
    for epoch in range(cfg.epochs(task_id)):
        for x, y in loader:                          # CHỈ dữ liệu Task hiện tại
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with autocast_ctx(cfg.precision):
                h, z = model(x)
                loss = F.cross_entropy(head(z), y)
                if task_id > 0:
                    with torch.no_grad():
                        _, z_old = old_model(x)
                    loss = loss + cfg.lambda_kd * kd_loss(distiller, z, z_old)
            loss = loss + anti_collapse_loss(z)      # ngoài autocast (Cholesky)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        save_epoch_checkpoint(...)                   # để resume khi Colab ngắt
```

### 7.3. Gaussian statistics

```python
# src/efcil/stats/gaussian.py
import torch
from dataclasses import dataclass

@dataclass
class ClassStats:
    m: torch.Tensor      # [C, d]   backbone mean
    mu: torch.Tensor     # [C, S]   projected mean (prototype)
    Sigma: torch.Tensor  # [C, S, S] projected covariance
    class_ids: list

@torch.no_grad()
def compute_new_class_stats(H, Z, y, classes):
    """Thống kê lớp mới: tính trực tiếp từ đặc trưng ảnh Task hiện tại."""
    H, Z = H.double(), Z.double()
    m  = torch.stack([H[y == c].mean(0) for c in classes])
    mu = torch.stack([Z[y == c].mean(0) for c in classes])
    Sg = torch.stack([torch.cov(Z[y == c].T) for c in classes])
    return ClassStats(m, mu, Sg, list(classes))

@torch.no_grad()
def transport_old_stats(old: ClassStats, phi_h, phi_z, P, b) -> ClassStats:
    """Eq.(13)-(14): mean qua backbone + projector hiện tại; covariance qua Phi_z."""
    m_new  = old.m @ phi_h                                   # m_c^t = m_c^{t-1} Φ_h
    mu_new = m_new @ P.double().T + b.double()               # μ_c^t = m_c^t P_t^T + b_t
    S_new  = phi_z.T.unsqueeze(0) @ old.Sigma @ phi_z.unsqueeze(0)  # Σ^t = Φ_z^T Σ Φ_z
    return ClassStats(m_new, mu_new, S_new, old.class_ids)

def concat(a: ClassStats, b: ClassStats) -> ClassStats:
    return ClassStats(torch.cat([a.m, b.m]), torch.cat([a.mu, b.mu]),
                      torch.cat([a.Sigma, b.Sigma]), a.class_ids + b.class_ids)
```

### 7.4. Candidate Selection – Eq.(5)(6)

```python
# src/efcil/stage2/candidate.py
import torch

@torch.no_grad()
def select_candidates(Z_old_cur: torch.Tensor, mu_old: torch.Tensor, r: int):
    """Z_old_cur: [n_t, S] đặc trưng ảnh Task hiện tại qua MÔ HÌNH CŨ.
    mu_old: [C_old, S] prototype đã lưu. Trả về idx [C_old, r] và khoảng cách."""
    D = torch.cdist(mu_old.float(), Z_old_cur.float())       # [C_old, n_t]
    dist, idx = D.topk(min(r, D.shape[1]), dim=1, largest=False)
    return idx, dist
```

### 7.5. Adversarial generation + NCM filter – Eq.(7)(8)(9)

```python
# src/efcil/stage2/adversarial.py
import torch

def prototype_attack(old_model, x, target_mu, eta: float, K: int, return_trace=False):
    """Normalized gradient descent trên ẢNH, mô hình cũ cố định.
    x: [B,3,H,W] (đã normalize), target_mu: [B,S] prototype của lớp mục tiêu."""
    old_model.eval()
    for p in old_model.parameters():
        p.requires_grad_(False)
    x = x.clone().detach()
    trace = []
    for _ in range(K):
        x.requires_grad_(True)
        _, z = old_model(x)
        loss = ((z.float() - target_mu.float()) ** 2).sum(dim=1)   # L_adv per-sample
        grad, = torch.autograd.grad(loss.sum(), x)
        gnorm = grad.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
        x = (x - eta * grad / gnorm).detach()                      # chuẩn hóa từng mẫu
        if return_trace:
            trace.append(loss.detach().cpu())
    return (x, torch.stack(trace, 1)) if return_trace else x
```

```python
# src/efcil/stage2/ncm.py
import torch

@torch.no_grad()
def ncm_accept(old_model, x_adv, target_cls_idx, mu_old):
    """Chấp nhận nếu prototype gần nhất (dưới mô hình cũ) đúng là lớp mục tiêu."""
    _, z = old_model(x_adv)
    pred = torch.cdist(z.float(), mu_old.float()).argmin(dim=1)
    return pred == target_cls_idx
```

> Vì BatchNorm ở chế độ `eval`, các mẫu trong batch độc lập nhau → gradient của `loss.sum()` theo từng ảnh chính là gradient của loss riêng ảnh đó.

### 7.6. Identity-Regularized Transport – Eq.(11)(12)

```python
# src/efcil/stage2/transport.py
import torch

def estimate_transport(X_old: torch.Tensor, X_new: torch.Tensor, lam: float) -> torch.Tensor:
    """Φ = (X⁻ᵀX⁻ + λI)⁻¹ (X⁻ᵀX⁺ + λI). Giải hệ tuyến tính, KHÔNG nghịch đảo trực tiếp."""
    Xo, Xn = X_old.double(), X_new.double()
    I = torch.eye(Xo.shape[1], dtype=Xo.dtype, device=Xo.device)
    A = Xo.T @ Xo + lam * I
    B = Xo.T @ Xn + lam * I
    return torch.linalg.solve(A, B)

def select_lambda(X_old_real, X_new_real, grid, holdout_ratio=0.2, seed=0):
    """Chọn λ trên cặp đặc trưng ẢNH THẬT held-out (Sec. 4.4)."""
    g = torch.Generator().manual_seed(seed)
    n = X_old_real.shape[0]
    perm = torch.randperm(n, generator=g)
    n_val = max(1, int(n * holdout_ratio))
    va, tr = perm[:n_val], perm[n_val:]
    scores = {}
    for lam in grid:
        phi = estimate_transport(X_old_real[tr], X_new_real[tr], lam)
        pred = X_old_real[va].double() @ phi
        scores[lam] = torch.mean((pred - X_new_real[va].double()) ** 2).item()
    best = min(scores, key=scores.get)
    return best, scores
```

### 7.7. Orchestrator Stage II

```python
# src/efcil/stage2/adaptation.py (rút gọn)
def run_stage2(old_model, new_model, cur_loader, old_stats, cfg, logger):
    # 1) Đặc trưng ảnh thật Task hiện tại dưới mô hình cũ và mới
    H_o, Z_o, H_n, Z_n, imgs_idx = extract_paired(old_model, new_model, cur_loader)

    # 2) Candidate selection cho mỗi lớp cũ
    idx, d0 = select_candidates(Z_o, old_stats.mu, cfg.r)

    # 3) Adversarial + NCM (theo batch để vừa VRAM)
    adv_H_o, adv_Z_o, adv_H_n, adv_Z_n = [], [], [], []
    for batch in iterate_candidates(idx, cur_loader.dataset, cfg.adv_batch_size):
        x_adv, trace = prototype_attack(old_model, batch.x, old_stats.mu[batch.cls],
                                        cfg.eta, cfg.K, return_trace=True)
        ok = ncm_accept(old_model, x_adv, batch.cls, old_stats.mu)
        logger.log_adv(batch, trace, ok)                 # cho dashboard
        if ok.any():
            ho, zo = old_model(x_adv[ok]); hn, zn = new_model(x_adv[ok])
            adv_H_o.append(ho); adv_Z_o.append(zo); adv_H_n.append(hn); adv_Z_n.append(zn)
        # x_adv bị hủy sau vòng lặp – KHÔNG lưu để dùng cho Task sau

    # 4) Chọn λ_h, λ_z trên ảnh thật held-out
    lam_h, _ = select_lambda(H_o, H_n, cfg.lambda_grid)
    lam_z, _ = select_lambda(Z_o, Z_n, cfg.lambda_grid)

    # 5) Ước lượng lại trên toàn bộ ảnh thật + adversarial được chấp nhận
    Xh_o = cat([H_o, *adv_H_o]); Xh_n = cat([H_n, *adv_H_n])
    Xz_o = cat([Z_o, *adv_Z_o]); Xz_n = cat([Z_n, *adv_Z_n])
    phi_h = estimate_transport(Xh_o, Xh_n, lam_h)
    phi_z = estimate_transport(Xz_o, Xz_n, lam_z)

    # 6) Cập nhật thống kê lớp cũ
    new_old = transport_old_stats(old_stats, phi_h, phi_z, new_model.P, new_model.b)
    logger.log_transport(phi_h, phi_z, lam_h, lam_z, old_stats, new_old)
    return new_old, dict(phi_h=phi_h, phi_z=phi_z, lam_h=lam_h, lam_z=lam_z)
```

**Mẹo tận dụng một lần chạy cho nhiều phương án so sánh [Mở rộng demo]:** Stage II không ảnh hưởng đến Stage I (cần xác nhận lại với protocol AdaGauss bạn dùng – nếu Stage I có dùng thống kê lớp cũ thì không áp dụng được). Khi đó, với **cùng một chuỗi backbone**, có thể duy trì song song 3 bộ thống kê:

| Variant | Cách cập nhật lớp cũ |
|---|---|
| `proposed` | Φ ước lượng từ ảnh thật + adversarial được chấp nhận |
| `real_only` | Φ ước lượng chỉ từ ảnh thật |
| `no_adapt` | Giữ nguyên thống kê cũ (chỉ chiếu lại mean qua projector mới hoặc giữ nguyên hoàn toàn – ghi rõ cách chọn) |

Mỗi variant tự lan truyền thống kê qua các Task. Đây là dữ liệu cho trang **Forgetting Comparison** trên dashboard.

### 7.8. Mahalanobis classifier – Eq.(15)(16)(17)

```python
# src/efcil/classifier/mahalanobis.py
import torch
import torch.nn.functional as F

class MahalanobisClassifier:
    def __init__(self, mu: torch.Tensor, Sigma: torch.Tensor, gamma: float):
        mu, Sigma = mu.double(), Sigma.double()
        C, S, _ = Sigma.shape
        I = torch.eye(S, dtype=Sigma.dtype, device=Sigma.device)
        v_bar = Sigma.diagonal(dim1=1, dim2=2).mean(dim=1)              # tr(Σ)/S
        St = Sigma + gamma * v_bar.view(C, 1, 1) * I                    # Σ̃
        d = St.diagonal(dim1=1, dim2=2).sqrt()                          # sqrt(diag)
        R = St / (d.unsqueeze(2) * d.unsqueeze(1))                      # D^-1/2 Σ̃ D^-1/2
        self.R_inv = torch.linalg.inv(R).float()                        # tính 1 lần, cache
        self.mu_hat = F.normalize(mu, dim=1).float()

    @torch.no_grad()
    def distances(self, z: torch.Tensor) -> torch.Tensor:
        z_hat = F.normalize(z.float(), dim=1)                           # [B,S]
        delta = z_hat.unsqueeze(1) - self.mu_hat.unsqueeze(0)           # [B,C,S]
        return torch.einsum("bcs,cst,bct->bc", delta, self.R_inv, delta)

    @torch.no_grad()
    def predict(self, z, topk=5):
        D = self.distances(z)
        val, idx = D.topk(topk, dim=1, largest=False)
        return idx, val, D
```

> `R_inv` và `mu_hat` chỉ phụ thuộc thống kê → **tính trước khi xuất bundle**. Trên camera, việc phân loại chỉ còn là vài phép nhân ma trận nhỏ (C × 64 × 64), chạy được trên CPU yếu.

### 7.9. Unit test bắt buộc (chạy local, CPU)

```python
# tests/test_transport.py
import torch
from efcil.stage2.transport import estimate_transport

def test_closed_form_matches_gradient_optimum():
    torch.manual_seed(0)
    Xo, Xn, lam = torch.randn(200, 16), torch.randn(200, 16), 3.0
    phi = estimate_transport(Xo, Xn, lam)
    W = phi.clone().requires_grad_(True)
    obj = ((Xo.double() @ W - Xn.double())**2).sum() + lam * ((W - torch.eye(16))**2).sum()
    obj.backward()
    assert W.grad.abs().max() < 1e-6          # gradient = 0 tại nghiệm đóng

def test_large_lambda_gives_identity():
    Xo, Xn = torch.randn(50, 8), torch.randn(50, 8)
    phi = estimate_transport(Xo, Xn, 1e10)
    assert torch.allclose(phi, torch.eye(8, dtype=phi.dtype), atol=1e-6)

def test_exact_linear_map_recovered():
    Xo = torch.randn(1000, 8); W = torch.randn(8, 8)
    phi = estimate_transport(Xo, Xo @ W, 1e-8)
    assert torch.allclose(phi.float(), W, atol=1e-4)

# tests/test_gaussian.py: Σ sau transport vẫn đối xứng và PSD (eigvals >= -1e-8)
# tests/test_no_replay.py: dataloader Task t chỉ chứa nhãn thuộc C_t
```

---

## 8. Huấn luyện trên Colab T4/L4

### 8.1. Lệnh chạy

```python
# notebooks/02_train_cub200.ipynb – sau các cell bootstrap
!python scripts/train_incremental.py \
    --config configs/base.yaml configs/data/cub200.yaml \
             configs/method/proposed.yaml configs/hardware/{HW}.yaml \
    --split splits/cub200_T10_seed1993.json \
    --run-name cub200_T10_proposed_seed1993 \
    --resume auto
```

`train_incremental.py` thực hiện:

```text
for t in 1..T:
    if task_t đã hoàn tất trên Drive: bỏ qua (resume)
    Stage I: train model_t trên D_t (resume theo epoch nếu bị ngắt)
    if t == 1: tính stats lớp Task 1
    else:      Stage II (cho từng variant) → cập nhật stats lớp cũ; tính stats lớp mới
    Evaluate trên test set của mọi lớp đã học (từng variant)
    Lưu checkpoint task_t lên Drive + ghi metrics.csv + TensorBoard
    Export bundle task_t
```

### 8.2. Chống mất tiến trình khi Colab ngắt

- Lưu checkpoint **mỗi epoch** (`last.pt`, ghi đè) và **mỗi Task** (giữ lại).
- Ghi file theo kiểu atomic: lưu `*.tmp` rồi `os.replace` để tránh file hỏng nếu bị ngắt giữa chừng.
- `--resume auto`: đọc `progress.json` trong thư mục run để biết đang ở Task/epoch nào.
- Theo dõi bằng TensorBoard ngay trong Colab: `%load_ext tensorboard` → `%tensorboard --logdir {DRIVE_ROOT}/runs`.

### 8.3. Thứ tự thực nghiệm khuyến nghị

1. **CIFAR-100, T=10, 1 seed** → kiểm tra pipeline, so sánh gần đúng với Table 1.
2. **CUB-200, T=10, 1 seed** → tạo bundle demo đầu tiên (dùng ngay cho dashboard).
3. CUB-200 / CIFAR-100 nhiều seed, T=20, ablation → số liệu cho slide.
4. (Tùy chọn) TinyImageNet, ImageNet-100.

---

## 9. Checkpoint, log và Model Bundle

### 9.1. Checkpoint huấn luyện (trên Drive, phục vụ training/resume)

```text
runs/<run>/task_03/
├── model.pt                 # state_dict model hiện tại (+ head, distiller nếu cần)
├── stats_proposed.pt        # ClassStats (m, mu, Sigma) – thống kê GỐC, chưa shrink
├── stats_real_only.pt
├── stats_no_adapt.pt
├── transport.pt             # phi_h, phi_z, lam_h, lam_z, scores grid
├── classes.json             # class ids/names đã học đến task này
├── metrics.json             # acc tổng, old/new acc, per-class acc, từng variant
└── viz/                     # dữ liệu nhỏ CHỈ để hiển thị
    ├── stage2_log.json      # số candidate, accepted/rejected, loss trace, d0, d_K
    ├── adv_samples/*.png    # vài ảnh trước/sau tấn công (thumbnail)
    └── pca_points.npz       # đặc trưng test (subset) chiếu PCA 2D + ellipse
```

> [!IMPORTANT]
> `viz/adv_samples` là **ảnh minh họa** (một số ít thumbnail) cho dashboard, **không bao giờ** được nạp lại vào quá trình huấn luyện. Ghi rõ điều này trong README và khi trình bày để hội đồng không hiểu nhầm là exemplar replay.

### 9.2. Model Bundle (phục vụ serving & camera)

```text
bundles/cub200_T10/task_10/
├── manifest.json            # version, dataset, task, method, git commit, sha256 từng file
├── model.pt                 # TorchScript hoặc state_dict (cho TorchRuntime)
├── model.onnx               # outputs: h [B,512], z [B,64]; dynamic batch
├── stats.npz                # mu_hat, R_inv (đã tính sẵn) + m, mu, Sigma (gốc)
├── stats_variants.npz       # (tùy chọn) cho trang so sánh
├── classes.json             # id → tên lớp (+ tên tiếng Việt, ảnh đại diện)
├── preprocess.json          # resize, crop, mean, std, RGB – dùng chung mọi runtime
└── calibration.json         # [Mở rộng] ngưỡng "Unknown" (open-set)
```

```python
# scripts/export_onnx.py (rút gọn)
model.eval()
dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy, "model.onnx",
                  input_names=["image"], output_names=["h", "z"],
                  dynamic_axes={"image": {0: "B"}, "h": {0: "B"}, "z": {0: "B"}},
                  opset_version=17)
# Kiểm tra: |z_torch - z_onnx|.max() < 1e-3 và top-1 trùng khớp trên 500 ảnh test
```

Lưu trữ bundle để deploy:

- **Hugging Face Hub** (model repo, private hoặc public) – tiện nhất cho HF Spaces và camera tải về (OTA).
- Hoặc **GitHub Releases** (đính kèm file `.zip` của bundle theo tag).
- Không đưa bundle vào git thường (dùng Git LFS nếu bắt buộc).

---

## 10. Đánh giá, baseline và ablation

### 10.1. Metric

| Metric | Bài báo báo cáo | Hiển thị trên dashboard |
|---|---|---|
| A_last, A_inc | ✅ | Bảng + đường accuracy theo Task |
| Old / New class accuracy | – | Biểu đồ cột theo Task |
| Forgetting theo lớp | – | Heatmap lớp × Task |
| Adversarial acceptance rate | – | Theo Task, theo lớp |
| Transport alignment error (held-out) | – | Theo λ (đường cong chọn λ) |
| ‖Φ_h − I‖_F, ‖Φ_z − I‖_F | – | Theo Task |

### 10.2. So sánh

| Phương án | Nguồn |
|---|---|
| No adaptation | Variant `no_adapt` (cùng run) |
| Real-only transport | Variant `real_only` (cùng run) |
| AdaGauss | Chạy code gốc AdaGauss theo cùng split/seed |
| Proposed (Ours + AdvAttack) | Variant `proposed` |

> [!CAUTION]
> Trên slide và dashboard luôn **tách bạch** "Số liệu trong bài báo" (Table 1) và "Kết quả chạy lại trong demo này". Không chọn hyperparameter dựa trên test set.

---

## 11. Inference Service (FastAPI)

Service là cầu nối chung cho dashboard, ứng dụng web khác và camera.

### 11.1. Endpoint

| Method | Endpoint | Chức năng |
|---|---|---|
| GET | `/health` | Kiểm tra sống, thiết bị, runtime |
| GET | `/bundles` | Danh sách bundle/task có sẵn |
| POST | `/bundles/load` | Chọn bundle đang dùng (ví dụ `task_05`, variant `proposed`) |
| GET | `/classes` | Danh sách lớp đã học |
| POST | `/predict/image` | Upload ảnh → top-k, khoảng cách Mahalanobis |
| POST | `/predict/video` | Upload video → kết quả theo frame + tổng hợp |
| WS | `/ws/stream` | Nhận frame JPEG liên tục → trả kết quả realtime (webcam/camera) |
| POST | `/predict/compare` | Một ảnh → dự đoán qua mọi task/variant (cho trang so sánh) |

### 11.2. Runtime trừu tượng

```python
# src/efcil/bundle/runtime.py
class BaseRuntime:
    def features(self, batch_np) -> "np.ndarray":   # trả về z [B,64]
        raise NotImplementedError

class TorchRuntime(BaseRuntime): ...      # dev, Colab GPU
class OnnxRuntime(BaseRuntime): ...       # server CPU, HF Spaces, Raspberry Pi
class TensorRTRuntime(BaseRuntime): ...   # Jetson

class Predictor:
    def __init__(self, bundle_dir, runtime="onnx"):
        self.pre = Preprocessor.from_json(f"{bundle_dir}/preprocess.json")
        self.rt = make_runtime(runtime, bundle_dir)
        s = np.load(f"{bundle_dir}/stats.npz")
        self.mu_hat, self.R_inv = s["mu_hat"], s["R_inv"]
        self.classes = load_json(f"{bundle_dir}/classes.json")

    def predict(self, images_rgb, topk=5):
        z = self.rt.features(self.pre(images_rgb))
        D = mahalanobis_np(z, self.mu_hat, self.R_inv)     # numpy, không cần torch
        ...
```

Như vậy **cùng một `Predictor`** chạy trên Colab, laptop, server và camera; chỉ khác `runtime`.

### 11.3. Xử lý video

```python
def predict_video(path, predictor, fps_sample=1.0, max_frames=300, batch=32):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps / fps_sample)))
    frames, stamps, i = [], [], 0
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok: break
        if i % step == 0:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); stamps.append(i / fps)
        i += 1
    D = np.concatenate([predictor.distances(frames[k:k+batch])
                        for k in range(0, len(frames), batch)])
    video_label = np.median(D, axis=0).argmin()        # [Mở rộng demo] median distance
    return stamps, D, video_label
```

Chạy local: `uvicorn services.api.main:app --reload --port 8000`.

---

## 12. Giao diện người dùng (Streamlit Dashboard)

### 12.1. Lý do chọn Streamlit + FastAPI

- **Streamlit:** dựng nhanh dashboard khoa học (chart, heatmap, upload ảnh/video), phù hợp trình bày hội đồng.
- **FastAPI:** API chuẩn để camera/ứng dụng khác dùng lại. Dashboard có 2 chế độ: gọi trực tiếp `Predictor` (chạy offline, đơn giản) hoặc gọi qua API (khi deploy tách dịch vụ). Chọn bằng biến `EFCIL_UI_MODE=local|api`.
- Khi cần sản phẩm thương mại có thể thay Streamlit bằng React/Next.js mà **không đổi API**.

### 12.2. Các trang

| Trang | Nội dung chính | Dữ liệu |
|---|---|---|
| **Home** | Tóm tắt bài toán EFCIL, sơ đồ Stage I/II, đóng góp, chọn bundle & variant (sidebar) | `manifest.json` |
| **1. Learning Process** | Timeline Task 1→T; lớp mới mỗi Task (ảnh đại diện); đường A_t của 3 variant + AdaGauss; old/new accuracy; bảng A_last, A_inc (tách số liệu paper vs demo) | `metrics.json` |
| **2. Adversarial Visualization** | Chọn Task + lớp cũ → prototype; danh sách candidate và d₀; ảnh trước/sau; đường loss qua K bước; badge **NCM Accepted/Rejected**; tỉ lệ chấp nhận theo lớp | `viz/stage2_log.json`, `adv_samples` |
| **3. Transport & Gaussian** | Heatmap Φ_z (64×64), Φ_h (512×512, có zoom); ‖Φ−I‖_F theo Task; đường cong chọn λ; PCA 2D với ellipse Gaussian **trước/sau** cập nhật so với phân bố thật của test set | `transport.pt`, `pca_points.npz` |
| **4. Image Recognition** | Upload/chụp ảnh → nhãn, top-5, bar chart khoảng cách Mahalanobis; slider chọn checkpoint Task; hiển thị Task mà lớp dự đoán được học | API `/predict/image` |
| **5. Forgetting Comparison** ⭐ | Một ảnh của lớp cũ (Task 1) → ma trận dự đoán **Task 1…T × {no_adapt, real_only, proposed}**, tô xanh/đỏ đúng/sai. Minh chứng trực quan nhất cho đóng góp của bài báo | `/predict/compare` |
| **6. Video Recognition** | Upload video → timeline dự đoán theo timestamp, top-1 theo frame, nhãn tổng hợp toàn video, video có overlay | `/predict/video` |
| **7. Live Camera** | Webcam qua `streamlit-webrtc` hoặc URL RTSP; overlay nhãn + độ tin cậy; làm mượt theo thời gian; FPS/latency | `/ws/stream` |

### 12.3. Khung code dashboard

```python
# apps/dashboard/pages/4_Image_Recognition.py (rút gọn)
import streamlit as st, plotly.express as px
from PIL import Image
from components.state import get_predictor, sidebar_bundle_picker

st.set_page_config(page_title="Image Recognition", layout="wide")
bundle, variant = sidebar_bundle_picker()
pred = get_predictor(bundle, variant)              # @st.cache_resource

file = st.file_uploader("Tải ảnh chim", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    res = pred.predict([img], topk=5)[0]
    c1, c2 = st.columns([1, 1])
    c1.image(img, caption="Ảnh đầu vào", use_container_width=True)
    c2.metric("Dự đoán", res.top1_name, help=f"Học ở Task {res.top1_task}")
    c2.plotly_chart(px.bar(x=res.topk_dist, y=res.topk_names, orientation="h",
                           labels={"x": "Mahalanobis distance (nhỏ = phù hợp)", "y": ""}))
```

Chạy local:

```powershell
streamlit run apps/dashboard/Home.py
```

### 12.4. Yêu cầu UX cho buổi bảo vệ

- Có **chế độ trình chiếu**: font lớn, ẩn sidebar, mỗi trang một thông điệp.
- Chuẩn bị sẵn **thư viện ảnh/video mẫu** trong `demo_assets/` (nút "Dùng ảnh mẫu") – không phụ thuộc mạng hay việc tìm ảnh lúc trình bày.
- Mọi biểu đồ có chú thích: "số liệu bài báo" hay "kết quả demo".
- Có tooltip giải thích ký hiệu (m_c, μ_c, Σ_c, Φ_h, Φ_z) bằng tiếng Việt.

---

## 13. Deploy

### 13.1. Bốn môi trường chạy

| Môi trường | Khi nào dùng | Cách chạy |
|---|---|---|
| **Laptop offline** ⭐ | **Buổi bảo vệ** (không phụ thuộc Internet) | `docker compose up` hoặc `make ui` với bundle đã tải sẵn |
| **Colab + tunnel** | Demo cần GPU (ví dụ chạy Stage II trực tiếp) | Notebook `03_demo_on_colab.ipynb` |
| **Hugging Face Spaces** | Link public cho hội đồng/reviewer xem trước | Docker Space, CPU, ONNX Runtime |
| **VPS / server riêng** | Lâu dài, kết nối camera | Docker Compose + reverse proxy (Caddy/Nginx, HTTPS) |

### 13.2. Docker

```dockerfile
# docker/dashboard.Dockerfile
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY requirements ./requirements
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -e . -r requirements/serve.txt -r requirements/ui.txt
COPY apps ./apps
COPY services ./services
ENV EFCIL_UI_MODE=local EFCIL_RUNTIME=onnx
EXPOSE 8501
CMD ["streamlit", "run", "apps/dashboard/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```yaml
# docker/docker-compose.yml
services:
  api:
    build: { context: .., dockerfile: docker/api.Dockerfile }
    environment: [EFCIL_BUNDLE_ROOT=/bundles, EFCIL_RUNTIME=onnx]
    volumes: ["../bundles:/bundles:ro"]
    ports: ["8000:8000"]
  dashboard:
    build: { context: .., dockerfile: docker/dashboard.Dockerfile }
    environment: [EFCIL_UI_MODE=api, EFCIL_API_URL=http://api:8000, EFCIL_BUNDLE_ROOT=/bundles]
    volumes: ["../bundles:/bundles:ro"]
    ports: ["8501:8501"]
    depends_on: [api]
```

### 13.3. Hugging Face Spaces

1. Tạo Space loại **Docker**, đặt cổng `8501` trong `README.md` của Space (`app_port: 8501`).
2. Đặt bundle trên HF Hub (model repo); Space tải về lúc khởi động bằng `huggingface_hub.snapshot_download` (token lưu trong **Space Secrets** nếu repo private).
3. Đồng bộ code: GitHub Action push sang Space khi tạo tag `v*`, hoặc Space là một remote git thứ hai.
4. Lưu ý: CPU miễn phí đủ cho ảnh và video ngắn; webcam qua WebRTC trên cloud có thể cần TURN server – với buổi bảo vệ hãy dùng webcam ở **bản local**.

### 13.4. Chạy dashboard từ Colab

```python
# notebooks/03_demo_on_colab.ipynb
!pip install -q -e . -r requirements/serve.txt -r requirements/ui.txt
!nohup streamlit run apps/dashboard/Home.py --server.port 8501 > ui.log 2>&1 &
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
!chmod +x cloudflared && ./cloudflared tunnel --url http://localhost:8501
# cloudflared in ra một URL *.trycloudflare.com – mở URL đó trên trình duyệt
```

URL tạm thời sẽ mất khi phiên Colab kết thúc → chỉ dùng cho thử nghiệm, không dùng làm phương án chính khi bảo vệ.

### 13.5. CI/CD với GitHub Actions

```yaml
# .github/workflows/ci.yml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
      - run: pip install -e . -r requirements/serve.txt ruff pytest
      - run: ruff check src tests
      - run: pytest -q
```

---

## 14. Lộ trình tích hợp Camera AI

### 14.1. Vì sao phương pháp phù hợp với camera

- **Exemplar-free = bảo vệ quyền riêng tư:** hệ thống không cần lưu ảnh lịch sử, chỉ lưu thống kê (m, μ, Σ). Bộ nhớ thống kê chỉ cỡ `C × (d + S + S²)` số thực – với 200 lớp khoảng 200 × (512 + 64 + 4096) ≈ 0,93 triệu số (~3,7 MB float32).
- **Inference nhẹ:** ResNet-18 + phép Mahalanobis với `R_inv` tính sẵn.
- **Cập nhật lớp mới không cần dữ liệu cũ:** phù hợp camera lắp đặt lâu dài, cần học thêm đối tượng theo thời gian.

### 14.2. Kiến trúc Edge – Cloud

```mermaid
flowchart LR
    subgraph EDGE["Camera AI (thiết bị biên)"]
        S[Cảm biến: CSI / USB / RTSP] --> P[Tiền xử lý]
        P --> DET["Detector (tùy chọn): tìm và crop đối tượng"]
        DET --> CLS["EFCIL Classifier: ONNX/TensorRT + Mahalanobis"]
        CLS --> OS["Open-set: Known / Unknown"]
        OS --> TS[Làm mượt theo thời gian / tracking]
        TS --> EV[Sự kiện: MQTT / Webhook / màn hình]
        OS -- "Unknown + người dùng gán nhãn" --> Q[Hàng đợi dữ liệu lớp mới]
    end
    subgraph CLOUD["Server huấn luyện (Colab → GPU server)"]
        Q -- upload ảnh LỚP MỚI --> TR["Stage I + Stage II (Task mới)"]
        TR --> BN[Bundle mới: model + stats]
    end
    BN -- OTA, kiểm tra sha256 --> CLS
```

Luồng học tăng dần ngoài thực địa:

1. Camera gặp đối tượng **Unknown** (khoảng cách Mahalanobis nhỏ nhất vượt ngưỡng).
2. Người vận hành gán nhãn một nhóm ảnh lớp mới → gửi lên server. **Chỉ dữ liệu lớp mới** được gửi.
3. Server chạy một Task EFCIL mới (Stage I + Stage II), đánh giá, xuất bundle.
4. Camera tải bundle qua OTA, kiểm tra chữ ký/sha256, **hot-reload** không cần khởi động lại.
5. Server xóa ảnh lớp mới sau khi học xong (tuân thủ tinh thần exemplar-free).

### 14.3. Lựa chọn phần cứng

| Nền tảng | Runtime | Định dạng model | Nhận xét |
|---|---|---|---|
| **NVIDIA Jetson Orin Nano / Orin NX** | TensorRT, ONNX Runtime GPU | ONNX → TensorRT engine (FP16/INT8) | **Khuyến nghị** cho prototype: hỗ trợ PyTorch/CUDA tốt, chuyển đổi dễ nhất |
| **Raspberry Pi 5 + AI HAT+ (Hailo-8L / Hailo-8)** | HailoRT | ONNX → HEF (INT8, Hailo Dataflow Compiler) | Giá thấp; cần lượng tử hóa INT8, quy trình compile riêng |
| **Rockchip RK3588 (NPU)** | RKNN Runtime | ONNX → RKNN (INT8) | Phổ biến trong camera thương mại Trung Quốc/IPC |
| **Raspberry Pi 5 (chỉ CPU)** | ONNX Runtime CPU | ONNX | Đủ cho vài FPS ở 224px; phù hợp demo phần cứng tối giản |
| **Camera IP có sẵn + mini PC** | ONNX Runtime / OpenVINO | ONNX / OpenVINO IR | Không cần sửa camera; đọc luồng RTSP |

### 14.4. Những điều cần lưu ý khi đưa lên phần cứng

1. **Lượng tử hóa làm thay đổi đặc trưng.** Thống kê Gaussian được tính bằng model FP32; khi chạy INT8, đặc trưng z bị lệch. Cách xử lý: (a) ưu tiên FP16; (b) nếu INT8, kiểm tra accuracy trên tập validation và cân nhắc **tính lại thống kê lớp mới / hiệu chỉnh** bằng model đã lượng tử hóa; (c) giữ phần Mahalanobis ở FP32 trên CPU.
2. **Preprocessing phải giống hệt** lúc train (`preprocess.json`): thứ tự RGB/BGR, resize, crop, mean/std.
3. **Ảnh camera khác ảnh dataset** (domain shift: góc nhìn, ánh sáng, độ phân giải). Dùng detector để crop đối tượng trước khi phân loại – CUB là ảnh chim chiếm phần lớn khung hình, frame camera thì không.
4. **Open-set [Mở rộng]:** hiệu chỉnh ngưỡng từ phân bố khoảng cách của dự đoán đúng trên validation (ví dụ phân vị 95%), lưu vào `calibration.json`.
5. **Làm mượt theo thời gian:** EMA khoảng cách qua các frame hoặc bỏ phiếu theo track (ByteTrack) để tránh nhãn nhảy liên tục.
6. **Chế độ học nhẹ trên thiết bị [Mở rộng]:** nếu chỉ thêm lớp mới **mà không train lại backbone**, camera có thể tự tính (m, μ, Σ) của lớp mới từ vài chục ảnh và thêm vào bộ thống kê ngay lập tức (giống FeCAM với backbone cố định). Đây **không phải** phương pháp của bài báo, nhưng là tính năng bổ trợ hữu ích; bản cập nhật đầy đủ (có transport) vẫn chạy trên server.

### 14.5. Khung chương trình camera

```python
# edge/camera_app.py (rút gọn)
from efcil.bundle.runtime import Predictor
from edge.sources import open_source
from edge.publisher import MqttPublisher
from edge.ota import BundleWatcher

pred = Predictor("/opt/efcil/bundle", runtime="tensorrt")   # hoặc "onnx"
watcher = BundleWatcher(url=CFG.ota_url, on_update=pred.reload)
pub = MqttPublisher(CFG.mqtt)
ema = None
for frame in open_source(CFG.source):          # "rtsp://..." | 0 | "/dev/video0" | file
    crops = detector(frame) if CFG.use_detector else [frame]
    D = pred.distances(crops)                  # [n, C]
    ema = D if ema is None else 0.7 * ema + 0.3 * D
    label, dist = decide(ema, pred.calibration)  # Known / Unknown
    pub.publish({"label": label, "distance": float(dist), "ts": now()})
    watcher.poll()
```

### 14.6. Lộ trình theo giai đoạn

| Giai đoạn | Mục tiêu | Kết quả |
|---|---|---|
| E0 | Demo webcam laptop qua web app | Trang `/live/` chạy realtime qua WebSocket |
| E1 | ONNX Runtime trên Raspberry Pi 5 / mini PC + webcam USB | `camera_app.py` chạy độc lập, gửi MQTT |
| E2 | Jetson Orin + TensorRT FP16 + detector | Realtime, có crop đối tượng, tracking |
| E3 | Open-set + gán nhãn lớp mới + OTA | Vòng học tăng dần khép kín Edge–Cloud |
| E4 | Đóng gói phần cứng (vỏ, nguồn, camera CSI) | Prototype Camera AI |

---

## 15. Kịch bản trình bày trước hội đồng

Thời lượng gợi ý: 10–12 phút demo.

| Phút | Trang | Thông điệp |
|---|---|---|
| 0–1 | Overview | Bài toán: học lớp mới, không lưu ảnh cũ, thống kê lớp cũ bị lỗi thời khi feature space thay đổi |
| 1–3 | Learning Process | Học 10 Task × 20 loài chim; đường accuracy: proposed giữ tốt hơn no_adapt / real_only |
| 3–5 | **Forgetting Comparison** | Ảnh loài học ở Task 1 → qua các Task, no_adapt bắt đầu sai, proposed vẫn đúng |
| 5–7 | Adversarial Visualization | Ảnh Task hiện tại được "kéo" về gần prototype cũ trong feature space; NCM lọc mẫu không đạt |
| 7–9 | Transport & Gaussian | Φ gần identity ở hướng ít quan sát; ellipse Gaussian sau cập nhật khớp phân bố thật hơn |
| 9–10 | Image / Video | Upload ảnh/video chim ngoài dataset |
| 10–12 | Live Camera + Roadmap | Webcam realtime; định hướng Camera AI bảo vệ quyền riêng tư |

**Phương án dự phòng:** quay sẵn video màn hình toàn bộ demo; chạy offline trên laptop; mang theo ổ USB có bundle + Docker image.

---

## 16. Lộ trình thực hiện và checklist

```mermaid
flowchart LR
    W1["Tuần 1: Repo, môi trường, data, split"] --> W2["Tuần 2: Model + Stage I CIFAR"]
    W2 --> W3["Tuần 3: Stage II + unit test"]
    W3 --> W4["Tuần 4: Eval CIFAR, đối chiếu Table 1"]
    W4 --> W5["Tuần 5: CUB-200 + bundle"]
    W5 --> W6["Tuần 6: FastAPI + khung Next.js + trang Recognize"]
    W6 --> W7["Tuần 7: Trang visualize, Forgetting, Video, Live"]
    W7 --> W8["Tuần 8: Docker, HF Space, Playwright e2e"]
    W8 --> W9["Tuần 9: Tổng duyệt, slide, edge prototype"]
```

### Checklist

**Hạ tầng**
- [ ] Repo GitHub, `.gitignore`, pre-commit, nbstripout
- [ ] `pyproject.toml`, `pip install -e .` chạy được local và Colab
- [ ] Drive: `datasets/`, `runs/`, `bundles/`; Drive for Desktop đồng bộ về local
- [ ] Colab Secrets `GH_TOKEN` (nếu private), notebook bootstrap
- [ ] CI GitHub Actions xanh

**Thuật toán**
- [ ] Task split JSON cố định, commit vào git
- [ ] EFCILNet (h 512, z 64) khớp AdaGauss
- [ ] Stage I theo đúng protocol AdaGauss
- [ ] Candidate selection, adversarial, NCM
- [ ] Transport + chọn λ held-out
- [ ] Mean / covariance transport
- [ ] Mahalanobis classifier
- [ ] Unit test: transport, PSD, no-replay
- [ ] 3 variant thống kê song song

**Thực nghiệm**
- [ ] CIFAR-100 T=10 chạy hết 10 Task, resume hoạt động
- [ ] CUB-200 T=10, bundle task_01…task_10
- [ ] Bảng kết quả tách biệt số liệu paper và demo

**Ứng dụng**
- [ ] Export ONNX, kiểm tra sai số so với PyTorch
- [ ] FastAPI đủ endpoint
- [ ] Type TypeScript sinh từ OpenAPI, CI kiểm tra đồng bộ
- [ ] Web Next.js 8 trang (Overview, Learning, Adversarial, Transport, Recognize, Forgetting, Video, Live)
- [ ] Chế độ trình chiếu + chạy offline (font, Plotly không dùng CDN)
- [ ] Playwright e2e chạy hết kịch bản demo
- [ ] Docker Compose chạy offline trên laptop
- [ ] HF Space public
- [ ] Webcam realtime
- [ ] (Tùy chọn) Chạy trên Raspberry Pi / Jetson

---

## 17. Rủi ro thường gặp và cách xử lý

| Rủi ro | Triệu chứng | Cách xử lý |
|---|---|---|
| Colab ngắt phiên | Mất tiến trình train | Checkpoint mỗi epoch lên Drive, `--resume auto` |
| Đọc data từ Drive chậm | GPU usage thấp | Copy file nén về `/content`, giải nén local |
| NaN ở Stage II / classifier | Cholesky/solve lỗi | Tính bằng float64 ngoài autocast; kiểm tra Σ đối xứng `(Σ+Σᵀ)/2` |
| Hết VRAM khi adversarial | CUDA OOM | Giảm `adv_batch_size`, xử lý candidate theo lô |
| Accept rate quá thấp | Ít mẫu adversarial | Kiểm tra η, K, ảnh đang ở không gian đã normalize; log d₀ và d_K |
| Kết quả demo khác paper | A_last thấp hơn nhiều | Đối chiếu từng chi tiết Stage I với AdaGauss; kiểm tra class order, preprocessing |
| Preprocessing lệch giữa train và serve | Ảnh upload bị dự đoán sai hàng loạt | Dùng chung `transforms.py` và `preprocess.json` |
| Code Colab khác code local | Không tái lập được | Chỉ sửa ở local; lưu git hash trong mỗi run |
| Lộ token | Mất quyền kiểm soát repo | Colab/HF Secrets; token fine-grained, chỉ đọc |
| Mạng hỏng khi bảo vệ | Không mở được demo | Bản offline trên laptop + video quay sẵn |
| Lỗi CORS khi dev | Trình duyệt báo `blocked by CORS policy` | Đặt `EFCIL_CORS_ORIGINS` gồm `http://localhost:3000`; production dùng cùng origin |
| Webcam không bật được | `getUserMedia` bị từ chối | Chỉ chạy trên HTTPS hoặc `localhost`; kiểm tra quyền camera của trình duyệt |
| WebSocket rớt sau proxy | Live camera đứng hình | Dùng Caddy (tự hỗ trợ WS) hoặc cấu hình `Upgrade` header trên Nginx; client tự kết nối lại |
| Frontend dùng type cũ | Lỗi runtime khi đổi schema API | Sinh lại `schema.d.ts`, CI so sánh với bản commit |
| Lỗi `window is not defined` | Build Next.js thất bại | Import Plotly/webcam component bằng `dynamic(..., { ssr: false })` |

---

## 18. Phụ lục: file mẫu

### 18.1. `.gitignore`

```gitignore
# Python
__pycache__/
*.py[cod]
.venv/
*.egg-info/
.env
# Dữ liệu & kết quả (để trên Drive / HF Hub)
data/
datasets/
runs/
bundles/
checkpoints/
*.pt
*.pth
*.onnx
*.engine
*.npz
*.tgz
*.zip
*.mp4
# Frontend
web/node_modules/
web/.next/
web/out/
web/.env.local
web/playwright-report/
# Notebook
.ipynb_checkpoints/
# IDE
.vscode/
.idea/
```

### 18.2. `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "efcil"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["numpy", "pyyaml", "pillow", "tqdm"]   # torch cài riêng theo môi trường

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
line-length = 100
```

### 18.3. `requirements/*.txt`

```text
# train.txt
tensorboard
pandas
matplotlib
scikit-learn
# serve.txt
fastapi
uvicorn[standard]
python-multipart
onnx
onnxruntime
opencv-python-headless
huggingface_hub
pydantic-settings
# edge.txt
onnxruntime
opencv-python-headless
paho-mqtt
```

### 18.4. `Makefile` (dùng được với `make` trên Git Bash/WSL; trên PowerShell gõ trực tiếp lệnh)

```makefile
test:      ; pytest -q
lint:      ; ruff check src tests
api:       ; uvicorn services.api.main:app --reload --port 8000
web:       ; cd web && npm run dev
web-build: ; cd web && npm run build
types:     ; cd web && npx openapi-typescript http://localhost:8000/openapi.json -o src/lib/api/schema.d.ts
compose:   ; docker compose -f docker/docker-compose.yml up --build
onnx:      ; python scripts/export_onnx.py --bundle $(BUNDLE)
```

---

### Ghi chú cuối

- Toàn bộ code trong tài liệu là **code tham chiếu** để định hình kiến trúc; các chi tiết Stage I và các hyperparameter (r, K, η, λ grid, γ) cần điền đúng theo bài báo / protocol AdaGauss mà bạn đã dùng.
- Phần video, webcam, open-set, học nhẹ trên thiết bị và tích hợp camera là **mở rộng kỹ thuật của demo**; khi trình bày cần nói rõ đây không phải đóng góp phương pháp của bài báo.

