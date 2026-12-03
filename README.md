# EFCIL Demo – Identity-Regularized Transport (Next.js + FastAPI + Colab GPU + Edge AI)

Hệ thống trình diễn và thực nghiệm cho bài báo **Exemplar-Free Class-Incremental Learning (EFCIL)** với cơ chế **Identity-Regularized Linear Transport**, thiết kế theo kiến trúc 3 lớp:

1. **Lõi thuật toán (`src/efcil/`)**: ResNet-18 ($d=512$) + Affine Projector ($S=64$), Stage I (Representation Learning), Stage II (Candidate Selection, Prototype Adversarial, NCM Filter, Identity-Regularized Transport $\Phi_h, \Phi_z$, cập nhật giải tích $m_c, \mu_c, \Sigma_c$), Mahalanobis Classifier và xuất **Model Bundle** (ONNX + tham số tính sẵn).
2. **Backend (`services/api/`)**: FastAPI phục vụ REST (`/api/*`), WebSocket webcam thời gian thực (`/ws/predict`), trực quan hóa nghiên cứu và quản trị đội thiết bị Camera AI.
3. **Frontend (`web/`) & Thiết bị biên (`edge/`)**: Giao diện Next.js (TypeScript + Tailwind CSS) 9 trang có chế độ trình chiếu hội đồng, cùng ứng dụng `edge/camera_app.py` sẵn sàng tích hợp lên Jetson / Raspberry Pi.

---

## Phần A – Chạy ngay Giao diện trên Máy Local (5 phút, chưa cần đợi Colab train)

Dự án đã đi kèm sẵn bộ dữ liệu mô phỏng toán học `cub200_demo` (10 Task, 200 loài chim) để bạn bật lên kiểm tra toàn bộ 9 trang giao diện ngay lập tức trên máy tính cá nhân.

### Bước 1: Tạo môi trường ảo Python & cài thư viện serving

Mở **PowerShell** tại `d:\Demo`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -e . -r requirements/serve.txt pytest

# Kiểm tra 9 bài unit test toán học & bundle
python tests/run_all.py

# (Nếu muốn tạo lại dữ liệu mẫu cub200_demo)
python scripts/generate_demo_bundle.py
```

### Bước 2: Khởi động Backend FastAPI (Terminal 1)

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn services.api.main:app --reload --port 8000
```

- Mở `http://localhost:8000/docs` để xem tài liệu OpenAPI tương tác.

### Bước 3: Khởi động Frontend Next.js (Terminal 2)

Mở một cửa sổ PowerShell thứ hai tại `d:\Demo\web`:

```powershell
cd d:\Demo\web
copy .env.local.example .env.local
npm install
npm run dev
```

- Mở trình duyệt tại **`http://localhost:3000`**.
- Nhấn phím **`P`** để bật **Chế độ Trình chiếu Hội đồng** và dùng phím **`←` / `→`** để chuyển trang theo kịch bản bảo vệ.

---

## Phần B – Kết hợp Code Local + GitHub + Google Colab (T4/L4) + Google Drive

Đây là quy trình chuẩn để bạn **sửa code ở Local**, **huấn luyện bằng GPU T4/L4 trên Colab**, lưu dữ liệu/checkpoint trên **Google Drive**, và **nạp kết quả thực nghiệm thẳng vào giao diện Local**.

### Bước 1: Đẩy code từ Local lên GitHub

Tại `d:\Demo`:

```powershell
git init
git add .
git commit -m "feat: initial EFCIL demo framework (efcil + FastAPI + Next.js + Colab + Edge)"
git branch -M main
git remote add origin https://github.com/<TEN_USER_CUA_BAN>/efcil-demo.git
git push -u origin main
```

> **Nếu bạn để repo ở chế độ Private (khuyến nghị trước khi công bố bài báo):**
> 1. Vào GitHub → **Settings** → **Developer settings** → **Fine-grained tokens** → tạo token chỉ cấp quyền **Contents: Read-only** cho repo `efcil-demo`.
> 2. Mở Google Colab → bấm biểu tượng **Chìa khóa (Secrets)** ở thanh bên trái → thêm khóa tên `GH_TOKEN` với giá trị là token vừa tạo → bật công tắc *Notebook access*.

### Bước 2: Chuẩn bị thư mục trên Google Drive

1. Tạo thư mục `efcil` trên Google Drive của bạn (`MyDrive/efcil/`) với 3 thư mục con:
   - `MyDrive/efcil/datasets/` — nơi chứa file nén `CUB_200_2011.tgz` (nếu chưa có, notebook số `02` sẽ tự động tải về đây trong lần chạy đầu tiên).
   - `MyDrive/efcil/runs/` — nơi Colab tự động lưu lịch sử huấn luyện, `metrics_summary.json`, ma trận `transport.npz`, `pca_points.npz` và log `stage2_log.json`.
   - `MyDrive/efcil/bundles/` — nơi Colab tự động xuất các gói `model.onnx`, `model.pt` và tham số Mahalanobis `stats.npz` sau mỗi Task.
2. **(Rất nên cài)** Cài **Google Drive for Desktop** trên Windows. Khi đó Drive sẽ xuất hiện như một ổ đĩa trên máy (ví dụ `G:\My Drive\efcil\`).

### Bước 3: Mở Notebook trên Google Colab & Chọn GPU T4 hoặc L4

1. Vào Google Colab → **File → Open notebook → GitHub** → chọn repo `efcil-demo`:
   - Chạy thử nghiệm và kiểm chứng nhanh thuật toán trước với **`notebooks/01_colab_train_cifar100.ipynb`**.
   - Huấn luyện bộ dữ liệu demo chính (200 loài chim) với **`notebooks/02_colab_train_cub200.ipynb`**.
2. Vào menu **Runtime → Change runtime type** → chọn **T4 GPU** hoặc **L4 GPU**:
   - Notebook sẽ tự động nhận diện GPU: nếu là **T4** sẽ nạp `configs/hardware/t4.yaml` (`fp16` + `GradScaler`), nếu là **L4** sẽ nạp `configs/hardware/l4.yaml` (`bf16` + `TF32`).
   - Toàn bộ phép đại số tuyến tính của Stage II (`solve`, `cholesky`, hiệp phương sai) luôn chạy ở `float32/float64` bên ngoài `autocast` để chống tràn số / NaN.
3. **Chống mất tiến trình khi Colab ngắt kết nối:**
   - Script `train_incremental.py` tự động lưu trạng thái **sau mỗi epoch** (`stage1_last.pt`) và đánh dấu `DONE` **sau mỗi Task** trên Google Drive.
   - Nếu Colab bị ngắt giữa chừng, bạn chỉ cần kết nối lại runtime và bấm **Run all** — cờ `--resume auto` sẽ tiếp tục đúng từ epoch/Task đang dở.

> **Nhắc nhở khoa học trước khi chạy tái tạo số liệu chính thức:** Kiểm tra lại `configs/method/proposed.yaml` và `src/efcil/stage1/` để đảm bảo các siêu tham số ($r, K, \eta, \gamma$, số epoch, learning rate, $\lambda_{KD}$ và chi tiết distiller/anti-collapse) khớp 100% với cấu hình thực nghiệm của bạn và mã nguồn gốc AdaGauss.

### Bước 4: Đưa Checkpoint từ Colab về Giao diện Web ở Local

Ngay khi Colab chạy xong (hoặc thậm chí mới xong Task 2, Task 3!), Google Drive for Desktop sẽ tự đồng bộ thư mục `runs/` và `bundles/` về máy bạn:

1. Tạo file `.env` tại `d:\Demo\.env` (copy từ `.env.example`) và trỏ vào ổ Google Drive trên máy:

```ini
EFCIL_RUN_ROOT=G:/My Drive/efcil/runs
EFCIL_BUNDLE_ROOT=G:/My Drive/efcil/bundles
EFCIL_RUNTIME=auto
EFCIL_DEVICE=cpu
```

2. Khởi động lại FastAPI (hoặc bấm nút **Refresh ↻** ngay trên thanh Header của giao diện Web!).
3. Ở ô chọn **Bundle** góc trên bên phải của Web, chuyển từ `cub200_demo` sang **`cub200_T10_proposed_seed1993`** — huy hiệu trên thanh tiêu đề sẽ tự động chuyển sang màu xanh lá **"Checkpoint Thực nghiệm (Colab GPU)"** và toàn bộ 9 trang giao diện sẽ chạy bằng mô hình ONNX thật của bạn!

### Bước 5 (Tùy chọn): Chạy Web + API trực tiếp trên GPU của Colab

Nếu bạn muốn gửi một đường link HTTPS tạm thời chạy trực tiếp trên GPU của Colab cho giảng viên hướng dẫn xem thử:
- Mở `notebooks/03_colab_serve_tunnel.ipynb` trên Colab và chạy 3 cell.
- Cell cuối sẽ in ra một đường dẫn `https://xxxx.trycloudflare.com` (có sẵn HTTPS nên mở được cả tính năng **Live Webcam**).

---

## Phần C – Đóng gói Chạy 1 Cổng (Offline khi Bảo vệ) & Tích hợp Camera AI

### 1. Chạy Production 1 cổng duy nhất trên Laptop lúc Bảo vệ (100% Offline)

```powershell
# Build Next.js thành bộ file tĩnh trong d:\Demo\web\out
cd d:\Demo\web
$env:NEXT_PUBLIC_API_URL=""
npm run build

# Chạy FastAPI phục vụ cả giao diện lẫn API tại cổng 8000
cd d:\Demo
.\.venv\Scripts\Activate.ps1
$env:EFCIL_WEB_DIST="d:\Demo\web\out"
uvicorn services.api.main:app --host 0.0.0.0 --port 8000
```

Mở `http://localhost:8000` — không cần mạng Internet, không cần bật 2 terminal. Hoặc dùng Docker:

```powershell
docker compose -f docker/docker-compose.yml up --build
```

### 2. Chạy thử Ứng dụng Camera AI ở Biên (`edge/camera_app.py`)

```powershell
.\.venv\Scripts\Activate.ps1
python edge/camera_app.py `
    --bundle-dir bundles/cub200_demo/task_10 `
    --source 0 `
    --api-url http://localhost:8000
```

Khi chạy lệnh trên, luồng camera sẽ suy luận liên tục, làm mượt EMA, phát hiện đối tượng lạ (`UNKNOWN`) và đẩy sự kiện trực tiếp lên trang **`8. Hệ thống Camera AI`** (`/cameras/`) trên giao diện Web để bạn gán nhãn cho Task $T+1$ tiếp theo.

