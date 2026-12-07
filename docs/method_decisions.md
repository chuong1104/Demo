# Các lựa chọn triển khai Task 0

Tham chiếu chính: `Ke_hoach_demo_Wildlife12_EFCIL.md`, mục 2, 11.1, 14–16, 18.
`Paper.pdf` chưa có trong workspace. Chưa tuyên bố tái lập đầy đủ EFCIL.

| Thành phần | Triển khai hiện tại | Cơ sở/trạng thái |
|---|---|---|
| Backbone/projector | Fine-tune toàn bộ ResNet-18 `IMAGENET1K_V1`, affine 512→64 có bias khởi tạo mới | Theo yêu cầu fine-tune; thay khởi tạo ngẫu nhiên của bản pilot cũ |
| Head/CE | Linear 64→3, CE mặc định, không label smoothing | Lựa chọn demo; chưa đối chiếu chi tiết `criterions/ce.py` nguồn |
| AC | `-mean(min(diag(cholesky(Cov(z)+jitter*I)), beta))` | Đã đọc hàm `loss_ac` trong AdaGauss; thêm jitter cho batch 16/32 |
| Covariance AC | N−1, FP32, jitter 1e-4 | Biến thể ổn định số học của demo; làm thay đổi objective gốc |
| Hệ số | lambda_ac=1, beta=1 | Khởi điểm pilot; cần đánh giá trên validation |
| KD/distiller | Chưa dùng ở Task 0 | Không có teacher; chưa triển khai Task 1 |
| Optimizer | SGD, momentum 0.9, LR backbone 0.001; projector/head 0.01; weight_decay 5e-4 | Hai nhóm tham số đều được học; LR khởi điểm cần validation |
| Schedule | Cosine theo epoch, 30 epoch, chọn epoch cuối | Cấu hình pilot; không phải lịch gốc AdaGauss |
| Clip gradient | Norm tối đa 1 | Tương ứng cách train tham chiếu |
| Augmentation | RandomResizedCrop 224 scale 0.7–1, horizontal flip | Lựa chọn demo; không rotation/pseudo classes |
| Tiền xử lý xác định | Resize cạnh ngắn 256, center crop 224, ImageNet mean/std | Cùng stats, validation, test, predict; phù hợp weights ImageNet đã chọn |
| Stats | Batch merge moment FP64 CPU, covariance N−1; lưu FP32 | Theo mục 15.3; không lưu feature từng ảnh |
| Gaussian | Shrinkage gamma·trace(Cov)/64, jitter, correlation, L2 feature/mean, Cholesky solve | Theo mục 15.4; covariance gốc giữ nguyên |
| Ngưỡng | Quantile 0.95 min-distance validation hiện tại | Heuristic tùy chọn, chưa phải detector unknown đã kiểm chứng |
| Resume | Cuối epoch: model/head, SGD, cosine, scaler, RNG, DataLoader generator | Không hỗ trợ giữa epoch; giữ nguyên config |
| CSV trên Drive | `path → relative_path`, `task_id → introduced_task`; ID mẫu mặc định là path | Đọc trực tiếp dataset.csv tại `/content/drive/MyDrive/Wildlife12/splits_v1/`; giữ split và số ảnh hiện có |
| Nhóm dữ liệu | Giữ group_id nếu có, nếu thiếu dùng SHA-256 kèm cảnh báo | Chỉ xác minh trùng byte khi thiếu nhóm; chưa kết luận không rò rỉ pHash/quan sát |
| Profile Colab | T4 high RAM: batch 64; L4: batch 128; số worker ≤4 và ≤CPU | Giá trị khởi điểm, chưa benchmark; batch ảnh hưởng số bước optimizer và AC, cần validation |
| Tăng tốc | AMP FP16, channels-last, cuDNN benchmark, prefetch, persistent worker train, non-blocking transfer, metric GPU | Matmul AC/covariance không bật TF32; stats vẫn tích lũy FP64 CPU |
| Cache RAM | Byte ảnh nén của từng Dataset đang dùng, tối đa 2.048 MiB/Dataset khi RAM ≥20 GiB | Chỉ Task 0 được cấp; giải phóng loader train trước stats; không lưu cache vào checkpoint |
| Resume profile nhanh | Giữ trạng thái học và RNG tiến trình chính; không giữ RNG worker đang sống | Không cam kết trùng từng bit với run liên tục; tắt persistent_workers/cuDNN benchmark khi cần |

Nguồn đã đọc ngày 2026-12-07: [AdaGauss — ada_gauss.py](https://github.com/grypesc/AdaGauss/blob/master/src/approach/ada_gauss.py), các hàm `loss_ac` và `train_loop`.
Chưa lấy được commit SHA nguồn; link `master` có thể thay đổi. Cần ghim commit và đối chiếu đầy đủ Stage I với mã nhóm/PDF trước khi gắn nhãn experiment chính thức.

Phương pháp mặc định hiện tại là `task0_ce_ac_imagenet_finetune_pilot`, thư mục run `task0_finetune_01`. Run kiểm tra chỉ CE có tên `ce_smoke`. Resume giữ nguyên cấu hình/trọng số checkpoint, không khởi tạo lại ImageNet; cấu hình cũ thiếu `backbone_lr` giữ optimizer một nhóm. Task 0 không có transport. Chưa có kết quả thực nghiệm, lockfile Colab hay benchmark T4/L4.
