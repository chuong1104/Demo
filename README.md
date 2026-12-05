# Continual Vision — Phase 1 (Colab T4 / L4)

Luồng chính: **sửa code ở local → đẩy GitHub → chạy mọi thứ trên Google Colab**. Không cần cài Python, Node, Docker hay chạy ứng dụng trên máy local.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chuong1104/Demo/blob/main/notebooks/04_colab_phase1.ipynb)

Mở notebook, chọn **Runtime → Change runtime type → T4 GPU hoặc L4 GPU**, rồi chạy tuần tự các cell. Notebook clone GitHub, giữ cặp PyTorch/Torchvision sẵn có trên Colab, cài dependency ứng dụng trong runtime, chạy unit/UI tests và GPU smoke, sau đó mở giao diện Gradio có xác thực. Có thể lưu run vào Google Drive để resume khi runtime ngắt.

**Trạng thái kiểm chứng:** mã Phase 1 được viết và rà soát tĩnh ở local. Chưa chạy test, training hay xác nhận trên T4/L4 trong phiên phát triển này. Notebook sẽ chạy những kiểm tra đó trên Colab và lưu environment/log thực tế. Các khoảng phiên bản dependency chưa phải environment lock đã kiểm chứng.

Đặc tả: [Continual_Vision_Phase1_Specification.md](Continual_Vision_Phase1_Specification.md). Hướng dẫn chi tiết: [PHASE1_COLAB.md](PHASE1_COLAB.md).

## Những gì được triển khai

- CIFAR-100 fine labels từ torchvision; Quick 4×5 lớp đúng danh sách đặc tả; Sandbox ≥2 lớp mới/task; benchmark thử nghiệm 100 lớp T=10/20.
- ResNet18 cold-start với CIFAR stem, affine projector 512→64; Stage I CE, feature distillation và anti-collapse; AMP fp16 + GradScaler trên T4, bf16/TF32 trên L4.
- Stage II identity ridge ở FP64, chọn lambda_h/z bằng real train/validation pairs của task hiện tại; real pairs + adversarial pixel [0,1], NCM acceptance trên mọi prototype cũ.
- Ba Gaussian bank `no_adapt`, `ours`, `ours_adv` dùng chung Stage I, mỗi bank có lịch sử riêng; không replay ảnh train cũ.
- Mahalanobis correlation normalization, Cholesky/solve, cache theo version, global IDs; closed-set, không tự gán Unknown.
- Gradio theo 4 bước: **Bắt đầu → Học thêm → Thử nhận dạng → Kết quả**. Chọn lớp theo tên, xem nhóm lớp sắp học và kết quả nhận dạng dễ đọc. Các phân tích PCA/covariance/adversarial/compare/checkpoint nằm trong mục mở rộng.
- Accuracy, old/new, top-k, macro, coverage, forgetting, A_inc, confusion, loss, lambda, memory, timing; 15 biểu đồ và export CSV/JSON/HTML/report ZIP từ dữ liệu thật.
- Commit checksum trước khi xuất bản latest; weights-only load; resume tại epoch/task boundary; failure/cancel không thay model đã commit.

## Giới hạn khoa học và dữ liệu

Các preset là **cấu hình thử nghiệm Phase 1**, không phải tuyên bố tái lập paper. Chi tiết Stage I hiện dùng MSE feature distillation qua MLP GELU và Cholesky anti-collapse của repo; chưa đối chiếu thành công toàn bộ implementation AdaGauss chính thức. Benchmark dùng seed/order và split 450/50 riêng, `protocol_verified: false`. Chưa tích hợp baseline AdaGauss adapter/sampling và fine-tuning; giao diện ghi rõ chưa có kết quả. Không có webcam/video/Unknown trong luồng Phase 1.

Ảnh CIFAR gốc còn trong cache của DatasetManager để mô phỏng luồng dữ liệu. Learner chỉ nhận bản sao ảnh task hiện tại + model/bank, không nhận global dataset hay test. Sau commit không giữ ảnh task upload hoặc adversarial trong learner/checkpoint/report. Hash ảnh đã dùng có thể được giữ để chống upload lặp; không tuyên bố bảo mật tuyệt đối.

Custom upload: JPG/JPEG/PNG/WebP, ≤10 MiB/ảnh, ≤500 ảnh/lần, EXIF/RGB, chống trùng hash trong uploads và với CIFAR. Chia train/val trước augmentation, tối thiểu 20/5; khuyến nghị nhiều ảnh đa dạng, tách phiên chụp trước upload. Custom class chưa có test độc lập được báo N/A, coverage chỉ phản ánh lớp có test. Upload để Predict không tự trở thành dữ liệu train.

## Cấu trúc Phase 1

| Đường dẫn | Vai trò |
|---|---|
| `notebooks/04_colab_phase1.ipynb` | Điểm chạy chính, chỉ trên Colab |
| `app.py` | Gradio Blocks, gọi application service |
| `src/efcil/phase1/data.py` | DatasetManager, split, upload, task isolation |
| `src/efcil/phase1/learner.py` | Stage I/II, Gaussian classifier |
| `src/efcil/phase1/service.py` | RunManager, commit/resume, evaluator, report |
| `src/efcil/phase1/plots.py` | Biểu đồ V01–V15 |
| `configs/quick_t4.yaml`, `configs/quick_l4.yaml` | Preset thực nghiệm |
| `scripts/train.py`, `scripts/evaluate.py`, `scripts/smoke_test.py` | CLI chạy trong Colab |
| `tests/test_phase1*.py` | Tests chạy trong Colab |

Các thư mục `web/`, `services/`, `edge/`, notebook 01–03 và script `train_incremental.py` là luồng cũ, không được notebook Phase 1 sử dụng. Một số luồng cũ có dữ liệu mô phỏng hoặc mở rộng Unknown/video; không dùng chúng làm bằng chứng nghiệm thu Phase 1.
