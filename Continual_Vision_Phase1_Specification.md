# CONTINUAL VISION — ĐẶC TẢ DEMO GIAI ĐOẠN 1

**Bài toán:** Nhận dạng ảnh với học tăng dần lớp không sử dụng ảnh huấn luyện lịch sử (Exemplar-Free Class-Incremental Learning — EFCIL)  
**Dataset chính:** CIFAR-100  
**Phương thức:** Supervised Class-Incremental Learning (hướng 1)  
**Nền tảng:** GitHub · Google Colab GPU T4/L4 · PyTorch · Gradio Blocks  
**Phiên bản đặc tả:** 1.0 — 05/12/2026  
**Trạng thái:** Thiết kế kỹ thuật để triển khai; chưa phải mã nguồn hoặc kết quả đã chạy thực tế.

---

## Mục lục

1. [Mục tiêu và phạm vi](#1-mục-tiêu-và-phạm-vi)
2. [Bài toán và nguyên tắc thêm lớp, thêm ảnh](#2-bài-toán-và-nguyên-tắc-thêm-lớp-thêm-ảnh)
3. [Dataset và giao thức thực nghiệm](#3-dataset-và-giao-thức-thực-nghiệm)
4. [Kiến trúc hệ thống](#4-kiến-trúc-hệ-thống)
5. [Thuật toán cốt lõi](#5-thuật-toán-cốt-lõi)
6. [Pipeline huấn luyện và cập nhật](#6-pipeline-huấn-luyện-và-cập-nhật)
7. [Đặc tả giao diện](#7-đặc-tả-giao-diện)
8. [Trực quan hóa và đánh giá](#8-trực-quan-hóa-và-đánh-giá)
9. [So sánh phương pháp và benchmark](#9-so-sánh-phương-pháp-và-benchmark)
10. [Mã nguồn và hợp đồng module](#10-mã-nguồn-và-hợp-đồng-module)
11. [Quản lý trạng thái và checkpoint](#11-quản-lý-trạng-thái-và-checkpoint)
12. [Cấu hình và triển khai Colab](#12-cấu-hình-và-triển-khai-colab)
13. [Kiểm thử và tiêu chí nghiệm thu](#13-kiểm-thử-và-tiêu-chí-nghiệm-thu)
14. [Kịch bản trình diễn](#14-kịch-bản-trình-diễn)
15. [Lộ trình phát triển và mở rộng](#15-lộ-trình-phát-triển-và-mở-rộng)
16. [Nguồn và các điểm chưa xác định](#16-nguồn-và-các-điểm-chưa-xác-định)

## 1. Mục tiêu và phạm vi

### 1.1. Mục tiêu sản phẩm

Xây dựng một ứng dụng nghiên cứu tương tác, cho phép người dùng huấn luyện mô hình trên từng nhóm lớp CIFAR-100, thử nhận dạng ảnh, tự chọn lớp mới, bổ sung dữ liệu có nhãn và kiểm chứng khả năng duy trì kiến thức cũ sau mỗi lần cập nhật. Điểm nhấn không phải chỉ là phân loại ảnh mà là quá trình **học thêm lớp mới, hiệu chỉnh thống kê Gaussian của lớp cũ và đánh giá mức độ quên**.

### 1.2. Phạm vi giai đoạn 1

| Chức năng | Mức ưu tiên | Phạm vi |
|---|---|---|
| Dataset CIFAR-100, phân chia task, duyệt ảnh | P0 | Bắt buộc |
| Huấn luyện task đầu và các task tăng dần | P0 | Bắt buộc |
| Identity-Regularized Transport, adversarial inputs | P0 | Bắt buộc |
| Nhận dạng ảnh dataset và ảnh upload | P0 | Bắt buộc |
| Chọn lớp chưa học và thêm dữ liệu có nhãn | P0 | Bắt buộc |
| Thêm lớp tùy chỉnh ngoài CIFAR-100 từ ảnh upload | P1 | Có trong giao diện; luồng riêng, không tính vào benchmark chuẩn |
| Accuracy, forgetting, confusion matrix, loss, memory | P0 | Bắt buộc |
| PCA, drift, covariance, adversarial explorer | P0/P1 | PCA/drift P0; explorer chi tiết P1 |
| So sánh No Adaptation / Ours / Ours + Adv | P0 | Bắt buộc |
| AdaGauss và fine-tuning | P1 | Sau khi pipeline cốt lõi ổn định |
| Checkpoint, resume, export báo cáo | P0 | Bắt buộc |
| Video, webcam, object detection | Ngoài phạm vi | Giai đoạn sau |
| Unknown detection, tự phát hiện và đặt tên lớp | Ngoài phạm vi | Không giả lập như chức năng đã có |

P0 = cần hoàn thành trước bản demo chính; P1 = hoàn thiện trong giai đoạn 1 sau P0.

### 1.3. Định nghĩa thành công

- Một notebook có thể tải mã từ GitHub và mở giao diện thật trên Colab.
- Mô hình được cập nhật bằng dữ liệu của task mới; toàn bộ các lớp đã học nằm trong tập ứng viên khi suy luận.
- Có thể kiểm chứng không có ảnh huấn luyện lịch sử được đưa vào learner.
- Các biểu đồ sử dụng dữ liệu đo từ run thực, không điền kết quả giả định.
- Có chế độ benchmark chuẩn và chế độ demo tương tác riêng biệt, có thể tái lập.
- Không cam kết mọi ảnh lớp cũ vẫn được nhận dạng đúng; hiệu quả bảo toàn kiến thức phải được đo.

## 2. Bài toán và nguyên tắc thêm lớp, thêm ảnh

### 2.1. Giả thiết theo Paper.pdf

Tại task $t$, learner chỉ được nhận tập dữ liệu có nhãn $D_t=\{(x_i,y_i)\}$, với tập lớp $C_t$ không giao với các tập lớp trước đó. Sau khi học, mô hình dự đoán trên $C_{\le t}=\bigcup_{j=1}^t C_j$, không được cung cấp task ID khi suy luận. Giữ mô hình và thống kê lớp, không giữ ảnh huấn luyện cũ hoặc adversarial inputs để tái sử dụng. Nguồn: Paper.pdf, §3.1 và §4.5, trang 4 và 9.

### 2.2. Phân biệt các thao tác trên giao diện

| Thao tác | Có thay đổi mô hình? | Quy tắc |
|---|---|---|
| Upload ảnh để nhận dạng | Không | Chỉ suy luận; không tự lưu vào tập train |
| Thêm lớp CIFAR-100 chưa học | Có, khi bấm Train | Dataset Manager lấy ảnh train đúng lớp từ kho dataset |
| Upload ảnh cho lớp mới đã đưa vào task nháp | Có, khi bấm Train | Gán nhãn rõ ràng, kiểm tra dữ liệu và tách validation |
| Tạo lớp tùy chỉnh ngoài CIFAR-100 | Có, khi bấm Train | ID mới, dữ liệu có nhãn; chỉ chế độ Sandbox |
| Thêm ảnh vào lớp đã học | Không trong protocol chuẩn | Từ chối dùng để train; có thể dùng làm ảnh kiểm thử riêng |
| Tải ảnh lớp chưa học để suy luận | Không | Mô hình vẫn trả về một lớp đã biết; cảnh báo closed-set |

**Không có cơ chế tự học chỉ từ ảnh đầu vào không nhãn.** Nhãn lớp mới phải do dataset hoặc người dùng cung cấp. Một ảnh mới của lớp đã biết không phải là một lớp mới. Việc cập nhật thêm dữ liệu cho lớp đã học thuộc bài toán khác (new instances / class-incremental có lớp lặp lại), không thuộc giả thiết của paper.

### 2.3. Học một lớp đơn lẻ

Stage I dùng cross-entropy trên các lớp task hiện tại theo thiết kế AdaGauss cần được đối chiếu với code gốc. Nếu head chỉ có một logit, cross-entropy bằng 0 và không tạo tín hiệu phân biệt lớp. Vì vậy giai đoạn 1 cho phép **thêm từng lớp vào hàng đợi**, nhưng mặc định cần ít nhất hai lớp mới có dữ liệu hợp lệ để bắt đầu một task huấn luyện đầy đủ. Không cho chạy task một lớp bằng cách âm thầm thay đổi loss. Nếu cần học đúng một lớp, phải thiết kế và đánh giá chế độ khác (ví dụ frozen-feature enrollment) và ghi nhãn là phần mở rộng, không phải kết quả phương pháp gốc.

### 2.4. Hành vi nhận dạng

Với Mahalanobis classifier trong paper, $\hat y=\arg\min_{c\in C_{\le t}}d_c(x)$. Không có ngưỡng Unknown. Nếu chỉ học bottle, bowl, can, cup, plate thì một ảnh keyboard vẫn bị chọn vào một trong năm lớp đó. UI phải có dòng cảnh báo này, và không gắn nhãn Unknown dựa trên điểm thấp. Nếu chưa có model, không cho dự đoán.

## 3. Dataset và giao thức thực nghiệm

### 3.1. CIFAR-100

- 100 fine classes, 20 superclasses; RGB 32×32.
- 50.000 train và 10.000 test; mỗi fine class có 500 train và 100 test.
- Tải tự động bằng `torchvision.datasets.CIFAR100` vào cache dataset. Kiểm tra file, số mẫu, class IDs và train/test split.
- Dùng fine labels (không huấn luyện theo superclass trừ khi có giao thức riêng).
- Lấy tên/ID trực tiếp từ `dataset.classes` và `class_to_idx`; không hard-code thứ tự chữ cái thành ID.

### 3.2. Ba chế độ chạy

| Chế độ | Thiết lập | Mục đích |
|---|---|---|
| Benchmark | 100 lớp, T=10 (10×10) hoặc T=20 (20×5), cold-start | Đối chiếu paper; class order, seed, schedule cố định |
| Quick Demo | 20 lớp, 4 task × 5 lớp, cold-start | Trình diễn nhanh và trực quan |
| Interactive Sandbox | Người dùng chọn ≥2 lớp mới/task, có thể upload ảnh và tạo lớp custom | Minh họa ứng dụng; không so trực tiếp với bảng paper |

Benchmark không cho thay đổi task order, thêm ảnh ngoài, đổi hyperparameter theo kết quả test hoặc bỏ task giữa run. Sandbox có thể tạo run từ checkpoint tương thích nhưng lịch sử phải được đánh dấu là nhánh riêng. Quick Demo cũng không được mô tả như kết quả benchmark 100 lớp.

### 3.3. Kịch bản Quick Demo mặc định

| Task | Các fine label (kiểm tra trong dataset.classes) | Train gốc | Test tích lũy |
|---|---|---:|---:|
| 1 | bottle, bowl, can, cup, plate | 2.500 | 500 |
| 2 | clock, keyboard, lamp, telephone, television | 2.500 | 1.000 |
| 3 | bicycle, bus, motorcycle, pickup_truck, train | 2.500 | 1.500 |
| 4 | bear, leopard, lion, tiger, wolf | 2.500 | 2.000 |

Đây là thứ tự minh họa được đề xuất, không phải thứ tự thực nghiệm chính thức của bài báo. Với torchvision, dùng đúng tên lớp thực tế (chẳng hạn `pickup_truck`), hiển thị dấu cách cho UI.

### 3.4. Train/validation/test và chống rò rỉ

- Quick Demo/Sandbox: đề xuất chia stratified mỗi lớp CIFAR thành 450 train + 50 validation. Mọi split và seed được lưu trong manifest ở Dataset Manager/Evaluator, không đưa manifest ảnh cũ vào learner.
- Benchmark: xác minh cách chia train/validation và class order của code nghiên cứu trước khi công bố khả năng tái lập; không mặc định 450/50 là protocol của paper. Paper yêu cầu held-out real pairs để chọn $\lambda_h,\lambda_z$.
- Test CIFAR gốc không dùng để huấn luyện, chọn ngưỡng, lambda, epoch hay early stopping.
- Các biểu đồ PCA và đánh giá lớp cũ được tạo ở evaluator độc lập sau khi model đã commit; không đưa feature/test labels ngược vào learner.
- Dataset Manager có thể giữ bản CIFAR gốc để mô phỏng dòng dữ liệu; learner chỉ được cấp loader task hiện tại. Đây là **mô phỏng exemplar-free**, không tuyên bố xóa cả dataset trên ổ đĩa.
- Với custom data, chia train/val/test trước augmentation, theo nguồn hoặc phiên chụp nếu có. Kiểm tra trùng hash giữa split; ảnh test giữ ở vùng đánh giá riêng (hoặc người dùng cung cấp lại).
- Không dùng các lớp CIFAR chưa học để pretrain hoặc xây dựng representation trong cold-start.

### 3.5. Kiểm tra ảnh upload

Cho phép JPG/JPEG/PNG/WebP đọc được bởi Pillow, giới hạn đề xuất 10 MiB/ảnh và 500 ảnh/lần; chuyển RGB, xử lý EXIF orientation, resize theo config; từ chối ảnh lỗi/không giải mã được. Hiển thị gallery, số ảnh hợp lệ, số ảnh trùng và nhãn. Không nhận ZIP ở P0; nếu bổ sung cần kiểm tra path traversal, kích thước sau giải nén và loại file. Không tự suy ra nhãn từ tên ảnh.

Với custom class: khuyến nghị 100–300 ảnh đa dạng/lớp; mức cảnh báo dưới 65 mẫu train do covariance 64 chiều có thể suy biến, mức tối thiểu sản phẩm đề xuất 20 ảnh train và 5 ảnh validation mỗi lớp cho thử nghiệm Sandbox. Đây không phải ngưỡng đã được chứng minh, và ảnh gần giống nhau không thay thế mẫu độc lập. Không dùng dữ liệu test làm train. Khi ảnh upload chứa đối tượng nhỏ hoặc nhiều đối tượng, yêu cầu người dùng crop chủ thể chính trước.

## 4. Kiến trúc hệ thống

```mermaid
flowchart TD
    UI[Gradio UI] --> S[Application Service / Run Manager]
    S --> DM[Dataset Manager]
    DM --> TD[Current-task train and validation loaders]
    TD --> TR[Incremental Trainer]
    S --> CK[Checkpoint Store]
    CK --> TR
    TR --> REP[Stage I: Representation Learning]
    REP --> AD[Stage II: Statistical Adaptation]
    AD --> MB[Gaussian Memory Bank]
    MB --> CM[Committed Model Version]
    CM --> INF[Mahalanobis Inference]
    DM --> EV[Independent Evaluator: test only]
    CM --> EV
    EV --> MET[Metrics and visualization artifacts]
    INF --> UI
    MET --> UI
    CM --> CK
```

### 4.1. Stack công nghệ

Python, PyTorch/Torchvision, NumPy, Pillow, scikit-learn, Plotly, Pandas, PyYAML, Gradio Blocks, pytest. GitHub quản lý code, cấu hình và notebook; Google Drive lưu checkpoint nếu người dùng chọn. Không commit ảnh, dataset, bí mật truy cập hoặc checkpoint nặng vào Git.

### 4.2. Các lớp trách nhiệm

- `DatasetManager`: sở hữu dataset, tách task, validation, test; không đưa global dataset vào trainer.
- `IncrementalTrainer`: chỉ nhận model/old statistics và current-task loaders; không truy cập evaluator.
- `TransportEstimator`: chọn candidate, tạo adversarial inputs, tính pair statistics, giải ridge.
- `GaussianBank`: lưu class ID, mean, covariance, metadata; không lưu ảnh/raw features lịch sử.
- `Evaluator`: nhận checkpoint đóng băng và test loader; xuất metric/plot; không trả dữ liệu phục vụ cập nhật model.
- `RunManager`: quản lý job, model version, checkpoint, rollback, concurrency.
- `UI`: không tính toán thuật toán trực tiếp; gọi application service.

## 5. Thuật toán cốt lõi

Phần này bám sát Paper.pdf, §3.3, §4.1–4.5 và §5.2. Công thức dùng quy ước vector hàng.

### 5.1. Mô hình và bộ nhớ

ResNet-18, backbone feature $h^t(x)\in\mathbb R^{1\times512}$, affine projector $P_t\in\mathbb R^{64\times512}, b_t\in\mathbb R^{1\times64}$:

$$z^t(x)=h^t(x)P_t^\top+b_t.$$

Mỗi lớp lưu $m_c\in\mathbb R^{512}$ (backbone mean), $\mu_c\in\mathbb R^{64}$ (projected mean), $\Sigma_c\in\mathbb R^{64\times64}$ (projected covariance gốc). Không lưu backbone covariance. Phân biệt training head (CE) với Gaussian classifier dùng khi inference. Dùng chính xác affine projector không chèn activation sau nó nếu triển khai phương trình (4).

### 5.2. Stage I — Representation Learning

$$\mathcal L_{rep}=\mathcal L_{CE}+\lambda_{KD}\mathcal L_{KD}+\mathcal L_{AC}.$$

- Task đầu: không KD; huấn luyện từ đầu (cold-start).
- Task sau: clone previous model, đóng băng tham số, đặt `eval()`; current model kế thừa trọng số và huấn luyện với data mới.
- Distiller học ánh xạ để hỗ trợ feature distillation; anti-collapse hạn chế suy giảm chiều hữu hiệu.
- Công thức chi tiết của KD, AC, architecture distiller, optimizer/schedule, CIFAR stem và augmentation không được đặc tả đầy đủ trong Paper.pdf. Phải đối chiếu implementation AdaGauss chính thức hoặc code tác giả; không tự chọn loss khác rồi gọi là tái lập chính xác.
- AMP cho Stage I; logging CE/KD/AC/total và learning rate theo epoch. Không cập nhật previous model hoặc batch norm statistics của previous model.

### 5.3. Stage II — Candidate Selection và Adversarial Generation

Sau Stage I, freeze cả hai model. Với từng lớp cũ $c$:

1. Trích $z^{t-1}(x_i)$ của ảnh train hiện tại, tính Euclidean distance đến $\mu_c^{t-1}$.
2. Chọn top-r mẫu gần nhất (r không vượt số ảnh hợp lệ).
3. Tối ưu input, giữ nguyên tham số mô hình:

$$L_{adv}(x,c)=\|z^{t-1}(x)-\mu_c^{t-1}\|_2^2,$$

$$x^{(k+1)}=x^{(k)}-\eta\frac{\nabla_x L_{adv}}{\|\nabla_x L_{adv}\|_2}.$$

4. Chỉ chấp nhận nếu NCM dưới previous model, trên tất cả lớp cũ, dự đoán đúng target c.
5. Hợp nhất ảnh train thực và adversarial inputs được chấp nhận để tạo cặp feature của cùng một input qua hai model.

Xử lý kỹ thuật đề xuất: epsilon chống chia 0, cập nhật ở miền pixel đã xác định rõ, clamp về miền pixel hợp lệ, sau đó áp normalization tương ứng. Các lựa chọn này cần ghi trong config và kiểm tra với mã nghiên cứu; Paper.pdf chưa ghi chi tiết clamp hoặc đơn vị step size. Không dùng adversarial sample làm ảnh thật của lớp cũ, không lưu ảnh sinh sau task. Nếu không có mẫu được chấp nhận thì dùng real pairs và log rõ fallback.

### 5.4. Identity-Regularized Transport

Từ cặp backbone $(H^-,H^+)$ và projected $(Z^-,Z^+)$, giải độc lập:

$$\Phi=\arg\min_W\|X^-W-X^+\|_F^2+\lambda\|W-I\|_F^2,$$

$$\Phi=((X^-)^\top X^-+\lambda I)^{-1}((X^-)^\top X^++\lambda I).$$

$\Phi_h$ có kích thước 512×512, $\Phi_z$ có kích thước 64×64. Chọn $\lambda_h,\lambda_z>0$ riêng biệt bằng train real pairs và held-out real pairs theo §4.4. Validation error đề xuất là mean squared feature residual; lưu grid, split và score. Sau khi chọn lambda, fit lại bằng toàn bộ real pairs hợp lệ của current task và accepted adversarial pairs (bao gồm real pairs đã dùng chọn lambda nếu protocol cho phép; tuyệt đối không dùng test). Các giá trị lambda grid và tie-break là cấu hình đề xuất, cần xác nhận để tái lập benchmark.

```python
# Khung triển khai, không phải toàn bộ source code.
import torch

def identity_ridge(x_old, x_new, lam):
    assert x_old.ndim == 2 and x_old.shape == x_new.shape
    assert x_old.shape[0] > 0 and lam > 0
    x, y = x_old.double(), x_new.double()
    q = x.shape[1]
    I = torch.eye(q, dtype=x.dtype, device=x.device)
    phi = torch.linalg.solve(x.T @ x + lam * I,
                             x.T @ y + lam * I)
    if not torch.isfinite(phi).all():
        raise FloatingPointError('Non-finite transport')
    return phi
```

Có thể cộng dồn $X^TX$ và $X^TY$ theo batch, tránh lưu toàn bộ paired feature tensors. Giữ nguyên scale của objective (tổng bình phương theo paper); nếu chuyển thành mean loss thì cần điều chỉnh lambda tương ứng. Không dùng `inverse()` trực tiếp trong code production.

### 5.5. Cập nhật Gaussian

Lớp cũ:

$$m_c^t=m_c^{t-1}\Phi_h,\qquad \mu_c^t=m_c^tP_t^\top+b_t,$$

$$\Sigma_c^t=\Phi_z^\top\Sigma_c^{t-1}\Phi_z.$$

Lớp mới: trích đặc trưng từ current model ở `eval()`; tính empirical backbone mean, projected mean, covariance bằng dữ liệu task mới (quy ước mẫu/ population phải thống nhất với baseline). Có thể dùng streaming moments bằng FP64; đối xứng hóa covariance bằng $(\Sigma+\Sigma^\top)/2$ để giảm sai số số học. Kiểm tra finite, eigenvalue min và PSD trong tolerance. Không resampling khi transport, không lưu backbone covariance.

### 5.6. Mahalanobis Inference đúng theo paper

Regularization và correlation normalization chỉ áp dụng tại inference:

$$\tilde\Sigma_c=\Sigma_c+\gamma\frac{\operatorname{tr}(\Sigma_c)}{64}I,$$

$$D_c=\operatorname{diag}(\operatorname{diag}(\tilde\Sigma_c)),\qquad R_c=D_c^{-1/2}\tilde\Sigma_cD_c^{-1/2},$$

$$\hat z=z/\|z\|_2,\quad \hat\mu_c=\mu_c/\|\mu_c\|_2,\quad \delta_c=\hat z-\hat\mu_c,$$

$$d_c(x)=\delta_c R_c^{-1}\delta_c^\top,\quad \hat y=\arg\min_c d_c(x).$$

- Cache factorization theo model version; dùng Cholesky/solve thay cho inverse. Có epsilon bảo vệ norm/diagonal; nếu cần jitter khi Cholesky fail, log mức jitter và số lớp ảnh hưởng. Covariance gốc phải không bị thay đổi.
- Top-k sắp theo khoảng cách tăng dần. Nếu UI cần score tương đối, có thể dùng softmax(-distance/T) với T đề xuất; phải ghi **điểm tương đối, không phải xác suất đã hiệu chuẩn**. P0 ưu tiên hiện distance.
- Không dùng task ID để hạn chế lớp ứng viên; không tự gán nhãn Unknown.

## 6. Pipeline huấn luyện và cập nhật

### 6.1. Task đầu tiên

Chọn lớp → kiểm tra split → tạo model/head → Stage I (CE + AC) → tính thống kê của lớp mới → dựng Gaussian classifier → commit checkpoint → evaluator chạy test của lớp đã học → cập nhật dashboard.

### 6.2. Task tiếp theo

```python
def learn_task(previous, current_task, config):
    validate_new_disjoint_classes(previous, current_task)
    old = frozen_snapshot(previous.model)
    model = train_representation(old, current_task.train, config)
    freeze_eval(model)
    # Validation chỉ từ dữ liệu task hiện tại.
    lambda_h, lambda_z = select_lambdas(old, model, current_task, config)
    adv = generate_accepted_inputs(old, previous.bank, current_task.train, config)
    phi_h, phi_z = fit_transports(old, model, current_task.real_pairs, adv,
                                 lambda_h, lambda_z)
    old_bank = transport_old_bank(previous.bank, phi_h, phi_z, model.projector)
    new_bank = compute_new_bank(model, current_task.train)
    bank = merge_disjoint(old_bank, new_bank)
    candidate = validate_model_and_bank(model, bank)
    commit_atomically(candidate)
    cleanup_temporary_training_inputs_and_adversarial_inputs()
    return candidate
```

Đây là pseudocode; cần định nghĩa policy real pairs/validation theo §5.4. Commit chỉ thực hiện khi model/statistics hợp lệ; nếu lỗi, phiên bản cũ vẫn dùng được và job có trạng thái failed. Đánh giá độc lập sau commit có thể retry nếu lỗi; không sửa model bằng test metric.

### 6.3. Quy trình thêm lớp từ UI

1. Chọn `Add CIFAR class` hoặc `Create custom class` (Sandbox).
2. Chọn các lớp chưa học; UI đưa vào Draft Task. Lớp đã học bị khóa, có giải thích.
3. Chọn nguồn ảnh: CIFAR train hoặc upload ảnh bổ sung (Sandbox). Xác nhận từng nhãn, kiểm tra dữ liệu, số mẫu, split.
4. Khi đủ ít nhất hai lớp mới hợp lệ, bật `Start training`.
5. Xem cấu hình, chọn phương pháp, xác nhận job; khóa chỉnh sửa task khi đang chạy.
6. Hiển thị progress từng stage, epoch, candidate/accepted, lambda, update statistics và evaluation.
7. Khi thành công, lớp mới chuyển sang Learned; tự refresh dropdown inference, gallery, metric và model version.
8. Chỉ giữ model, statistics và metadata cần thiết; xóa ảnh upload train tạm khỏi vùng learner và cache do ứng dụng quản lý. Dataset CIFAR gốc vẫn do Dataset Manager quản lý. Không hứa xóa mọi bản sao ở dịch vụ bên ngoài hoặc thiết bị người dùng.

### 6.4. Quản lý ảnh mới

`Predict` không tự thêm ảnh vào train. `Add to draft` là thao tác riêng, yêu cầu xác nhận nhãn mới. Nếu ảnh thuộc lớp đã học, chỉ cho lưu vào phiên kiểm thử tùy chọn (không đưa vào learner). Với custom class chưa đủ mẫu, có thể giữ task ở trạng thái draft và bổ sung thêm ảnh trước khi huấn luyện. Không âm thầm relabel ảnh hoặc tự huấn luyện khi upload.

## 7. Đặc tả giao diện

### 7.1. Bố cục và quy tắc chung

Ứng dụng Gradio Blocks có header cố định: tên hệ thống, chế độ chạy, dataset, GPU, model version và task hiện tại. Dùng giao diện sáng, màu xanh dương cho thao tác chính, xanh lá cho trạng thái thành công, vàng cho cảnh báo, đỏ cho lỗi. Label tiếng Việt kèm thuật ngữ tiếng Anh khi cần. Thiết kế responsive, ưu tiên desktop 1280px trở lên; bảng dài có phân trang hoặc giới hạn số hàng.

```text
+------------------------------------------------------------------+
| CONTINUAL VISION | CIFAR-100 | Run ID | GPU | Model v02 | Task 2   |
+------------------------------------------------------------------+
| Dashboard | Dataset & Classes | Train | Predict | Evaluation     |
| Feature Lab | Adversarial Lab | Compare | Memory & Checkpoints    |
+------------------------------------------------------------------+
|                                                                  |
|                     Nội dung tab hiện tại                        |
|                                                                  |
+------------------------------------------------------------------+
| Job status | Last update | Logs | Documentation                   |
+------------------------------------------------------------------+
```

Toàn bộ dữ liệu hiển thị phải thuộc run/model version đã chọn. Không dùng số demo tĩnh để thay cho kết quả thật; trước khi có kết quả hiển thị `Chưa có dữ liệu`. Các tác vụ huấn luyện có tiến trình, thông báo lỗi rõ ràng và không khóa vĩnh viễn giao diện khi thất bại. Chỉ cho phép một job ghi model tại một thời điểm; inference hoặc sử dụng checkpoint đã commit hoặc bị tạm khóa, không đọc model đang cập nhật.

### 7.2. Tab Dashboard

**Mục đích:** cung cấp tổng quan nhanh về tiến trình học.

| Thành phần | Nội dung |
|---|---|
| Model status | Not initialized / Ready / Training / Failed / Evaluating |
| GPU | Device name, CUDA, VRAM allocated/peak, thông báo CPU fallback |
| Current task | Task ID, số lớp mới, số lớp đã học, số lớp CIFAR chưa học |
| Accuracy cards | Latest seen-class accuracy, A_inc đến hiện tại, old/new accuracy |
| Forgetting | Average forgetting theo định nghĩa §8; N/A tại task đầu |
| Memory | Bytes Gaussian bank, số ảnh huấn luyện cũ learner giữ lại |
| Progress | Timeline các task: Pending, Training, Learned, Failed |
| Chart | Accuracy theo task; old/new accuracy; số lớp tích lũy |
| Recent activities | Run started, task committed, checkpoint loaded, lỗi |

Nút: `New Run`, `Load Checkpoint`, `Continue Learning`, `Refresh`. `New Run` yêu cầu xác nhận nếu có trạng thái chưa lưu; không xóa run cũ.

### 7.3. Tab Dataset & Classes

**Mục đích:** duyệt CIFAR-100, quản lý lớp đã học, lớp chưa học và tập dữ liệu task nháp.

- Bộ lọc: tên lớp, superclass nếu có metadata, Learned/Unseen/Pending, split được phép duyệt.
- Gallery mẫu theo lớp; hiển thị ảnh gốc 32×32 và bản phóng to bằng nearest-neighbor để tránh tạo cảm giác độ phân giải cao hơn thực tế.
- Bảng lớp: `class_id`, `name`, `source`, `state`, `introduced_task`, `train_count`, `val_count`, `test_count`, `stat_memory_bytes`.
- Chọn nhiều lớp chưa học bằng multiselect; nút `Add to Draft Task`.
- `Create Custom Class`: chỉ Sandbox, tên duy nhất sau normalize, ID từ 100 trở lên, không tái sử dụng ID đã commit.
- `Upload Training Images`: chọn lớp mới trong draft, upload nhiều ảnh, preview, xóa ảnh lỗi, đếm số mẫu, xác nhận nhãn và split.
- `Remove from Draft`, `Clear Draft`, `Save Draft`, `Validate Draft`, `Go to Training`.
- Benchmark mode: hiển thị lớp sắp học theo plan cố định; vô hiệu hóa thêm tùy ý hoặc upload train.
- Cho phép duyệt ảnh lớp cũ bằng dataset browser hoặc evaluator để trình diễn, nhưng không cung cấp đường dẫn tải chúng vào trainer. Ảnh test không có nút `Add to Draft`.

**Điều kiện kiểm tra draft:** lớp mới không trùng learned IDs, ≥2 lớp, train/val hợp lệ, không trùng dữ liệu giữa splits, chưa có job ghi khác. Nếu chưa đạt, hiển thị lý do và không bật Start Training.

### 7.4. Tab Incremental Training

Bố cục hai cột: trái là cấu hình và xác nhận task; phải là progress, log và biểu đồ trực tiếp.

| Nhóm | Điều khiển / hiển thị |
|---|---|
| Task summary | Danh sách lớp mới, số ảnh train/val, model version trước cập nhật |
| Method | No Adaptation / Ours / Ours + Adv; AdaGauss nếu đã tích hợp đúng |
| Hyperparameters | Epochs, batch size, learning rate, KD weight, candidate r, K, eta, lambda grid, gamma, seed |
| Presets | Quick T4 / Quick L4 / Benchmark verified; hiện config thực tế đã áp dụng |
| Controls | Start Training, Cancel Request (hủy tại điểm an toàn), Download Log |
| Stage progress | Prepare → Stage I → Pair selection → Adversarial → Ridge → Gaussian update → Commit → Evaluate |
| Live charts | Total/CE/KD/AC loss, LR, current-task validation accuracy nếu có |
| Transport log | N real, N candidates, N accepted, acceptance rate, lambda_h/z, residual, condition diagnostics |
| Result | Checkpoint version, số lớp trước/sau, thời gian từng stage, trạng thái đánh giá |

`Cancel Request` chỉ đánh dấu yêu cầu hủy, trainer kiểm tra giữa batch/epoch hoặc các stage an toàn. Không gọi là đã hủy khi vẫn đang chạy. Nếu đang commit, hoàn tất commit nguyên tử hoặc rollback nhất quán. Các cấu hình ngoài benchmark được ghi rõ trong run manifest.

### 7.5. Tab Image Recognition

Hai chế độ đầu vào: chọn ảnh ngẫu nhiên từ CIFAR test (lọc lớp đã học/chưa học), hoặc upload ảnh riêng. Hỗ trợ batch ảnh ở P1.

```text
+-----------------------------+-----------------------------------+
| Input image                 | Prediction                        |
| [ Upload ] [ CIFAR sample ] | Top-1: ...                        |
| [ image preview ]           | Top-5 classes / distances         |
| Ground truth (if available) | Introduced task | Latency        |
| [ Predict ] [ Clear ]       | Model version | Correct/Incorrect|
+-----------------------------+-----------------------------------+
| Closed-set: hệ thống chỉ dự đoán trong các lớp đã học.           |
+-----------------------------------------------------------------+
```

- Kết quả: Top-1, Top-3/5, squared Mahalanobis distance (nhỏ hơn tốt hơn), thời gian preprocessing/inference, danh sách lớp ứng viên, model version.
- Chỉ hiển thị Correct/Incorrect nếu có ground truth; với lớp chưa học từ CIFAR, hiển thị `Ground truth is unseen` và lớp bị gán theo closed-set, không tính vào seen-class accuracy.
- Nút `Use image in Draft`: chỉ ảnh upload chưa thuộc test/learner lịch sử, yêu cầu chọn một lớp mới và xác nhận nhãn. Không tự đưa ảnh inference vào train.
- Có dropdown lựa chọn checkpoint để minh họa trước/sau học; khi so sánh sử dụng cùng ảnh và ghi rõ tập lớp ứng viên ở mỗi checkpoint.
- Không đặt thanh confidence phần trăm mặc định; nếu có điểm tương đối phải có giải thích.

### 7.6. Tab Evaluation

Điều khiển: chọn run/checkpoint, `Evaluate Seen Classes`, `Export Metrics`, lọc task/class, chọn chuẩn hóa confusion matrix. Không có nút lấy test metric để chọn hyperparameter.

Hiển thị KPI và các biểu đồ mô tả ở §8: task accuracy, A_inc, forgetting, old/new class accuracy, per-class accuracy, accuracy matrix, confusion matrix, lỗi dự đoán điển hình (chỉ evaluator), training time, memory. Phải hiển thị số mẫu thực tế và số lớp có test data. Custom class không có tập test độc lập phải ghi N/A; không giả định accuracy 0 hay 100%.

### 7.7. Tab Feature Lab

- Chọn task transition, tối đa 5–10 lớp hiển thị một lần, số test points/lớp, PCA basis ID.
- Ba trạng thái: `Old statistics (stale)`, `Transported statistics`, `Reference test distribution`.
- Scatter Plotly, mean marker, covariance ellipse, mũi tên dịch chuyển mean.
- Covariance heatmap trước/sau, delta heatmap, eigenvalue spectrum; khoảng cách mean đến empirical test mean; lỗi covariance nếu có đủ mẫu test.
- Transport diagnostics: Frobenius norm của $\Phi-I$, paired residual trước/sau, lambda validation curve, condition number của regularized normal matrix.
- Bật/tắt từng layer; export PNG/HTML (nếu dependency xuất ảnh được cấu hình), CSV cho metric tổng hợp.
- Cảnh báo: PCA chỉ là hình chiếu 2D, không thể thay thế metric 64 chiều; test reference chỉ dùng minh họa sau commit, không dùng để hiệu chỉnh model.

### 7.8. Tab Adversarial Lab

Hiển thị summary theo lớp cũ: số candidates, accepted, rejected, acceptance rate, khoảng cách prototype trước/sau tổng hợp, số bước K, eta. Biểu đồ loss/distance theo iteration nếu có logging.

**Quy tắc exemplar-free:** ảnh candidate/adversarial chỉ hiển thị trong lúc job đang chạy hoặc ở phiên tái tạo bằng một task hiện hành riêng chưa commit. Sau commit chỉ giữ metric tổng hợp; xóa ảnh và raw input khỏi temp/gallery/cache do app quản lý. Không lưu thumbnail adversarial trong checkpoint, log hoặc báo cáo. UI có thể minh họa nguyên lý bằng sơ đồ không chứa ảnh thật nếu run đã kết thúc. Không tuyên bố adversarial input là ảnh chân thực của lớp cũ.

### 7.9. Tab Method Comparison

Chọn hai hoặc nhiều run tương thích: cùng dataset, class order, task index, test split, seed (nếu so sánh paired) và cấu hình Stage I phù hợp. Hiển thị bảng method/config/metric, đường accuracy và forgetting, runtime, memory; test một ảnh trên nhiều checkpoint, hiển thị top-k khác nhau.

Nếu một phương pháp chưa chạy, hiển thị `Not evaluated`; không tạo checkpoint giả hoặc gán kết quả paper cho model đang chạy. Bảng paper reference đặt riêng và có nhãn `Reported in Paper.pdf`.

### 7.10. Tab Memory & Checkpoints

- Bảng thống kê lớp và kích thước tensor, shape, dtype, finite/PSD checks, task introduced.
- Biểu đồ bytes theo nhóm backbone mean/projected mean/covariance; tổng model weights, temporary VRAM đo riêng.
- Danh sách checkpoint: run ID, task, method, seed, timestamp, file size, status, checksum.
- Nút Save/Load, Resume, Export Statistics (không kèm raw features/ảnh), Export Run Report, Delete run (xác nhận rõ phạm vi).
- Không tải pickle/checkpoint không tin cậy bằng unsafe deserialization. Chỉ chấp nhận checkpoint từ schema và nguồn tin cậy; ưu tiên tensor weights-only hoặc safetensors nếu phù hợp, metadata JSON.

## 8. Trực quan hóa và đánh giá

### 8.1. Định nghĩa metric

Gọi $A_t$ là accuracy trên tập test của toàn bộ lớp đã học đến task $t$ (micro accuracy), $a_{t,j}$ là accuracy của model sau task $t$ trên test của nhóm lớp thuộc task $j$; mọi dự đoán đều xét toàn bộ lớp đã học. Nếu custom data mất cân bằng, báo cáo thêm macro class accuracy và coverage.

| Metric | Công thức / cách đo |
|---|---|
| Seen-class accuracy $A_t$ | correct / total seen-test samples × 100% |
| Final accuracy $A_{last}$ | $A_T$ khi hoàn thành plan T task; run đang chạy ghi latest accuracy |
| Average incremental accuracy $A_{inc}$ | $\frac{1}{T}\sum_{t=1}^{T} A_t$; run chưa xong ghi average-to-date |
| Old-class accuracy | Accuracy trên các lớp $C_{\le t-1}$; N/A ở task 1 |
| New-class accuracy | Accuracy trên các lớp $C_t$ |
| Task forgetting $F_t$ | $\frac{1}{t-1}\sum_{j<t}(\max_{j\le k<t}a_{k,j}-a_{t,j})$; N/A tại t=1; giá trị âm có thể biểu thị cải thiện |
| Balanced / macro accuracy | Trung bình accuracy từng lớp có test data |
| Confusion matrix | Rows=true labels, columns=predicted; counts hoặc normalize theo row |
| Top-k accuracy | Ground truth thuộc k lớp có distance thấp nhất, k=min(k, số lớp đã học) |
| Training time | Wall-clock, chia theo Stage I/II/evaluation; ghi GPU |
| Inference latency | Batch size, warmup, p50/p95 hoặc trung bình; synchronize CUDA khi đo |
| Gaussian memory | Tổng `numel * element_size` của m, mu, covariance gốc |
| GPU memory | Peak allocated/reserved theo job; không lẫn với Gaussian bank |

Forgetting và metric mở rộng là đề xuất cho demo, không phải tất cả đều được báo cáo trong paper. Đối chiếu chính xác cách tính A_inc, A_last theo code nghiên cứu trước benchmark.

### 8.2. Bảng biểu đồ bắt buộc

| ID | Biểu đồ | Trục / dữ liệu | Khi nào cập nhật |
|---|---|---|---|
| V01 | Accuracy over tasks | x=task, y=A_t (%), series method | Sau evaluation |
| V02 | Old vs New Accuracy | x=task, y=accuracy (%) | Sau evaluation |
| V03 | Forgetting curve | x=task, y=percentage points | Sau evaluation |
| V04 | Task accuracy matrix | x=eval task j, y=checkpoint t; ô chưa học=N/A | Sau evaluation |
| V05 | Confusion matrix | true/predicted class | Sau evaluation |
| V06 | Per-class accuracy | bar theo class, màu nhóm task | Sau evaluation |
| V07 | Loss curves | epoch, CE/KD/AC/total | Trong training |
| V08 | PCA + Gaussian ellipses | PC1, PC2; old/transported/test reference | Sau transition |
| V09 | Covariance heatmaps | 64×64, cùng color scale trước/sau | Sau transition |
| V10 | Mean drift / residual | class ID, L2 mean error và transport residual | Sau transition |
| V11 | Lambda validation curve | log lambda, validation residual | Stage II |
| V12 | Adversarial acceptance | old class, accepted/rejected và ratio | Stage II |
| V13 | Memory growth | task, MiB, statistics only/model bytes | Sau commit |
| V14 | Timing breakdown | task, seconds, stage stacked bar | Sau job |
| V15 | Eigenvalue spectrum | eigenvalue rank, eigenvalue | Sau transition |

P0: V01–V11, V13–V14; V12 là P0 nếu chạy Ours + Adv; V15 và tương tác drill-down nâng cao là P1. Biểu đồ có chú thích đơn vị, run/version, legend và dữ liệu export tương ứng. Không điền 0 vào ô chưa học hay chưa đo.

### 8.3. Trực quan hóa PCA đúng cách

Không fit PCA riêng trước và sau rồi so sánh vị trí. Với một transition, chọn một PCA basis duy nhất (ví dụ fit trên tập feature test reference ở model mới cho mục đích phân tích sau commit), sử dụng cùng phép chiếu cho mọi projected mean/covariance cần so. Nếu $B\in\mathbb R^{64\times2}$ và tâm PCA là $u$, mean 2D là $(\mu-u)B$, covariance 2D là $B^\top\Sigma B$. Vẽ ellipse theo eigenvectors/eigenvalues; nếu chọn ellipse 95% theo Gaussian 2D thì dùng hệ số $\sqrt{\chi^2_{2,0.95}}$ và ghi rõ giả định. Dùng raw projected feature moments, không nhầm với correlation matrix dùng inference. Stale stats nằm trong hệ tọa độ cũ nhưng được đặt số học lên basis mới để minh họa mismatch, không phải phép căn chỉnh ground truth.

Test reference moments chỉ là ước lượng từ held-out test samples, không phải true population moments. Lưu số mẫu và không dùng để tune thuật toán. Có thể lưu aggregate drift metrics và plot artefact riêng ở evaluator, không lưu test embeddings vào learner checkpoint.

### 8.4. Ước lượng bộ nhớ thống kê

Với float32, $d=512$, $S=64$:

| Thành phần | Số giá trị / lớp | Byte / lớp |
|---|---:|---:|
| Backbone mean | 512 | 2.048 |
| Projected mean | 64 | 256 |
| Projected covariance | 4.096 | 16.384 |
| Tổng | 4.672 | 18.688 |

100 lớp: 1.868.800 bytes ≈ 1,782 MiB. Đây là phép tính lý thuyết chỉ cho ba tensor gốc, không gồm trọng số model, factorization cache, metadata, file serialization, temporary model và GPU activations. Nếu lưu FP64 thì dung lượng gấp đôi. Không dùng con số này làm tổng memory usage của hệ thống.

### 8.5. Log và export

`metrics.csv`: run_id, task_id, method, seed, model_version, split, n_samples, n_seen_classes, accuracy, old_acc, new_acc, forgetting, a_inc_to_date, time_sec, stats_bytes.

`per_class.csv`: run_id, task_id, class_id, introduced_task, n_test, correct, accuracy.

`transport.csv`: run_id, task_id, space, lambda, val_residual, n_real, n_adv, identity_deviation, condition_number.

`epochs.csv`: run_id, task_id, epoch, ce, kd, ac, total, lr, elapsed_sec.

`adversarial_summary.csv`: run_id, task_id, target_class, n_candidates, n_accepted, mean_distance_before, mean_distance_after.

Xuất JSON config, CSV, plot và báo cáo Markdown tổng hợp, không chứa dữ liệu train thô. Metric thiếu dùng null/NA, không thay bằng 0.

## 9. So sánh phương pháp và benchmark

### 9.1. Phương pháp

| Method ID | Stage I | Stage II | Mục đích |
|---|---|---|---|
| `no_adapt` | Cùng representation learning | Giữ stats cũ nguyên trạng, tính stats lớp mới | Cô lập ảnh hưởng drift |
| `ours` | Cùng representation learning | Ridge identity, real pairs only; mean/covariance transport | Đánh giá transport |
| `ours_adv` | Cùng representation learning | Real + accepted adversarial pairs, identity transport | Phương pháp đầy đủ |
| `adagauss` | Theo AdaGauss | Adapter + pseudo-feature sampling/re-estimation theo code gốc | Baseline nghiên cứu, P1 |
| `finetune` | CE theo thiết kế được ghi rõ | Gaussian/no adaptation hoặc head được định nghĩa nhất quán | Baseline phụ, P1 |

No Adaptation/Ours/Ours + Adv phải dùng cùng khởi tạo, data order/split, Stage I config và seeds. Có thể reuse chính xác Stage I snapshot trong một transition để so sánh riêng Stage II, nhưng nếu chạy full sequence từng phương pháp thì mỗi phương pháp giữ bank lịch sử của mình. Không ghi đè bank của phương pháp khác. Fine-tuning head chỉ dự đoán lớp task hiện tại không tương đương classifier all-seen; nếu sử dụng phải ghi rõ và không trộn vào so sánh công bằng.

### 9.2. Kết quả tham chiếu từ Paper.pdf

Table 1, CIFAR-100 cold-start, mean ± std như bài báo báo cáo:

| Method | T=10 A_last | T=10 A_inc | T=20 A_last | T=20 A_inc |
|---|---:|---:|---:|---:|
| AdaGauss | 46.8 ± 1.2 | 60.9 ± 1.0 | 37.9 ± 1.0 | 54.4 ± 0.8 |
| Ours | 54.6 ± 0.3 | 67.4 ± 0.2 | 45.4 ± 0.7 | 60.1 ± 0.5 |
| Ours + AdvAttack | 55.2 ± 0.3 | 67.6 ± 0.3 | 46.6 ± 0.3 | 60.6 ± 0.5 |

Đơn vị %. Nguồn: Paper.pdf, Table 1, trang 10. Đây không phải mục tiêu nghiệm thu cứng của Quick Demo/Sandbox. Để tái lập benchmark cần protocol và hyperparameters đầy đủ, chạy nhiều seed (paper ghi Ours dùng 5 seed), báo cáo mean/std và toàn bộ sai khác. Không claim SOTA hoặc tái lập thành công chỉ từ một lần chạy.

## 10. Mã nguồn và hợp đồng module

### 10.1. Repository đề xuất

```text
continual-vision/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── app.py
├── configs/
│   ├── quick_t4.yaml
│   ├── quick_l4.yaml
│   ├── benchmark_cifar100_t10.yaml
│   ├── benchmark_cifar100_t20.yaml
│   └── sandbox.yaml
├── notebooks/
│   ├── 01_train_benchmark.ipynb
│   ├── 02_prepare_demo_checkpoints.ipynb
│   └── 03_launch_demo.ipynb
├── src/continual_vision/
│   ├── data/
│   │   ├── cifar100.py
│   │   ├── task_manager.py
│   │   ├── splits.py
│   │   ├── uploads.py
│   │   └── transforms.py
│   ├── models/
│   │   ├── resnet.py
│   │   ├── projector.py
│   │   ├── heads.py
│   │   └── distiller.py
│   ├── losses/
│   │   ├── distillation.py
│   │   └── anti_collapse.py
│   ├── adaptation/
│   │   ├── candidates.py
│   │   ├── adversarial.py
│   │   ├── paired_features.py
│   │   ├── ridge.py
│   │   └── gaussian_transport.py
│   ├── memory/
│   │   ├── gaussian_bank.py
│   │   └── checkpoints.py
│   ├── methods/
│   │   ├── no_adapt.py
│   │   ├── proposed.py
│   │   └── adagauss.py
│   ├── classifiers/mahalanobis.py
│   ├── engine/
│   │   ├── trainer.py
│   │   ├── evaluator.py
│   │   ├── inference.py
│   │   └── run_manager.py
│   ├── metrics/
│   │   ├── accuracy.py
│   │   ├── forgetting.py
│   │   └── resource_usage.py
│   ├── visualization/
│   │   ├── curves.py
│   │   ├── confusion.py
│   │   ├── feature_drift.py
│   │   └── transport.py
│   ├── services/demo_service.py
│   └── ui/
│       ├── dashboard.py
│       ├── dataset_tab.py
│       ├── training_tab.py
│       ├── inference_tab.py
│       ├── evaluation_tab.py
│       ├── feature_tab.py
│       ├── adversarial_tab.py
│       ├── compare_tab.py
│       └── memory_tab.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── smoke_test.py
├── tests/
│   ├── test_task_isolation.py
│   ├── test_ridge.py
│   ├── test_transport.py
│   ├── test_gaussian_bank.py
│   ├── test_mahalanobis.py
│   ├── test_metrics.py
│   ├── test_checkpoint.py
│   └── test_workflow.py
├── docs/
│   └── PHASE1_SPEC.md
└── runs/                      # gitignored
```

`app.py` là entrypoint mỏng, không train khi import. CLI train/evaluate độc lập với UI; notebook chỉ cài đặt, clone, cấu hình và khởi chạy. Thư mục datasets, runs, temp uploads, secrets đều gitignored.

### 10.2. Hợp đồng dữ liệu

```python
# Interfaces/pseudocode; không phải các class hoàn chỉnh.
@dataclass
class ClassSpec:
    class_id: int
    name: str
    source: str              # cifar100 | custom
    introduced_task: int | None

@dataclass
class GaussianStats:
    class_id: int
    backbone_mean: Tensor    # [512]
    projected_mean: Tensor   # [64]
    covariance: Tensor       # [64, 64], raw
    n_train: int
    introduced_task: int

@dataclass
class TaskData:
    task_id: int
    new_classes: list[ClassSpec]
    train_loader: DataLoader
    validation_loader: DataLoader
    # Không chứa full dataset hoặc old train loader.

@dataclass
class Prediction:
    class_ids: list[int]
    distances: list[float]
    model_version: str
    latency_ms: float
```

ID global không thay đổi khi mở rộng class list; training head có thể cần mapping global ID → local target, lưu mapping rõ ràng. Inference dùng global IDs từ bank và không giả định chúng liên tục.

### 10.3. Application service và UI events

| API/service | Input | Output |
|---|---|---|
| `create_run` | preset, method, seed, task plan | run_id, dashboard state |
| `list_classes` | run_id, filters | class table |
| `add_classes` | run_id, class_ids | draft state |
| `create_custom_class` | run_id, name | class_id, draft state |
| `add_training_images` | run_id, class_id, files | accepted/rejected counts, preview |
| `validate_draft` | run_id | errors, warnings, split summary |
| `train_next_task` | run_id, config | progress events, final version/status |
| `predict` | run_id, version, image, top_k | prediction, timing |
| `evaluate` | run_id, version | evaluation summary, plots |
| `get_feature_plots` | run_id, transition, classes | figures, diagnostics |
| `compare_runs` | run_ids, task selection | compatibility status, plots |
| `save_checkpoint` / `load_checkpoint` | run_id/version/path | validated checkpoint metadata |
| `export_report` | run_id | artifact path |

Các callback Gradio phải kiểm tra input server-side, không tin trạng thái nút phía client. `train_next_task` có thể là generator phát progress/loss snapshots; không gửi tensor model qua `gr.State`, chỉ giữ run ID và UI state nhỏ. Refresh tất cả tab bằng model version mới sau commit.

## 11. Quản lý trạng thái và checkpoint

### 11.1. State machine

```mermaid
stateDiagram-v2
    [*] --> Empty
    Empty --> Draft: Create run and select classes
    Ready --> Draft: Add new classes
    Draft --> Training: Validate and start
    Training --> Adapting: Stage I completed
    Training --> Failed: Error / safe cancellation
    Adapting --> Failed: Invalid statistics / error
    Adapting --> Committing: Validate model and bank
    Committing --> Ready: Atomic commit
    Ready --> Evaluating: Run independent evaluation
    Evaluating --> Ready: Evaluation success or recorded failure
    Failed --> Draft: Retry with previous committed version
```

Nếu task đầu không có old stats, bỏ qua transport và đi thẳng tới tính bank mới. Failed/Cancelled không tăng task index và không đánh dấu lớp Learned. Nếu evaluation fail sau commit, model vẫn Ready, metric status=failed và cho retry.

### 11.2. Checkpoint layout

```text
runs/<run_id>/
  manifest.json
  configs/resolved.yaml
  checkpoints/
    task_001/
      weights.pt
      gaussian_stats.pt
      class_registry.json
      checkpoint_manifest.json
    task_002/
      ...
  metrics/
    metrics.csv
    epochs.csv
    per_class.csv
    transport.csv
    adversarial_summary.csv
  evaluator_artifacts/
    confusion_task_002.csv
    plots/
  logs/
    run.log
```

Manifest ghi schema version, git commit, package versions, dataset ID, protocol, class order, split seed, model architecture, method, completed tasks, config hash, checkpoint checksum, GPU và thời gian. Lưu RNG states/optimizer chỉ nếu cần resume chính xác job hiện tại; không lưu ảnh cũ. Resume tại ranh giới task là P0; mid-epoch resume là P1 nếu có cơ chế khôi phục dữ liệu task hiện tại hợp lệ.

Dùng đường dẫn staging cùng filesystem, ghi file tạm, kiểm tra rồi rename/commit; với Google Drive không mặc định rename có tính nguyên tử như local filesystem, nên commit local trước rồi copy và verify checksum vào thư mục version mới. Cập nhật pointer latest sau khi verify. Không sửa checkpoint đã commit. Có thể giữ checkpoint cũ phục vụ so sánh nhưng không giữ ảnh huấn luyện cũ kèm theo.

### 11.3. Chính sách dữ liệu

`dataset_cache/`: CIFAR-100 gốc do dataset/evaluator quản lý. `temp_uploads/<run_id>/<draft_id>/`: ảnh lớp mới tạm thời. `runs/`: weights, Gaussian statistics, metadata và aggregate metrics. Dọn ảnh task upload sau khi commit và mọi adversarial inputs sau adaptation; kiểm tra thư mục temp do Gradio tạo nếu app quản lý được. Nếu lỗi/cancel, giữ draft chưa commit để người dùng retry hoặc xóa theo yêu cầu; không trộn với task đã học. Không xuất ảnh train/adversarial vào log/checkpoint.

Không tuyên bố phương pháp là privacy-preserving tuyệt đối: Gaussian stats và trọng số vẫn có thể chứa thông tin về dữ liệu. Chỉ cam kết điều kiện exemplar-free trong pipeline được kiểm thử.

## 12. Cấu hình và triển khai Colab

### 12.1. Preset khởi đầu

Các giá trị dưới đây là **đề xuất để chạy thử**, chưa benchmark trên GPU T4/L4 và không phải bộ hyperparameter chính thức của Paper.pdf. Benchmark preset phải được đánh dấu `unverified` cho đến khi đối chiếu code nghiên cứu.

| Tham số | Quick T4 | Quick L4 |
|---|---:|---:|
| Input | 32×32 RGB | 32×32 RGB |
| Backbone | ResNet-18 cold-start | ResNet-18 cold-start |
| Backbone / projector dimension | 512 / 64 | 512 / 64 |
| Batch size | 64 | 128 |
| Epochs/task | 10 | 15 |
| Candidate r/class | 25 | 50 |
| Adversarial iterations K | 3 | 3 |
| Pair extraction batch | 64 | 128 |
| Train AMP | FP16 + GradScaler | FP16 + GradScaler (BF16 chỉ nếu kiểm tra hỗ trợ) |
| Ridge solve / moments | FP64 hoặc FP32 đã kiểm tra sai số | Tương tự |
| Bank persistence | FP32 | FP32 |
| GPU concurrency (training) | 1 | 1 |
| DataLoader workers | 2 | 2–4 |

ResNet CIFAR stem (3×3 stride 1, bỏ maxpool) là phương án demo đề xuất, cần đối chiếu với code AdaGauss trước khi dùng benchmark. Dùng train transform và eval transform riêng (random crop/flip đề xuất cho train; deterministic cho eval/pairs/moments; chuẩn hóa CIFAR cố định theo config). Ảnh upload sử dụng cùng preprocessing với inference. Không resize mặc định lên 224×224 nếu demo đang dùng CIFAR stem. Thử smoke test với batch nhỏ, giảm batch nếu CUDA OOM, không tự thay đổi protocol đã ghi log.

### 12.2. YAML mẫu

```yaml
# configs/quick_t4.yaml — draft, cần kiểm nghiệm thực tế
run:
  protocol: quick_demo
  seed: 42
  method: ours_adv
  benchmark_verified: false
  task_plan:
    - [bottle, bowl, can, cup, plate]
    - [clock, keyboard, lamp, telephone, television]
    - [bicycle, bus, motorcycle, pickup_truck, train]
    - [bear, leopard, lion, tiger, wolf]
data:
  name: cifar100
  root: /content/continual-vision/dataset_cache
  image_size: 32
  val_per_class: 50
  workers: 2
model:
  backbone: resnet18
  pretrained: false
  cifar_stem: true
  backbone_dim: 512
  projected_dim: 64
training:
  epochs: 10
  batch_size: 64
  optimizer: sgd
  lr: 0.01       # demo starting point, not paper hyperparameter
  momentum: 0.9
  weight_decay: 0.0005
  amp: true
  kd_weight: null  # resolve using verified Stage I implementation
  anti_collapse: true
adaptation:
  use_adversarial: true
  candidates_per_old_class: 25
  steps: 3
  eta: 0.02      # provisional, raw pixel [0,1] domain
  lambda_h_grid: [0.01, 0.1, 1.0, 10.0, 100.0]
  lambda_z_grid: [0.01, 0.1, 1.0, 10.0, 100.0]
  solve_dtype: float64
classifier:
  gamma: 0.1     # provisional shrinkage, not confirmed from paper
  eps: 1.0e-8
  top_k: 5
storage:
  root: /content/continual-vision/runs
  bank_dtype: float32
  retain_old_training_images: false
  retain_adversarial_images: false
ui:
  default_concurrency_limit: 1
  share: true
```

`kd_weight: null` cố ý để chưa chốt giá trị thiếu trong tài liệu. Config validator phải yêu cầu resolve tham số này cùng công thức loss/schedule trước khi start task có KD. Không tự điền giá trị mà không ghi lại. Khi chạy Ours không Adv, vô hiệu hóa adversarial generation hoàn toàn. Với benchmark, freeze toàn bộ config đã xác minh và hash vào manifest.

### 12.3. Notebook launcher (khung dự kiến)

Cell 1 — chọn Runtime > Change runtime type > GPU, kiểm tra môi trường:

```python
!nvidia-smi
import torch
print(torch.__version__)
assert torch.cuda.is_available(), 'Please enable a GPU runtime.'
print(torch.cuda.get_device_name(0))
```

Cell 2 — clone repo (thay URL và commit thật):

```python
!git clone https://github.com/USERNAME/continual-vision.git
%cd /content/continual-vision
# !git checkout <verified-commit-or-tag>
!pip install -r requirements.txt
!pip install -e .
```

`requirements.txt` và version lock phải được tạo sau smoke test trên Colab hiện hành. Không cài đè tùy tiện PyTorch/CUDA có sẵn; xác minh torch/torchvision tương thích, pin Gradio, Plotly và các dependency ứng dụng đã test. Ghi version trong run report.

Cell 3 — kiểm tra dataset và chạy unit tests:

```python
from torchvision.datasets import CIFAR100
train = CIFAR100(root='./dataset_cache', train=True, download=True)
test = CIFAR100(root='./dataset_cache', train=False, download=True)
assert len(train) == 50000 and len(test) == 10000
assert len(train.classes) == 100
# Do not pass full datasets to the incremental trainer.
!python -m pytest -q
```

Cell 4 — tùy chọn lưu checkpoint trên Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Cell 5 — khởi chạy ứng dụng (API đề xuất, cần hiện thực trong app.py):

```python
import os
from app import create_app

# Set DEMO_USER and DEMO_PASSWORD via a secure secret mechanism, not in Git.
user = os.environ.get('DEMO_USER')
password = os.environ.get('DEMO_PASSWORD')
assert user and password, 'Configure demo credentials first.'
app = create_app(config_path='configs/quick_t4.yaml')
app.queue(default_concurrency_limit=1, max_size=8).launch(
    share=True, debug=True, auth=(user, password)
)
```

Tất cả callback và lệnh CLI trong tài liệu là hợp đồng dự kiến, không phải các file đã tồn tại. Link Gradio share là link công khai có thể truy cập qua Internet; xác thực giúp hạn chế truy cập, không nên upload dữ liệu nhạy cảm. Tuân thủ điều khoản Colab; runtime GPU và thời lượng không được bảo đảm, giao diện chỉ tồn tại khi runtime hoạt động. Chuẩn bị notebook/CLI để chạy đánh giá không phụ thuộc UI và checkpoint dự phòng nếu runtime ngắt.

### 12.4. CLI dự kiến

```bash
python scripts/train.py --config configs/quick_t4.yaml
python scripts/evaluate.py --run-id RUN_ID --task 2
python scripts/smoke_test.py --device cuda
```

Benchmark chạy qua CLI/notebook có logging để tránh phụ thuộc người dùng giữ trình duyệt. Demo UI có thể load checkpoint đã train sẵn hoặc thực hiện train task mới thật. Không giả lập training bằng sleep hay các metric ngẫu nhiên.

### 12.5. Quản lý GitHub

- Repository chứa README (quickstart), đặc tả này, notebook, configs, source, tests.
- Thêm badge chỉ khi CI thực sự chạy; CI CPU unit tests không thay thế GPU integration tests.
- `.gitignore`: `dataset_cache/`, `runs/`, `checkpoints/`, `temp_uploads/`, `.env`, `__pycache__/`, notebook output lớn.
- Tạo release tag cho demo ổn định; lưu checkpoint dự phòng kèm manifest và checksum ở Drive hoặc nơi lưu trữ được phép.
- Kiểm tra giấy phép AdaGauss và các dependency trước khi sao chép/phân phối code; ghi nguồn nếu sử dụng hoặc chuyển thể.

## 13. Kiểm thử và tiêu chí nghiệm thu

### 13.1. Unit tests bắt buộc

| Test | Điều kiện đạt |
|---|---|
| Task disjointness | Từ chối class ID đã learned trong current task |
| Current-task isolation | Loader trainer không trả ảnh train lớp cũ, test hoặc future classes |
| First task | Không chạy KD/adversarial/transport; bank đủ các lớp mới |
| Identity transport | Nếu X_old=X_new, lambda>0 thì Phi gần I trong tolerance số học |
| Strong regularization | Với dữ liệu cố định, lambda rất lớn làm Phi tiến gần I |
| Closed-form solution | Residual phương trình chuẩn gần 0; đối chiếu batch vs streaming |
| Covariance propagation | So với synthetic samples được biến đổi tuyến tính; symmetry và PSD trong tolerance |
| Mean propagation | Đúng affine projection sau backbone transport; kiểm tra bias |
| NCM acceptance | Chỉ accept nếu nearest old prototype đúng target |
| Empty accepted set | Ours + Adv vẫn dùng real pairs và log 0 accepted |
| Mahalanobis | Đối chiếu implementation solve với reference nhỏ; top-k đúng thứ tự |
| Raw stats integrity | Inference shrinkage/correlation không mutate raw covariance |
| Global IDs | ID không liên tục vẫn map đúng label và confusion matrix |
| Forgetting/accuracy | So với ma trận accuracy nhỏ tính tay; task đầu N/A |
| Checkpoint reload | Same preprocessing và checkpoint cho dự đoán tương đương trong tolerance |
| Failure / cancel | Không commit model hỏng, giữ model cũ, task index không tăng |
| Data cleanup | Không có raw historical train/adv images trong learner checkpoints/logs/cache quản lý |

### 13.2. Integration tests

1. CPU smoke: 2 task nhỏ, mỗi task ≥2 lớp, ít ảnh, 1 epoch. Kiểm tra workflow chứ không đánh giá chất lượng mô hình.
2. Colab GPU smoke: train task 1, infer, train task 2, save/load, evaluate. Ghi hardware và package versions.
3. Quick Demo: chạy đủ 4 task, ít nhất Ours và Ours + Adv, cùng điều kiện, kiểm tra tất cả biểu đồ bắt buộc; chạy No Adaptation để thấy ảnh hưởng drift.
4. Upload flow: ảnh hợp lệ, ảnh lỗi, ảnh trùng, sai label, lớp mới ngoài CIFAR, lớp cũ bị từ chối train, test ảnh unseen closed-set.
5. UI: mọi tab cập nhật version nhất quán, các nút thực hiện đúng chức năng, trường hợp chưa có dữ liệu hiển thị N/A, lỗi không làm mất checkpoint.
6. Stress: nhiều job đồng thời bị queue/khóa, batch-size OOM được báo rõ, restart runtime và load checkpoint hợp lệ.
7. Benchmark: sau khi có config xác minh, chạy T=10 và T=20 theo seed đã ghi; kiểm tra thống kê qua nhiều seed trước khi công bố.

### 13.3. Checklist nghiệm thu giai đoạn 1

- [ ] Repo clone thành công, notebook chạy được trên T4 và L4 đã kiểm tra (ghi rõ GPU thực tế nếu chỉ có một loại).
- [ ] CIFAR-100 tự tải, đúng fine labels, chia task và split không rò rỉ.
- [ ] Task 1 và task tiếp theo thực sự huấn luyện model, không dùng metric mô phỏng.
- [ ] Learner không replay ảnh train lịch sử; chỉ nhận current-task loader + model/bank.
- [ ] Stage I CE/KD/AC đúng implementation đã chọn; Stage II đúng công thức Paper.pdf.
- [ ] Cho chọn lớp mới có sẵn; cho thêm ảnh vào draft; custom class Sandbox dùng được nếu hoàn thành P1.
- [ ] Predict ảnh upload và ảnh CIFAR trên toàn bộ lớp đã học; cảnh báo closed-set rõ ràng.
- [ ] Loss, accuracy, forgetting, confusion matrix, PCA, mean/covariance drift và memory được tính từ run thật.
- [ ] So sánh No Adaptation, Ours, Ours + Adv công bằng; phương pháp chưa chạy hiển thị N/A.
- [ ] Checkpoint save/load/resume, export CSV/JSON/report hoạt động.
- [ ] Job lỗi hoặc bị hủy không phá hỏng model đang phục vụ.
- [ ] README hướng dẫn cài đặt, thao tác demo và nêu rõ giới hạn.
- [ ] Không lưu ảnh/adversarial lịch sử trong learner sau commit; không claim bảo mật tuyệt đối.
- [ ] Bảng kết quả paper tách riêng khỏi kết quả demo thực tế.

Không đặt ngưỡng accuracy tùy tiện cho nghiệm thu kỹ thuật. Tiêu chí khoa học riêng: báo cáo mức cải thiện/giảm so với baseline từ run thực; nếu không cải thiện, vẫn báo cáo trung thực và phân tích nguyên nhân (data ít, drift, hyperparameters, seed, protocol khác).

## 14. Kịch bản trình diễn

### 14.1. Kịch bản chính với CIFAR-100 Quick Demo

| Bước | Thao tác | Kết quả cần quan sát |
|---|---|---|
| 1 | Mở Colab, load checkpoint Task 1 hoặc train Task 1 | 5 lớp đã học; 5 Gaussian records |
| 2 | Predict ảnh bottle/cup từ test | Top-k trên 5 lớp; có ground truth |
| 3 | Predict ảnh keyboard chưa học | Bị gán một trong 5 lớp; closed-set warning |
| 4 | Chọn Task 2 (clock, keyboard, lamp, telephone, television) | Draft có 5 lớp mới và 2.500 ảnh train gốc trước split |
| 5 | Start Training hoặc load checkpoint đã chuẩn bị | Stage I/II thật hoặc ghi rõ đang load run trước |
| 6 | Mở Training/Adversarial Lab | Loss, accepted samples, lambda_h/z, drift diagnostics |
| 7 | Predict lại keyboard và ảnh bottle/cup | So kết quả cùng ảnh trước/sau; hiện 10 lớp ứng viên |
| 8 | Evaluation | Accuracy, old/new, forgetting, confusion matrix |
| 9 | Feature Lab | Stale vs transported moments, PCA và covariance |
| 10 | Compare | No Adaptation/Ours/Ours + Adv từ các run tương thích |
| 11 | Memory & Checkpoints | 10 lớp, 186.880 bytes stats FP32, 0 ảnh train lịch sử trong learner |
| 12 | Tiếp Task 3/4 nếu phù hợp | Mô hình mở rộng đến 20 lớp |

Không hứa ảnh cụ thể luôn đúng sau khi học. Chọn ví dụ minh họa đã được xác định từ run thật, đồng thời trình bày metric trên toàn bộ test set để tránh chỉ chọn ảnh có lợi. Bản trình diễn có thể load checkpoint để tiết kiệm tài nguyên, nhưng phải phân biệt rõ kết quả đã train trước với task đang huấn luyện trực tiếp.

### 14.2. Kịch bản bổ sung ảnh và lớp tùy chỉnh (Sandbox)

Tạo run Sandbox từ đầu hoặc branch checkpoint tương thích. Thêm hai lớp mới chưa học (ví dụ một lớp CIFAR còn lại và một lớp ngoài CIFAR do người dùng đặt tên), upload ảnh cho custom class, kiểm tra dữ liệu, split và label. Huấn luyện task, kiểm tra class registry và suy luận. Dữ liệu ngoài CIFAR có domain/resolution shift; kết quả có thể kém vì backbone cold-start chỉ học ảnh 32×32. Không gộp run này vào benchmark chuẩn.

Nếu người dùng chỉ có ảnh của đúng một lớp mới, giữ ở draft để bổ sung lớp thứ hai; giải thích giới hạn Stage I, không tự tạo lớp giả hoặc dùng lại lớp cũ để đủ số lớp.

## 15. Lộ trình phát triển và mở rộng

| Mốc | Công việc | Đầu ra |
|---|---|---|
| M1 — Data & Model | CIFAR loader, class registry, task/split manager, ResNet/projector, Stage I verified | Train task 1 qua CLI |
| M2 — Gaussian & Transport | Bank, Mahalanobis, candidates, adversarial, lambda selection, moment updates | Train task 2 và unit tests |
| M3 — Evaluation | Accuracy matrix, forgetting, metrics CSV, confusion matrix, PCA/drift | Đánh giá 2–4 task |
| M4 — UI P0 | Dashboard, dataset, training, predict, evaluation, feature, memory, compare | Gradio demo dùng checkpoint và train thật |
| M5 — Interaction P1 | Upload nhiều ảnh, custom class Sandbox, adversarial explorer, AdaGauss | Demo mở rộng và baseline đầy đủ |
| M6 — Colab QA | T4/L4 smoke, version lock, checkpoint dự phòng, README, security | Release phase-1 |

Không gán ngày hoàn thành hoặc thời gian train khi chưa có benchmark hardware. Ưu tiên hoàn thành CLI thuật toán trước UI; mọi tab dựa trên cùng application service.

### Hướng mở rộng giai đoạn 2 (không triển khai trong phase-1)

- Video inference: trích frame → dùng chung image inference service → temporal smoothing → overlay tên lớp.
- Video training: chọn các video một đối tượng, trích frame, lọc ảnh trùng/mờ, xác nhận nhãn, chia theo phiên quay, đưa vào Draft Task.
- Dataset video phù hợp hơn (ví dụ CORe50) qua adapter `DatasetManager`; có thể cần input size và protocol mới, không mặc định checkpoint CIFAR tổng quát tốt trên video.
- Open-set recognition: module reject/Unknown, ngưỡng hiệu chuẩn, đánh giá riêng AUROC/FPR95 và known/unknown; không gọi đây là chức năng của paper gốc.
- Human-in-the-loop: queue unknown samples, người dùng đặt tên và xác nhận dữ liệu trước khi học.
- Multi-object detection: detector/proposal + crop + EFCIL classifier; là bài toán mở rộng, không đồng nhất với phân loại ảnh.

Thiết kế phase-1 phải tách `predict(image)` khỏi UI để module video dùng lại được mà không sửa thuật toán Gaussian transport.

## 16. Nguồn và các điểm chưa xác định

### 16.1. Nguồn chính

1. **Paper.pdf** (tệp người dùng cung cấp), 13 trang. §3.1–3.3 (trang 4–5): EFCIL và representation learning; §4.1–4.5 (trang 6–9): candidate selection, adversarial generation, identity-regularized ridge, Gaussian transport, Mahalanobis inference và memory; §5.1–5.2, Table 1 (trang 9–10): dataset/protocol, backbone 512 → 64 và kết quả CIFAR-100. Đây là bản thảo có một số tham chiếu placeholder và bảng thí nghiệm chưa đầy đủ, không giả định mọi chi tiết đã được xác nhận.
2. AdaGauss: Rypeść et al., *Task-recency bias strikes back: Adapting covariances in exemplar-free class incremental learning*, NeurIPS 2024. Code tham khảo: https://github.com/grypesc/AdaGauss ; bài báo: https://arxiv.org/abs/2409.18265
3. CIFAR-100, Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009: https://www.cs.toronto.edu/~kriz/cifar.html ; mô tả dataset bổ sung: https://github.com/tensorflow/datasets/blob/master/docs/catalog/cifar100.md
4. Gradio Blocks: https://www.gradio.app/docs/gradio/blocks ; launch/queue: https://gradio.app/main/docs/gradio/blocks
5. Google Colab FAQ: https://research.google.com/colaboratory/faq.html

### 16.2. Phân biệt thông tin paper và quyết định thiết kế

| Nội dung | Nguồn / trạng thái |
|---|---|
| EFCIL, 2-stage training, adversarial + real pairs | Paper.pdf |
| ResNet-18, d=512, S=64, identity ridge và moment transport | Paper.pdf |
| Mahalanobis correlation normalization và raw statistics memory | Paper.pdf |
| T=10/20, cold-start CIFAR-100, kết quả Table 1 | Paper.pdf |
| Quick Demo 20 lớp, class order và split 450/50 | Đề xuất phase-1, không phải protocol paper |
| Gradio 9 tabs, CSV schemas, checkpoint policy, P0/P1 | Đề xuất kỹ thuật |
| Preset T4/L4, lr, r, K, eta, gamma, lambda grid | Giá trị thử nghiệm đề xuất; chưa đo, chưa xác nhận tương đương paper |
| Custom class, upload ảnh, giới hạn tối thiểu hai lớp/task | Quyết định triển khai nhằm giữ rõ giả thiết Stage I; cần đối chiếu code gốc |
| PCA, forgetting, runtime metrics | Phân tích bổ sung của demo, không mặc định là đóng góp paper |
| Unknown/video/zero-shot | Không thuộc phase-1 |

### 16.3. Các việc cần xác nhận trước khi chốt code nghiên cứu

- [ ] Lấy mã nguồn tác giả (nếu có) hoặc chốt implementation AdaGauss được phép sử dụng.
- [ ] Xác minh công thức KD/AC, distiller, training head, optimizer, LR schedule, epochs, augmentation, CIFAR stem, batch size, seed/class order.
- [ ] Xác minh candidate count r, số bước K, step size eta, pixel/normalization domain, lambda grid và held-out split; cách chọn gamma và covariance convention.
- [ ] Kiểm tra các giá trị hyperparameter ở Table 3 của bản thảo (cột sample count chưa có số liệu đầy đủ; ký hiệu alpha cần xác định quan hệ với eta, không tự quy đổi).
- [ ] Tạo environment lock và chạy thử thật trên T4/L4.
- [ ] Ghi rõ mọi sai khác nếu không thể tái lập đầy đủ protocol của paper.

**Kết luận:** Phase-1 là một workbench CIFAR-100 supervised EFCIL, có khả năng học task mới thực sự, nhận dạng ảnh, phân tích Gaussian statistical adaptation và so sánh các phương pháp. Thiết kế cho phép bổ sung dữ liệu có nhãn của lớp mới mà không replay ảnh lịch sử. Unknown detection và video sẽ được bổ sung sau khi pipeline cơ bản đã hoạt động và được kiểm chứng.
