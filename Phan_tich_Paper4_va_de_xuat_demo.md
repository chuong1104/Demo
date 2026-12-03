# Phân tích bài báo và đề xuất xây dựng demo EFCIL

> **Nguồn phân tích:** `Paper(4).pdf` (13 trang).  
> **Mục tiêu:** hiểu đúng phương pháp trong bài báo, thiết kế demo đồ án nhận đầu vào ảnh hoặc video, lựa chọn dữ liệu, kiến trúc phần mềm, lộ trình huấn luyện và đánh giá.

---

## 1. Tóm tắt bài báo

### 1.1. Bài toán nghiên cứu

Bài báo tập trung vào **Exemplar-Free Class-Incremental Learning (EFCIL)** – học tăng dần theo lớp mà không lưu lại ảnh huấn luyện của các lớp cũ.

Một hệ thống EFCIL được học qua nhiều Task. Mỗi Task giới thiệu một nhóm lớp mới và không trùng với các lớp ở Task trước. Khi học Task mới:

- Hệ thống chỉ được truy cập dữ liệu của Task hiện tại.
- Ảnh huấn luyện của những Task trước không được lưu trữ hoặc sử dụng lại.
- Hệ thống được phép giữ tham số mô hình và các thống kê gọn của lớp cũ.
- Sau mỗi Task, mô hình phải phân loại được tất cả lớp đã xuất hiện, không cần biết trước Task ID của ảnh kiểm tra.

Ví dụ với bài toán nhận diện loài chim:

| Giai đoạn | Dữ liệu huấn luyện hiện tại | Các lớp cần nhận diện sau Task |
|---|---|---|
| Task 1 | 20 loài đầu tiên | 20 loài |
| Task 2 | 20 loài mới | 40 loài |
| Task 3 | 20 loài mới | 60 loài |
| ... | ... | ... |
| Task 10 | 20 loài mới | 200 loài |

Khó khăn nằm ở **catastrophic forgetting** (quên thảm họa): khi mô hình tiếp tục học lớp mới, biểu diễn đặc trưng của các lớp cũ có thể thay đổi. Vì không còn ảnh cũ nên không thể đơn giản đưa ảnh đó qua mô hình mới để tính lại thống kê.

### 1.2. Ý tưởng tổng quát

Các phương pháp Gaussian-based EFCIL lưu lại thống kê của mỗi lớp, chủ yếu gồm:

- **Mean / Prototype:** vị trí trung tâm của lớp trong không gian đặc trưng.
- **Covariance:** mô tả mức độ và hướng phân tán của các đặc trưng trong lớp.

Khi Feature Extractor thay đổi từ Task \(t-1\) sang Task \(t\), vị trí trung tâm và hình dạng phân bố của lớp cũ có thể thay đổi. Vì vậy, các thống kê đã lưu trở nên không còn tương thích hoàn toàn với Feature Space hiện tại.

Bài báo đề xuất một cơ chế **Identity-Regularized Transport** để ước lượng sự thay đổi giữa biểu diễn cũ và biểu diễn mới. Cơ chế này kết hợp:

1. Ảnh thật thuộc Task hiện tại.
2. Adversarial inputs được điều chỉnh để tiến gần prototype của lớp cũ.
3. Hai phép biến đổi tuyến tính có regularization hướng về ma trận đồng nhất.
4. Cách cập nhật Mean và Covariance riêng biệt theo hai không gian đặc trưng.

### 1.3. Đóng góp chính

Theo nội dung bài báo, các đóng góp chính là:

- Kết hợp quan sát từ ảnh thật của Task hiện tại và prototype-directed adversarial inputs để ước lượng sự thay đổi giữa các biểu diễn liên tiếp.
- Đề xuất hai phép transport tuyến tính có identity-centered regularization.
- Cập nhật class mean thông qua backbone space và projector hiện tại.
- Cập nhật projected covariance bằng phép biến đổi giải tích, không cần Gaussian resampling.
- Đánh giá trên CIFAR-100, TinyImageNet, ImageNet-100 và CUB-200.

### 1.4. Quan hệ với AdaGauss và ADC

Cần phân biệt đúng các phương pháp:

- **AdaGauss:** cung cấp nền tảng Gaussian-based EFCIL và mục tiêu Representation Learning mà bản thảo này kế thừa.
- **ADC:** có chiến lược dùng ảnh hiện tại và perturbation hướng về prototype cũ để thu được quan sát gần vùng lớp cũ hơn.
- **Phương pháp trong Paper(4).pdf:** giữ Stage I (Representation Learning) theo hướng AdaGauss, tập trung thiết kế lại Stage II (Statistical Adaptation), với hai transport mapping có identity regularization và cập nhật moment theo hai không gian khác nhau.

Do đó, không nên mô tả bài báo như thể nó chỉ là ADC, cũng không nên nói rằng nó thay thế toàn bộ AdaGauss.

---

## 2. Phân tích phương pháp theo từng bước

### 2.1. Kiến trúc biểu diễn

Bài báo phân biệt hai loại đặc trưng:

\[
h_t(x)\in\mathbb R^{1\times d}
\]

là đặc trưng sau Backbone, và

\[
z_t(x)=h_t(x)P_t^\top+b_t\in\mathbb R^{1\times S}
\]

là đặc trưng sau Projector.

Trong phần Implementation Details, cấu hình được nêu là:

| Thành phần | Kích thước |
|---|---:|
| Backbone | ResNet-18 |
| Backbone feature | 512 chiều |
| Projected feature | 64 chiều |
| Projector | Affine projector |

Với cấu hình này, \(d=512\) và \(S=64\).

Đối với mỗi lớp \(c\), hệ thống giữ ba thống kê:

| Ký hiệu | Tên | Ý nghĩa |
|---|---|---|
| \(m_c\) | Backbone Mean | Mean của đặc trưng trong backbone space, kích thước \(d\) |
| \(\mu_c\) | Projected Mean / Prototype | Mean trong projected space, kích thước \(S\) |
| \(\Sigma_c\) | Projected Covariance | Covariance trong projected space, kích thước \(S\times S\) |

Mean và Prototype trong ngữ cảnh này đều là vector trung bình đặc trưng, nhưng chúng nằm ở hai không gian khác nhau. Chúng không phải ảnh trung bình của lớp.

### 2.2. Stage I – Representation Learning

Ở Task \(t\):

- Mô hình cũ \(z^{t-1}\) được giữ cố định.
- Mô hình hiện tại \(z^t\) được huấn luyện trên dữ liệu \(\mathcal D_t\).
- Mục tiêu huấn luyện được mô tả là tổng của Classification Loss, Knowledge Distillation Loss và Anti-Collapse Loss:

\[
\mathcal L_{rep}^t=
\mathcal L_{CE}^t+
\lambda_{KD}\mathcal L_{KD}^t+
\mathcal L_{AC}^t.
\]

Trong đó:

- \(\mathcal L_{CE}^t\): học phân loại các lớp mới.
- \(\mathcal L_{KD}^t\): căn chỉnh biểu diễn hiện tại với mô hình trước qua một learnable distiller.
- \(\mathcal L_{AC}^t\): hạn chế dimensional collapse.
- \(\lambda_{KD}\): trọng số của thành phần distillation.

Knowledge Distillation được bỏ qua ở Task đầu tiên.

**Lưu ý triển khai:** Paper(4).pdf nói rõ rằng Stage I kế thừa AdaGauss, nhưng không trình bày toàn bộ chi tiết triển khai của AdaGauss. Muốn tái hiện sát bài báo, cần đối chiếu thêm cấu hình, loss, optimizer, schedule và protocol của AdaGauss. Không nên tự thay bằng một quy trình train CE đơn giản rồi gọi đó là reproduction đầy đủ.

### 2.3. Stage II – Statistical Adaptation

Sau Stage I, mô hình cũ và mới đều được cố định. Stage II ước lượng sự thay đổi của biểu diễn rồi cập nhật thống kê của lớp cũ.

Luồng tổng quát:

```mermaid
flowchart TD
    A[Current-task images] --> B[Candidate Selection using Old Model]
    B --> C[Prototype-directed Adversarial Optimization]
    C --> D[NCM Acceptance Filter]
    D --> E[Accepted adversarial inputs]
    A --> F[Real current-task observations]
    E --> G[Pair old/current model features]
    F --> G
    G --> H[Estimate backbone transport Phi_h]
    G --> I[Estimate projected transport Phi_z]
    H --> J[Update old-class backbone means]
    I --> K[Update old-class projected covariances]
    J --> L[Apply current projector]
    K --> M[Updated Gaussian statistics]
    L --> M
    M --> N[Inference over all seen classes]
```

### 2.4. Candidate Selection

Do không còn ảnh của lớp cũ, hệ thống chọn ứng viên từ ảnh của Task hiện tại.

Với mỗi lớp cũ \(c\), hệ thống đưa ảnh hiện tại \(x_i\) qua Old Model rồi tính khoảng cách đến projected mean đã lưu:

\[
d_i=\left\|z^{t-1}(x_i)-\mu_c^{t-1}\right\|_2.
\]

Sau đó lấy \(r\) ảnh có khoảng cách nhỏ nhất:

\[
I_c=\operatorname{argsort}_{i=1,\ldots,n_t}(d_i)[1:r].
\]

**Mục đích:** chọn điểm khởi tạo có biểu diễn tương đối gần prototype cũ, để bước tối ưu đối kháng không phải bắt đầu từ khoảng cách quá xa.

Ví dụ minh họa:

- Task 1 đã học Dog và Cat.
- Task 2 đang học Horse và Cow.
- Ảnh Dog/Cat cũ không còn được truy cập.
- Với prototype Dog đã lưu, hệ thống đưa ảnh Horse/Cow qua Old Model, tính khoảng cách và chọn các ảnh gần prototype Dog nhất.
- Các ảnh được chọn được gắn target class Dog để bắt đầu adversarial optimization.

Ảnh được chọn không nhất thiết giống lớp mục tiêu về mặt pixel. Tiêu chí chọn là khoảng cách trong Feature Space của Old Model.

### 2.5. Adversarial Sample Generation

Với ảnh ứng viên \(x_i\) và lớp mục tiêu cũ \(c\), bài báo định nghĩa:

\[
\mathcal L_{adv}(x,c)=
\left\|z^{t-1}(x)-\mu_c^{t-1}\right\|_2^2.
\]

Ảnh được cập nhật bằng normalized gradient descent:

\[
x^{(k+1)}=x^{(k)}-
\eta\frac{\nabla_x\mathcal L_{adv}(x^{(k)},c)}
{\left\|\nabla_x\mathcal L_{adv}(x^{(k)},c)\right\|_2}.
\]

Diễn giải:

- \(x\): ảnh đầu vào, có thể hiểu là tensor pixel.
- \(z^{t-1}(x)\): đặc trưng projected do Old Model tạo ra.
- \(\mu_c^{t-1}\): prototype cũ của lớp mục tiêu.
- \(\mathcal L_{adv}\): bình phương khoảng cách giữa đặc trưng ảnh và prototype.
- \(\nabla_x\mathcal L_{adv}\): gradient của loss theo pixel đầu vào.
- \(\eta\): bước cập nhật.
- \(K\): số vòng lặp tối ưu.

**Đối tượng được cập nhật là ảnh đầu vào**, không phải trọng số Old Model. Tham số của Old Model giữ cố định trong quá trình này.

Sau \(K\) bước, ảnh chỉ được chấp nhận nếu lớp có mean gần nhất theo NCM đúng bằng lớp mục tiêu:

\[
\operatorname*{arg\,min}_{j\in\mathcal C_{\leq t-1}}
\left\|z^{t-1}(x^{(K)})-\mu_j^{t-1}\right\|_2^2=c.
\]

Như vậy, không phải mọi candidate đều tạo ra adversarial input hợp lệ. Có thể có ảnh bị từ chối.

**Những gì nên hiển thị trong demo:** ảnh gốc, ảnh sau tối ưu, loss/khoảng cách theo từng bước, target class, số bước tối ưu và trạng thái NCM Accepted/Rejected.

### 2.6. Identity-Regularized Transport Estimation

Tập quan sát gồm:

- Ảnh thật thuộc Task hiện tại.
- Adversarial inputs đã được NCM chấp nhận.

Cùng một ảnh được đưa qua cả Old Model và Current Model để tạo cặp đặc trưng:

\[
H^-=[h^{t-1}(u_i)]_{i=1}^{N},\qquad
H^+=[h^t(u_i)]_{i=1}^{N},
\]

\[
Z^-=[z^{t-1}(u_i)]_{i=1}^{N},\qquad
Z^+=[z^t(u_i)]_{i=1}^{N}.
\]

- \(H^-,H^+\): cặp đặc trưng backbone cũ/mới.
- \(Z^-,Z^+\): cặp đặc trưng projected cũ/mới.

Với cặp đặc trưng tổng quát \((X^-,X^+)\), bài báo tối ưu:

\[
\Phi=\operatorname*{arg\,min}_{W\in\mathbb R^{q\times q}}
\left\{
\|X^-W-X^+\|_F^2+
\lambda\|W-I_q\|_F^2
\right\}.
\]

Nghiệm đóng:

\[
\Phi=\left((X^-)^\top X^-+\lambda I_q\right)^{-1}
\left((X^-)^\top X^++\lambda I_q\right).
\]

Phương pháp được áp dụng hai lần:

\[
\Phi_h\in\mathbb R^{d\times d},\qquad
\Phi_z\in\mathbb R^{S\times S}.
\]

Với cấu hình trong bài báo:

- \(\Phi_h\): ma trận 512 × 512.
- \(\Phi_z\): ma trận 64 × 64.

**Ý nghĩa Identity Regularization:**

- Thành phần \(\|X^-W-X^+\|_F^2\) tìm phép biến đổi phù hợp với các cặp quan sát.
- Thành phần \(\lambda\|W-I_q\|_F^2\) khuyến khích phép biến đổi gần ma trận đồng nhất.
- Khi dữ liệu quan sát chưa đủ để xác định một hướng thay đổi, regularization khiến phép biến đổi có xu hướng bảo toàn hướng đó.
- \(\lambda\) lớn hơn làm transport bị ràng buộc mạnh hơn về phía identity.

Bài báo chọn \(\lambda_h\) và \(\lambda_z\) độc lập bằng held-out real current-task feature pairs, sau đó ước lượng lại các mapping trên toàn bộ ảnh thật và adversarial inputs được chấp nhận.

### 2.7. Mean và Covariance Transport

#### Mean transport

Với mỗi lớp cũ:

\[
m_c^t=m_c^{t-1}\Phi_h,
\]

\[
\mu_c^t=m_c^tP_t^\top+b_t.
\]

Ý nghĩa:

1. Đưa backbone mean cũ qua backbone transport.
2. Dùng projector hiện tại để đưa mean sang projected space hiện tại.
3. Lưu backbone mean đã cập nhật để sử dụng ở Task tiếp theo.

#### Covariance transport

Covariance được cập nhật trực tiếp trong projected space:

\[
\Sigma_c^t=\Phi_z^\top\Sigma_c^{t-1}\Phi_z.
\]

Điểm khác biệt quan trọng:

- Không cần lưu covariance 512 × 512 trong backbone space.
- Không cần lấy mẫu pseudo-features từ Gaussian để tính lại moment.
- Mean và Covariance sử dụng hai transport mapping khác nhau.

Với lớp mới của Task hiện tại, Mean và Covariance được tính trực tiếp từ đặc trưng ảnh của lớp đó.

### 2.8. Inference bằng covariance-aware Mahalanobis classifier

Trước khi phân loại, covariance được regularize:

\[
\widetilde\Sigma_c^t=\Sigma_c^t+\gamma\bar v_c^t I_S,
\qquad
\bar v_c^t=\frac{1}{S}\operatorname{tr}(\Sigma_c^t).
\]

Sau đó chuẩn hóa marginal variance:

\[
D_c^t=\operatorname{diag}(\operatorname{diag}(\widetilde\Sigma_c^t)),
\]

\[
R_c^t=(D_c^t)^{-1/2}\widetilde\Sigma_c^t(D_c^t)^{-1/2}.
\]

Chuẩn hóa đặc trưng và prototype:

\[
\widehat z_t(x)=\frac{z_t(x)}{\|z_t(x)\|_2},
\qquad
\widehat\mu_c^t=\frac{\mu_c^t}{\|\mu_c^t\|_2}.
\]

Khoảng cách Mahalanobis:

\[
\delta_c(x)=\widehat z_t(x)-\widehat\mu_c^t,
\]

\[
D_c(x)=\delta_c(x)(R_c^t)^{-1}\delta_c(x)^\top.
\]

Dự đoán:

\[
\widehat y(x)=\operatorname*{arg\,min}_{c\in\mathcal C_{\leq t}}D_c(x).
\]

Khoảng cách càng nhỏ thì đặc trưng ảnh càng phù hợp với phân bố của lớp tương ứng.

Sau mỗi Task, hệ thống lưu model hiện tại và \((m_c^t,\mu_c^t,\Sigma_c^t)\) cho toàn bộ lớp đã học. Theo bài báo, covariance regularization được áp dụng ở inference; thống kê gốc được giữ lại để tiếp tục adaptation. Ảnh cũ và adversarial samples không được lưu để dùng cho Task tiếp theo.

---

## 3. Đề xuất mục tiêu và phạm vi demo

### 3.1. Tên demo đề xuất

**EFCIL Interactive Recognition System**  
*Hệ thống nhận diện ảnh/video và trực quan hóa học tăng dần không lưu ảnh cũ.*

### 3.2. Mục tiêu demo

Demo cần chứng minh được ba điểm:

1. Mô hình học thêm các lớp mới theo từng Task.
2. Sau mỗi Task, mô hình vẫn có thể phân loại các lớp cũ mà không replay ảnh huấn luyện cũ.
3. Hệ thống có thể dùng checkpoint đã học để nhận diện ảnh; đồng thời hỗ trợ video thông qua lấy mẫu frame và phân loại từng frame.

Không nên chỉ xây một trang upload ảnh trả về nhãn. Điểm đáng trình bày là quá trình cập nhật thống kê của lớp cũ.

### 3.3. Hai luồng chính

```mermaid
flowchart TD
    A[Dataset and Task Split] --> B[Incremental Training]
    B --> C[Representation Learning]
    C --> D[Candidate Selection and Adversarial Generation]
    D --> E[Identity-Regularized Transport]
    E --> F[Mean and Covariance Adaptation]
    F --> G[Task Checkpoint]
    G --> H[Inference Model]
    H --> I[Image Upload]
    H --> J[Video Upload]
    I --> K[Image Prediction]
    J --> L[Frame Extraction]
    L --> M[Per-frame Prediction]
    M --> N[Video-level Aggregation]
```

**Luồng học:** chạy offline, theo Task, lưu checkpoint sau mỗi Task.  
**Luồng inference:** dashboard tải checkpoint đã huấn luyện, xử lý ảnh hoặc video mà không cần huấn luyện lại.

### 3.4. Các trang giao diện

#### Trang 1 – Learning Process

Hiển thị:

- Task hiện tại và tổng số Task.
- Số lớp đã học.
- Các lớp được thêm ở Task hiện tại.
- Lịch sử checkpoint.
- Số candidate được chọn cho lớp cũ.
- Số adversarial inputs được NCM chấp nhận/từ chối.
- Trạng thái cập nhật Mean và Covariance.

#### Trang 2 – Candidate and Adversarial Visualization

Với một lớp cũ được chọn, hiển thị:

- Prototype/target class.
- Danh sách candidate ban đầu.
- Khoảng cách từ candidate đến prototype trong Old Model.
- Ảnh trước và sau adversarial optimization.
- Loss hoặc feature distance theo từng bước.
- Kết quả NCM Accepted/Rejected.

Không cần kỳ vọng ảnh Horse sẽ biến thành ảnh Dog bằng mắt thường. Điều cần quan sát là đặc trưng của ảnh được tối ưu tiến gần prototype Dog trong Feature Space của Old Model.

#### Trang 3 – Transport and Gaussian Visualization

Nên có:

- Heatmap \(\Phi_h\), kích thước 512 × 512.
- Heatmap \(\Phi_z\), kích thước 64 × 64.
- Chênh lệch so với identity: \(\|\Phi_h-I\|_F\), \(\|\Phi_z-I\|_F\).
- Mean trước/sau cập nhật của một số lớp cũ.
- Covariance trước/sau cập nhật.
- PCA 2D của projected features và ellipse minh họa Gaussian distribution.

PCA chỉ phục vụ trực quan hóa. Phân loại thực tế vẫn thực hiện trên không gian projected 64 chiều, không phải PCA 2 chiều.

#### Trang 4 – Image Recognition

Người dùng tải một ảnh và xem:

- Ảnh đầu vào.
- Checkpoint/Task đang sử dụng.
- Nhãn dự đoán.
- Top-k lớp có khoảng cách Mahalanobis nhỏ nhất.
- Điểm/khoảng cách theo từng lớp.
- Danh sách lớp mô hình đã học đến thời điểm checkpoint đó.

#### Trang 5 – Video Recognition

Người dùng tải video, hệ thống:

1. Giải mã video bằng OpenCV.
2. Lấy frame theo khoảng thời gian hoặc số frame định trước.
3. Chuyển BGR sang RGB.
4. Resize và normalize theo đúng preprocessing của mô hình.
5. Batch inference cho các frame.
6. Hiển thị dự đoán theo timestamp.
7. Tổng hợp kết quả nếu người dùng yêu cầu một nhãn cho toàn video.

Một cách tổng hợp có thể dùng median khoảng cách theo lớp:

\[
S_c(V)=\operatorname{median}_{i\in F(V)}D_c(x_i),
\]

\[
\widehat y(V)=\operatorname*{arg\,min}_c S_c(V).
\]

Đây là **phần mở rộng do đồ án đề xuất**, không phải thuật toán video được bài báo mô tả.

---

## 4. Bộ dữ liệu đề xuất

### 4.1. Các benchmark trong bài báo

Bài báo nêu bốn bộ dữ liệu:

| Dataset | Vai trò | Nhận xét |
|---|---|---|
| CIFAR-100 | Kiểm chứng và debug thuật toán | Nhỏ, dễ chạy thử, ảnh 32 × 32 |
| TinyImageNet | Benchmark trung gian | 200 lớp, ảnh 64 × 64 |
| ImageNet-100 | Đánh giá trên ảnh đa dạng hơn | Chi phí dữ liệu và huấn luyện cao hơn |
| CUB-200-2011 | Benchmark và demo trực quan | 200 loài chim, ảnh tự nhiên có độ phân biệt lớp cao |

Theo phần Experimental Setup của PDF, CIFAR-100, TinyImageNet và ImageNet-100 được huấn luyện từ đầu; CUB-200 sử dụng pretrained backbone.

### 4.2. Bộ dữ liệu chính đề xuất: CUB-200-2011

**Khuyến nghị:** dùng CUB-200-2011 làm bộ dữ liệu chính cho demo.

Đặc điểm:

- 200 loài chim.
- 11.788 ảnh.
- Có nhãn lớp và các annotation như bounding box, part locations, attributes.
- Phù hợp để tạo giao diện nhận diện loài chim.

Nguồn dữ liệu: [CUB-200-2011 – Caltech](https://www.vision.caltech.edu/datasets/cub_200_2011/).

Cấu hình chia Task đề xuất:

\[
T=10,\qquad 20\text{ lớp/Task}.
\]

Hoặc để thí nghiệm bổ sung:

\[
T=20,\qquad 10\text{ lớp/Task}.
\]

Tất cả split phải được tạo một lần với seed cố định và lưu mapping class ID để các lần chạy có thể tái lập.

### 4.3. CIFAR-100 để kiểm tra thuật toán

CIFAR-100 có 100 lớp, 60.000 ảnh màu kích thước 32 × 32 (50.000 ảnh train và 10.000 ảnh test).

Nguồn chính thức: [CIFAR-100 – University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html).

CIFAR-100 phù hợp để:

- Kiểm tra pipeline Task Split.
- Debug Stage I.
- Kiểm tra Candidate Selection, Adversarial Generation và NCM.
- Kiểm tra hai phép transport.
- Đo A_inc và A_last trước khi chạy CUB-200.

Hạn chế: độ phân giải thấp nên ảnh demo sẽ không trực quan bằng CUB-200.

### 4.4. TinyImageNet và ImageNet-100

Đây là hai benchmark được bài báo sử dụng. Có thể triển khai sau khi phiên bản trên CIFAR-100 và CUB-200 ổn định.

Không cần ưu tiên cả bốn dataset ngay từ đầu. Làm đầy đủ một benchmark và một demo có giải thích rõ ràng tốt hơn chạy nhiều dataset nhưng không kiểm tra được chất lượng reproduction.

### 4.5. Dữ liệu video và giới hạn ontology

Cần phân biệt hai cách dùng video:

**Cách A – Video chứa cùng loại đối tượng mà mô hình đã học.**

Ví dụ mô hình được huấn luyện trên CUB-200, đầu vào video có các loài chim thuộc các lớp tương ứng. Hệ thống lấy frame và phân loại từng frame bằng mô hình CUB. Đây là hướng phù hợp nhất để mở rộng demo mà không thay đổi phương pháp cốt lõi.

**Cách B – Nhận diện hành động trong video.**

Có thể tham khảo UCF101, gồm 101 nhóm hành động và 13.320 video. Tuy nhiên, hành động thường cần thông tin thời gian/chuyển động. Chỉ đưa từng frame qua bộ phân loại ảnh không đủ để tuyên bố đang thực hiện action recognition theo đúng nghĩa.

Nguồn UCF101: [UCF101 – Center for Research in Computer Vision, UCF](https://www.crcv.ucf.edu/data/UCF101.php).

Nếu muốn thực hiện action recognition, cần mở rộng bằng mô hình temporal như 3D CNN, video transformer hoặc mô-đun xử lý chuỗi. Đây là phần nghiên cứu bổ sung, không thuộc phương pháp trong Paper(4).pdf.

### 4.6. Quy tắc chia dữ liệu EFCIL

Ví dụ với CUB-200 và 10 Task:

```text
Task 1: Class 001–020
Task 2: Class 021–040
Task 3: Class 041–060
Task 4: Class 061–080
Task 5: Class 081–100
Task 6: Class 101–120
Task 7: Class 121–140
Task 8: Class 141–160
Task 9: Class 161–180
Task 10: Class 181–200
```

Nguyên tắc:

- Các Task có class set không giao nhau.
- Khi train Task \(t\), chỉ train trên ảnh train của Task \(t\).
- Không replay ảnh train của Task trước.
- Tập test có thể chứa tất cả lớp đã học để đo khả năng nhận diện class-incremental.
- Giữ thứ tự lớp và seed cố định.
- Tách train/validation/test theo đúng benchmark protocol; không sử dụng ảnh test để chọn hyperparameter.

---

## 5. Kiến trúc phần mềm

### 5.1. Kiến trúc tổng thể

```mermaid
flowchart TD
    A[Datasets: CIFAR-100 / CUB-200] --> B[Dataset Loader and Task Split]
    B --> C[Incremental Task Manager]
    C --> D[Representation Learning]
    D --> E[ResNet-18 Backbone]
    E --> F[512-d Feature]
    F --> G[64-d Projector]
    G --> H[Projected Feature]
    H --> I[Candidate Selection]
    I --> J[Adversarial Generation]
    J --> K[NCM Filter]
    K --> L[Paired Feature Extraction]
    L --> M[Phi_h and Phi_z]
    M --> N[Gaussian Statistics Adaptation]
    N --> O[Checkpoint Manager]
    O --> P[Streamlit Dashboard]
    P --> Q[Image Inference]
    P --> R[Video Frame Inference]
```

### 5.2. Công nghệ đề xuất

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Model | PyTorch | Backbone, Projector, loss, gradient, transport |
| Image processing | Pillow / torchvision | Đọc ảnh, resize, normalize |
| Video processing | OpenCV | Decode và lấy frame |
| Data handling | NumPy, pandas | Dataset index, thống kê |
| Visualization | Matplotlib / Plotly | Accuracy, heatmap, PCA, timeline |
| Demo UI | Streamlit | Dashboard và upload ảnh/video |
| Experiment tracking | CSV / TensorBoard / MLflow tùy chọn | Lưu metrics và cấu hình |
| Compute | Local + Google Colab GPU tùy cấu hình | Phát triển và huấn luyện |

Ở phiên bản đồ án đầu tiên, không cần microservices, Kafka hoặc hạ tầng phân tán. Nên giữ hệ thống đơn giản để dễ debug và trình bày.

### 5.3. Cấu trúc thư mục đề xuất

```text
EFCIL-Demo/
│
├── configs/
│   ├── cub200.yaml
│   ├── cifar100.yaml
│   └── model.yaml
│
├── data/
│   ├── CUB_200_2011/
│   ├── CIFAR100/
│   ├── videos/
│   └── task_splits/
│
├── src/
│   ├── datasets/
│   │   ├── base_dataset.py
│   │   ├── cub200.py
│   │   ├── cifar100.py
│   │   ├── task_split.py
│   │   └── video_dataset.py
│   │
│   ├── models/
│   │   ├── backbone.py
│   │   ├── projector.py
│   │   └── efcil_model.py
│   │
│   ├── training/
│   │   ├── trainer.py
│   │   ├── representation_learning.py
│   │   └── losses.py
│   │
│   ├── adaptation/
│   │   ├── candidate_selection.py
│   │   ├── adversarial_generation.py
│   │   ├── ncm_filter.py
│   │   ├── transport.py
│   │   └── gaussian_statistics.py
│   │
│   ├── inference/
│   │   ├── mahalanobis.py
│   │   ├── image_inference.py
│   │   └── video_inference.py
│   │
│   └── evaluation/
│       ├── accuracy.py
│       ├── incremental_metrics.py
│       └── visualization.py
│
├── checkpoints/
│   ├── task_01/
│   ├── task_02/
│   └── ...
│
├── scripts/
│   ├── prepare_data.py
│   ├── train_incremental.py
│   ├── evaluate.py
│   └── export_checkpoints.py
│
├── demo/
│   ├── app.py
│   ├── learning_page.py
│   ├── image_page.py
│   ├── video_page.py
│   └── visualization_page.py
│
├── tests/
│   ├── test_transport.py
│   ├── test_gaussian.py
│   └── test_incremental.py
│
├── requirements.txt
└── README.md
```

### 5.4. Trách nhiệm các module

| Module | Trách nhiệm |
|---|---|
| `task_split.py` | Tạo class-disjoint tasks, lưu thứ tự lớp cố định |
| `backbone.py` | ResNet-18, trích xuất feature 512 chiều |
| `projector.py` | Affine projector, chuyển 512 → 64 chiều |
| `representation_learning.py` | Stage I: huấn luyện biểu diễn |
| `candidate_selection.py` | Chọn Top-r ảnh cho từng prototype cũ |
| `adversarial_generation.py` | Tối ưu input theo prototype mục tiêu |
| `ncm_filter.py` | Kiểm tra candidate adversarial bằng NCM của Old Model |
| `transport.py` | Ước lượng \(\Phi_h\) và \(\Phi_z\) |
| `gaussian_statistics.py` | Tính và cập nhật Mean/Covariance |
| `mahalanobis.py` | Phân loại theo covariance-aware Mahalanobis distance |
| `video_inference.py` | Đọc video, lấy frame và tổng hợp kết quả |
| `incremental_metrics.py` | Tính A_inc, A_last và các chỉ số bổ sung |

Nên tách `transport.py` và `gaussian_statistics.py`: một module ước lượng mapping, module còn lại áp dụng mapping để cập nhật thống kê.

---

## 6. Quy trình triển khai và huấn luyện

### Giai đoạn 1 – Chuẩn bị dữ liệu

1. Tải CIFAR-100 trước để kiểm tra pipeline.
2. Tạo class mapping và thứ tự lớp.
3. Tạo Task Split class-disjoint.
4. Lưu split vào JSON/CSV để tái lập.
5. Kiểm tra không có ảnh train cũ xuất hiện trong dataloader của Task mới.

Ví dụ file `task_splits/cub200_10_tasks.json` lưu class IDs theo từng Task. Không nên tạo lại thứ tự lớp ngẫu nhiên mỗi lần chạy.

### Giai đoạn 2 – Xây dựng Backbone và Projector

```text
Input image
    ↓
ResNet-18
    ↓
512-dimensional feature h_t(x)
    ↓
Affine Projector
    ↓
64-dimensional feature z_t(x)
```

Kiểm tra shape:

```python
backbone_feature.shape       # [batch_size, 512]
projected_feature.shape      # [batch_size, 64]
```

### Giai đoạn 3 – Hoàn thành Stage I

- Huấn luyện Task 1.
- Tính class statistics của Task 1.
- Lưu checkpoint Task 1.
- Huấn luyện Task 2 bằng đúng Stage I protocol.
- Kiểm tra Old Model và Current Model đều có thể chạy inference trên cùng một batch.

### Giai đoạn 4 – Candidate Selection và Adversarial Generation

Luồng xử lý:

```text
Current-task images
        ↓
Old Model feature extraction
        ↓
Distance to each old-class prototype
        ↓
Select Top-r candidates per old class
        ↓
Adversarial optimization under frozen Old Model
        ↓
NCM acceptance/rejection
        ↓
Accepted adversarial inputs
```

Các trường cần log:

- Target class ID.
- Candidate IDs.
- Distance ban đầu.
- Loss/distance qua các bước tối ưu.
- Distance cuối.
- NCM prediction.
- Accepted/Rejected.

### Giai đoạn 5 – Transport estimation

Nên triển khai hàm riêng:

```python
def estimate_transport(old_features, new_features, regularization):
    """Estimate identity-regularized linear transport."""
    ...
```

Đặt:

\[
A=(X^-)^TX^-+\lambda I,
\qquad
B=(X^-)^TX^++\lambda I.
\]

Giải hệ tuyến tính:

\[
A\Phi=B.
\]

Trong PyTorch nên ưu tiên `torch.linalg.solve(A, B)` thay vì tính nghịch đảo ma trận trực tiếp. Ước lượng riêng hai mapping:

```python
phi_h = estimate_transport(
    old_backbone_features,
    new_backbone_features,
    lambda_h,
)

phi_z = estimate_transport(
    old_projected_features,
    new_projected_features,
    lambda_z,
)
```

### Giai đoạn 6 – Cập nhật Gaussian Statistics

```python
# Backbone mean transport
new_backbone_mean = old_backbone_mean @ phi_h

# Project into the current feature space
new_projected_mean = new_backbone_mean @ projector.T + bias

# Projected covariance transport
new_covariance = phi_z.T @ old_covariance @ phi_z
```

Đối với lớp mới, tính thống kê trực tiếp từ feature của ảnh trong Task hiện tại.

### Giai đoạn 7 – Checkpointing

Đề xuất cấu trúc:

```text
checkpoints/
    task_01/
        model.pt
        statistics.pt
        classes.json
        metrics.json
        config.yaml
    task_02/
        model.pt
        statistics.pt
        classes.json
        metrics.json
        config.yaml
```

Checkpoint nên lưu:

- Trọng số Current Model.
- Backbone mean của các lớp đã học.
- Projected mean của các lớp đã học.
- Projected covariance của các lớp đã học.
- Mapping class ID/name.
- Task ID, seed và cấu hình thực nghiệm.
- Metrics của Task.

Không lưu ảnh train cũ hoặc adversarial samples để replay sang Task sau. Candidate và adversarial inputs là dữ liệu trung gian của bước adaptation hiện tại.

### Giai đoạn 8 – Evaluation và Demo

Sau khi checkpoint Task 1…Task T được tạo:

- Chạy evaluation trên test set của tất cả lớp đã học.
- Tổng hợp A_inc và A_last.
- Kiểm tra old-class accuracy và new-class accuracy.
- Đưa checkpoint vào Streamlit.
- Kiểm thử ảnh ngoài dataset.
- Kiểm thử video theo frame.

---

## 7. Thiết kế xử lý ảnh và video

### 7.1. Image inference

```mermaid
flowchart TD
    A[Upload image] --> B[Decode and preprocess]
    B --> C[Current checkpoint: Backbone]
    C --> D[Projector]
    D --> E[Normalize projected feature]
    E --> F[Mahalanobis distance to seen classes]
    F --> G[Sort classes by distance]
    G --> H[Predicted class and Top-k]
```

Preprocessing trong demo phải giống preprocessing dùng khi train/evaluate: kích thước ảnh, normalization, RGB/BGR, mean/std và cách xử lý crop.

### 7.2. Video inference

```mermaid
flowchart TD
    A[Upload MP4/AVI] --> B[OpenCV VideoCapture]
    B --> C[Read FPS and duration]
    C --> D[Sample frames]
    D --> E[RGB conversion and preprocessing]
    E --> F[Batch image inference]
    F --> G[Per-frame class and distance]
    G --> H[Timestamp timeline]
    G --> I[Optional video-level aggregation]
```

Khuyến nghị:

- Bản đầu tiên lấy 1 frame/giây hoặc lấy 8–16 frame phân bố đều.
- Với video dài, giới hạn frame để kiểm soát thời gian inference.
- Xử lý frame theo batch thay vì gọi model từng frame một.
- Giữ timestamp để trình bày timeline.
- Nếu tổng hợp một nhãn cho video, dùng median distance hoặc majority vote và nêu rõ đó là heuristic của demo.

**Phạm vi khoa học:** bài báo xử lý ảnh đơn lẻ. Video support ở đây là wrapper chuyển video thành ảnh/frame để dùng lại image classifier. Không nên tuyên bố đây là video continual learning hoặc action recognition nếu chưa có temporal model.

---

## 8. Thực nghiệm và đánh giá

### 8.1. Chỉ số chính

| Metric | Ý nghĩa |
|---|---|
| Average Incremental Accuracy (A_inc) | Accuracy trung bình qua quá trình học tăng dần theo protocol benchmark |
| Final Accuracy (A_last) | Accuracy sau Task cuối cùng |
| Old Class Accuracy | Accuracy trên các lớp đã học từ các Task trước |
| New Class Accuracy | Accuracy trên các lớp vừa được thêm ở Task hiện tại |
| Forgetting | Mức suy giảm khả năng nhận diện lớp cũ theo thời gian |
| Adversarial Acceptance Rate | Tỷ lệ adversarial candidates được NCM chấp nhận |
| Transport Alignment Error | Sai số giữa feature sau mapping và feature từ Current Model trên tập đánh giá |

Hai metric chính được bài báo báo cáo là \(A_{inc}\) và \(A_{last}\). Các metric còn lại là đề xuất bổ sung để giúp demo giải thích được hoạt động của thuật toán.

### 8.2. Baseline và ablation đề xuất

Nên triển khai các phương án sau:

| Phiên bản | Mô tả |
|---|---|
| Baseline 1 | Không adaptation thống kê lớp cũ |
| Baseline 2 | AdaGauss theo protocol phù hợp |
| Baseline 3 | Transport chỉ dùng ảnh thật, không dùng adversarial inputs |
| Proposed | Đầy đủ identity-regularized transport và adversarial observations |

Ablation bổ sung:

- Bỏ identity regularization.
- Bỏ adversarial inputs.
- Chỉ cập nhật Mean.
- Chỉ cập nhật Covariance.
- Thay đổi số vòng lặp adversarial.
- Thay đổi số candidate \(r\).
- Thay đổi \(\lambda_h\) và \(\lambda_z\).

### 8.3. Số liệu được nêu trong PDF

Ví dụ, bảng CIFAR-100 với \(T=10\) báo cáo:

| Phương pháp | A_last | A_inc |
|---|---:|---:|
| AdaGauss | 46.8 ± 1.2 | 60.9 ± 1.0 |
| Ours | 54.6 ± 0.3 | 67.4 ± 0.2 |
| Ours + AdvAttack | 55.2 ± 0.3 | 67.6 ± 0.3 |

Đây là số liệu được trích từ PDF, không phải kết quả đã được tái chạy hoặc xác minh độc lập trong project. Khi báo cáo, cần phân biệt **số liệu của bài báo** và **kết quả thực nghiệm tự triển khai**.

---

## 9. Rủi ro, thiếu sót và lưu ý khi tái hiện

### 9.1. Thông tin chưa đầy đủ trong PDF

Bản PDF có dấu hiệu là bản thảo chưa hoàn thiện:

- Tiêu đề là `Contribution Title`.
- Tác giả và affiliation ở dạng mẫu (`First Author`, `Second Author`, `Third Author`, thông tin Springer/ABC Institute).
- Có các trích dẫn placeholder như `[?,?]`.
- Bảng ảnh hưởng số lượng samples trong Table 3 có các ô kết quả để dấu gạch ngang.
- Một số chi tiết hyperparameter và Stage I được giao cho protocol AdaGauss nhưng không được liệt kê đầy đủ trong tài liệu này.

Nhận xét này chỉ mô tả trạng thái của bản PDF được cung cấp; không tự suy luận về lịch sử xuất bản hoặc tình trạng phản biện của công trình.

### 9.2. Hyperparameter cần xác định khi triển khai

Cần tìm trong mã nguồn/phụ lục hoặc xác định bằng thực nghiệm:

- \(r\): số candidate cho mỗi lớp cũ.
- \(K\): số bước adversarial optimization.
- \(\eta\): step size.
- \(\lambda_h\), \(\lambda_z\): identity regularization.
- \(\gamma\): covariance shrinkage.
- Optimizer, learning rate, epoch, batch size và scheduler của Stage I.
- Preprocessing và augmentation theo từng dataset.

Không nên ghi các giá trị tự chọn là giá trị chính thức của bài báo.

### 9.3. Kiểm soát tính đúng đắn của EFCIL

Các lỗi cần tránh:

- Replay ảnh train của lớp cũ khi học Task mới.
- Chọn hyperparameter dựa trên test set.
- Thay đổi class order giữa các lần chạy mà không ghi lại.
- Nhầm prototype trong projected space với backbone mean.
- Cập nhật trọng số Old Model trong adversarial generation.
- Dùng \(\Phi_h\) cập nhật covariance hoặc dùng \(\Phi_z\) cập nhật backbone mean.
- Lưu adversarial examples sang Task tiếp theo như exemplars.
- Dùng kết quả frame-based để tuyên bố đã giải quyết temporal action recognition.

---

## 10. Lộ trình triển khai ưu tiên

| Giai đoạn | Công việc | Đầu ra cần có |
|---|---|---|
| 1 | Data pipeline, class mapping, Task Split trên CIFAR-100 | Dataset/task split tái lập được |
| 2 | ResNet-18 + Projector 512 → 64 | Model và feature extraction ổn định |
| 3 | Representation Learning và Gaussian Statistics Task 1 | Checkpoint Task 1 |
| 4 | Candidate Selection, Adversarial Generation, NCM | Module adaptation kiểm thử độc lập |
| 5 | Identity-Regularized Transport và Mean/Covariance Update | Hoàn thiện Stage II |
| 6 | Evaluation CIFAR-100 và CUB-200 | Metrics, baseline và ablation |
| 7 | Streamlit Image/Video Demo | Ứng dụng trình diễn |
| 8 | Visualization và báo cáo | Hình ảnh, bảng số liệu, mô tả thực nghiệm |

### Checklist triển khai

- [ ] Tạo CIFAR-100 task split cố định.
- [ ] Xây ResNet-18 backbone.
- [ ] Xây affine projector 512 → 64.
- [ ] Implement Stage I theo protocol được kế thừa từ AdaGauss.
- [ ] Lưu backbone mean, projected mean và projected covariance.
- [ ] Implement Candidate Selection.
- [ ] Implement adversarial optimization theo prototype.
- [ ] Implement NCM filter.
- [ ] Implement \(\Phi_h\) và \(\Phi_z\) bằng identity-regularized ridge regression.
- [ ] Implement Mean Transport và Covariance Transport.
- [ ] Implement covariance-aware Mahalanobis classifier.
- [ ] Chạy evaluation qua tất cả Task.
- [ ] Reproduce trên CUB-200.
- [ ] Xây dashboard hiển thị Task history và thống kê.
- [ ] Xây image upload/inference.
- [ ] Xây video frame extraction/inference.
- [ ] Viết rõ trong báo cáo phần nào là phương pháp gốc, phần nào là mở rộng demo.

---

## 11. Kết luận và lựa chọn demo cuối cùng

Phương án phù hợp để triển khai đồ án:

1. **CIFAR-100** dùng để phát triển, debug và kiểm tra thuật toán.
2. **CUB-200-2011** dùng làm benchmark chính và demo nhận diện ảnh trực quan.
3. **Video** được hỗ trợ bằng cách lấy frame từ clip có cùng ontology lớp với mô hình ảnh (ví dụ video chim nếu dùng classifier CUB-200).
4. **Streamlit** làm giao diện, tải checkpoint đã huấn luyện offline.
5. Phần trình diễn trung tâm là Candidate Selection → Adversarial Generation → Identity-Regularized Transport → Mean/Covariance Adaptation → Mahalanobis Inference.

Không nên bắt đầu bằng việc làm giao diện video hoặc huấn luyện cả bốn dataset. Hãy hoàn thiện một pipeline EFCIL có thể chạy từ Task 1 đến Task cuối trên CIFAR-100 trước, sau đó chuyển sang CUB-200. Khi phương pháp đã ổn định mới hoàn thiện giao diện ảnh/video.

**Thông điệp chính khi bảo vệ đồ án:** hệ thống không chỉ nhận diện một ảnh; nó minh họa cách mô hình tiếp thu lớp mới và duy trì khả năng nhận diện lớp cũ mà không lưu ảnh huấn luyện cũ, thông qua việc thích nghi các thống kê Gaussian khi Feature Space thay đổi.
