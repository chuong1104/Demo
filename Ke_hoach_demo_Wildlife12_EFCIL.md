# Kế hoạch xây dựng demo Wildlife12

**Nhận diện động vật trên ảnh và video bằng học liên tục tăng dần lớp không lưu mẫu (EFCIL)**

**Tra cứu theo công việc**

| Cần thực hiện | Đọc mục |
|---|---|
| Hiểu sản phẩm, dữ liệu và phần mở rộng | 1–10 |
| Tạo repository và phân công module | 11–13 |
| Kiểm kê dataset, chốt split và giới hạn dữ liệu mỗi task | 14 |
| Viết representation, thống kê và classifier | 15 |
| Huấn luyện Task 0 và các task tiếp theo | 16–17 |
| Lưu/nạp checkpoint, resume và lựa chọn Drive | 18 |
| Nhận diện ảnh/video, API và giao diện | 19–21 |
| Chuẩn bị notebook và lệnh chạy | 22 |
| Kiểm tra, đối chứng và báo cáo thí nghiệm | 23–24 |
| Sửa lỗi, diễn tập và checklist công việc | 25–27 |

## 1. Ý tưởng trình diễn

**Sau khi học thêm sư tử, mô hình có nhận đúng sư tử và còn nhận ra ngựa vằn trong cùng đoạn phim không?** Dùng một clip đã duyệt, có cảnh ngựa vằn và cảnh sư tử, để người xem tự kiểm tra. Hai con có thể xuất hiện ở hai thời điểm khác nhau. Ghim một khung hình cho mỗi con, sau đó phát lại cùng clip với các checkpoint sau Task 0 và Task 1.

| Thao tác khi bảo vệ | Điều người xem kiểm chứng được |
|---|---|
| Mở clip với checkpoint Task 0, dừng ở ngựa vằn rồi đến sư tử | Ngựa vằn thuộc ba lớp đã học. Sư tử chưa có trong danh mục. Chế độ đóng vẫn trả về một lớp đã học. Bật ngưỡng từ chối để xem hệ thống có gắn cờ “Cần xác minh” hay không. |
| Mở phiên học Task 1 | Màn hình liệt kê đúng ba nhãn được phép huấn luyện: tê giác, sư tử, voi. Hiện số ảnh thực đọc của từng lớp và lượng bộ nhớ dành cho thống kê lớp cũ. |
| Phát lại clip bằng checkpoint Task 1 | So sánh dự đoán trước/sau trên đúng khung hình và vùng cắt đã ghim. Kiểm tra cả khả năng học sư tử lẫn khả năng ghi nhớ ngựa vằn. |
| Giữ nguyên bộ trích xuất sau Task 1, bật/tắt cập nhật thống kê lớp cũ | Trên cùng ảnh ngựa vằn, xem thứ hạng lớp, khoảng cách và nhãn thay đổi thế nào. Bước này cho thấy tác động riêng của cơ chế trong bài báo. |
| Chuyển sang kết quả của cả bốn task | Đối chiếu ví dụ trong video với độ chính xác và độ quên trên toàn bộ tập test. Nếu mô hình dự đoán sai, hiển thị lỗi thực tế. |

**Bản đầu tiên nên hoàn thành:** Task 0 → Task 1, một ảnh tải lên, một clip ngắn, hai checkpoint và hai cách xử lý thống kê cũ. Khi luồng này chạy trọn vẹn, mở rộng lên 4 task, nhiều con trong cùng cảnh và so sánh đối chứng. Khi bảo vệ, có thể nạp checkpoint đã huấn luyện trước và chạy suy luận trực tiếp trên một clip người xem chọn.

## 2. Dữ liệu và giao thức bốn task

Giữ ID toàn cục từ 0 đến 11, seed chia tập 42 và kích thước đầu vào 224 × 224. Khởi tạo ResNet-18 ngẫu nhiên cho thí nghiệm cold-start. Mỗi task giới thiệu ba lớp có nhãn. Khi dự đoán, người dùng chọn phiên mô hình, mô hình xét **toàn bộ lớp đã học** và không nhận thông tin task thật của con vật.

| Task | ID và nhãn mới theo đúng thứ tự | Lớp đã học | Train mới¹ | Validation mới¹ | Test tích lũy¹ |
|---|---|---:|---:|---:|---:|
| 0 | 0 `zebra` · 1 `wildebeest` · 2 `giraffe` | 3 | 3.120 | 390 | 390 |
| 1 | 3 `rhinoceros` · 4 `lion` · 5 `elephant` | 6 | 3.120 | 390 | 780 |
| 2 | 6 `jaguar` · 7 `baboon` · 8 `reindeer` | 9 | 3.120 | 390 | 1.170 |
| 3 | 9 `wolf` · 10 `bear` · 11 `sea_turtle` | 12 | 3.120 | 390 | 1.560 |

¹ **Số mục tiêu.** 1.300 ảnh/lớp, chia 1.040 train, 130 validation và 130 test. Toàn bộ 12 lớp có mục tiêu **15.600 ảnh**, gồm 12.480 ảnh train, 1.560 ảnh validation và 1.560 ảnh test. Số thực tế sau kiểm duyệt và chia theo nhóm chưa được xác nhận.

- **Kiểm kê trước khi chạy.** Đọc `splits_v1/dataset.csv`, đếm theo lớp × split × nguồn rồi đối chiếu `split_summary.csv` và các CSV từng task. Hiện cột “Mục tiêu” cạnh “Thực tế”. Nếu bản chia có sẵn khác lịch hoặc tỷ lệ đã chốt, báo chênh lệch và tạo phiên bản split riêng khi cần. Gắn mã băm của bản chia và bảng nhãn vào từng lần chạy.
- **Kiểm tra rò rỉ dữ liệu.** Gom ảnh cùng quan sát, chuỗi camera hoặc video gốc vào một nhóm. Dùng SHA-256 để tìm ảnh trùng và pHash để rà ảnh gần trùng xuyên nguồn. Giữ toàn bộ ảnh và vùng cắt của một nhóm trong cùng split. Chỉ tăng cường dữ liệu khi huấn luyện. Tách clip trình diễn và mọi khung hình trích từ clip khỏi train, validation và quá trình chọn ngưỡng.
- **Nguồn ảnh.** Đối chiếu iNaturalist, Open Images V7, Snapshot Serengeti, GBIF và Wikimedia Commons theo nguồn thực ghi trong manifest. Giữ mã quan sát, tác giả và giấy phép khi có. LILA BC hiện là nguồn dự phòng.
- **Quyền đọc theo task.** Bộ huấn luyện chỉ nhận danh sách train của ba lớp mới, checkpoint cha và thống kê đã lưu. Bộ đánh giá riêng đọc test của các lớp đã học sau khi chốt checkpoint. Ghi log số ảnh duy nhất đã đọc theo split và lớp để kiểm tra số ảnh train lớp cũ ở mỗi lần cập nhật bằng 0.

## 3. Triển khai phương pháp trong bài báo

Thiết kế theo `Paper.pdf`, mục 3.3, 4.1–4.5 và 5.2. ResNet-18 tạo vector backbone 512 chiều. Lớp chiếu affine đưa vector về 64 chiều. Mỗi lớp lưu tâm backbone $m_c$, tâm sau phép chiếu $\mu_c$ và hiệp phương sai gốc $\Sigma_c$ kích thước $64\times64$.

| Giai đoạn | Xử lý của mô hình | Dữ liệu để hiển thị |
|---|---|---|
| Task 0 · Khởi tạo | Học ba lớp đầu bằng cross-entropy và điều chuẩn chống suy giảm số chiều hiệu dụng. Tính ba thống kê mỗi lớp trên ảnh train với tiền xử lý xác định. | Checkpoint T0, số lớp, số ảnh và dung lượng thống kê. |
| Task 1–3 · Học biểu diễn | Đóng băng mô hình trước. Khởi tạo mô hình hiện tại từ checkpoint cha, học trên ảnh mới bằng cross-entropy, chưng cất đặc trưng qua distiller và điều chuẩn chống suy giảm số chiều. Sau bước này, cố định cả hai mô hình. | Loss từng thành phần, lớp được đọc và thời gian huấn luyện. |
| Chọn quan sát gần lớp cũ | Với mỗi tâm chiếu cũ, dùng mô hình trước chọn $r$ ảnh train mới gần tâm nhất theo khoảng cách Euclid. Điều chỉnh các ảnh ứng viên về phía tâm đích bằng $K$ bước gradient chuẩn hóa. Giữ ứng viên khi bộ phân loại tâm gần nhất của mô hình trước chọn đúng lớp đích. | Số ứng viên được chọn và được nhận theo lớp. Mẫu biến đổi chỉ tồn tại trong task hiện tại. |
| Ước lượng trôi dạt | Cho cùng đầu vào qua hai mô hình để lấy cặp đặc trưng trước/sau. Chọn riêng hệ số ridge $\lambda_h,\lambda_z>0$ trên các cặp ảnh thật giữ riêng từ train task hiện tại. Sau đó khớp lại hai ánh xạ bằng toàn bộ cặp ảnh thật và ứng viên được nhận. | Số cặp, hai hệ số ridge và sai số trên các cặp giữ riêng. Nếu không có ứng viên đạt, vẫn dùng được các cặp ảnh thật. |
| Cập nhật bộ nhớ | Vận chuyển tâm backbone bằng $\Phi_h$, chiếu tâm qua projector hiện tại. Vận chuyển hiệp phương sai trong không gian 64 chiều bằng $\Phi_z$. Tính thống kê lớp mới trực tiếp từ train mới, sau đó ghép vào bộ nhớ. | Số lớp tích lũy, thay đổi tâm, phổ trị riêng của hiệp phương sai và checkpoint mới. |

**Ba phép cập nhật cần đối chiếu trong mã** (quy ước vector hàng, công thức 13–14):

$$
m_c^t=m_c^{t-1}\Phi_h,\qquad
\mu_c^t=m_c^tP_t^\top+b_t,\qquad
\Sigma_c^t=\Phi_z^\top\Sigma_c^{t-1}\Phi_z.
$$

Với mỗi cặp ma trận đặc trưng $X^-,X^+$, giải hệ $[(X^-)^\top X^-+\lambda I]\Phi=(X^-)^\top X^++\lambda I$. Có $\lambda I$ ở **cả hai vế** vì bài báo điều chuẩn ánh xạ về ma trận đơn vị. Tính thống kê và giải hệ ở FP32 hoặc độ chính xác cao hơn. Tách hiệp phương sai gốc khỏi bản dùng suy luận để tránh cộng điều chuẩn lặp qua các task.

**Suy luận trên ảnh hoặc vùng cắt.** Theo công thức 15–17, cộng $\gamma\,\mathrm{tr}(\Sigma_c)I/64$ vào hiệp phương sai, chuẩn hóa phương sai biên thành ma trận tương quan $R_c$, rồi chuẩn hóa L2 vector ảnh và tâm lớp. Chọn lớp có **khoảng cách Mahalanobis bình phương nhỏ nhất**. Giao diện hiển thị top-3 và khoảng cách, với chú thích “nhỏ hơn là gần hơn”. Danh sách ứng viên chỉ gồm các lớp có thống kê trong checkpoint đang dùng.

**Dung lượng có thể kiểm tra ngay.** Với float32, ba tensor cần $(512+64+64^2)\times4=18.688$ byte/lớp, tương ứng **219 KiB cho 12 lớp**. Dashboard đo riêng dung lượng tệp checkpoint, vốn còn chứa trọng số mô hình và metadata. Chỉ giữ thống kê tổng hợp giữa các task, không lưu ảnh cũ, ảnh biến đổi hoặc danh sách embedding từng ảnh để học lại.

## 4. Nhận diện video, ảnh và xử lý lớp chưa học

| Chức năng | Thiết kế cho Wildlife12 | Cách kiểm tra |
|---|---|---|
| Ảnh tĩnh | Cho tải ảnh, dùng toàn ảnh khi có một con rõ nét hoặc chọn vùng cắt. Dùng chung bộ tiền xử lý và phân loại với video. | Cùng một vùng ảnh và checkpoint phải cho cùng top-3 ở cả hai luồng. |
| Clip một con hoặc một cảnh | Đọc MP4 theo timestamp. Bắt đầu với clip 30–60 giây, lấy mẫu 2 khung/giây cho bản thử. Lưu timestamp gốc và cho bấm vào từng đoạn trên dòng thời gian. | Có thể dừng đúng khung đã ghim và xem dự đoán thô. Tốc độ lấy mẫu là cấu hình, tách riêng với tốc độ xử lý đo được. |
| Clip nhiều con | Dùng detector có sẵn, chẳng hạn MegaDetector, để lấy hộp động vật. Bộ EFCIL gán nhãn Wildlife12 cho từng vùng cắt. Dùng tracker như ByteTrack để giữ mã đối tượng trong một cảnh, đặt lại khi chuyển cảnh. Nếu lấy mẫu thưa làm mất dấu, chạy tracker ở tốc độ khung cao hơn và chỉ phân loại các mốc đã chọn. | Tạo hộp và mã theo dõi một lần cho cả hai checkpoint. Hộp bị bỏ sót hiển thị riêng. Cho phép chọn hộp đã duyệt thủ công để kiểm tra riêng bộ phân loại. |
| So sánh đồng bộ | Hai cột “Trước khi học” và “Sau khi học” dùng chung thanh phát, timestamp, crop và tham số. Ở một task có thể đổi cột trái sang “Thống kê cũ chưa cập nhật”. | Lưu mã clip, thời điểm, hộp, checkpoint A/B, top-3 và khoảng cách. Nếu dùng làm mượt theo track, cho phép xem cả nhãn thô. |
| “Cần xác minh” | Chế độ tùy chọn của demo. Nếu khoảng cách nhỏ nhất vượt ngưỡng của checkpoint, gắn cờ. Điểm khởi đầu có thể dùng phân vị 95% của khoảng cách nhỏ nhất trên validation lớp mới của chính task. Lưu ngưỡng và nguồn hiệu chỉnh. | Báo tỷ lệ từ chối nhầm trên test lớp cũ và mới riêng biệt. Dùng loài ngoài 12 lớp hoặc loài ở task tương lai làm dữ liệu đánh giá sau khi khóa ngưỡng. Ở Task 3 cần loài ngoài danh mục để kiểm tra lớp lạ. |
| Bổ sung lớp có nhãn | Người dùng xem cảnh bị gắn cờ, xác nhận tên lớp rồi nạp **bộ ảnh có nhãn độc lập với clip test**. Giao diện kiểm tra nhãn, trùng lặp, số ảnh và checkpoint cha trước khi tạo task. | Với chuỗi chuẩn chỉ mở đúng ba lớp kế tiếp. Nếu tự thêm lớp thứ 13, tạo nhánh thử riêng với ID nối tiếp. Sau khi huấn luyện, chạy lại clip đã giữ riêng. |

**Bộ clip để bảo vệ.** Chuẩn bị một clip có lớp cũ và lớp mới (ngựa vằn/sư tử), một clip có nhiều cá thể hoặc cảnh khó, và một clip có động vật ngoài danh mục. Lập bảng nhãn tham chiếu theo `clip_id, start_s, end_s, track_id, label`, thêm hộp ở các khung được chấm. Xem trực tiếp để xác nhận loài. Với cảnh bỏ sót động vật, ghi “Chưa phát hiện”; với một con đã có hộp nhưng vượt ngưỡng phân loại, ghi “Cần xác minh”. Detector và tracker là phần mở rộng của ứng dụng. [MegaDetector](https://github.com/agentmorris/MegaDetector) · [ByteTrack](https://github.com/FoundationVision/ByteTrack)

## 5. Các phần mở rộng sau demo nhận diện

Sau khi người xem đã thử nhận diện ảnh/video ở mục 4, mở các chức năng dưới đây để trình bày quá trình học liên tục và cơ chế trong bài báo. Các thao tác xem kết quả sử dụng checkpoint, thống kê và số liệu đã lưu sau từng task. Giao diện ghi rõ “Kết quả đã tính trước”, “Suy luận trực tiếp” hoặc “Đang huấn luyện” theo tác vụ thực tế.

### 5.1. Theo dõi quá trình học qua bốn task

- **Thao tác.** Chọn T0 → T1 → T2 → T3 trên dòng thời gian. Chọn một lớp, ví dụ ngựa vằn, rồi theo dõi từ task giới thiệu lớp đến task cuối.
- **Hiển thị.** Danh sách lớp mới, số lớp tích lũy 3/6/9/12, accuracy lớp cũ và mới, thời gian huấn luyện và checkpoint đang xem. Đường kết quả của một lớp bắt đầu từ task mà lớp đó được học.
- **Dữ liệu chuẩn bị.** Bốn checkpoint hoàn tất và kết quả đánh giá sau từng task. Các ô chưa chạy hiển thị “Chưa đo”.
- **Nghiệm thu.** Đổi task phải cập nhật đồng bộ danh sách lớp, biểu đồ và checkpoint. Nhãn mới/cũ được xác định theo task đang chọn.

### 5.2. Bổ sung lớp mới từ dữ liệu có nhãn

- **Thao tác.** Chọn checkpoint cha, nhập hoặc chọn nhãn mới, nạp ảnh huấn luyện độc lập với clip test. Xem kết quả kiểm tra ảnh lỗi, ảnh trùng và phân bố số lượng trước khi tạo task.
- **Hiển thị.** Những lớp được phép học, số ảnh hợp lệ, cấu hình huấn luyện, tiến độ học biểu diễn, tiến độ cập nhật thống kê và kết quả đánh giá sau khi hoàn tất.
- **Chuẩn bị cho buổi bảo vệ.** Có sẵn nhật ký và checkpoint của một task đã hoàn thành để mở xem ngay. Khi chọn “Huấn luyện task mới”, giao diện chạy tác vụ thật và báo tiến độ thực tế. Thời gian cần được đo trước trên GPU được cấp.
- **Nghiệm thu.** Chuỗi chuẩn tiếp tục đúng ba lớp kế tiếp. Thử lớp thứ 13 tạo nhánh riêng. Mô hình chỉ nhận diện lớp vừa thêm sau khi task hoàn tất và checkpoint mới được kích hoạt.

### 5.3. Kiểm tra bộ nhớ EFCIL

- **Thao tác.** Mở “Bộ nhớ sau task”, chọn một lớp để xem các tensor thống kê và dung lượng.
- **Hiển thị.** Kích thước tâm backbone 512 chiều, tâm chiếu 64 chiều, hiệp phương sai 64 × 64, tổng byte thống kê và dung lượng checkpoint. Đặt cạnh nhật ký số ảnh train duy nhất đã đọc theo lớp trong lần cập nhật.
- **Dữ liệu chuẩn bị.** Thống kê của toàn bộ lớp đã học, số byte tensor đo thực tế và nhật ký đọc dữ liệu của bộ huấn luyện. Với Task 0, trạng thái lớp cũ hiển thị “Chưa có lớp cũ”.
- **Nghiệm thu.** Với Task 1–3, nhật ký thể hiện số ảnh train lớp cũ thực đọc bằng 0. Bộ nhớ dùng để học tiếp chứa trọng số và thống kê tổng hợp. Ảnh minh họa trên trang dữ liệu được quản lý bằng luồng đọc riêng với bộ huấn luyện.

### 5.4. Quan sát trôi dạt và bật/tắt bù thống kê

- **Thao tác.** Chọn một lớp cũ và một lần chuyển task, ghim ảnh hoặc vùng cắt rồi đổi giữa “Giữ thống kê cũ” và “Vận chuyển thống kê”.
- **Hiển thị.** Giữ cùng backbone/projector sau cập nhật để so sánh hai bộ thống kê. Hiện top-3 khoảng cách, tâm lớp, heatmap hiệp phương sai và phổ trị riêng. Có thể mở thông số hai ánh xạ và số quan sát đã dùng để ước lượng chúng.
- **Dữ liệu chuẩn bị.** Bộ thống kê trước vận chuyển, bộ sau vận chuyển và hai ánh xạ dùng trong lần chuyển task. Nếu vẽ PCA, dùng cùng hệ tọa độ cho các đại lượng trên một biểu đồ. Tâm tham chiếu tính từ test chỉ phục vụ phân tích sau đánh giá.
- **Nghiệm thu.** Công tắc chỉ thay bộ thống kê của lớp cũ trong phép so sánh, giữ nguyên trọng số, vùng ảnh, tiền xử lý và thống kê lớp mới. Hiện đúng kết quả thực đo, kể cả khi một ví dụ không cải thiện.

### 5.5. So sánh hiện tượng quên thảm họa

- **Thao tác.** Chọn phương pháp đầy đủ, fine-tuning hoặc Gaussian giữ nguyên thống kê cũ. Chọn task/lớp và bấm vào một ô trong ma trận nhầm lẫn để xem trường hợp dự đoán tương ứng.
- **Hiển thị.** Accuracy lớp cũ/mới, ma trận accuracy theo task, độ quên cuối và ma trận nhầm lẫn. Kèm phiên bản split, seed và điều kiện khởi tạo của các lần chạy.
- **Dữ liệu chuẩn bị.** Kết quả đánh giá và bảng dự đoán test có mã ảnh của từng phương pháp. Các ví dụ lỗi được đọc từ tập đánh giá theo yêu cầu.
- **Nghiệm thu.** Các phương pháp trong một bảng so sánh dùng cùng giao thức. Đường kết quả của nhánh không vận chuyển dùng bộ thống kê riêng xuyên suốt bốn task. Công tắc ở mục 5.4 là phép so sánh riêng tại một lần chuyển task.

### 5.6. Theo dõi đầu vào chưa học đến khi được học

- **Thao tác.** Đưa cùng ảnh sư tử vào T0 và T1. Bật “Cần xác minh”, xem khoảng cách nhỏ nhất và ngưỡng của mỗi checkpoint, rồi mở danh sách lớp đã học.
- **Hiển thị.** Ở T0, sư tử chưa thuộc danh mục và hệ thống có thể gắn cờ khi vượt ngưỡng. Ở T1, sư tử trở thành ứng viên phân loại. Có thể mở tỷ lệ từ chối nhầm của lớp cũ và mới để đọc kết quả trong bối cảnh.
- **Dữ liệu chuẩn bị.** Hai checkpoint, ngưỡng đã khóa, ảnh thử độc lập và số liệu đánh giá lớp lạ. Cơ chế từ chối này là phần mở rộng ứng dụng.
- **Nghiệm thu.** Nhãn lớp không được tự thêm từ một cảnh bị gắn cờ. Người dùng xác nhận nhãn và cung cấp dữ liệu có nhãn trước khi tạo task học mới. Sau T3, thử lớp lạ bằng động vật ngoài 12 nhãn.

### 5.7. Khôi phục hệ thống từ checkpoint

- **Thao tác.** Khởi động lại ứng dụng hoặc mở phiên Colab mới, chọn checkpoint đã lưu, kiểm tra danh sách lớp rồi chạy một ảnh chuẩn.
- **Hiển thị.** Task, số lớp, nguồn checkpoint, cấu hình suy luận và kết quả nạp. Mở tiếp kết quả đánh giá đã lưu để khôi phục dashboard.
- **Dữ liệu chuẩn bị.** Checkpoint hoàn tất, bảng nhãn, thống kê và cấu hình đi kèm. Khi chọn Drive, lưu bền vững trước buổi trình diễn. Có thể tải checkpoint từ máy nếu người dùng chọn lưu cục bộ.
- **Nghiệm thu.** Sau khi nạp lại, ảnh chuẩn cho cùng nhãn và khoảng cách trong sai số số học. Có thể chuyển sang task tiếp theo từ checkpoint đã khôi phục.

### 5.8. Lưu gì để trình diễn nhanh?

| Sau mỗi task cần lưu | Mục đích khi demo |
|---|---|
| Trọng số backbone/projector, thống kê gốc mọi lớp đã học, bảng nhãn, cấu hình tiền xử lý/phân loại, ngưỡng nếu bật từ chối | Nạp lại và nhận diện trực tiếp, tiếp tục task mới. |
| Thống kê trước/sau vận chuyển, hai ánh xạ và thông số khớp ánh xạ | Mở phép so sánh bù trôi dạt ở mục 5.4. |
| Metrics, ma trận nhầm lẫn, dự đoán test và log huấn luyện/đọc dữ liệu | Mở các biểu đồ, ví dụ lỗi và bộ nhớ EFCIL ngay. |
| Với clip đã chuẩn bị, lưu timestamp, hộp, mã theo dõi và dự đoán theo checkpoint | Phát lại đồng bộ kết quả đã tính trước. Cache gắn mã băm clip, checkpoint, tiền xử lý và cấu hình detector/tracker để tránh dùng nhầm. |

Nếu cần khôi phục một task đang huấn luyện dở, lưu thêm optimizer, scheduler, trạng thái mixed precision, epoch/bước và trạng thái ngẫu nhiên trong checkpoint huấn luyện. Việc xem lại một task đã hoàn tất sử dụng checkpoint hoàn tất.

**Thứ tự triển khai mở rộng.** Làm trước mục 5.1, 5.3 và 5.4 vì dùng ngay checkpoint và thống kê của luồng nhận diện. Sau đó thêm so sánh độ quên, quy trình thêm lớp, đánh giá lớp lạ và khôi phục phiên. Đây là thứ tự phát triển được đề xuất để tận dụng dữ liệu đã có.

**Thứ tự trình diễn sau nhận diện.** Mở dòng thời gian bốn task → chọn ảnh lớp cũ để bật/tắt bù → mở accuracy và độ quên → kiểm tra bộ nhớ và nhật ký EFCIL. Nếu còn thời gian, trình diễn chuẩn bị lớp mới và khôi phục checkpoint. Bố trí các tab “Tiến trình task”, “Bộ nhớ EFCIL”, “Bù trôi dạt” và “Độ quên” trong màn hình phân tích; luồng thêm lớp nằm trên màn hình học liên tục, chọn checkpoint nằm tại thanh điều khiển chung.

## 6. Kiến trúc chạy trên Colab T4/L4

| Thành phần | Công nghệ | Trách nhiệm |
|---|---|---|
| Giao diện | Next.js App Router, React, TypeScript, Tailwind CSS | Hiển thị ảnh, video, biểu đồ và kết quả. Xuất frontend tĩnh bằng `output: 'export'`, dùng route cố định và component phía trình duyệt cho bộ phát. |
| API và tiến trình GPU | FastAPI, PyTorch, torchvision | FastAPI trả mã công việc ngay khi nhận yêu cầu dài. Một worker dùng GPU cho huấn luyện hoặc suy luận. Giao diện hỏi tiến độ định kỳ và có thể mở lại công việc bằng mã đã cấp. |
| Xử lý video | FFmpeg hoặc OpenCV, detector/tracker tùy chế độ | Giải mã tuần tự, xử lý theo lô nhỏ. Trả JSON theo timestamp để React vẽ hộp lên video gốc. Chỉ mã hóa lại MP4 khi người dùng chọn xuất video có chú thích. |
| Lưu trữ | Ổ tạm Colab và Google Drive theo lựa chọn | Đọc dataset từ vị trí người dùng cung cấp. Tạo checkpoint trong phiên. Công tắc **“Lưu checkpoint vào Drive” mặc định tắt**, độc lập với việc dataset đã đặt trên Drive. Có nút tải checkpoint về máy. |

**Cách mở ứng dụng.** Một notebook mở từ GitHub sẽ chọn GPU, lấy mã theo commit, cài gói theo lockfile, kiểm tra split và dựng frontend. Chạy FastAPI trên loopback, đăng ký `/api/*` trước rồi phục vụ `web/out/` cùng cổng. Frontend gọi đường dẫn tương đối. Trong phiên Colab phù hợp, nhúng giao diện bằng `output.serve_kernel_port_as_iframe(...)` để xem ngay trong notebook. Với Colab miễn phí không có số dư compute unit, khởi chạy các tác vụ từ cell notebook. Nếu iframe không hoạt động, cell vẫn gọi cùng hàm huấn luyện/suy luận và xuất JSON; frontend Next.js mở cục bộ có thể nhập JSON và clip để phát lại kết quả. [Colab FAQ](https://research.google.com/colaboratory/faq.html) · [Colab notebook output](https://github.com/googlecolab/colabtools/blob/main/google/colab/output/_util.py) · [Next.js static export](https://nextjs.org/docs/app/guides/static-exports) · [FastAPI StaticFiles](https://fastapi.tiangolo.com/tutorial/static-files/)

**Cấu hình khởi điểm để đo trên GPU thực tế**

| Mục | T4 | L4 |
|---|---|---|
| Huấn luyện ResNet-18, ảnh 224 × 224 | Thử batch 16, mixed precision cho backbone. | Thử batch 32, giữ cùng cấu hình học khi so sánh phương pháp. |
| Suy luận video | Bắt đầu 2 khung/giây, xử lý từng lô nhỏ. | Dùng cùng tốc độ lấy mẫu khi đối chiếu; thử tăng sau khi đo VRAM và thời gian. |
| Khi thiếu bộ nhớ | Giảm batch, dùng tích lũy gradient nếu cần giữ batch hiệu dụng. | Áp dụng cùng cơ chế. Hai checkpoint có thể chạy tuần tự trên cùng danh sách vùng cắt. |

Tạo profile `smoke` dùng số ít nhóm ảnh mỗi lớp và 1 epoch để kiểm tra luồng; profile `experiment` dùng split đầy đủ, chốt số epoch và siêu tham số sau chạy thử trên train/validation. Ghi GPU thực được cấp, batch hiệu dụng, thời gian mỗi task, VRAM cực đại và số khung xử lý/giây. Kết quả của profile `smoke` phải có nhãn riêng trên giao diện.

## 7. Các màn hình cần xây dựng

| Màn hình | Thao tác chính | Thông tin để người xem ra quyết định |
|---|---|---|
| **Tổng quan và dữ liệu** | Chọn lần chạy, xem task và kiểm tra split. | 3/6/9/12 lớp đã học, số ảnh mục tiêu và thực tế, nguồn dữ liệu, trạng thái kiểm tra trùng. |
| **Học liên tục** | Chọn checkpoint cha, xem lớp mới, mở phiên học hoặc nạp phiên đã hoàn thành. | Số ảnh từng lớp thực đọc, loss, số mẫu hướng tâm được nhận, trạng thái cập nhật thống kê, nơi lưu checkpoint. |
| **Nhận diện ảnh** | Tải ảnh, chọn vùng, đổi checkpoint, bật/tắt “Cần xác minh”. | Top-3, khoảng cách nhỏ nhất, ngưỡng và nhãn cũ/mới theo phiên đang xem. |
| **So sánh video** | Tải clip, chọn hai checkpoint, bấm vào một con hoặc ghim một mốc. | Hai dự đoán trên cùng ROI, mã đối tượng, dòng thời gian và kết quả thô/làm mượt. ROI là vùng ảnh dùng để phân loại. |
| **Phân tích và đối chứng** | Chọn lớp cũ, lần chuyển task và phương pháp đối chứng. | Độ chính xác cũ/mới, ma trận nhầm lẫn và phổ trị riêng. Hiển thị tác động của cập nhật thống kê lên thứ hạng lớp của vùng cắt đang chọn. |

**API tối thiểu.** `GET /api/runs` và `GET /api/runs/{id}/tasks` cung cấp danh mục checkpoint cùng các lớp đã học. `POST /api/media` nhận ảnh/clip, trả `media_id`. `POST /api/train`, `POST /api/predict/image` và `POST /api/predict/video` nhận cấu hình hoặc mã đầu vào. Tác vụ dài trả `job_id`; `GET /api/jobs/{id}` trả tiến độ, lỗi hoặc kết quả. Endpoint video nhận cả checkpoint A và B để dùng cùng khung hình, vùng cắt và cấu hình lấy mẫu. Mỗi kết quả mang mã checkpoint, phiên bản split và phiên bản thuật toán.

## 8. Đánh giá khoa học

| So sánh | Thiết lập | Câu hỏi |
|---|---|---|
| Fine-tuning tuần tự | Chỉ học dữ liệu mới, mở rộng đầu phân loại và đánh giá trên tất cả lớp đã thấy. | Sau mỗi task, độ chính xác ở các lớp cũ thay đổi bao nhiêu? |
| Gaussian giữ nguyên thống kê cũ | Dùng cùng bộ trích xuất sau task, cùng thống kê lớp mới và cùng bộ phân loại với phương pháp đầy đủ. Nhánh này giữ thống kê cũ qua các task. | Riêng việc vận chuyển thống kê đem lại chênh lệch gì? |
| Vận chuyển chỉ từ ảnh thật | Khớp hai ánh xạ bằng cặp đặc trưng ảnh thật của task hiện tại. | Quan sát bổ sung hướng về tâm cũ có giúp ích trên Wildlife12 không? |
| Phương pháp đầy đủ | Ảnh thật và ứng viên hướng tâm được nhận, hai ánh xạ ridge hướng đơn vị, cập nhật cả tâm và hiệp phương sai. | Cân bằng giữa học lớp mới và ghi nhớ lớp cũ như thế nào? |

- **Ảnh.** Tắt ngưỡng từ chối khi chấm giao thức đóng. Gọi $A_{t,j}$ là accuracy của checkpoint sau Task $t$ trên ảnh test của các lớp được thêm ở Task $j$. Tính $a_t$ trên toàn bộ ảnh test của các lớp đã học tính đến Task $t$, $A_{last}=a_3$, $A_{inc}=(a_0+a_1+a_2+a_3)/4$. Báo độ quên cuối bằng trung bình của $\max_{k=j,\ldots,3}A_{k,j}-A_{3,j}$ với $j=0,1,2$; ghi đơn vị điểm phần trăm. Xuất ma trận $A_{t,j}$ cùng accuracy riêng lớp cũ/lớp mới để thấy task nào mất nhiều nhất.
- **Video.** Chấm độ đúng nhãn trên các vùng cắt đã duyệt. Chấm thêm tỷ lệ con vật được phát hiện và tỷ lệ đối tượng vừa có hộp khớp vừa đúng lớp trên các khung có nhãn chuẩn. Cố định quy tắc ghép hộp, ví dụ IoU ≥ 0,5 và mỗi đối tượng chỉ ghép một lần. Báo số clip, số track và số khung đã chấm bên cạnh tỷ lệ. So sánh hai checkpoint trên cùng danh sách này.
- **Lớp lạ.** Báo tỷ lệ lớp lạ được gắn cờ và tỷ lệ lớp đã học bị từ chối nhầm. Nếu đủ mẫu, bổ sung AUROC từ khoảng cách nhỏ nhất. Công bố số mẫu, nguồn loài lạ và ngưỡng theo task. Với ngưỡng hiệu chỉnh trên lớp mới, cần xem riêng tỷ lệ từ chối nhầm ở lớp cũ.
- **Trôi dạt đặc trưng.** Trong bộ đánh giá, dùng cùng ảnh test lớp cũ qua hai checkpoint để đo độ dịch chuyển. Trong không gian hiện tại, so khoảng cách từ tâm test tham chiếu tới hai tâm ước lượng (giữ nguyên / đã vận chuyển). Tâm test chỉ dùng phân tích sau khi khóa mô hình và ngưỡng. Nếu vẽ PCA hai chiều, dùng chung phép chiếu cho các điểm được so sánh.

Mọi đối chứng dùng cùng split, lịch lớp và điều kiện khởi tạo. Khi đo riêng tác động của vận chuyển, dùng chung trọng số biểu diễn. Chạy seed 42 trước, thêm nhiều seed huấn luyện để báo trung bình và độ lệch chuẩn khi đủ ngân sách. Số liệu trong bài báo thuộc bốn benchmark khác; các ô Wildlife12 chỉ điền sau khi đo.

## 9. Tổ chức GitHub và checkpoint

| Trong repository | Nội dung |
|---|---|
| `web/` | Mã Next.js/React, Tailwind CSS, kiểu dữ liệu API và lockfile. |
| `src/wildlife12/` | Đọc split theo task, học biểu diễn, vận chuyển thống kê, suy luận, đánh giá và xử lý video. |
| `api/` | FastAPI, hàng đợi GPU, API tiến độ và phục vụ frontend. Dùng chung các hàm xử lý với notebook. |
| `configs/` | Bảng ID 12 lớp, lịch bốn task, profile thử/thực nghiệm và các baseline. Chỉ lưu đường dẫn mẫu. |
| `notebooks/Wildlife12_Demo.ipynb` | Các cell cài đặt, chọn dữ liệu, huấn luyện/nạp checkpoint, thử ảnh/video và xuất kết quả. Xóa output trước commit. |
| `tests/` | Kiểm tra giới hạn dữ liệu task, công thức vận chuyển, nạp checkpoint và tính nhất quán giữa ảnh/video. |

**Quy ước Git.** Không commit ảnh, video, dataset, file manifest chứa dữ liệu thực, bí mật truy cập hoặc checkpoint nặng. Bỏ qua thư mục dữ liệu, upload, run, checkpoint, `.env`, tệp khóa cá nhân, `*.pt`, `*.pth`, `*.safetensors` và sản phẩm build. Chỉ commit cấu hình mẫu, mã và notebook sạch output. Kiểm tra danh sách tệp đã stage trước khi push, kể cả ảnh/video đã nhúng vào output của notebook.

**Nội dung checkpoint hoàn tất.** Lưu trọng số, bảng ID lớp đã học, $m_c,\mu_c,\Sigma_c$ gốc, cấu hình tiền xử lý, tham số suy luận/ngưỡng, task, checkpoint cha, seed, commit và mã băm split. Chỉ đánh dấu hoàn tất sau khi nạp thử và kiểm tra đủ thống kê. Khi người dùng bật lưu Drive, sao chép checkpoint theo `run_id/task_id`, kiểm tra mã băm rồi mới cho chọn để khôi phục. Khi tắt, checkpoint chỉ có trong phiên trừ khi người dùng tải về. Lần khởi động sau tiếp tục từ task hoàn tất gần nhất đã lưu. Từ chối nối chuỗi nếu bảng nhãn hoặc phiên bản split không khớp.

## 10. Lộ trình triển khai và nghiệm thu

| Mốc | Phần việc | Điều kiện hoàn thành |
|---|---|---|
| 1 · Chốt dữ liệu | Kiểm kê manifest, kiểm tra nhóm/trùng, đóng phiên bản split và chuẩn bị clip có nhãn tham chiếu. | Có bảng đếm thực tế cho 12 lớp, danh sách lỗi và mã băm split. Clip test được tách khỏi các nguồn ảnh train. |
| 2 · Chạy hai task đầu | Xây ResNet-18, bộ nhớ Gaussian, cập nhật thống kê, checkpoint và đối chứng giữ nguyên thống kê. | T0 nhận 3 lớp, T1 nhận 6 lớp. Log ở T1 xác nhận số ảnh train lớp cũ thực đọc bằng 0. Nạp lại checkpoint cho cùng nhãn và khoảng cách trong sai số số học. |
| 3 · Nối giao diện với Colab | Dựng Next.js, API, xử lý ảnh và clip một con, màn hình so sánh và tùy chọn lưu Drive. | Tải ảnh/MP4 từ giao diện, xem tiến độ, so sánh hai checkpoint ở cùng timestamp; kiểm tra cả hai trạng thái của tùy chọn Drive. |
| 4 · Đủ 12 lớp và đánh giá | Chạy T2, T3 và các đối chứng; khóa ngưỡng trước khi chấm test. | Có đủ bốn checkpoint, ma trận accuracy, độ quên, kết quả lớp lạ và bộ nhớ đã đo. |
| 5 · Video nhiều con và bảo vệ | Tích hợp detector/tracker, rà hộp tham chiếu, đo tốc độ trên GPU được cấp, diễn tập mất phiên. | Chọn được từng con, phân biệt lỗi detector với lỗi phân loại, mở lại được kết quả lưu trước và chạy được một clip mới. |

**Kịch bản bảo vệ 5 phút.** Phút đầu phát clip ở T0 và ghim hai khung hình. Phút thứ hai mở nhật ký T1 để chỉ ra mô hình đã đọc những lớp nào. Trong hai phút tiếp, phát lại clip ở T1 rồi bật/tắt vận chuyển trên cảnh ngựa vằn. Phút cuối mở kết quả T3 để trả lời bằng số liệu thực tế: mô hình học được bao nhiêu ở lớp mới, còn nhớ bao nhiêu ở lớp cũ, và đã lưu bao nhiêu byte thống kê.

## 11. Cách sử dụng hướng dẫn triển khai

Các mục 1–10 xác định sản phẩm và giao thức. Từ mục 11 trở đi là hướng dẫn thực hiện. Các thư mục, hàm, lệnh CLI và API bên dưới là **thiết kế cần xây dựng**. Hiện tài liệu chưa đi kèm repository chạy được, checkpoint Wildlife12 hay số đo trên GPU.

Thực hiện theo trình tự **dữ liệu → lõi mô hình → hai task đầu → checkpoint → ảnh/video → API → giao diện → bốn task và đối chứng → diễn tập**. Sau mỗi bước, kiểm tra đầu ra trong bảng nghiệm thu trước khi ghép bước tiếp.

### 11.1. Phân biệt thông số có nguồn và lựa chọn triển khai

| Nội dung | Cơ sở | Cách thực hiện |
|---|---|---|
| ResNet-18, backbone 512, projector affine 64 | Paper, mục 4.1 và 5.2 | Giữ đúng kích thước và bias của projector. |
| Chọn ứng viên, gradient hướng tâm, lọc theo tâm gần nhất, hai ánh xạ ridge và vận chuyển thống kê | Paper, mục 4.2–4.5 | Đối chiếu công thức 5–17 và kiểm tra bằng dữ liệu tổng hợp. |
| Cross-entropy, distiller và anti-collapse | Paper, mục 3.3 kế thừa AdaGauss | Đọc implementation Stage I của AdaGauss, ghi lại commit, công thức loss, chiều distillation, kiến trúc distiller và cách xử lý head. |
| Số epoch, learning rate, optimizer, hệ số KD/AC, augmentation, số ứng viên và bước gradient | Paper hiện không cung cấp đầy đủ cấu hình tái lập | Lấy từ mã gốc của nhóm nếu có. Khi chọn cho Wildlife12, ghi là cấu hình thực nghiệm của demo và lưu giá trị cuối. |
| 12 lớp, 4 task, 224 × 224, seed chia tập 42 | Thiết kế Wildlife12 đã thống nhất | Giữ lịch lớp và đóng phiên bản split. |
| Khởi tạo ngẫu nhiên | Lựa chọn đã đề xuất cho thí nghiệm Wildlife12 | Ghi `initialization=random`. Thuật ngữ cold-start trong lịch task và việc dùng pretraining là hai thông tin cần báo riêng. |
| Batch, số worker, mixed precision, lấy mẫu video, detector/tracker và ngưỡng lớp lạ | Lựa chọn kỹ thuật của ứng dụng | Đo trên phiên GPU thực, lưu cấu hình và phân biệt với thí nghiệm trong paper. |

**Việc đối chiếu Stage I cần làm trước lần chạy báo cáo.** Tạo bảng trong `docs/method_decisions.md` ghi tên file/hàm nguồn, commit, cách tính CE, đầu vào/đầu ra distiller, loss KD, loss AC, trọng số từng thành phần, optimizer và lịch learning rate. Bản chạy chỉ dùng CE có thể kiểm tra đường dữ liệu và lưu/nạp, nhưng cần mang tên `ce_smoke`. Nhãn phương pháp đầy đủ chỉ gắn khi các thành phần Stage I và Stage II đã được nối và kiểm tra.

Nếu mã phương pháp riêng của nhóm đang có sẵn, ưu tiên giữ nguyên Stage I của mã đó và thay đúng phần cần tích hợp. AdaGauss là nguồn tham chiếu cho Stage I mà bản PDF chỉ mô tả ở mức tổng quát. [Mã AdaGauss](https://github.com/grypesc/AdaGauss)

### 11.2. Các mốc cần đạt

| Mốc | Sản phẩm chạy được | Phạm vi kiểm tra |
|---|---|---|
| M0 | Báo cáo kiểm kê dữ liệu | Số ảnh, nhãn, nhóm, split và lịch task. |
| M1 | Lõi toán học và suy luận Gaussian | Shape, covariance, ridge, transport và phân loại. |
| M2 | Task 0 hoàn tất và nạp lại được | Chạy học, tính thống kê, suy luận và checkpoint. |
| M3 | Task 1 hoàn tất | Teacher cố định, chỉ đọc train mới, vận chuyển lớp cũ, đánh giá 6 lớp. |
| M4 | Ảnh và video qua CLI | Cùng crop cho cùng kết quả, timestamp và hai checkpoint. |
| M5 | Next.js gọi API thật | Upload, job, tiến độ, lỗi, kết quả và chọn checkpoint. |
| M6 | Đủ bốn task và đối chứng | Metrics, nhật ký, ngưỡng lớp lạ, cache và phân tích. |
| M7 | Diễn tập trong phiên mới | Khôi phục checkpoint, video mới, kết quả đã tính trước và vận hành khi mất kết nối. |

## 12. Cấu trúc thư mục và trách nhiệm từng phần

### 12.1. Repository trên GitHub

Dùng một repository với một package Python và một ứng dụng Next.js. Cấu trúc dưới đây là danh sách đường dẫn tương đối cần tạo. Tạo từng file khi bắt đầu phần việc tương ứng.

| Đường dẫn | Nhiệm vụ | Đầu vào → đầu ra |
|---|---|---|
| `README.md` | Cài đặt, mở Colab, chạy demo và mô tả profile | Hướng dẫn cho người mới tham gia. |
| `pyproject.toml` | Khai báo package `wildlife12`, dependency và entry point | Cài bằng `pip install -e .`. |
| `requirements/colab-lock.txt` | Gói đã kiểm tra trên Colab | Phiên runtime → môi trường tái lập được ở mức phiên bản. |
| `configs/classes.yaml` | ID, nhãn và tên tiếng Việt | ID ổn định xuyên các task. |
| `configs/protocol.yaml` | Lịch 4 task, seed split và phiên bản dữ liệu | Chọn task → tập ID mới/đã học. |
| `configs/smoke.yaml` | Chạy ngắn để kiểm tra luồng | Số nhóm ảnh hạn chế, 1 epoch, run mang nhãn smoke. |
| `configs/experiment.yaml` | Cấu hình đã chọn cho báo cáo | Toàn bộ split, giá trị loss/optimizer đã chốt. |
| `configs/demo.yaml` | Upload, video, chế độ chạy và lưu checkpoint | Cấu hình vận hành giao diện. |
| `src/wildlife12/cli.py` | Điểm vào CLI dùng cả trong notebook | Đối số → gọi pipeline tương ứng. |
| `src/wildlife12/config.py` | Đọc, kiểm tra và hợp nhất cấu hình | YAML + tham số runtime → config đã giải quyết đường dẫn. |
| `src/wildlife12/data/manifest.py` | Đọc CSV, kiểm kê, kiểm tra schema | CSV → danh sách bản ghi và báo cáo. |
| `src/wildlife12/data/splits.py` | Kiểm tra nhóm, trùng ảnh, phân bố split | Manifest → split version và summary. |
| `src/wildlife12/data/task_dataset.py` | Dataset giới hạn theo task và split | Danh sách ảnh được phép → batch có ID/nhãn. |
| `src/wildlife12/data/transforms.py` | Tiền xử lý train, stats và inference | RGB → tensor chuẩn hóa. |
| `src/wildlife12/models/representation.py` | Backbone và projector | Tensor ảnh → `h[B,512]`, `z[B,64]`. |
| `src/wildlife12/models/training_heads.py` | Head học task hiện tại và distiller | Features → logits hoặc đặc trưng chưng cất. |
| `src/wildlife12/training/losses.py` | CE, KD và AC đã đối chiếu nguồn | Batch features → từng thành phần loss và tổng. |
| `src/wildlife12/training/trainer.py` | Vòng lặp train/validation, resume và log | Dataset mới + teacher → representation đã học. |
| `src/wildlife12/adaptation/statistics.py` | Tính/cập nhật bộ nhớ Gaussian | Features lớp mới và stats cũ → bộ stats. |
| `src/wildlife12/adaptation/candidates.py` | Chọn ảnh train mới gần tâm lớp cũ | Features teacher → ID ứng viên theo lớp đích. |
| `src/wildlife12/adaptation/adversarial.py` | Gradient hướng tâm và lọc ứng viên | Ảnh mới + tâm cũ → quan sát được nhận trong task. |
| `src/wildlife12/adaptation/transport.py` | Khớp ridge và vận chuyển hai moment | Cặp features + stats → ánh xạ và stats cập nhật. |
| `src/wildlife12/inference/gaussian.py` | Chuẩn bị ma trận tương quan và phân loại | `z` + stats → khoảng cách, top-k và nhãn. |
| `src/wildlife12/inference/images.py` | Đọc ảnh, crop, gọi representation/classifier | Ảnh hoặc hộp → prediction thống nhất. |
| `src/wildlife12/inference/unknown.py` | Hiệu chỉnh ngưỡng và cờ cần xác minh | Khoảng cách + ngưỡng → trạng thái. |
| `src/wildlife12/video/decode.py` | Đọc video theo timestamp và lấy mẫu | Clip → khung RGB có timestamp. |
| `src/wildlife12/video/detect_track.py` | Adapter detector/tracker | Khung → hộp, confidence detector, track ID. |
| `src/wildlife12/video/pipeline.py` | Dùng chung ROI cho checkpoint A/B và xuất kết quả | Clip + model IDs → JSON theo thời gian. |
| `src/wildlife12/evaluation/metrics.py` | Accuracy, forgetting, confusion, lớp lạ | Nhãn chuẩn + predictions → metrics. |
| `src/wildlife12/evaluation/evaluator.py` | Đọc tập đánh giá riêng và lập báo cáo | Checkpoint đã chốt → bảng kết quả. |
| `src/wildlife12/checkpoints.py` | Lưu, nạp, kiểm tra schema, hash và hoàn tất | Trạng thái pipeline ↔ checkpoint version. |
| `src/wildlife12/pipeline.py` | Điều phối một task từ đầu đến cuối | Config + parent → task hoàn tất. |
| `api/app.py` | Khởi tạo FastAPI và phục vụ frontend tĩnh | HTTP → route hoặc trang. |
| `api/schemas.py` | Kiểu request/response dùng OpenAPI | Ràng buộc dữ liệu của API. |
| `api/routes/` | Runs, media, jobs, training, prediction, evaluation | Request → lời gọi dịch vụ. |
| `api/jobs.py` | Quản lý công việc dài và khóa GPU | Job specification → trạng thái và artifact. |
| `web/src/app/` | Các trang cố định của App Router | Dashboard, train, image, video, analysis. |
| `web/src/components/` | Thành phần giao diện dùng lại | Player, top-k, task selector, biểu đồ. |
| `web/src/lib/api.ts` | Lời gọi API và xử lý lỗi chung | Typed request → typed response. |
| `web/src/types/api.ts` | Kiểu được đồng bộ với OpenAPI | Tránh lệch field Python/TypeScript. |
| `web/package.json`, `web/package-lock.json` | Build frontend và cố định dependency | `npm ci` → `npm run build`. |
| `notebooks/Wildlife12_Train.ipynb` | Chuẩn bị dữ liệu và chạy task | Gọi CLI/package Python. |
| `notebooks/Wildlife12_Demo.ipynb` | Nạp kết quả, chạy API và trình diễn | Checkpoints → ứng dụng tương tác. |
| `tests/` | Kiểm tra những lỗi dễ phá giao thức/kết quả | Synthetic data và ảnh thử → pass/fail. |
| `docs/method_decisions.md` | Nguồn và lựa chọn Stage I/II | Tài liệu đối chiếu để viết báo cáo. |

Các module train, video và đánh giá được dùng chung qua CLI, notebook và API. API không viết lại thuật toán. UI không tự tính lại accuracy hoặc khoảng cách bằng một công thức khác với backend.

### 12.2. Dữ liệu nằm ngoài repository

| Vị trí | Nội dung |
|---|---|
| `DATA_ROOT/images/<label>/` | Ảnh đã thu thập theo cấu trúc Wildlife12. |
| `DATA_ROOT/manifest.jsonl`, `manifest_clean.csv` | Nguồn, giấy phép, nhóm và trạng thái kiểm duyệt. |
| `DATA_ROOT/splits_v1/` | dataset/train/validation/test/config/summary đã chốt. |
| `VIDEO_ROOT/` | Clip gốc và bảng nhãn tham chiếu do người dùng cung cấp. |
| `RUNS_ROOT/<run_id>/` | Cấu hình, checkpoint và kết quả của một lần chạy. |
| `UPLOAD_ROOT/<media_id>/` | File tải lên và metadata trong phiên. |
| `CACHE_ROOT/` | Kết quả giải mã/phát hiện/dự đoán có mã băm nhận diện. |

Khi dataset nằm trên Drive, đặt `DATA_ROOT=/content/drive/MyDrive/Wildlife12`. Nếu bật lưu checkpoint, có thể chọn `PERSIST_ROOT=/content/drive/MyDrive/Wildlife12_runs`. Thư mục làm việc nhanh của một phiên dùng `/content/wildlife12_runtime`. Các đường dẫn là ví dụ cấu hình, cần kiểm tra đường dẫn thực khi khởi chạy.

Ảnh có thể được chép vào ổ tạm để giảm đọc nhiều file nhỏ từ Drive. Chỉ stage dữ liệu train/validation task hiện tại cho tiến trình học. Bộ đánh giá stage test cần thiết theo luồng riêng. Trước task kế tiếp, xóa bản stage và cache đặc trưng từng ảnh của task cũ khỏi vùng làm việc của learner.

### 12.3. Các tệp sinh ra cho một task

| Đường dẫn dưới `RUNS_ROOT/<run_id>/` | Nội dung |
|---|---|
| `resolved_config.yaml` | Mọi giá trị cuối cùng sau override. |
| `environment.json` | Python, PyTorch, torchvision, CUDA, GPU và commit. |
| `dataset_snapshot.json` | Hash split, số ảnh theo lớp/split, version và bảng ID. |
| `task_00/metadata.json` | Parent, task ID, stage, nguồn cấu hình và trạng thái. |
| `task_00/checkpoint.pt` | Trạng thái hoàn tất đủ để suy luận và khởi tạo task sau. |
| `task_00/resume.pt` | Trạng thái train để tiếp tục từ cuối epoch gần nhất. |
| `task_00/train_log.jsonl` | Loss, learning rate, thời gian và VRAM theo epoch. |
| `task_00/data_access.json` | Số ảnh duy nhất và số lượt đọc theo vai trò/lớp/split. |
| `task_00/evaluation/metrics.json` | Accuracy và chỉ số của task. |
| `task_00/evaluation/predictions.csv` | ID ảnh, nhãn thật, nhãn dự đoán và khoảng cách. |
| `task_00/evaluation/confusion.csv` | Ma trận nhầm lẫn kèm thứ tự ID. |
| `task_00/checksums.json` | Hash và kích thước các artifact bắt buộc. |
| `task_00/COMPLETE.json` | Dấu hoàn tất, chỉ tạo sau kiểm tra checkpoint. |
| `task_01/adaptation/stats_before.pt` | Thống kê nhận từ parent, dùng phân tích lần chuyển task. |
| `task_01/adaptation/transport.pt` | Hai ánh xạ, lambda và metadata quan sát. |
| `task_01/adaptation/summary.json` | Số ứng viên, số nhận, MSE held-out và lỗi số học. |
| `demo/<clip_id>/<cache_key>/predictions.json` | Dự đoán video gắn đúng checkpoint và cấu hình. |

Tạo tương tự cho `task_01`, `task_02`, `task_03`. Task 0 không có parent hay giai đoạn vận chuyển. Bộ thống kê sau vận chuyển nằm trong checkpoint hoàn tất. Các thống kê/ánh xạ phục vụ phân tích có kích thước nhỏ và được lưu riêng để mở nhanh.

## 13. Chuẩn bị môi trường và cấu hình

### 13.1. Thiết lập repository

1. Tạo repository, thêm `.gitignore` trước khi nạp dữ liệu. Tạo package Python, bộ cấu hình và scaffold Next.js TypeScript/Tailwind.
2. Định nghĩa `python -m wildlife12.cli` là lệnh chính. Mọi subcommand đều hỗ trợ `--help`, kiểm tra config và in đầu ra có đường dẫn rõ ràng.
3. Tạo lockfile cho frontend. Với Python, ghi lại phiên bản đang chạy được trên Colab, đặc biệt cặp torch/torchvision và bộ CUDA của runtime.
4. Xác nhận một môi trường sạch cài được package, import được torch/torchvision và chạy được forward ResNet-18. Với Colab, kiểm tra bản được cài sẵn trước khi thay dependency.
5. Commit mã và cấu hình sau mỗi mốc đã kiểm tra. Ghi commit vào run metadata. Khi tiếp tục run cũ, kiểm tra commit/config thay đổi và hiển thị chênh lệch.

### 13.2. Cấu hình tối thiểu phải có

| Nhóm | Field cần định nghĩa | Kiểm tra |
|---|---|---|
| Run | `run_id, method, profile, seed, initialization` | Run ID không ghi đè kết quả của run khác. |
| Data | `data_root, split_dir, split_hash, image_size` | Đọc được split, ID khớp config và kích thước bằng 224. |
| Protocol | `tasks, class_ids, task_id, parent_checkpoint` | Task mới khớp parent và chưa có lớp trùng. |
| Model | `backbone, backbone_dim, projection_dim, projector_bias` | resnet18, 512, 64, true. |
| Train | `epochs, batch_size, accumulation_steps, optimizer, lr, weight_decay, scheduler` | Giá trị số hợp lệ, log batch hiệu dụng. |
| Loss | `ce_variant, distiller_variant, kd_variant, ac_variant, lambda_kd, lambda_ac` | Có công thức và nguồn đã đối chiếu. Giá trị AC phản ánh đúng cách gộp hệ số của implementation. |
| Adapt | `enabled, use_adversarial, r, K, eta, input_domain, lambda_grid, holdout_fraction` | Lambda dương, K/r hợp lệ, có mô tả miền cập nhật ảnh. |
| Inference | `gamma, norm_epsilon, covariance_jitter, unknown_enabled` | Gamma dương, ghi mọi ổn định số học đã áp dụng. |
| Video | `sample_fps, max_duration_s, max_upload_bytes, detector_id, tracker_config` | Giới hạn hữu hạn, ID detector và weights được truy vết. |
| Storage | `runs_root, save_to_drive, persist_root` | Lựa chọn lưu tách khỏi lựa chọn đọc dataset từ Drive. |

Ghi rõ seed chia dataset bằng 42. Các seed huấn luyện bổ sung giữ nguyên split, chỉ đổi khởi tạo, thứ tự batch và randomness của train theo cấu hình.

### 13.3. Profile chạy thử và thí nghiệm

- `math_check` dùng tensor tổng hợp để kiểm tra công thức, có thể chạy CPU.
- `smoke` lấy một số nhóm train mỗi lớp, 1 epoch/task và clip ngắn để chạy đủ các đường đi. Giữ cùng quy tắc nhóm ảnh. Báo rõ số ảnh được dùng.
- `experiment` dùng split đầy đủ, Stage I đã đối chiếu và cấu hình đã chọn trước khi chấm test.
- `demo` nạp checkpoint experiment đã hoàn tất, cho chọn ảnh/video, hiển thị log và phân tích.

Ví dụ batch 16 trên T4, 32 trên L4 ở mục 6 là điểm xuất phát để đo. Số epoch và learning rate cần được quyết định bằng train/validation. Nếu phải đổi batch vì thiếu VRAM, log thay đổi và dùng accumulation khi muốn giữ batch hiệu dụng. Không suy ra thời gian train từ tên GPU.

## 14. Chuẩn hóa dữ liệu và xác nhận giao thức

### 14.1. Schema CSV cần thống nhất

| Field | Ý nghĩa |
|---|---|
| `sample_id` | ID duy nhất, ổn định giữa các lần đọc. |
| `relative_path` | Đường dẫn dưới DATA_ROOT. |
| `class_id, label` | ID toàn cục và nhãn, khớp classes.yaml. |
| `split` | train, validation hoặc test. |
| `introduced_task` | Task đầu tiên có lớp này. |
| `group_id` | Quan sát/chuỗi ảnh/cụm ảnh gần trùng đã gom. |
| `sha256` | Hash ảnh để phát hiện bản sao. |
| `source, source_id, license` | Nguồn và dữ liệu truy vết nếu có. |

Nếu CSV hiện dùng `id/path/task/group`, tạo bộ ánh xạ schema trong `manifest.py`. Chuẩn hóa ở một đầu vào, giữ bản gốc và log ánh xạ. Với ảnh thiếu group nguồn, tạo nhóm từ liên kết bản sao/ảnh gần trùng đã rà và ghi rõ độ bao phủ thông tin nhóm.

### 14.2. Các bước kiểm kê

1. Đọc từng ảnh, áp dụng hướng EXIF, chuyển RGB, kiểm tra kích thước và lỗi giải mã. Ghi ảnh lỗi vào báo cáo.
2. Đối chiếu từng nhãn với bảng 12 lớp. Rà ảnh nhiều con khác lớp, ảnh đồ chơi, hình vẽ hoặc biển chữ để quyết định giữ/crop/loại theo tiêu chí đã ghi.
3. Gom bản sao theo SHA-256. Rà ứng viên gần trùng bằng pHash và kiểm duyệt các trường hợp biên. Nếu một ảnh xuất hiện từ iNaturalist và GBIF, gom cùng nhóm theo ID nguồn khi có.
4. Đối chiếu group và hash xuyên ba split. Mỗi nhóm chỉ thuộc một split. Chia theo nhóm thường cho số lượng chênh nhẹ so với 80/10/10, ghi số thực tế.
5. Nếu cần cân bằng, lấy mẫu xuống ở mức nhóm khi có thể. Các ảnh augmentation được tạo trong train và không tăng số ảnh gốc báo cáo.
6. Đóng split version, xuất summary, lưu hash. Khi bổ sung dữ liệu sau này, tạo split version/run mới.

### 14.3. Sinh danh sách cho từng task

| Tệp logic | Quy tắc lọc |
|---|---|
| Train task t | split=train và introduced_task=t. |
| Validation task t | split=validation và introduced_task=t. |
| Test tích lũy t | split=test và introduced_task≤t. |
| Hold-out khớp vận chuyển t | Chọn từ train task t, chia theo group nếu đủ nhóm. Dùng cặp ảnh thật để chọn lambda sau khi representation đã cố định. |
| Đánh giá unknown t | Lớp tương lai hoặc ngoài 12 lớp, chỉ dùng sau khi khóa ngưỡng. |

Train dataset phải kiểm tra class ID ngay ở constructor và ngay trước trả batch. Trong smoke, cố ý đưa một ảnh train lớp cũ vào danh sách của task mới để kiểm tra hệ thống phát hiện lỗi.

### 14.4. Tách quyền đọc theo vai trò trong chương trình

| Vai trò | Danh sách được cấp |
|---|---|
| Trainer | Train mới, validation mới, parent checkpoint và thống kê tổng hợp. |
| Adaptation | Train mới, teacher/student đã cố định và stats parent. |
| Evaluator | Test cần chấm và checkpoint đã chốt. |
| Dataset browser | Manifest phục vụ quản trị, không chuyển tensor ảnh từ trang quản trị vào train. |

Đây là cách giới hạn luồng dữ liệu trong ứng dụng. Log đọc phải phát sinh từ Dataset/loader thực tế, gồm vai trò, sample_id, lớp và split. Đếm riêng số ảnh duy nhất và số lượt đọc qua các epoch. Khi dùng nhiều DataLoader worker, hợp nhất log ở cuối epoch hoặc theo lô để tránh mất bản ghi.

**Hoàn thành M0 khi** có summary thật, không còn trùng nhóm xuyên split đã phát hiện chưa xử lý, mỗi lớp có ảnh trong các tập cần dùng và danh sách task đúng lịch. Chưa đủ 1.300 ảnh/lớp vẫn có thể chạy smoke và phát triển hệ thống với số thực tế.

## 15. Lõi biểu diễn và suy luận Gaussian

### 15.1. Hợp đồng đầu vào/đầu ra

| Hàm dự kiến | Hợp đồng |
|---|---|
| `Representation.forward(images)` | Nhận tensor [B,3,224,224], trả h [B,512] và z [B,64]. |
| `compute_class_stats(loader, model)` | Chỉ đọc train task hiện tại, trả count/mu_backbone/mu_projected/cov_projected theo ID. |
| `fit_transport(pairs, lambda_value)` | Trả ma trận [q,q] và báo cáo sai số. |
| `adapt_old_stats(stats, phi_h, phi_z, projector)` | Trả bản stats cập nhật, giữ nguyên bản đầu vào để so sánh. |
| `prepare_classifier(stats, config)` | Tạo cache tâm chuẩn hóa và phân rã ma trận dùng suy luận. |
| `predict(features, classifier)` | Trả khoảng cách [B,C_seen], top-k ID toàn cục và nhãn. |

Tách tensor thống kê theo thứ tự `class_ids` rõ ràng. ID toàn cục có thể không liền nhau khi chạy nhánh thêm lớp. Hàng thứ i trong tensor luôn ánh xạ qua `class_ids[i]`.

### 15.2. Tiền xử lý

1. Đọc RGB và xử lý EXIF trước crop. Với OpenCV, chuyển BGR sang RGB đúng một lần.
2. Train dùng augmentation đã chọn. Stats, chọn ứng viên, tạo cặp features, validation, test và suy luận dùng biến đổi xác định.
3. Lựa chọn khởi điểm cho ảnh toàn cảnh là resize cạnh ngắn rồi center crop 224. Với vùng hộp, giữ tỷ lệ và letterbox/resize theo policy đã lưu. Nếu chọn policy khác nhau giữa toàn ảnh và ROI, ghi rõ vào config và đo riêng ảnh hưởng.
4. Dùng cùng chuẩn hóa kênh màu ở train và inference. Mean/std là một phần checkpoint. Khi tự tính, chỉ dùng train được phép tại thời điểm thiết lập, tránh dùng test hay lớp tương lai.
5. Ở đường cập nhật ảnh hướng tâm, giữ phép normalize trong graph để gradient đến được pixel.

### 15.3. Tính thống kê

- Đưa model về eval và dùng chế độ không ghi gradient cho trích xuất thông thường. BatchNorm chạy bằng running statistics, augmentation ngẫu nhiên được tắt.
- Tính trung bình theo lớp trên feature chưa chuẩn hóa L2. Lưu cả mean backbone và mean projected.
- Chọn rõ quy ước covariance theo N hoặc N−1. PDF dùng ký hiệu Cov và không chốt mẫu số trong mô tả này. Đối chiếu mã nguồn khi tái lập. Nếu chọn N−1 cho demo, ghi `covariance_ddof=1` xuyên suốt và cần ít nhất hai ảnh cho lớp.
- Tính bằng thuật toán cộng gộp ổn định, có thể tích lũy FP64 ở CPU. Ép đối xứng bằng (Σ+Σᵀ)/2 để xử lý sai số nhỏ. Kiểm tra hữu hạn, trị riêng âm vượt ngưỡng và count từng lớp.
- Nếu giữ tính affine của projector, tâm chiếu thực nghiệm phải gần `mean_backbone @ P.T + b` trong sai số số học. Kiểm tra này giúp phát hiện lệch chế độ eval hoặc khác đầu vào.

### 15.4. Chuẩn bị bộ phân loại

1. Sao chép covariance gốc của lớp, cộng shrinkage theo công thức 15.
2. Từ đường chéo dương tính ma trận tương quan R. Nếu covariance suy biến hoàn toàn, cộng jitter nhỏ có log theo config trước khi lấy căn/cholesky.
3. Chuẩn hóa L2 tâm và feature ảnh với epsilon. Vector gần 0 được báo trong diagnostics.
4. Dùng Cholesky hoặc solve để tính khoảng cách bình phương, tránh nghịch đảo ma trận tường minh cho mỗi ảnh.
5. Cache phân rã cho một checkpoint/bộ thống kê/gamma. Đổi một trong các thành phần này phải tạo cache mới.
6. Trả khoảng cách và nhãn cho toàn bộ lớp đã học. Khi bật unknown, so khoảng cách nhỏ nhất với ngưỡng sau bước phân loại đóng.

**Hoàn thành M1 khi** dữ liệu tổng hợp cho kết quả dự đoán đúng tâm, identity transport giữ nguyên covariance, khoảng cách hữu hạn và lưu/nạp không làm đổi thứ tự lớp.

## 16. Huấn luyện Task 0 từng bước

### 16.1. Khởi tạo lần chạy

1. Kiểm tra split, class config và môi trường. Tạo run_id mới và resolved_config.
2. Seed Python, NumPy, torch và bộ sinh thứ tự DataLoader. Ghi trạng thái deterministic đã chọn, số worker và phiên bản thư viện.
3. Khởi tạo ResNet-18 và projector affine. Tạo head phục vụ học ba lớp đầu.
4. Tạo train/validation loader chỉ chứa ID 0,1,2. Với CE dùng head 3 đầu ra, ánh xạ nhãn toàn cục về local ID 0–2. Lưu mapping.
5. Tạo optimizer, scheduler và mixed precision theo cấu hình Stage I đã đối chiếu.

### 16.2. Vòng lặp học biểu diễn

1. Bật train cho student và training head.
2. Với mỗi batch, đưa ảnh lên GPU, forward, tính CE và AC. Task 0 chưa có KD từ teacher.
3. Kiểm tra từng loss và tổng loss hữu hạn. Zero gradient, backward, optimizer step và cập nhật scaler theo cấu hình.
4. Sau mỗi epoch, chạy validation của ba lớp hiện tại, log loss, metric được chọn, learning rate, thời gian và VRAM.
5. Lưu `resume.pt` ở cuối epoch, cùng epoch hoàn tất và toàn bộ trạng thái train. Chọn chính sách hoàn tất rõ ràng, ví dụ epoch cuối theo budget cố định. Nếu chọn best-validation, phải lưu/khôi phục trọn trạng thái cần dùng và ghi tiêu chí.
6. Khi chạy thử, kiểm tra một minibatch nhỏ có thể được overfit với CE. Nếu không, kiểm tra nhãn, head, normalize, learning rate và gradient trước khi chạy dài.

### 16.3. Sau khi học biểu diễn

1. Chốt representation cần dùng. Đưa model về eval.
2. Dùng train T0 với biến đổi xác định để tính thống kê ba lớp.
3. Chuẩn bị bộ phân loại Gaussian và kiểm tra đầu ra trên ảnh train/validation.
4. Hiệu chỉnh ngưỡng từ chối nếu cần, chỉ dùng validation mới. Lưu cách tính và số mẫu.
5. Tạo checkpoint tạm, nạp lại ở CPU/GPU và chạy ảnh chuẩn.
6. Chốt checkpoint hoàn tất, sau đó evaluator chấm test T0 và lưu metrics. Trạng thái “mô hình hoàn tất” và “đã đánh giá” được lưu riêng.
7. Nếu chọn lưu Drive, đồng bộ các artifact đã kiểm tra và hash. Chỉ hiện “Đã lưu” khi bản lưu được xác nhận.

**Kết quả M2** gồm checkpoint T0 có ba lớp, stats đủ shape, nạp lại cho cùng dự đoán và báo cáo đánh giá thực tế.

## 17. Huấn luyện Task 1–3 và cập nhật thống kê

### 17.1. Nạp parent và tạo teacher/student

1. Nạp checkpoint task trước, kiểm tra COMPLETE, hash, class IDs, kích thước và split version.
2. Tạo teacher từ parent, gọi eval và tắt gradient toàn bộ tham số. Lưu hash hoặc bản sao tham số và BatchNorm buffers để kiểm tra cuối task.
3. Tạo student là bản sao độc lập của representation parent. Tham số teacher/student phải ở vùng lưu trữ riêng.
4. Tạo head mới và distiller theo Stage I đã đối chiếu. Trong thiết kế CE theo task, head có ba đầu ra, local label 0–2 tương ứng ba ID mới. Nếu mã gốc sử dụng head khác, giữ đúng hợp đồng đó và ghi vào method_decisions.
5. Tạo loader chỉ cho ba lớp mới. Task 1 là ID 3–5, Task 2 là 6–8, Task 3 là 9–11.

### 17.2. Học representation

1. Student ở train, teacher luôn ở eval.
2. Cùng batch ảnh mới tạo đặc trưng teacher và student. Teacher forward cho KD có thể đặt trong no_grad, student/distiller vẫn giữ graph.
3. Tính CE, KD và AC. Log từng thành phần trước và sau nhân hệ số để thấy loss nào chi phối.
4. Backward chỉ cập nhật student, distiller và head được phép. Kiểm tra teacher không có gradient và buffers không đổi.
5. Validation, checkpoint epoch và kết thúc theo cùng policy đã chọn ở T0.
6. Cố định student sau khi chốt epoch. Chuyển cả teacher và student về eval cho adaptation.

### 17.3. Tạo cặp quan sát thật

1. Dùng loader train mới, biến đổi xác định, lấy từng ảnh qua teacher và student.
2. Giữ sample_id cạnh mỗi cặp h_old/h_new/z_old/z_new. Thứ tự cặp phải khớp cùng ảnh, cùng crop.
3. Có thể trích xuất theo batch rồi tích lũy XᵀX và XᵀY để giảm bộ nhớ. Khi cần giữ features trong task để thử lambda, chỉ lưu trong vùng tạm của task.
4. Chia cặp ảnh thật thành fit và held-out bằng seed đã lưu, theo nhóm nếu khả thi. Chọn riêng lambda_h và lambda_z bằng MSE features trên held-out. Chuẩn hóa quy ước sum/mean của objective để grid lambda có ý nghĩa nhất quán.
5. Lưu các điểm grid đã thử, MSE và hệ số được chọn. Chưa đưa ứng viên hướng tâm vào bước chọn lambda theo mô tả của paper.

### 17.4. Chọn và tạo quan sát hướng tâm

1. Với từng lớp cũ, tính khoảng cách Euclid giữa z_teacher của train mới và tâm chiếu cũ. Chọn tối đa r ảnh gần nhất.
2. Khởi tạo input có gradient. Tham số teacher vẫn đóng băng nhưng forward cho bước này phải giữ graph đến input.
3. Tính loss bình phương khoảng cách đến tâm đích. Tính gradient theo từng ảnh, chia cho norm L2 toàn bộ C×H×W của chính ảnh đó với epsilon, rồi cập nhật input.
4. Detach input sau mỗi bước và bật lại requires_grad để tránh graph tăng dần qua K vòng.
5. Chốt rõ miền cập nhật. Với lựa chọn pixel RGB [0,1], normalize bên trong forward. PDF không nêu rõ clamp hay ràng buộc perturbation, vì vậy cần đối chiếu mã nhóm/ADC. Nếu thêm clamp [0,1] hoặc ràng buộc khác cho demo, ghi rõ đó là lựa chọn triển khai và lưu thông số.
6. Sau K bước, dùng NCM của teacher trên toàn bộ lớp cũ để lọc. Điều kiện nhận là lớp gần nhất đúng lớp đích.
7. Với ứng viên được nhận, trích cặp features qua teacher/student từ chính tensor đã cập nhật đó. Gộp với quan sát thật để khớp cuối.
8. Một ảnh mới có thể làm ứng viên cho nhiều lớp đích. Lưu quy tắc giữ các quan sát này và số lượng theo lớp. Trường hợp không nhận được ảnh nào ở một lớp vẫn được ghi bằng 0.

**Tránh lỗi autograd phổ biến.** Teacher đóng băng tham số vẫn cho phép gradient theo input. Nếu bọc toàn bộ giai đoạn tạo ứng viên trong no_grad/inference_mode, bước cập nhật ảnh sẽ hỏng.

### 17.5. Khớp hai ánh xạ và vận chuyển

1. Với lambda đã chọn, dùng toàn bộ cặp ảnh thật và ứng viên được nhận để khớp lại hai hệ tuyến tính của mục 3.
2. Kiểm tra kích thước phi_h=[512,512], phi_z=[64,64]. Ghi norm phi−I và residual của hệ solve.
3. Sao chép stats parent thành `stats_before`. Mọi lớp cũ được vận chuyển đúng một lần từ bản này.
4. Cập nhật m_c bằng phi_h. Tính mu_c từ m_c mới và projector student, gồm bias.
5. Cập nhật covariance bằng phi_z.T @ covariance_old @ phi_z. Ép đối xứng khi cần xử lý sai số nhỏ, log trị riêng bất thường.
6. Tính stats ba lớp mới trực tiếp từ student trên train mới. Ghép theo global class ID.
7. Tạo classifier, hiệu chỉnh ngưỡng tùy chọn và kiểm tra một ảnh chuẩn.
8. Chốt checkpoint mới. Xóa cache embedding từng ảnh và ảnh ứng viên của task khỏi bộ nhớ learner. Giữ stats, trọng số, ánh xạ và log tổng hợp.

### 17.6. Đánh giá và tiến sang task tiếp

1. Evaluator nạp checkpoint hoàn tất, chấm test tích lũy 6/9/12 lớp.
2. Xuất a_t, A_t,j, accuracy cũ/mới, confusion và predictions.
3. Kiểm tra teacher không đổi, count lớp đúng và train lớp cũ thực đọc bằng 0.
4. Lưu COMPLETE/hash và trạng thái đánh giá. Nếu bước đánh giá lỗi, giữ checkpoint và chạy lại evaluator độc lập.
5. Task kế tiếp dùng chính checkpoint hoàn tất này làm parent. Không vận chuyển lại stats của task đã hoàn tất khi chỉ nạp để demo.

**Kết quả M3** là T1 với sáu lớp, nhật ký quyền đọc hợp lệ, hai bộ thống kê so sánh và kết quả test. Sau khi M3 ổn định, dùng cùng pipeline cho T2 và T3.

### 17.7. Luồng điều phối của một task

Mã giả sau mô tả thứ tự gọi module. Tên hàm là hợp đồng dự kiến để triển khai trong pipeline, cần kết nối với các module của mục 12.

```python
def run_task(config, task_id):
    task_spec = resolve_task(config, task_id)
    check_task_data(task_spec)
    parent = load_parent_if_incremental(task_spec)
    student, teacher = initialize_models(task_spec, parent)

    trained_student = train_representation(
        student=student,
        teacher=teacher,
        train_data=task_spec.new_train,
        validation_data=task_spec.new_validation,
        config=config,
    )

    new_stats = compute_class_stats(
        loader=task_spec.new_train_deterministic,
        model=trained_student,
    )

    if task_id == 0:
        all_stats = new_stats
    else:
        real_pairs = collect_paired_features(
            teacher, trained_student, task_spec.new_train_deterministic
        )
        selected_lambdas = select_lambdas_from_real_pairs(real_pairs, config)
        accepted_pairs = collect_adversarial_pairs(
            teacher, trained_student, parent.stats, task_spec.new_train, config
        )
        phi_h, phi_z = fit_final_transports(
            real_pairs, accepted_pairs, selected_lambdas
        )
        old_stats = adapt_old_stats(
            parent.stats, phi_h, phi_z, trained_student.projector
        )
        all_stats = merge_stats_by_global_id(old_stats, new_stats)

    classifier = prepare_classifier(all_stats, config.inference)
    threshold = calibrate_if_enabled(
        trained_student, classifier, task_spec.new_validation, config
    )
    checkpoint = save_and_verify_completed_task(
        trained_student, all_stats, threshold, task_spec, config
    )
    release_task_observations()
    return checkpoint
```

Evaluator được gọi sau khi hàm trên trả checkpoint hoàn tất. Luồng pseudocode giả định mọi giá trị cấu hình đã được giải quyết và kiểm tra trước đó. Ở profile real-only, collector adversarial trả tập rỗng theo cấu hình. Task 0 bỏ toàn bộ phần teacher/transport.

## 18. Checkpoint, lưu bền vững và khôi phục

### 18.1. Schema checkpoint hoàn tất

| Nhóm field | Nội dung |
|---|---|
| `schema_version, run_id, task_id, method` | Nhận dạng và phiên bản định dạng. |
| `parent_checkpoint_id, parent_sha256` | Chuỗi task để tránh nối nhầm. |
| `model_state` | Backbone, projector và buffers như BatchNorm running statistics. |
| `class_ids, class_names, introduced_tasks` | Thứ tự tensor và danh mục lớp đã học. |
| `stats.counts, stats.backbone_means` | Count gốc để truy vết và tâm 512 chiều. |
| `stats.projected_means, stats.projected_covariances` | Tâm 64 và covariance gốc 64×64. |
| `preprocess_config, inference_config` | Resize/crop/normalize, gamma, epsilon và ngưỡng theo checkpoint. |
| `dataset_version, split_hash, class_config_hash` | Xác nhận dữ liệu và thứ tự lớp. |
| `resolved_config, commit, environment` | Tái lập lần chạy. |
| `representation_stage, adaptation_stage` | Xác nhận hai giai đoạn đã hoàn tất. |

Counts của lớp cũ giữ ý nghĩa số ảnh dùng để khởi tạo thống kê ở task giới thiệu lớp. Các thống kê sau vận chuyển là ước lượng, không tự tăng counts như thể có ảnh cũ mới.

### 18.2. Resume trong một task

Lưu thêm student, head và distiller đang học, optimizer, scheduler, GradScaler, epoch/global step, RNG Python/NumPy/torch/CUDA và generator DataLoader. Resume từ cuối epoch là mức triển khai đầu tiên. Nếu muốn resume giữa epoch, phải lưu vị trí sampler và trạng thái tiến trình dữ liệu tương ứng.

Với adaptation bị ngắt, có thể chạy lại adaptation từ representation đã chốt và stats parent bất biến. Lưu tên stage để hệ thống biết cần làm lại từ đâu. Không lấy stats đã vận chuyển một phần để vận chuyển lần nữa.

PyTorch hướng dẫn checkpoint dùng state_dict và trạng thái optimizer để tiếp tục huấn luyện. Các field task/statistics ở đây bổ sung cho giao thức Wildlife12. [PyTorch checkpoint](https://docs.pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)

### 18.3. Quy trình ghi an toàn

1. Ghi file tạm vào vùng run của task, đóng file.
2. Nạp kiểm tra schema, shape, số lớp, các giá trị hữu hạn và ảnh chuẩn.
3. Tính hash, đổi tên file tạm sang file checkpoint chính trong cùng ổ cục bộ.
4. Khi bật Drive, sao chép vào thư mục task đang ghi, đọc kiểm tra hash ở đích.
5. Tạo COMPLETE cuối cùng. Danh mục checkpoint trên UI chỉ liệt kê task có dấu hoàn tất hợp lệ.
6. Chỉ đổi active checkpoint sau khi nạp thành công. Nếu lỗi, giữ checkpoint đang phục vụ.

Nếu người dùng tắt lưu Drive, cho tải gói task hoàn tất về máy trước khi kết thúc phiên. Không coi bản chỉ nằm ở ổ tạm Colab là bản có thể khôi phục vào ngày khác.

### 18.4. Bộ nhớ EFCIL và hồ sơ thí nghiệm

Để demo quá trình tiến triển, kho kết quả giữ bốn checkpoint lịch sử cùng metrics. **Tại một lần cập nhật**, learner nhận một parent, một bộ stats tổng hợp và dữ liệu mới được phép. Báo dung lượng bộ nhớ hoạt động của learner và tổng dung lượng kho checkpoint lịch sử bằng hai chỉ số có tên rõ ràng.

Bảng dự đoán test và clip tham chiếu phục vụ đánh giá/trình diễn, không được đưa vào optimizer, chọn lambda, cập nhật stats hoặc chọn ngưỡng. Việc giữ tập dữ liệu nghiên cứu ngoài learner cần được mô tả trong báo cáo để người đọc hiểu giao thức.

## 19. Xây dựng nhận diện ảnh và video theo từng mức

### 19.1. Ảnh tĩnh trước

1. Viết CLI nhận đường dẫn ảnh và checkpoint, trả JSON top-3.
2. Thêm tùy chọn crop theo bbox và trả tọa độ đã thực dùng.
3. Gọi cùng pipeline cho ảnh RGB được trích từ một khung video.
4. Lưu một ảnh chuẩn và expected output để so sánh sau thay code/nạp checkpoint.
5. Đo latency sau warm-up và lần đầu riêng, ghi thiết bị.

### 19.2. Video một con, chưa cần detector

1. Nhận MP4, kiểm tra decode, thời lượng và kích thước.
2. Dùng toàn khung hoặc ROI do người dùng chọn, lấy mẫu theo timestamp.
3. Phân loại tuần tự hoặc theo batch nhỏ. Ghi progress theo số timestamp đã xử lý.
4. Xuất JSON gồm frame/time/bbox/prediction và metadata.
5. React phát video gốc, tra mốc kết quả gần nhất trong khoảng hiệu lực để vẽ nhãn. Khoảng chưa xử lý hiện “Chưa có kết quả tại mốc này”.

Hoàn thành mức này trước khi thêm tracking. Đây là đường dự phòng hữu ích khi detector bỏ sót đối tượng.

### 19.3. Thêm detector

- Chọn detector có lớp động vật tổng quát và kiểm tra trên clip thực của bạn. MegaDetector có nguồn gốc ứng dụng camera trap, cần đo riêng trên phim tài liệu, đặc biệt cảnh dưới nước và rùa biển.
- Cố định weights, ngưỡng detector, NMS và cách resize. Confidence phát hiện được lưu tách khỏi khoảng cách phân loại Wildlife12.
- Bbox lưu theo pixel ảnh gốc, kèm width/height và convention xyxy. Clip tọa độ trong giới hạn, bỏ hộp rỗng và dùng padding đã chọn.
- Dùng cùng hộp cho các model so sánh. Bbox thủ công có field `bbox_source=manual` để phân biệt.

### 19.4. Thêm tracker và làm mượt

1. Chạy tracker theo thứ tự thời gian trong một cảnh. Đặt lại state khi chuyển cảnh hoặc khi tua/chạy job mới.
2. Với lấy mẫu 2 fps, thử độ ổn định ID trước. Nếu cần, chạy detect/track dày hơn rồi phân loại thưa.
3. Giữ track ID chỉ có ý nghĩa trong scene/clip hiện tại. Chuyển cảnh không ngầm nhận diện lại cùng cá thể.
4. Làm mượt bằng một quy tắc đã ghi, ví dụ trung vị distance theo lớp trong cửa sổ thời gian của cùng track. Lưu cả kết quả raw và smoothed.
5. Với clip so sánh, giữ cùng track, hộp, timestamp và cửa sổ smoothing.

### 19.5. JSON đầu ra video

| Field | Ý nghĩa |
|---|---|
| `clip_id, clip_sha256, duration_s, width, height` | Nhận dạng đầu vào. |
| `checkpoint_ids, checkpoint_hashes` | Model thực dùng. |
| `sample_fps, detector_config, tracker_config, preprocess_hash` | Điều kiện xử lý. |
| `frames[].frame_index, timestamp_ms, scene_id` | Mốc thời gian. |
| `frames[].objects[].track_id, bbox_xyxy, bbox_source` | Vùng ảnh được phân loại. |
| `predictions.<checkpoint_id>.topk, min_distance, unknown_flag` | Kết quả từng checkpoint. |
| `raw_label, smoothed_label, result_mode` | Nhãn và nguồn kết quả. |
| `timings.decode_s, detect_s, classify_s, total_s` | Phân tích tốc độ. |

Khi hiển thị, việc chọn timestamp bằng milliseconds phải khớp video gốc. Video variable-frame-rate cần timestamp từ decoder, không chỉ tính frame_index/fps danh nghĩa.

### 19.6. Cache và xuất video

Cache key bao gồm hash clip, detector weights/config, tracker config, danh sách timestamp, crop policy, hash checkpoint và inference config. Cache phát hiện có thể tái dùng khi chỉ đổi classifier. Cache dự đoán phải được tạo lại khi đổi checkpoint, gamma hoặc threshold liên quan.

Xử lý streaming để RAM không tăng theo toàn bộ thời lượng clip. Nếu xuất MP4 chú thích, kiểm tra codec trình duyệt phát được, tỷ lệ ảnh và đồng bộ âm thanh. Video có sẵn không cần mã hóa lại chỉ để vẽ hộp tương tác.

**Hoàn thành M4 khi** một clip được xử lý bằng hai checkpoint trên cùng ROI, JSON truy vết được và kết quả ảnh/video khớp trên cùng tensor đầu vào.

## 20. Thiết kế API và quản lý công việc

### 20.1. Trạng thái job

Job có trạng thái `queued → running → succeeded`, có thể kết thúc ở `failed` hoặc `cancelled`. Job training còn có stage `representation, adaptation, checkpoint, evaluation`. Progress luôn kèm stage và đơn vị, ví dụ epoch 2/10 hoặc 30/120 timestamps.

Một GPU worker dùng chung cho train/inference trong bản đầu. API web vẫn phản hồi trong khi worker chạy. Worker nạp model trong tiến trình của nó, tránh mỗi route tạo một bản GPU. Một khóa chung ngăn hai công việc học/suy luận nặng tranh GPU.

### 20.2. Hợp đồng endpoint

| Endpoint | Request chính | Response/chức năng |
|---|---|---|
| `GET /api/health` | Không có | API, worker, GPU và chế độ notebook/web. |
| `GET /api/runs` | Bộ lọc profile/method | Danh sách runs và task hoàn tất. |
| `GET /api/runs/{id}/tasks` | Run ID | Metadata, lớp, metrics và checkpoint khả dụng. |
| `POST /api/media` | Multipart ảnh/clip | media_id, hash và thông tin kích thước. |
| `POST /api/train` | Parent ID, task ID, config ID, save_to_drive, request_id | job_id và cấu hình đã xác nhận. |
| `POST /api/predict/image` | media_id, checkpoint_id, bbox tùy chọn | Prediction ngay hoặc job_id nếu xếp hàng. |
| `POST /api/predict/video` | media_id, checkpoint IDs, video config | job_id. |
| `GET /api/jobs/{id}` | Job ID | Stage, progress, error_code, result_id. |
| `POST /api/jobs/{id}/cancel` | Job ID | Đề nghị dừng tại điểm an toàn. |
| `GET /api/results/{id}` | Result ID | JSON kết quả và metadata. |
| `GET /api/analysis/{run_id}/{task_id}` | Run/task | Metrics, summary bộ nhớ, transport và đường dẫn artifact được phép. |

### 20.3. Tính nhất quán khi retry và mất kết nối

1. Với lệnh tạo train/job, frontend tạo request_id. Server lưu mapping request_id → job_id để retry mạng không khởi chạy hai lần.
2. Poll tiến độ mỗi 1–2 giây khi đang mở, giảm khi tab nền. Nếu lỗi mạng, giữ job_id và có nút kết nối lại.
3. Ghi metadata job ra ổ local, đồng bộ khi bật lưu. Khi worker khởi động lại, job running cũ được đánh dấu interrupted và cho resume theo checkpoint cuối.
4. Không đánh dấu job thành công khi mới xong train nhưng adaptation/checkpoint còn lỗi. Có trạng thái lỗi cụ thể và artifact đã hoàn thành được giữ.
5. Hủy train tại batch/epoch boundary phù hợp, lưu trạng thái được phép. Checkpoint cũ tiếp tục dùng được.
6. Nạp checkpoint mới vào vùng tạm, kiểm tra rồi hoán đổi active model. Mọi prediction gắn ID/hash model đã thực dùng.

### 20.4. Upload và đường dẫn

Giới hạn kích thước/thời lượng bằng config và kiểm tra cả metadata lẫn decode. Đặt tên file theo media_id, không dùng đường dẫn do client gửi để đọc tùy ý. API chỉ trả artifact dưới run/media roots được phép. Bí mật truy cập nằm ở runtime hoặc secret của môi trường, không đưa vào frontend bundle hay log. Nếu mở kết nối ngoài notebook, cấu hình xác thực và origin cụ thể theo cách truy cập thực dùng.

## 21. Xây dựng Next.js, React và Tailwind CSS

### 21.1. Tạo khung giao diện

1. Tạo App Router với TypeScript và Tailwind theo phiên bản đã chọn. Ghi phiên bản Node trong cấu hình môi trường và commit lockfile.
2. Tạo route cố định `/`, `/train/`, `/image/`, `/video/`, `/analysis/`. Run/task/clip lựa chọn nằm trong query hoặc state. Route động cần thông tin chưa biết khi build không phù hợp với static export.
3. Tạo layout chung có run selector, checkpoint selector, trạng thái API/GPU và sidebar.
4. Dùng font rõ tiếng Việt như Inter hoặc Be Vietnam nếu môi trường có sẵn nguồn phù hợp. Với font tải từ ngoài, đóng gói local cho bản demo ít phụ thuộc mạng. Chọn một kiểu chữ và hệ khoảng cách nhất quán.
5. Dựng một màn hình ảnh gọi API thật trước, rồi mở rộng train/video/analysis.

### 21.2. Component cần dùng

| Component | Trách nhiệm |
|---|---|
| `RunTaskSelector` | Chọn run/task đã hoàn tất và cập nhật metadata. |
| `MediaUploader` | Upload, trạng thái và lỗi định dạng. |
| `PredictionPanel` | Top-3, khoảng cách, ngưỡng và trạng thái. |
| `SynchronizedVideoPlayer` | Một nguồn thời gian điều khiển hai khung so sánh. |
| `BoundingBoxOverlay` | Quy đổi tọa độ ảnh gốc theo vùng video thực hiển thị. |
| `JobProgress` | Stage, tiến độ, thời gian đã chạy và lỗi. |
| `TaskTimeline` | Lớp mới/cũ và chuyển checkpoint. |
| `MemoryInspector` | Shape tensor, số byte và thống kê đọc ảnh. |
| `TransportComparison` | Hai bộ thống kê cùng representation hiện tại. |
| `MetricsTable`, `ConfusionMatrix` | Metrics từ backend, thứ tự lớp rõ ràng. |

### 21.3. Những trạng thái UI cần xử lý

- Chưa chọn checkpoint, đang nạp, checkpoint lỗi và sẵn sàng.
- Chưa upload, đang upload, clip không giải mã được và vượt giới hạn.
- Job đang chờ GPU, chạy, thất bại, hủy và hoàn tất.
- Không có hộp động vật, có hộp nhưng cần xác minh và có dự đoán lớp đã học.
- Chưa có metrics, metrics đã tính và dữ liệu của run/profile khác.

Khi đổi run, xóa selection không còn hợp lệ. Khi đổi checkpoint, giữ media để so sánh nhưng cập nhật prediction và ngưỡng. Không giữ nhãn cũ trên màn hình như thể đó là kết quả của checkpoint mới.

### 21.4. Build và phục vụ trên Colab

Chọn `output: 'export'`, tạo frontend tĩnh rồi phục vụ qua FastAPI cùng API. Dùng client components cho fetch, player và trạng thái tương tác. Trường hợp dùng ảnh từ upload, chọn thẻ ảnh thông thường hoặc loader phù hợp với static export. Route API được đăng ký trước static mount để không bị bắt vào fallback HTML.

Kiểm tra đường dẫn tài nguyên dưới proxy notebook, điều hướng trực tiếp từng trang và refresh trang con. Nếu cần base path, cấu hình và build nhất quán. Khi thử local hai cổng, cấu hình API origin theo môi trường phát triển. Bản phục vụ cùng cổng dùng URL tương đối. [Next.js static export](https://nextjs.org/docs/app/guides/static-exports)

**Hoàn thành M5 khi** tải ảnh/video, tạo job, xem lỗi, đổi checkpoint và mở analysis đều dùng dữ liệu backend thật, frontend build thành công và chạy được dưới cách truy cập Colab đã chọn.

## 22. Notebook Colab theo từng cell

### 22.1. Notebook huấn luyện

| Cell | Nội dung cần làm | Đầu ra kiểm tra |
|---|---|---|
| 1 | Chọn profile, run ID, seed, task và lựa chọn lưu | In cấu hình người dùng sẽ chạy. |
| 2 | Kiểm tra GPU, RAM, dung lượng ổ và phiên bản Python/PyTorch | environment.json và tên GPU thực. |
| 3 | Clone repository, checkout commit, cài package | Import package và forward model được. |
| 4 | Mount Drive nếu cần đọc dataset hoặc lưu checkpoint | Các thư mục thực tồn tại. |
| 5 | Kiểm kê split và kiểm tra class/task mapping | Summary thật và split hash. |
| 6 | Chạy math checks và smoke phù hợp | Kết quả pass/fail và artifact smoke. |
| 7 | Tạo/nạp run experiment, chọn task | Parent đúng và dữ liệu mới đúng. |
| 8 | Chạy representation learning | Log, resume checkpoint và model đã chốt. |
| 9 | Chạy adaptation hoặc stats T0 | Stats, ánh xạ và adaptation summary. |
| 10 | Kiểm tra và lưu checkpoint hoàn tất | COMPLETE và hash. |
| 11 | Đánh giá bằng evaluator riêng | Metrics và bảng dự đoán. |
| 12 | Đồng bộ khi được chọn và kiểm tra bản lưu | Xác nhận artifact có thể nạp lại. |

Notebook có thể chạy trọn một task bằng một hàm pipeline, đồng thời cho gọi từng stage khi debug. Nhấn chạy lại cell phải phát hiện task đã hoàn tất và yêu cầu chọn resume/stage phù hợp qua tham số, tránh âm thầm tạo hai lần vận chuyển.

### 22.2. Notebook trình diễn

1. Cài package theo commit tương ứng checkpoint và kiểm tra GPU.
2. Chọn nguồn checkpoint, copy những task sẽ dùng vào ổ local sau khi xác nhận hash.
3. Kiểm tra ảnh chuẩn và warm-up một forward. Tải detector một lần nếu dùng.
4. Kiểm tra video mẫu và danh sách cache phù hợp.
5. Build frontend, khởi động API/worker, gọi health.
6. Với phiên Colab phù hợp, mở iframe. Với chế độ miễn phí không có số dư compute unit, chạy compute từ notebook và dùng giao diện local đọc kết quả như đã mô tả ở mục 6.
7. Mở trang video, chọn hai checkpoint và chạy một clip ngắn trước khi bắt đầu trình bày.
8. Giữ cell chẩn đoán để xem log API/worker và khôi phục job khi cần.

Tài nguyên GPU và thời lượng phiên Colab thay đổi theo loại tài khoản và tình trạng cấp phát. Quy trình demo cần được diễn tập trên chính cách truy cập dự kiến sử dụng. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

### 22.3. Chuỗi lệnh CLI cần triển khai

Các lệnh sau là giao diện đề xuất của package. Sau khi xây `cli.py`, chạy từ repository đã cài. Đường dẫn config chưa có giá trị cuối phải được điền trước khi chạy experiment.

```bash
python -m pip install -e .
python -m wildlife12.cli inspect-data --config configs/smoke.yaml
python -m wildlife12.cli check-math --config configs/smoke.yaml
python -m wildlife12.cli run-task --config configs/smoke.yaml --task 0
python -m wildlife12.cli run-task --config configs/smoke.yaml --task 1
python -m wildlife12.cli evaluate --config configs/smoke.yaml --task 1
python -m wildlife12.cli inspect-checkpoint --config configs/smoke.yaml --task 1
python -m wildlife12.cli predict-image --config configs/demo.yaml --task 1 --image /content/test_image.jpg
python -m wildlife12.cli predict-video --config configs/demo.yaml --tasks 0 1 --video /content/test_clip.mp4
python -m wildlife12.cli serve --config configs/demo.yaml --host 127.0.0.1 --port 8000
```

CLI `run-task` đọc parent từ config/run manifest. Task 0 không cần parent. Task 1–3 phải chỉ rõ được checkpoint cha trong run. `evaluate` và `predict` nạp checkpoint hoàn tất, không khởi chạy optimizer.

## 23. Kiểm tra tính đúng trước khi chạy dài

### 23.1. Kiểm tra công thức và thống kê

| Kiểm tra | Cách dựng trường hợp | Kết quả mong đợi |
|---|---|---|
| Mean/covariance | Tensor nhỏ có giá trị tính tay được | Khớp quy ước ddof đã chọn. |
| Projector affine | Dùng P và b biết trước | mean(z) gần mean(h)@P.T+b. |
| Identity transport | Đặt X_new=X_old, lambda>0 | Phi gần I trong sai số số học. |
| Hệ ridge | Dữ liệu tổng hợp cố định | Residual của phương trình solve nhỏ và nghiệm thỏa objective. |
| Chiều vận chuyển covariance | Sinh z_new=z_old@Phi | Cov(z_new) gần Phi.T@Cov(z_old)@Phi, cùng ddof. |
| Tính đối xứng/PSD | Dùng covariance PSD và Phi bất kỳ | Kết quả đối xứng, trị riêng thấp nhất trong ngưỡng sai số. |
| Bộ phân loại | Đặt ảnh-feature đúng tâm đã chuẩn hóa | Khoảng cách với tâm đó bằng gần 0. |
| Điều chuẩn | Gọi prepare_classifier hai lần | Covariance gốc không bị thay đổi. |
| Class mapping | Class IDs không liên tiếp | Top-k trả đúng ID toàn cục. |

### 23.2. Kiểm tra huấn luyện và giao thức

| Kiểm tra | Điều kiện đạt |
|---|---|
| Overfit minibatch nhỏ | CE giảm rõ khi tối ưu một batch đơn giản; gradient tới backbone/head. |
| Teacher cố định | Tham số và BatchNorm buffers không đổi sau task. |
| Gradient ứng viên | Input nhận gradient hữu hạn, teacher weights không nhận gradient. |
| Lọc ứng viên | Mọi mẫu được nhận có NCM teacher đúng lớp đích. |
| Ảnh cũ | Cố tình chèn train lớp cũ vào T1 bị phát hiện; log lần chạy hợp lệ bằng 0. |
| Cặp features | X_old và X_new có cùng sample_id/thứ tự/crop. |
| Validation/test | Không có batch test trong train/adapt/threshold selection. |
| Task lặp lại | Nạp task hoàn tất không làm thay stats và không chạy transport lại. |
| Checkpoint | Nạp lại cho cùng khoảng cách/nhãn trong sai số đã chọn. |
| Resume | Chạy tiếp cuối epoch giữ optimizer/scheduler và chuỗi epoch đúng. |

### 23.3. Kiểm tra tích hợp và giao diện

- Cùng crop RGB, checkpoint và tiền xử lý cho cùng dự đoán qua CLI, API ảnh và pipeline video.
- Hai checkpoint video dùng cùng timestamp/hộp. Overlay khớp khi thay kích thước cửa sổ, letterbox và toàn màn hình.
- Upload sai định dạng có lỗi dễ hiểu, job lỗi hiển thị mã lỗi và log tham chiếu.
- Nhấn chạy hai lần với cùng request_id trả cùng job.
- Mất mạng khi poll vẫn có thể nối lại job_id. Refresh trang không tự tạo job mới.
- Nạp checkpoint hỏng bị từ chối trước khi đổi model đang dùng.
- Tắt/bật lưu Drive được thử riêng. Mỗi trạng thái hiển thị đúng vị trí lưu.
- Frontend build và kiểm tra kiểu thành công. CPU/GPU không trả NaN hoặc tensor sai shape cho ảnh chuẩn.

Chạy kiểm tra toán bằng synthetic data trước, kiểm tra tích hợp trên smoke, rồi thực hiện nghiệm thu trên run đầy đủ. Khi lỗi ở tầng thấp, sửa và chạy lại các bước phụ thuộc thay vì huấn luyện toàn bộ bốn task ngay.

## 24. Thiết kế và chạy thí nghiệm

### 24.1. Ma trận thí nghiệm tối thiểu

| Run/phép thử | Representation | Stats cũ | Vai trò |
|---|---|---|---|
| Smoke T0–T1 | Số ít nhóm ảnh và 1 epoch | Đủ đường vận chuyển | Xác nhận pipeline. |
| Full T0–T3 | Stage I đã đối chiếu | Real + accepted adversarial, hai ánh xạ | Kết quả chính Wildlife12. |
| Real-only T0–T3 | Cùng Stage I khi điều kiện cho phép | Chỉ quan sát thật | Đo tác động quan sát hướng tâm. |
| No-transport T0–T3 | Dùng chung representation schedule với Full khi độc lập | Stats cũ giữ nguyên theo nhánh riêng | Đo tác động vận chuyển. |
| Fine-tune T0–T3 | CE trên dữ liệu mới, head tích lũy | Head phân loại mở rộng | So độ quên với học tuần tự cơ bản. |
| Video tại T0/T1/T3 | Checkpoint đã chốt | Theo từng phương pháp | Khả năng sử dụng trên clip độc lập. |

Với baseline fine-tune, giữ trọng số đầu ra cũ khi thêm đầu ra mới. CE dùng nhãn toàn cục trong head tích lũy. Baseline này có head khác classifier Gaussian, cần ghi rõ khi diễn giải. Có thể thêm Frozen backbone sau khi ma trận tối thiểu hoàn tất.

### 24.2. Tái dùng representation đúng cách

Stage I trong PDF tách khỏi adaptation. Có thể tái dùng checkpoint representation khi Stage I thực sự không phụ thuộc stats, quan sát hướng tâm hoặc trạng thái nhánh so sánh. Kiểm tra code trước khi tái dùng, đặc biệt cách khởi tạo task tiếp theo, head và teacher. Khi các điều kiện tương đương, dùng chung representation giảm chi phí và giữ phép so sánh adaptation sạch.

Đối với run qua nhiều task, stats mỗi nhánh phải được mang tiếp riêng. Công tắc trong một task dùng stats parent của lần chuyển đó để tạo hai kết quả và không tự đại diện cho cả chuỗi baseline không vận chuyển.

### 24.3. Chọn cấu hình trước khi chấm test

1. Chạy smoke để xác nhận mọi thành phần, không dùng smoke chọn kết luận.
2. Chạy pilot trên train/validation để chọn budget epoch, optimizer và các hệ số. Ghi tiêu chí chọn và các cấu hình thử.
3. Lambda transport chọn từ held-out real pairs train mới như đã mô tả.
4. Cấu hình chung chưa thể chọn trên validation lớp cũ tại task sau theo giao thức này. Giữ cố định từ cấu hình đã xác lập hoặc chọn bằng dữ liệu task hiện tại và báo cách chọn.
5. Khóa ngưỡng unknown từ validation mới trước khi mở tập unknown/test.
6. Chấm test sau khi checkpoint và cấu hình đã chốt. Nếu thay cấu hình sau khi xem test, ghi là vòng phát triển tiếp theo và tránh gọi cùng tập đó là đánh giá chưa dùng.

### 24.4. Báo cáo ảnh

Xuất một hàng cho mỗi run/method/seed/task gồm số lớp, số ảnh test, accuracy tổng, accuracy old/new, thời gian representation, adaptation, evaluation và VRAM. Xuất riêng ma trận A_t,j và bảng per-class accuracy.

Tính A_inc và A_last theo mục 8. Nếu số ảnh các lớp khác nhau, báo thêm macro accuracy, đồng thời giữ định nghĩa accuracy tổng cố định xuyên các phương pháp. Độ quên tính bằng điểm phần trăm, lớp mới nhất không có lịch sử quên được loại khỏi trung bình quên cuối theo công thức đã chọn.

### 24.5. Báo cáo video và unknown

- Với phân loại crop, ghi accuracy raw và sau smoothing trên cùng tập khung đã gán nhãn.
- Với end-to-end, ghi số đối tượng GT, số hộp khớp và số hộp khớp đúng nhãn. Nêu rõ IoU, threshold detector và quy tắc ghép.
- Thời gian tách decode/detect/track/classify/export, đo cold start và sau warm-up. Clip chỉ có lời bình chưa được gán nhãn hình ảnh cần được duyệt trước khi chấm.
- Với unknown, báo AUROC bằng score min-distance khi đủ mẫu, tỷ lệ phát hiện lớp lạ và từ chối nhầm tại ngưỡng đã khóa. Báo riêng old-known/new-known vì một ngưỡng từ validation mới có thể lệch ở lớp cũ.
- Video tài liệu và ảnh web có khác biệt bối cảnh. Báo nguồn clip và lỗi điển hình bên cạnh số liệu.

### 24.6. Nhiều seed và tổng hợp

Bắt đầu seed train 42. Nếu đủ ngân sách, bổ sung các seed train được chọn trước, giữ split seed 42. Tổng hợp trung bình/độ lệch chuẩn theo phương pháp trên cùng số run hoàn tất. Tách run lỗi/chưa đủ task khỏi bảng tổng hợp, giữ nhật ký lý do.

**Hoàn thành M6 khi** có bốn checkpoint phương pháp chính, bộ đối chứng đã chọn, số liệu thực tế, file cấu hình cuối và báo cáo rõ các thành phần chưa chạy.

## 25. Hiệu năng, phục hồi lỗi và vận hành

| Dấu hiệu | Kiểm tra trước | Cách xử lý và chạy lại |
|---|---|---|
| CUDA out of memory khi train | Batch, hai model, graph KD và tensors giữ trong log | Giảm batch, accumulation nếu cần, teacher không giữ graph cho KD. Resume từ checkpoint epoch. |
| OOM ở bước hướng tâm | Số ảnh ứng viên trong batch, K và graph qua vòng lặp | Chia nhỏ ứng viên, detach mỗi bước. Giữ gradient theo input. |
| Train chậm | Đọc file nhỏ từ Drive, decode và augmentation | Stage task hiện tại vào local, đo data time/compute time, điều chỉnh worker. |
| Loss NaN hoặc AC rất lớn | Normalize, LR, scale loss, batch và công thức AC | Kiểm tra từng thành phần, thử FP32 để xác định lỗi, lưu cấu hình thay đổi. |
| Solve/Cholesky lỗi | Covariance không hữu hạn, thiếu mẫu hoặc lambda/gamma không hợp lệ | Kiểm tra stats, sửa dữ liệu/cấu hình; dùng jitter nhỏ có log khi chỉ là suy biến số học. |
| Accuracy giảm đột ngột ở mọi lớp | Mapping ID, projector bias, train/eval, BGR/RGB và normalized features | Chạy ảnh chuẩn, kiểm tra shape/mapping và công thức 15–17. |
| Lớp cũ giảm mạnh | Stats parent, vận chuyển lặp, teacher đổi hoặc cặp ảnh lệch | So sánh stats_before, hash teacher và residual transport. |
| Không có adversarial được nhận | Khoảng cách ban đầu, miền input, K/eta và gradient | Kiểm tra gradient và NCM; ghi 0 hợp lệ, dùng cặp thật để chạy tiếp và báo kết quả. |
| Detector bỏ sót rùa biển | Miền clip khác camera trap, threshold và độ nhỏ đối tượng | Dùng ROI thủ công để đánh giá classifier, báo lỗi detector; thử detector khác trong nhánh ứng dụng riêng. |
| Video không phát/overlay lệch | Codec, timestamp, ratio và bbox convention | Kiểm tra video ngắn chuẩn, tọa độ ảnh gốc và phần letterbox. |
| API timeout | Endpoint đang chạy compute đồng bộ | Đưa vào job, trả job_id ngay, dùng poll. |
| Dashboard mở sai kết quả | Cache key hoặc run/task state cũ | Kiểm tra metadata/hash, xóa selection/cache không khớp. |
| Colab ngắt | Checkpoint epoch, stage và bản lưu đã xác nhận | Mở phiên mới, nạp task hoàn tất hoặc resume hợp lệ. |
| Drive chưa lưu đủ | Hash/kích thước đích, COMPLETE và lỗi copy | Giữ bản local, báo lưu chưa thành công, copy lại khi kết nối ổn rồi xác nhận. |

Trong phiên demo, copy checkpoint đã chọn về local trước khi bắt đầu, warm-up model và detector. Với so sánh nhiều model, có thể suy luận tuần tự trên cùng ROI để giảm VRAM. Đo tốc độ thực tế và hiển thị xử lý theo lô nếu chưa đạt thời gian thực.

## 26. Chuẩn bị buổi demo và checklist nghiệm thu cuối

### 26.1. Trước buổi demo

1. Xác nhận bốn checkpoint, các stats/ánh xạ so sánh và hash đã lưu bền vững.
2. Chuẩn bị clip cũ/mới, clip nhiều con và clip ngoài danh mục, kèm nhãn tham chiếu.
3. Kiểm tra từng chức năng sẽ trình bày trên một phiên Colab mới, gồm cài gói và build frontend.
4. Nạp T0/T1 và warm-up trước. Nếu so sánh T3, kiểm tra cả checkpoint đó và phần metadata.
5. Mở dashboard metrics, xác nhận profile=experiment. Smoke cần có dấu nhận diện riêng.
6. Chạy clip đã chuẩn bị, giữ cache hợp lệ. Chuẩn bị một ảnh hoặc clip mới để thử trực tiếp.
7. Xác nhận nút mở kết quả đã tính trước và nút chạy suy luận trực tiếp có tên rõ ràng.
8. Chuẩn bị đường nạp checkpoint từ máy khi không chọn hoặc không truy cập được Drive.

### 26.2. Kịch bản chính và phần mở rộng

| Đoạn trình diễn | Thao tác | Artifact dùng |
|---|---|---|
| Nhận diện trước học | T0 trên clip có ngựa vằn và sư tử | T0, clip và tùy chọn unknown. |
| Nhìn lại task học mới | Mở nhật ký T1 và bảng lớp được đọc | Logs, data_access và cấu hình. |
| Nhận diện sau học | Chọn T1 trên đúng clip/ROI | T1 và cùng timestamp. |
| Giải thích phương pháp | Bật/tắt bù thống kê ở ảnh lớp cũ | Representation T1, stats trước/sau. |
| Kiểm chứng EFCIL | Mở memory inspector | Stats, byte counts và log train. |
| Kết quả toàn chuỗi | Chọn T3 và so baseline | Metrics bốn task và ma trận quên. |
| Thử đầu vào mới | Upload ảnh/clip chưa dùng | Suy luận trực tiếp và kết quả có model hash. |
| Nếu đủ thời gian | Chuẩn bị task thêm lớp hoặc nạp lại checkpoint | Dữ liệu có nhãn độc lập hoặc checkpoint hoàn tất. |

Khi trình bày nhật ký của task đã chạy trước, ghi đúng nguồn kết quả. Khi thực sự khởi chạy học, UI báo trạng thái huấn luyện và thời gian thực tế. Có thể trình diễn quy trình chuẩn bị task mà không chờ hoàn tất trong khung bảo vệ.

### 26.3. Checklist bàn giao

- [ ] Repository cài được từ môi trường sạch và có commit xác định.
- [ ] Hướng dẫn Colab chạy đủ, notebook sạch output trước commit.
- [ ] Dataset summary thật, split/group/hash đã kiểm tra và lịch lớp đúng.
- [ ] Stage I có nguồn/công thức/cấu hình được ghi lại.
- [ ] Stage II qua kiểm tra ridge identity, moment transport và gradient input.
- [ ] T0–T3 có checkpoint hoàn tất, nạp lại được và class IDs khớp.
- [ ] Learner task mới có số ảnh train lớp cũ thực đọc bằng 0.
- [ ] Gaussian inference dùng covariance gốc, shrinkage/correlation/L2 đúng.
- [ ] Ảnh/video dùng chung pipeline và clip A/B dùng chung ROI.
- [ ] Kết quả đã tính trước và suy luận trực tiếp được ghi rõ.
- [ ] Các baseline dùng cùng split/giao thức và nhánh stats riêng.
- [ ] Metrics, thời gian, bộ nhớ và lỗi video được đo thực tế.
- [ ] Unknown threshold có nguồn hiệu chỉnh và báo lỗi từ chối nhầm.
- [ ] Khôi phục task hoàn tất và resume cuối epoch đã thử.
- [ ] Tắt/bật lưu Drive cho hành vi đúng, có phương án tải checkpoint.
- [ ] API job chịu được retry/mất poll, frontend build thành công.
- [ ] Git không chứa ảnh/dataset/video/bí mật/checkpoint nặng.

## 27. Thứ tự công việc thực hiện hằng ngày

| Bước | Công việc cụ thể | Chỉ chuyển tiếp khi |
|---|---|---|
| 1 | Scaffold repo, package, config và ignore | Import, config và Git sạch dữ liệu. |
| 2 | Manifest, audit, task dataset và transforms | M0 đạt, ảnh hiển thị đúng và giới hạn lớp có kiểm tra. |
| 3 | Representation, stats và Gaussian classifier | M1 đạt bằng tensor tổng hợp. |
| 4 | Đối chiếu Stage I, trainer và T0 smoke | Loss/gradient/log và checkpoint hoạt động. |
| 5 | T0 đầy đủ hoặc pilot để chọn cấu hình | M2 đạt và có nguồn cho cấu hình cuối. |
| 6 | Teacher/student, cặp features, ridge real-only | T1 smoke dùng đúng dữ liệu và covariance cập nhật đúng. |
| 7 | Ứng viên hướng tâm, lọc và transport đầy đủ | M3 đạt và có stats trước/sau. |
| 8 | CLI ảnh, clip ROI, so sánh hai model | M4 đạt trước tích hợp detector/tracker. |
| 9 | API jobs và Next.js các trang chính | M5 đạt với kết quả backend thật. |
| 10 | T2/T3, đối chứng và đánh giá | M6 đạt, đã lưu kết quả bền vững theo lựa chọn. |
| 11 | Detector/tracker và các phần mở rộng mục 5 | Có dữ liệu phân tích thực và nghiệm thu riêng. |
| 12 | Phiên mới, khôi phục, cache và diễn tập | M7 đạt, đủ checklist bàn giao. |

Khi hoàn thành một bước, ghi commit, cấu hình đã dùng, lệnh đã chạy, đường dẫn artifact và những lỗi đã xử lý. Những đầu ra này tạo thành nhật ký thực hiện, đồng thời là cơ sở viết chương thực nghiệm và chuẩn bị câu trả lời khi bảo vệ.
