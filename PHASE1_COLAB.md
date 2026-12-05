# Hướng dẫn Phase 1 — chỉ chạy trên Colab

## 1. Đẩy code và mở notebook

Local chỉ dùng editor và Git. Sau mỗi lần sửa:

```powershell
git add <các-file-code-đã-sửa>
git commit -m "feat: update phase1 Colab workbench"
git push origin main
```

Mở https://colab.research.google.com/github/chuong1104/Demo/blob/main/notebooks/04_colab_phase1.ipynb và chọn GPU T4/L4. Notebook 04 là luồng hiện tại; không cần chạy notebook 01–03, FastAPI, Next.js hay Docker.

Nếu repo private: thêm Colab Secret `GH_TOKEN` (quyền Contents: Read-only, chỉ repo này), bật notebook access. Token được truyền tạm qua environment khi git fetch, không được ghi vào URL remote hoặc file notebook. Có thể đặt `GIT_REF` thành commit/tag đã push để tái lập đúng mã nguồn.

## 2. Chạy các cell theo thứ tự

1. Clone/fetch repo vào `/content/Demo`, checkout mã từ GitHub.
2. Cài requirements trong Colab, kiểm tra torch/CUDA, tự chọn preset T4/L4. Không thay cặp torch/torchvision đã ghép sẵn của Colab.
3. Mount Drive (nếu chọn `USE_DRIVE=True`) để lưu `/content/drive/MyDrive/continual_vision_phase1/runs`. CIFAR tải vào `/content/dataset_cache`, không lưu vào Git.
4. Chạy unit tests và build Gradio thật. Lỗi sẽ dừng cell; không tiếp tục demo cho tới khi xử lý lỗi.
5. Chạy GPU smoke: CIFAR thật, hai task nhỏ, 1 epoch/task, predict, transport, evaluate, save/load, cancel. Đây là kiểm tra workflow, không đo chất lượng mô hình. Environment và log lưu dưới thư mục `qa` bên cạnh `runs`.
6. Mở Gradio với Secret `DEMO_USER` và `DEMO_PASSWORD`; thiếu thì nhập username và password qua prompt ẩn. Link share chỉ tồn tại khi runtime hoạt động.

Không dùng keepalive hoặc công cụ giả lập tương tác để kéo dài runtime. Colab không bảo đảm GPU hay thời lượng phiên. Chưa có kết quả QA T4/L4 từ phiên phát triển; chỉ đánh dấu đạt sau khi cell kiểm thử chạy thành công và lưu log.

## 3. Demo Quick 4 task

**1. Bắt đầu** → giữ **Demo có sẵn** → **Tạo phiên học**. Sang **2. Học thêm** và bấm **Bắt đầu học lượt này**. Task 1 học bottle/bowl/can/cup/plate; các task tiếp theo đúng danh sách đặc tả. Epoch và siêu tham số xem YAML/config trong Dashboard. Không sửa config theo test accuracy.

**3. Thử nhận dạng**: chọn tên lớp rồi **Lấy một ảnh mẫu**, hoặc upload ảnh, sau đó bấm **Nhận dạng ảnh**. Predict luôn dùng mọi lớp đã học. Ảnh unseen vẫn bị ép vào một lớp đã học; không có Unknown. Output có top-k distance, model version, candidate IDs và latency. Giữ cùng ảnh, đổi checkpoint task để so trước/sau.

Sau task 2 mở Evaluation, Feature Lab, Adversarial Lab, Compare. Các bank dùng cùng model Stage I để so riêng ảnh hưởng Stage II; mỗi method giữ bank riêng qua chuỗi task. Forgetting là pp và có thể âm; task 1 là N/A.

Feature Lab mặc định vẽ tối đa 5 lớp trên một PCA basis duy nhất fit từ test reference sau commit. Ellipse 95% giả định Gaussian 2D. Chọn Class ID để xem raw covariance/eigenvalues. Test reference chỉ để phân tích, không quay vào learner.

**4. Kết quả → Tải báo cáo kết quả** để lấy ZIP gồm metrics/per_class/epochs/transport/adversarial CSV, JSON, report và biểu đồ HTML có thể mở độc lập. Không chứa ảnh train hay adversarial.

## 4. Sandbox: thêm lớp và ảnh

Tạo run `sandbox` riêng. Chọn các CIFAR class mới và Save Draft; hoặc Create Custom Class để lấy ID từ 100 trở lên. Nhập đúng ID trong ô upload, chọn ảnh có nhãn và bấm xác nhận nhãn. ID phải thuộc draft, chưa learned. Dùng Validate để xem số mẫu/split và cảnh báo covariance. Một task cần ít nhất 2 lớp mới.

Ảnh hợp lệ được chuyển RGB/32×32; kiểm tra 10 MiB và 500 file/lần, chống trùng theo pixel/hash. Đối với ảnh custom cần ít nhất 25 ảnh hợp lệ để có 20 train + 5 val; nên dùng 100–300 ảnh đa dạng và tách nguồn/phiên chụp trước upload. Giao diện không tự suy nhãn từ tên file. Không nhận ZIP.

Draft được lưu với ảnh upload chưa commit để phục hồi khi runtime ngắt. Sau commit xóa các ảnh draft này; checkpoint chỉ lưu model và thống kê. Gallery/cache ingress do app quản lý cũng không giữ ảnh adversarial. Muốn retry khi hủy/lỗi, giữ nguyên draft; thay dữ liệu của job đã có epoch checkpoint sẽ bị từ chối để tránh resume nhầm.

Custom classes chưa có test độc lập không có accuracy: N/A; metric CIFAR có coverage riêng. Không lấy validation làm test. Chưa có luồng cung cấp custom test trong bản này.

## 5. Resume, retry và CLI (cũng chỉ trong Colab)

Sau reconnect, chạy lại notebook với cùng config/hyperparameters; mở **1. Bắt đầu → Tiếp tục phiên đã lưu trên Drive**, chọn phiên rồi **Mở phiên và tiếp tục**. Nhấn **Bắt đầu học lượt này** ở bước 2 để tiếp tục epoch boundary đã lưu. AMP scaler/optimizer/scheduler được phục hồi; thứ tự dữ liệu và augmentation được seed theo epoch. Đổi GPU có thể làm thay đổi sai số số học; batch size mới có thể thay trajectory. Runtime thực tế ghi theo task.

**Yêu cầu dừng** đánh dấu Event; learner dừng tại batch/stage an toàn, giữ nguyên version đã commit. Nếu evaluation lỗi sau commit, model mới vẫn giữ được; bấm **Đánh giá lại mô hình hiện tại** ở bước 4. Muốn đổi draft/hyperparameters của job dở, tạo run mới thay vì sửa checkpoint nội bộ.

Dừng cell UI trước khi chạy CLI; không mở hai writer vào cùng run trên hai runtime:

```python
# Các lệnh này chỉ chạy ở cell Colab.
!python scripts/train.py --config /content/phase1_runtime.yaml --mode quick
!python scripts/train.py --config /content/phase1_runtime.yaml --run-id RUN_ID
!python scripts/evaluate.py --config /content/phase1_runtime.yaml --run-id RUN_ID --task 2
!python scripts/train.py --config /content/phase1_runtime.yaml --mode benchmark --benchmark-tasks 10
```

Benchmark 100 lớp hiện vẫn thử nghiệm: chưa đối chiếu đầy đủ class order/split/Stage I AdaGauss. Không gắn nhãn paper reproduction hoặc cam kết accuracy. P1 AdaGauss adapter/sampling và fine-tuning baseline chưa tích hợp.

## 6. Checkpoint và tài nguyên

`runs/<id>/manifest.json` chứa config/hash, git commit, version package/GPU, class registry, plan và latest. `checkpoints/task_NNN` có weights, Gaussian tensors, details và checksum. Candidate model không thay model phục vụ cho tới khi bank finite/PSD và file đã copy/verify. Assembly trên Colab ephemeral disk; copy/verify vào Drive rồi mới xuất bản latest. File checkpoint đã commit không bị ghi đè.

`pending/task_NNN/epoch.pt` chỉ chứa model/head/distiller/optimizer/scaler/scheduler/history, không có ảnh. `draft_uploads.npz` chỉ tồn tại cho draft chưa commit. Test artifacts nằm riêng ở `evaluator_artifacts`; không lưu test embeddings vào learner bank. Gaussian stats FP32 là 18.688 bytes/lớp/method; ba phương pháp giữ ba bank độc lập. Tổng GPU memory còn gồm model, teacher và activations.

Nếu OOM: dừng job, reconnect hoặc dùng T4 preset/batch nhỏ hơn rồi mở run cũ. Không tự ý thay hyperparameters để so benchmark; ghi rõ thay đổi tài nguyên. Không load checkpoint không tin cậy; checksum chỉ kiểm tra toàn vẹn, không xác thực nguồn.

## 7. Phạm vi nghiệm thu

Đã viết code và test cases; chưa chạy bất kỳ Python/test/train hay cài dependency ở local. Các cell notebook là nơi thực hiện QA. Chưa xác nhận chạy thành công T4 hoặc L4. Chưa có kết quả accuracy thực nghiệm để báo cáo.

Nguồn thuật toán triển khai: đặc tả Phase 1 và lõi hiện có của repo. Stage I chưa được xác minh trọn vẹn với AdaGauss chính thức; mọi run ghi experimental. Phiên bản dependency quan sát từ Colab được lưu, nhưng requirements hiện là khoảng phiên bản, chưa phải lock đã test trên cả hai GPU.
