# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Vũ Nguyễn Hoàng Minh
- **MSSV:** `2A202603541`
- **Lớp:** K5 · L3/L4 · Track 2
- **Email:** *(cập nhật email LMS của bạn nếu cần)*
- **Link repo bài nộp:** `https://github.com/LufkyMama/K5-L3L4-Track2-VuNguyenHoangMinh-2A202603541-Day17-GPU-Platform`
- **Ngày học Day17 theo lịch lớp:** Day 17 (Track 2 — AI Infrastructure & GPU Platform)
- **Môi trường S1 và laptop S2:**
  - Laptop chạy S2 & S3 ([`results/local.json`](../../results/local.json)): Windows 11 (`AMD64`, 12 logical cores, Python `3.15.0`, `spawn_ok: true`, `io_ok: true`, `suggested_n_workers: 8`, không có GPU rời).
- **Nguồn S1:** **Sử dụng fixture dự phòng** ([`fixtures/s1_example.json`](../../fixtures/s1_example.json) sao chép nguyên bản sang [`results/s1.json`](../../results/s1.json) với `valid: false`, `fixture: true`) theo hướng dẫn tại `docs/setup.md`, do máy cá nhân hiện tại không có GPU NVIDIA và chưa kịp đồng bộ lượt đo trên Colab GPU thật. Phần code tối ưu từng bước trong [`lab/s1/pipeline.py`](../../lab/s1/pipeline.py) vẫn được cài đặt đầy đủ qua cờ `LAB_S1_OPTS`.

---

## 2. Tóm tắt cách làm

- **Lộ trình thực hiện:**
  1. Khai báo MSSV trong [`submission/student.txt`](../../submission/student.txt) (`2A202603541`) và kiểm tra môi trường laptop (`check local`).
  2. Ở **S1**, phân tích các điểm nghẽn cố ý trong `lab/s1/pipeline.py` (PIL resize từng ảnh trên CPU, đồng bộ `loss.item()` mỗi step, batch nhỏ 16, chạy FP32 chưa dùng Tensor Cores) và cài đặt cơ chế bật từng tối ưu một qua biến `LAB_S1_OPTS` (`gpupre`, `noitem`, `batch`, `amp`, `cl`, `workers`), đồng thời phân tích stack phần cứng–phần mềm trong `STACK.md` và `OPTIMISE.md`.
  3. Ở **S2**, ghi và commit dự đoán tốc độ 9 ô cho `n_workers: 8` (`commit 03db1bc`) **trước khi** chạy `s2 matrix`; sửa lỗi `spawn` (`if __name__ == "__main__":` trong `demo_spawn.py`), hàm cấp module tránh lỗi pickle lambda (`executors.py`), `run_async` giới hạn bằng `asyncio.Semaphore(n)`, sửa hai lỗi chia dữ liệu (`shard.py`: dùng full `parcel_id` thay vì mã kho và dùng `hashlib.blake2b` thay cho `hash()` bị salt theo `PYTHONHASHSEED`), và cài đặt `policy_queue` có xét `starting` workers cùng cửa sổ giữ ấm theo `cold_s`.
  4. Ở **S3**, dùng chính số liệu throughput/cold-start của S1 (`2,500 img/s`, `T_cold = 20 s`) và bài học autoscale/concurrency từ S2 để thiết kế hệ thống phân loại ảnh kiện hàng cho 300 trạm của LogiX-VN (`peak_rps = 3,000`, `SLO p95 = 300 ms`) kèm 2 manifest Kubernetes/KEDA.
- **Trạng thái các Checkpoint:**
  - **Đã hoàn thành đầy đủ trên máy thật:** CP3, CP4 (toàn bộ S2: predictions, spawn, matrix 12/12, scale Amdahl, shard `missing=0, duplicates=0, imbalance=1.03×`, autoscale cpu vs queue, `results/s2.json`) và CP5 (toàn bộ S3: `design.yaml`, `DESIGN.md`, 2 manifests đạt `s3 check`).
  - **Giới hạn bằng chứng:** CP1/CP2 phần đo trực tiếp trên GPU thật chưa có file `results/env.json` và `results/s1/bench_*.json` do dùng fixture dự phòng (`valid: false`, điểm script phần S1 = 0 theo rubric).

---

## 3. Kết quả và bằng chứng

### S1 — GPU
- Phân tích tầng phần cứng–driver–CUDA–PyTorch: [`submission/s1/STACK.md`](../../submission/s1/STACK.md)
- Phân tích nút thắt theo từng cờ `LAB_S1_OPTS` và giải thích bước không giúp ích (`workers` sau khi đã bật `gpupre`): [`submission/s1/OPTIMISE.md`](../../submission/s1/OPTIMISE.md)
- Code pipeline đã cài đặt công tắc từng bước: [`lab/s1/pipeline.py`](../../lab/s1/pipeline.py)
- File thông số xuất cho S2/S3 (bản sao nguyên vẹn từ fixture dự phòng, `valid: false`): [`results/s1.json`](../../results/s1.json)

### S2 — Cụm worker
- Dự đoán ban đầu (`n_workers: 8`), lưu và commit tại commit `03db1bc` (`S2: predictions`) trước khi chạy matrix: [`submission/s2/predictions.yaml`](../../submission/s2/predictions.yaml)
- Phân tích đối chiếu 9 ô dự đoán vs thực tế, hệ số Amdahl `s ≈ 0.38` và so sánh autoscale: [`submission/s2/FINDINGS.md`](../../submission/s2/FINDINGS.md)
- Code đã sửa: [`lab/s2/demo_spawn.py`](../../lab/s2/demo_spawn.py), [`lab/s2/executors.py`](../../lab/s2/executors.py), [`lab/s2/shard.py`](../../lab/s2/shard.py), [`lab/s2/policy.py`](../../lab/s2/policy.py)
- Bằng chứng số đo JSON:
  - Kiểm tra laptop: [`results/local.json`](../../results/local.json)
  - Ma trận 12/12 ô: [`results/s2/matrix.json`](../../results/s2/matrix.json)
  - Đường cong scaling W1 (`1, 2, 4, 8` processes): [`results/s2/scale_w1_processes.json`](../../results/s2/scale_w1_processes.json)
  - Chia shard 6,000 kiện hàng (`duplicates=0, missing=0, imbalance=1.03×`): [`results/s2/shard.json`](../../results/s2/shard.json)
  - Mô phỏng autoscale (`seed=1323, cold_s=20.0`): [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json) và [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json)
  - Bản tổng hợp export: [`results/s2.json`](../../results/s2.json)

### S3 — Thiết kế scale
- Ứng dụng lựa chọn: **Hệ thống phân loại ảnh kiện hàng thời gian thực tại 300 trạm phân loại của LogiX-VN** (`peak_rps = 3,000 req/s`, `SLO p95 = 300 ms`).
- Thông số máy kiểm: [`submission/s3/design.yaml`](../../submission/s3/design.yaml)
- Tài liệu trả lời đầy đủ 8 câu hỏi thiết kế (Mục 1 → Mục 8): [`submission/s3/DESIGN.md`](../../submission/s3/DESIGN.md)
- Manifests Kubernetes & KEDA:
  - [`submission/s3/manifests/gpu-classifier.yaml`](../../submission/s3/manifests/gpu-classifier.yaml) (`Deployment` + `PodDisruptionBudget`, `readinessProbe` `/healthz/model`)
  - [`submission/s3/manifests/gpu-classifier-autoscale.yaml`](../../submission/s3/manifests/gpu-classifier-autoscale.yaml) (KEDA `ScaledObject` theo Redis Streams `parcel-crops`)

---

## 4. Quyết định kỹ thuật & Chuẩn bị Vấn đáp

### Quyết định kỹ thuật có số liệu dẫn chứng
- **Quyết định:** Không dùng CPU HPA cho tầng `gpu-classifier` và `route-writer` trong S3, mà đặt Redis Streams đứng trước và dùng **KEDA scale theo `queue_depth`** kết hợp thời gian giữ ấm (`cooldownPeriod = 60 s > T_cold = 20 s`).
- **Số liệu bảo vệ quyết định:** Trong mô phỏng S2 trên trace của chính MSSV (`seed = 1323`, `cold_s = 20.0 s`), worker chờ I/O chỉ dùng ~5–8% CPU nên `policy_cpu` không thực hiện bất kỳ lần mở rộng nào (`scale_changes = 0`), đẩy `p95_wait_s` lên **`236 s`** và `cost = 59,494.6`. Khi chuyển sang `policy_queue` (`commit de39ac1`), dù tiêu tốn nhiều `worker_seconds` hơn (`1,000` so với `323`), độ trễ chờ `p95_wait_s` giảm xuống **`11 s`** và tổng `cost` giảm còn **`3,023.0`** (tốt hơn 19.7 lần).

### Con số chọn để giải thích khi vấn đáp 2 phút
- **Con số:** **`in_flight = 330` (request đồng thời)** và **`headroom cold-start = 60,000` (ảnh)** của tầng `gpu-classifier` trong [`submission/s3/design.yaml`](../../submission/s3/design.yaml).
- **Nguồn gốc & đơn vị:**
  - `in_flight = 330` (đơn vị: *số request/ảnh đang nằm trong tầng xử lý tại một thời điểm trung bình ở đỉnh tải*) được tính từ **Định luật Little**: $L = \lambda_{\text{peak}} \times \text{load\_share} \times W = 3,000\text{ req/s} \times 1.0 \times 0.11\text{ s} = 330\text{ requests}$, trong đó $W = 0.11\text{ s}$ lấy từ `p95_ms = 110 ms` ở `batch = 256` trong `results/s1.json`.
  - `60,000 ảnh` (đơn vị: *số bản tin tồn đọng tối đa trong hàng đợi*) tính từ $\lambda_{\text{peak}} \times T_{\text{cold}} = 3,000\text{ req/s} \times 20\text{ s}$ (`T_cold_s = 20.0 s` từ `results/s1.json`).
- **Thay đổi thế nào khi đầu vào đổi:**
  - Nếu lưu lượng đỉnh $\lambda_{\text{peak}}$ tăng gấp đôi lên `6,000 req/s` (giữ nguyên batch latency $W = 0.11\text{ s}$), số request đang bay $L$ tăng tuyến tính gấp đôi lên `660`, số replica GPU đỉnh tăng từ `ceil(3000/1500) = 2` lên `ceil(6000/1500) = 4`, và bộ đệm Redis cần chịu được `120,000` ảnh trong một chu kỳ cold-start.
  - Nếu bật `torch.compile` ở S1 làm throughput $X$ tăng nhưng đẩy $T_{\text{cold}}$ từ `20 s` lên `50 s`, số replica ở trạng thái ổn định có thể giảm, nhưng lượng hàng đợi dồn khi mất node đột ngột ($\lambda \cdot T_{\text{cold}}$) sẽ phình gấp `2.5×` lên `150,000` ảnh — buộc phải giữ thêm warm replica dự phòng.

---

## 5. Khó khăn và cách xử lý

1. **Khác biệt lớn giữa dự đoán và thực tế của `processes` trên Windows ở W1 và W2:**
   - *Dấu hiệu:* Dự đoán `w1/processes` đạt `5.0×` với 8 worker trên CPU 12 luồng, nhưng đo thực tế chỉ đạt `1.72×` (`2.11 s → 1.23 s`), và `w2/processes` chỉ đạt `2.12×` so với `6.22×` của `threads`.
   - *Nguyên nhân & xử lý:* Trên Windows, `multiprocessing` dùng `spawn` phải khởi tạo lại 8 tiến trình Python 3.15 mới hoàn toàn (~0.6–0.9 s overhead cố định), chiếm tỷ trọng rất lớn khi tổng bài đo chỉ dài ~2 giây (khớp với hệ số tuần tự Amdahl `s ≈ 0.38` đo được từ `scale_w1_processes.json`). Giữ nguyên dự đoán ban đầu đúng quy chế và giải thích rõ cơ chế trong `FINDINGS.md`.
2. **Hai lỗi chia dữ liệu trong `shard.py` dưới chế độ `spawn`:**
   - *Dấu hiệu:* Bản gốc dùng `hash()` tích hợp sẵn của Python (bị ngẫu nhiên hóa `PYTHONHASHSEED` khác nhau giữa các tiến trình `spawn` làm các rank bất đồng gây trùng và sót kiện hàng) và chỉ lấy tiền tố mã kho (ít giá trị phân biệt gây lệch tải nặng).
   - *Cách xử lý:* Đổi sang khóa đầy đủ `parcel_id` và hàm băm xác định `hashlib.blake2b(..., digest_size=8)` → kiểm tra lại bằng `python run.py s2 shard` đạt `processed_once = 6000/6000`, `duplicates = 0`, `missing = 0`, `imbalance = 1.03× ≤ 1.25`.
3. **Giới hạn chưa có GPU vật lý trên laptop:**
   - *Cách xử lý:* Áp dụng đúng quy trình dự phòng tại `docs/setup.md`: sao chép nguyên bản `fixtures/s1_example.json` sang `results/s1.json` (giữ nguyên `valid: false`), không sửa tay bất kỳ trường số đo nào và ghi rõ giới hạn này trong `STACK.md`, `OPTIMISE.md` và báo cáo cá nhân.

---

## 6. Tự đánh giá

- **Đối chiếu Rubric & Lệnh tự kiểm (`status`, `s3 check`, `grade`):**
  - **FROZEN files:** Không có bất kỳ file khóa nào trong `FROZEN.sha256` bị thay đổi.
  - **S1 (CP1–CP2):** Đã hoàn thiện `pipeline.py`, `STACK.md`, `OPTIMISE.md`; do dùng fixture dự phòng (`valid: false`) nên phần điểm script (D) của S1 là `0/25`, phần phân tích (J) có đầy đủ chẩn đoán tầng stack và nút thắt.
  - **S2 (CP3–CP4):** Đạt tối đa toàn bộ tiêu chí kiểm tự động (lưu dự đoán trước matrix, matrix 12/12 ô, `demo_spawn` chạy sạch dưới `spawn`, shard đúng 100% với `imbalance = 1.03×`, `policy_queue` vượt chuẩn chi phí tham chiếu trên các public seeds, có đường cong scaling W1 và `FINDINGS.md` đầy đủ).
  - **S3 (CP5):** Đạt toàn bộ kiểm tra nhất quán của `python run.py s3 check` (sizing, Little's Law, đối chiếu `s1.json`/`s2.json`, chi phí, 3 failure modes, 2 manifest YAML hợp lệ có `readinessProbe`), kèm tài liệu `DESIGN.md` chi tiết.
- **Khai báo sử dụng công cụ AI:**
  - **Công cụ:** Trợ lý AI (Google Antigravity / Codex).
  - **Mục đích sử dụng:** Hỗ trợ giải thích cơ chế lỗi tương thích giữa CUDA Runtime và NVIDIA Driver (`sm_90` vs `sm_75`), rà soát công thức khớp bình phương tối thiểu cho định luật Amdahl cùng công thức sizing Little's Law, và hỗ trợ cấu trúc hóa tài liệu báo cáo từ kết quả chạy thực tế trên máy.
  - **Phần tự kiểm chứng:** Kiểm tra lại toàn bộ phép tính tỷ lệ tăng tốc từ `results/s2/matrix.json`, hệ số `s` từ `results/s2/scale_w1_processes.json`, kiểm chứng chạy thực tế `s2 matrix`, `s2 export`, `s3 check`, `status` và `grade` trên máy cá nhân.

---

## 7. Tài liệu tham khảo

1. Tài liệu nội bộ repo bài lab: `docs/setup.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `RULES.md`, `RUBRIC.md`.
2. NVIDIA Documentation — *CUDA Compatibility & Forward/Backward PTX/SASS Compatibility*: https://docs.nvidia.com/deploy/cuda-compatibility/
3. Python 3 Standard Library Documentation — `multiprocessing` (`spawn` start method), `concurrent.futures`, `asyncio.Semaphore`, `hashlib.blake2b`: https://docs.python.org/3/library/
4. Kubernetes Documentation — *Configure Liveness, Readiness and Startup Probes* & KEDA *Redis Streams Scaler*: https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/ · https://keda.sh/docs/latest/scalers/redis-streams/
