# S2 · Phân tích Kết quả Cụm Worker & Autoscale

## 1. Dự đoán và thực tế (`n_workers = 8`)

Tốc độ đo được tính theo công thức $\text{Speed-up} = \dfrac{t_{\text{sequential}}}{t_{\text{mode}}}$ từ [`results/s2/matrix.json`](../../results/s2/matrix.json) (`w1/sequential = 2.1128 s`, `w2/sequential = 1.9194 s`, `w3/sequential = 6.7377 s`):

- **W1 (`w1_route_cost`)** | `threads` | `1.00×` | `0.96×` (`2.2015 s`) | Khớp sát dự đoán; thấp hơn `1.0×` một chút do tính toán Python thuần giữ GIL nên 8 luồng không chạy song song mà còn tốn chi phí tranh chấp GIL và chuyển ngữ cảnh OS.
- **W1 (`w1_route_cost`)** | `processes` | `5.00×` | `1.72×` (`1.2263 s`) | Lệch lớn so với `5.0×` vì tổng việc W1 chỉ có 16 task (`2.11 s`), trong khi trên Windows cơ chế `spawn` phải khởi động mới 8 tiến trình Python 3.15 và import lại module mất gần `~0.9 s` chi phí cố định (`2.11/8 + 0.96 ≈ 1.22 s`).
- **W1 (`w1_route_cost`)** | `async` | `1.00×` | `0.75×` (`2.8213 s`) | Chậm hơn sequential ~25% vì coroutine không có điểm nhường I/O thực sự vẫn chạy tuần tự trên 1 luồng, cộng thêm chi phí khởi tạo `asyncio` event loop, tạo task và biến động xung nhịp đơn nhân.
- **W2 (`w2_checksum`)** | `threads` | `5.00×` | `6.22×` (`0.3087 s`) | Nhanh hơn dự đoán (`6.22× > 5.0×`) vì `hashlib.sha256` chạy trong C (OpenSSL) nhả hoàn toàn GIL trên suốt 160 khối 1 MB mỗi task, tận dụng rất tốt 12 luồng CPU của máy với chi phí tạo thread gần bằng 0.
- **W2 (`w2_checksum`)** | `processes` | `3.50×` | `2.12×` (`0.9071 s`) | Thấp hơn dự đoán `3.5×` chủ yếu do chi phí `spawn` 8 tiến trình Python trên Windows (~`0.60 s`) lớn gấp đôi chính phần thời gian băm thực sự (~`0.31 s`), cộng thêm áp lực băng thông bộ nhớ giữa 8 tiến trình độc lập.
- **W2 (`w2_checksum`)** | `async` | `1.00×` | `1.24×` (`1.5537 s`) | Vẫn chạy tuần tự trên 1 luồng (không có song song thực sự); chênh lệch nhẹ từ `1.92 s` xuống `1.55 s` đến từ cache dữ liệu `_BLOCK` đã nóng và xung boost CPU cao hơn giữa hai lượt đo ngắn.
- **W3 (`w3_remote_call`)** | `threads` | `7.50×` | `7.96×` (`0.8466 s`) | Gần chạm trần lý thuyết `8.0×` (96 request chia cho 8 luồng = 12 đợt × ~70 ms/request) vì luồng OS nhả GIL và ngủ hoàn toàn trong suốt 60 ms chờ socket phản hồi.
- **W3 (`w3_remote_call`)** | `processes` | `5.00×` | `4.69×` (`1.4366 s`) | Khá sát dự đoán `5.0×`: 8 tiến trình vẫn chồng lấp tốt 12 đợt chờ socket (~`0.84 s`), nhưng bị cộng thêm ~`0.60 s` thời gian `spawn` 8 worker process trên Windows (`0.84 + 0.60 ≈ 1.44 s`).
- **W3 (`w3_remote_call`)** | `async` | `7.80×` | `8.10×` (`0.8317 s`) | Đạt tốc độ cao nhất; nhỉnh hơn `8.0×` một chút vì `sequential` tốn chi phí tạo `socket.create_connection` + bọc `makefile()` đồng bộ cho từng lần gọi (~70.2 ms/lượt), trong khi `asyncio.open_connection` ghép kênh trực tiếp qua selector với `Semaphore(8)` chỉ mất ~69.3 ms mỗi đợt.

---

## 2. Định luật Amdahl trên W1 (`results/s2/scale_w1_processes.json`)

- **Thời gian chạy thực tế của W1 (`processes`) theo số tiến trình $n$:**
  - `n = 1`: **`2.6301 s`** ($S(1) = 1.00\times$, hiệu suất $100\%$)
  - `n = 2`: **`1.8445 s`** ($S(2) = \frac{2.6301}{1.8445} = 1.43\times$, hiệu suất $71\%$)
  - `n = 4`: **`1.3665 s`** ($S(4) = \frac{2.6301}{1.3665} = 1.92\times$, hiệu suất $48\%$)
  - `n = 8`: **`1.2181 s`** ($S(8) = \frac{2.6301}{1.2181} = 2.16\times$, hiệu suất $27\%$)

- **Ước lượng hệ số tuần tự $s$:**
  Theo mô hình Amdahl $S(n) = \dfrac{1}{s + \frac{1 - s}{n}} \iff \dfrac{T(n)}{T(1)} - \dfrac{1}{n} = s\left(1 - \dfrac{1}{n}\right)$:
  - Tính tại $n = 8$: $s = \dfrac{1.2181 / 2.6301 - 0.125}{1 - 0.125} = \dfrac{0.4631 - 0.125}{0.875} \approx \mathbf{0.386}$.
  - Khớp bình phương tối thiểu trên toàn bộ $n \in \{1, 2, 4, 8\}$: **`s ≈ 0.379` (~37.9%)**, tương ứng trần tăng tốc tối đa $\lim_{n \to \infty} S(n) = \dfrac{1}{s} \approx \mathbf{2.64\times}$.

- **Ý nghĩa của $s$:**
  `s ≈ 0.38` biểu diễn **tỷ lệ phần công việc tuần tự không thể chia nhỏ song song** trong tổng thời gian thực thi. Cụ thể ở phép đo ngắn (16 task trên Windows với `spawn`), gần `~1.0 s` trên tổng `2.63 s` là chi phí cố định để hệ điều hành khởi tạo `ProcessPoolExecutor`, nạp lại trình thông dịch Python cho các worker con, import module, tuần tự hóa (`pickle`) hàm/tham số qua pipe IPC và thu gom kết quả — phần này không giảm đi (thậm chí tăng nhẹ) khi tăng thêm số process.

---

## 3. Autoscale: So sánh chính sách `cpu` và `queue`

Số liệu trích xuất từ [`results/s2/autoscale_cpu_sim.json`](../../results/s2/autoscale_cpu_sim.json) và [`results/s2/autoscale_queue_sim.json`](../../results/s2/autoscale_queue_sim.json) trên cùng trace `seed = 1323` (`2,560` task phục vụ):

- **Thời gian khởi động lạnh (`cold_s`) dùng trong lần chạy:** **`20.0 s`** (nạp từ `results/s1.json` / `fixtures/s1_example.json`).

| Chính sách (`policy`) | `p95_wait_s` (giây) | `worker_seconds` (worker-giây) | `late_task_seconds` (giây trễ > 2s) | `scale_changes` | Tổng `cost` (`worker_s + 0.2 × late_s`) |
|---|---:|---:|---:|---:|---:|
| **`cpu`** (tham chiếu kiểu HPA) | **236 s** | **323.0** | 295,858.0 | 0 | **59,494.6** |
| **`queue`** (`policy_queue` tự viết) | **11 s** | **1,000.0** | 10,115.0 | 8 | **3,023.0** |

- **Phân tích nguyên nhân & đánh đổi:**
  1. **Vì sao `cpu` thất bại hoàn toàn (`p95_wait_s = 236 s`):** Công việc của worker là chờ IO nên mức sử dụng CPU của worker đang chạy chỉ quanh `5%–8%` (thấp hơn rất xa ngưỡng mục tiêu `60%` của HPA). Hệ quả là `policy_cpu` không hề scale-out lần nào (`scale_changes = 0`), để 1 worker duy nhất gánh toàn bộ đợt burst khiến hàng đợi dồn ứ tới `236 s` và chịu phạt trễ SLO khổng lồ (`cost = 59,494.6`).
  2. **Đánh đổi của `queue` (`policy_queue`):** Bằng cách ước lượng tốc độ đến $\lambda$ (lọc mượt EWMA) cộng với lượng tồn đọng `waiting / (capacity × DECIDE_EVERY)`, tính cả số worker đang `starting` trong `20.0 s` cold-start để không gọi thừa gấp đôi, và giữ cửa sổ chống hạ vội `hold ≥ cold_s (20 s)`, `policy_queue` chấp nhận trả **nhiều gấp `3.1×` tài nguyên tính toán** (`1,000` so với `323` worker-giây, trong đó có phần worker đứng chờ `20 s` cold-start chưa xử lý việc và phần giữ ấm sau đỉnh tải), đổi lại **kéo `p95_wait_s` giảm `21.5×` (từ `236 s` xuống `11 s`)** và **giảm tổng `cost` tới `19.7×` (từ `59,494.6` xuống `3,023.0`)**.
