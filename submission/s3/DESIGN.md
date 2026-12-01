# S3 · Thiết kế Scale Hệ thống Phân loại Kiện hàng LogiX-VN

> Mọi thông số trong tài liệu này khớp trực tiếp với [`submission/s3/design.yaml`](design.yaml), kết quả S2 thực tế tại [`results/s2.json`](../../results/s2.json) và thông số S1 tham chiếu tại [`results/s1.json`](../../results/s1.json) (`fixtures/s1_example.json`).

---

## 1. Ứng dụng và tải

- **Ai dùng & bài toán:** Hệ thống tự động hóa tại **300 trạm phân loại (sorting stations)** của **LogiX-VN**. Mỗi băng chuyền có camera chụp ảnh kiện hàng đã cắt sẵn kích thước `32×32` (`uint8` RGB) và gửi về cụm xử lý để nhận nhãn tuyến đường (10 lớp từ model ResNet-18 ở Phần 1), sau đó ghi lệnh điều hướng xuống bộ gạt băng chuyền.
- **Các bước của 1 request:**
  1. `ingest-preprocess`: Nhận khung ảnh từ trạm, xác thực gói tin/checksum, giải mã và đóng gói vào Redis Streams (`parcel-crops`).
  2. `gpu-classifier`: Worker GPU gom micro-batch (tối đa `batch = 256`), đưa `uint8` lên GPU resize `64×64` + chạy ResNet-18 suy luận trả nhãn phân tuyến.
  3. `route-writer`: Ghi quyết định phân luồng vào cơ sở dữ liệu trạm/PLC qua kết nối mạng nội bộ và xác nhận hoàn tất.
- **Đặc tả tải & lý do giả định:**
  - **Lưu lượng đỉnh ($\lambda_{\text{peak}}$):** **`3,000 req/s`** (gấp 100× quy mô thử nghiệm 3 trạm ban đầu: `300 trạm × ~10 kiện/giây` vào ca cao điểm phân loại buổi tối 18:00–22:00).
  - **Tỷ lệ Peak / Trung bình (`peak_to_avg`):** **`3×`** ($\lambda_{\text{avg}} = 1,000\text{ req/s}$, do ca đêm và giữa trưa băng chuyền chạy thưa tải).
  - **SLO độ trễ (`slo_p95_ms`):** **`p95 ≤ 300 ms`**. Với vận tốc băng chuyền chuẩn ~1.5 m/s và khoảng cách từ camera tới cần gạt phân luồng là 0.5 m, hệ thống phần mềm phải trả kết quả trong vòng `300 ms` để cơ cấu cơ khí kịp gạt đúng máng. Tổng độ trễ xử lý qua 3 tầng là `20 + 110 + 60 = 190 ms`, chừa `110 ms` dự phòng cho mạng và hàng đợi.

---

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

| Tầng | Bản chất nút thắt | Bằng chứng định lượng từ Phần 1 (S1) và Phần 2 (S2) |
|---|---|---|
| `ingest-preprocess` | **CPU-bound** (kết hợp C-extension & logic Python) | Từ **S2**: logic Python thuần giữ GIL (`w1_route_cost`) không tăng tốc bằng threads, còn chạy `processes` trên laptop 12 luồng chỉ tăng tốc giới hạn (`2.16×` ở `n=8`, từ `2.63s` xuống `1.22s` trong `scale_w1_processes.json`) do chi phí IPC/tuần tự hóa; trong khi tác vụ băm C nhả GIL (`w2_checksum`) tận dụng đa luồng tốt hơn. Do đó tầng này dùng nhiều pod stateless độc lập (`X = 400 req/s/replica`) thay vì nhồi quá nhiều worker vào một pod. |
| `gpu-classifier` | **GPU-bound** (Compute & VRAM bandwidth) | Từ **S1 (`results/s1.json` — fixture T4)**: khi gom `batch = 256`, một GPU Tesla T4 đạt thông lượng **`X_gpu_img_s = 2,500 img/s`**, độ trễ **`p50 = 95 ms`, `p95 = 110 ms`**, nhưng thời gian khởi động lạnh nạp model + warmup mất **`T_cold_s = 20.0 s`**. |
| `route-writer` | **IO-bound** (Chờ socket DB / PLC trạm) | Từ **S2 (`w3_remote_call`, độ trễ 60 ms)**: thời gian chủ yếu là chờ mạng nên `async` và `threads` chồng lấp rất hiệu quả nhiều kết nối đồng thời trên ít CPU. Hơn nữa, mô phỏng autoscale ở **S2 (`seed = 1323, cold_s = 20s`)** chứng minh worker chờ IO có CPU rất thấp (~5–8%): scale theo `cpu` hoàn toàn tê liệt (`p95_wait_s = 236 s`, `scale_changes = 0`), trong khi scale theo hàng đợi `queue` kéo **`p95_wait_s` xuống `11 s`** và giảm `cost` từ **`59,494.6` xuống `3,023.0`** (~19.7 lần). |

---

## 3. Sizing (`λ_peak = 3,000 req/s`)

Áp dụng công thức nhất quán với `lab/s3/check.py` và `design.yaml`:
- Số bản sao ở đỉnh: $\text{replicas\_peak} = \left\lceil \dfrac{\lambda \times \text{share}}{X \times \rho} \right\rceil$
- Số request đang xử lý đồng thời theo Luật Little: $L = \lambda \times \text{share} \times W$
- Lượng request dồn lại trong 1 chu kỳ khởi động lạnh: $\text{Headroom}_{\text{cold}} = \lambda \times \text{share} \times T_{\text{cold}}$

| Tầng (`tiers`) | `share` | $\lambda_{\text{tầng}}$ (req/s) | $X$ mỗi replica (req/s) | $\rho$ mục tiêu | `replicas_min` | `replicas_peak` $\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \rceil$ | $W$ (`latency_s`) | $L = \lambda W$ (`in_flight`) | $T_{\text{cold}}$ (s) | $\lambda \cdot T_{\text{cold}}$ (req) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ingest-preprocess` | 1.0 | 3,000 | 400 | 0.70 | 2 | **11** ($\lceil 3000 / 280 \rceil$) | 0.02 s | **60** | 5 s | **15,000** |
| `gpu-classifier` | 1.0 | 3,000 | 2,500 | 0.60 | 1 | **2** ($\lceil 3000 / 1500 \rceil$) | 0.11 s | **330** | 20 s | **60,000** |
| `route-writer` | 1.0 | 3,000 | 1,000 | 0.70 | 1 | **5** ($\lceil 3000 / 700 \rceil$) | 0.06 s | **180** | 3 s | **9,000** |

- **Giải thích chọn $\rho = 0.60$ cho tầng GPU:** Tầng GPU có $T_{\text{cold}} = 20\text{ s}$ dài nhất (nếu trễ 20 s ở đỉnh sẽ dồn tới **60,000 ảnh** trong Redis Streams, tốn `60,000 × 3 KB ≈ 180 MB` RAM). Đặt $\rho = 0.60$ tạo biên dự trữ 40% công suất (`2 × 2,500 = 5,000 img/s` so với tải đỉnh `3,000 img/s`) để hấp thụ dao động ngắn hạn và rút nhanh backlog ngay khi replica thứ 2 vừa Ready.

---

## 4. Kiến trúc và tín hiệu Scale

```mermaid
flowchart LR
  S["300 Trạm phân loại<br/>(Camera 32x32, Peak 3,000 req/s)"] -->|HTTP/gRPC| ING["Tầng 1: ingest-preprocess<br/>(Deployment · CPU-bound · 2..11 pods)"]
  ING -->|Push crop| Q1[("Redis Streams: parcel-crops<br/>Buffer hấp thụ λ·T_cold = 60k msg")]
  Q1 -->|Micro-batch ≤ 256| GPU["Tầng 2: gpu-classifier<br/>(InferenceService/Deployment · T4 GPU · 1..4 pods)"]
  GPU -->|Push class ID| Q2[("Redis Streams: route-decisions<br/>Buffer hấp thụ 9k msg")]
  Q2 -->|Async socket write| RW["Tầng 3: route-writer<br/>(Deployment · IO-bound · 1..5 pods)"]
  RW -->|TCP 60ms| PLC["PLC Băng chuyền & DB Trạm"]

  HPA1["HPA: CPU utilization (70%)"] -.scale.-> ING
  KEDA1["KEDA: queue_depth (pendingEntriesCount=1500)"] -.scale.-> GPU
  KEDA2["KEDA: queue_depth"] -.scale.-> RW
```

- **Tại sao tầng 1 dùng `cpu`, nhưng tầng 2 và tầng 3 bắt buộc dùng `queue_depth`?**
  - `ingest-preprocess` làm việc thuần CPU đồng bộ theo từng gói tin đến, nên mức sử dụng CPU tỷ lệ thuận trực tiếp với lưu lượng.
  - Ngược lại, `gpu-classifier` (chờ gom batch / chờ kernel GPU) và `route-writer` (chờ socket IO 60 ms) đều có **CPU host thấp ngay cả khi hàng đợi đang phình to**. Thực nghiệm S2 đã chỉ ra HPA theo `cpu` giữ nguyên 1 worker (`p95_wait_s = 236 s`), còn KEDA theo `queue_depth` (`pendingEntriesCount = 1500`, tương đương ~1 giây tải hiệu dụng của 1 GPU ở $\rho=0.6$) kích hoạt mở rộng ngay khi hàng đợi chớm dồn.

---

## 5. Chiến lược GPU và Quota đa nhóm

- **Loại và số lượng GPU:** Chọn **NVIDIA Tesla T4 (16 GB)** — **1 GPU nguyên (`per_replica: 1`) ở chế độ `dedicated`** cho mỗi pod `gpu-classifier` (duy trì tối thiểu **1 GPU**, cao điểm **2 GPU**, trần autoscale **4 GPU**).
- **Lý do chọn `dedicated` thay vì Time-slicing / MPS / MIG:**
  1. T4 kiến trúc Turing **không hỗ trợ phần cứng MIG** (chỉ có từ A100/H100).
  2. ResNet-18 chạy batch 256 ở `3,000 img/s` đã khai thác ~60% năng lực tính toán FP16 của từng thẻ T4; nếu bật **Time-slicing** hoặc **MPS** cho nhiều workload dùng chung, hiện tượng chuyển ngữ cảnh CUDA và tranh chấp băng thông bộ nhớ sẽ đẩy đuôi độ trễ `p95` vượt ngưỡng cứng `300 ms` của băng chuyền.
- **Quản lý Quota khi dùng chung cụm giữa nhiều team (Kueue / ResourceQuota):**
  - Tách namespace `logix-prod` với `ResourceQuota` cứng đảm bảo tối thiểu 2–4 T4 cùng `PriorityClass: system-cluster-critical` (không bị thu hồi).
  - Các nhóm R&D huấn luyện thử nghiệm nộp `Job` qua **Kueue `ClusterQueue`**: được phép mượn (`borrow`) phần GPU nhàn rỗi vào ban đêm khi `gpu-classifier` hạ về `replicas_min = 1`, nhưng sẽ bị **preempt** tự động trả lại GPU trong vài giây ngay khi KEDA yêu cầu scale-out cho ca tối.

---

## 6. Manifest Kubernetes (`submission/s3/manifests/`)

Thiết kế đi kèm 2 file YAML hợp lệ và đã kiểm chứng bằng `python run.py s3 check`:
1. [`manifests/gpu-classifier.yaml`](manifests/gpu-classifier.yaml): Định nghĩa `Deployment` cho `gpu-classifier` (`nvidia.com/gpu: 1` số nguyên, `INFER_BATCH=256`, `nodeSelector` T4) và `PodDisruptionBudget` (`minAvailable: 1`).
2. [`manifests/gpu-classifier-autoscale.yaml`](manifests/gpu-classifier-autoscale.yaml): Định nghĩa KEDA `ScaledObject` đọc độ dài hàng đợi từ Redis Streams `parcel-crops` (`pendingEntriesCount: "1500"`, `minReplicaCount: 1`, `maxReplicaCount: 4`, `cooldownPeriod: 60` giây lớn hơn `3 × T_cold` để chống đập nhả replica).

- **Cơ chế `readinessProbe` biết model thực sự sẵn sàng như thế nào?**
  - Container Python vừa mở cổng HTTP `8080` chưa thể phục vụ ngay vì còn mất `T_cold = 20 s` để nạp trọng số ResNet-18 vào VRAM, khởi tạo CUDA context/cuDNN workspace và biên dịch/chạy thử batch đầu tiên.
  - Trong [`gpu-classifier.yaml`](manifests/gpu-classifier.yaml), `startupProbe` (`periodSeconds: 2, failureThreshold: 30` → cho phép tối đa 60 s khởi động) và `readinessProbe` cùng gọi `GET /healthz/model`. Endpoint này chỉ chuyển cờ trả `200 OK` **sau khi server đã nạp xong state_dict lên GPU và thực thi thành công 1 warm-up batch giả lập (`infer_step`)**. Nhờ vậy, pod đang trong 20 s cold-start không bị đưa vào danh sách nhận việc trước hạn, còn `livenessProbe` tách riêng tại `/healthz/live` để tránh Kubernetes giết nhầm pod khi đang nạp model.

---

## 7. Khi hệ thống hỏng (Failure Modes đặc thù)

| Sự cố cụ thể của LogiX-VN | Metric phát hiện (`detect`) | Phản ứng tự động & vận hành (`respond`) |
|---|---|---|
| **1. Một kho phân loại mất mạng cục bộ rồi kết nối lại, xả bù hàng chục nghìn ảnh đệm cùng lúc** làm phình hàng đợi | `queue_depth > λ × T_cold` (> 60,000 ảnh) liên tiếp trong 2 chu kỳ quyết định; `p95_wait_s > 300 ms` | KEDA kích hoạt scale-out sớm lên tối đa 4 GPU; tách luồng ảnh xả bù (replay) sang stream ưu tiên thấp hơn để ảnh trực tiếp trên băng chuyền đang chạy vẫn giữ được SLO ≤ 300 ms. |
| **2. Camera tại một trạm cập nhật firmware mới gửi sai kích thước crop hoặc đảo kênh màu BGR/RGB**, không gây crash nhưng phân tuyến sai âm thầm | Độ lệch phân phối lớp dự đoán theo từng trạm `PSI > 0.2` và tỷ lệ dự đoán độ tự tin thấp (`max_prob < 0.6`) tăng gấp đôi | Tự động gắn cờ chuyển kiện hàng của riêng trạm đó về làn phân loại thủ công (manual sort lane), ghim lại cấu hình tiền xử lý cũ cho firmware trạm đó và cảnh báo kỹ thuật hiện trường. |
| **3. Node GPU gặp lỗi OOM hoặc bị thu hồi đúng giờ cao điểm**, làm mất 1 trong 2 replica trong suốt `T_cold = 20 s` | `kube_deployment_status_replicas_ready < desired`, `readinessProbe` báo lỗi và tuổi tin nhắn đầu hàng đợi (`queue_oldest_age_s`) tăng nhanh | Giữ `PodDisruptionBudget` (`minAvailable: 1`), đặt lịch pre-scale giữ tối thiểu 2 replica nóng trước khung giờ cao điểm buổi tối (scheduled scaling) để 1 replica còn lại (`2,500 img/s`) cộng với ngưỡng tối đa 4 pod hấp thụ tải trong 20 s khôi phục. |

---

## 8. Chi phí và phương án rẻ hơn

- **Đơn giá tham chiếu:** `$0.35 / GPU-giờ` (giá cloud on-demand/committed phổ biến cho 1× NVIDIA T4).
- **Tổng GPU-giờ / ngày:**
  - **Mức tối thiểu (`replicas_min = 1` duy trì 24h):** `1 × 24 = 24 GPU-giờ/ngày` (`$8.40 / ngày`).
  - **Mức đỉnh quy đổi (`replicas_peak = 2` chạy 24h):** `2 × 24 = 48 GPU-giờ/ngày` (`$16.80 / ngày`). *(Thực tế vận hành theo chu kỳ ngày đêm trung bình ~40 GPU-giờ/ngày ≈ `$14.00 / ngày`).*
- **Chi phí trên 1,000 request (`usd_per_1k_requests`):**
  - Với lưu lượng trung bình cả ngày $\lambda_{\text{avg}} = 1,000\text{ req/s} \Rightarrow 1,000 \times 86,400 = 86,400,000\text{ req/ngày}$ (`86,400` nghìn request/ngày) và mức tiêu thụ thực tế ~`40 GPU-giờ/ngày` (`$14.00/ngày`):
    $$\text{Cost per 1k requests} = \frac{40 \times \$0.35}{86,400} \approx \mathbf{\$0.00016\text{ / 1,000 requests}}$$
- **Một phương án rẻ hơn & cái giá phải trả (Đánh đổi):**
  - **Phương án:** Chuyển replica thứ 2 (và các replica burst) sang **Spot / Preemptible T4 GPU** (~`$0.11/GPU-giờ`, rẻ hơn ~68%) kết hợp xuất model sang **ONNX Runtime / TensorRT INT8** để nâng throughput mỗi T4 lên ~`4,500 img/s` (nhờ đó cả giờ cao điểm chỉ cần 1 T4 chính + 1 Spot dự phòng ngắn hạn, giảm chi phí xuống còn ~`$0.00008 / 1,000 requests`).
  - **Đánh đổi:** Spot GPU có thể bị cloud thu hồi báo trước chỉ 30–120 giây (tăng rủi ro chạm ngưỡng `T_cold = 20 s` nếu không kịp spin-up node thay thế), còn lượng tử hóa INT8 đòi hỏi bộ dữ liệu hiệu chuẩn (calibration set) định kỳ mỗi khi thêm mẫu bao bì kiện hàng mới để không làm tụt độ chính xác phân tuyến.
