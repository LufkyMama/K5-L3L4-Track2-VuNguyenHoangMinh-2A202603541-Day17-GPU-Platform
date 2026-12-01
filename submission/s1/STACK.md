# S1 · GPU & Software Stack

## 1. Chuỗi stack của môi trường đo

> **Ghi chú nguồn dữ liệu:** Laptop thực hiện hiện tại không có GPU rời (`results/local.json`), nên phần S1 đang dùng dữ liệu tham chiếu dự phòng từ `fixtures/s1_example.json` (`valid: false`) theo hướng dẫn tại `docs/setup.md`.

- **Môi trường laptop cục bộ (`results/local.json`):**
  `CPU AMD64 (12 luồng, không có GPU CUDA/ROCm)` → `Windows 11 (không có NVIDIA Driver)` → `CUDA Runtime / cuDNN: không có` → `PyTorch: chưa cài trên Python 3.15 local`
- **Chuỗi stack mục tiêu của cấu hình tham chiếu T4 (`fixtures/s1_example.json` / Colab T4 runtime):**
  `NVIDIA Tesla T4 (16 GB GDDR6, kiến trúc Turing, Compute Capability 7.5 / sm_75)` → `NVIDIA GPU Driver (libcuda / CUDA Driver API, ví dụ 535.x+)` → `CUDA Runtime 12.x (libcudart) + cuDNN 8.9.x+` → `PyTorch 2.x (wheel build kèm CUDA 12.x)`

*(Nếu cập nhật `results/env.json` từ phiên chạy Colab GPU thật, thay trực tiếp phiên bản driver, `torch_cuda`, `cudnn` và `torch` tương ứng vào chuỗi trên).*

## 2. Trả lời câu hỏi

### Câu 1: Wheel PyTorch dùng CUDA mới hơn mức driver hỗ trợ thì gặp lỗi gì và ở tầng nào?

- **Tầng xảy ra lỗi:** Lỗi xảy ra tại **ranh giới giao tiếp giữa CUDA Runtime (`libcudart` đi kèm bên trong wheel PyTorch) và NVIDIA Driver (`libcuda.so` / `nvcuda.dll` — CUDA Driver API cài trên hệ điều hành host)** khi PyTorch cố khởi tạo ngữ cảnh CUDA (chẳng hạn lúc gọi `torch.cuda.init()`, `torch.cuda.is_available()`, hoặc `.to("cuda")`).
- **Lỗi cụ thể:** CUDA trả về mã lỗi **`cudaErrorInsufficientDriver` (Error 35)**. Trên PyTorch, `torch.cuda.is_available()` sẽ trả về `False` (kèm `UserWarning`), hoặc nếu gọi trực tiếp hàm CUDA sẽ ném ngoại lệ:
  `RuntimeError: The NVIDIA driver on your system is too old (found version XXXX). Please update your GPU driver...`
  *(Ngoại lệ duy nhất là một số dòng GPU Data Center cài thêm gói `cuda-compat` Forward Compatibility của NVIDIA; còn mặc định CUDA Driver phải có phiên bản hỗ trợ $\ge$ phiên bản CUDA Runtime đóng gói trong wheel).*

### Câu 2: Image chỉ build cho `sm_90` sẽ chạy thế nào trên GPU đã dùng?

- `sm_90` là mã kiến trúc của dòng GPU **NVIDIA Hopper (ví dụ H100)**, có Compute Capability `9.0`.
- Trên GPU mục tiêu của bài lab là **Tesla T4 (`sm_75`, Compute Capability `7.5` < `9.0`)** (hoặc các GPU phổ thông đời Ampere/Ada như A100 `sm_80`, L4 `sm_89`):
  1. **Mã máy SASS (`sm_90`)** không tương thích nhị phân với tập lệnh phần cứng của `sm_75`.
  2. **Mã trung gian PTX (`compute_90`, nếu có nhúng kèm)** chỉ hỗ trợ biên dịch JIT **tương thích tiến** (*forward-compatible*, lên GPU mới hơn `sm_90`) chứ **không tương thích ngược** xuống GPU có compute capability thấp hơn (`7.5 < 9.0`).
  3. **Hậu quả khi chạy:** Container và tiến trình Python vẫn khởi động được, nhưng ngay khi thực thi kernel đầu tiên trên GPU (ví dụ bước `model(x)` hoặc phép toán tensor trên `"cuda"`), chương trình sẽ thất bại với lỗi **`cudaErrorNoKernelImageForDevice`**:
     `RuntimeError: CUDA error: no kernel image is available for execution on the device`
     kèm cảnh báo từ PyTorch rằng thiết bị hiện tại (`sm_75`) không nằm trong danh sách kiến trúc được biên dịch của bản cài đặt (`sm_90`).
