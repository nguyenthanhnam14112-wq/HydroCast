# HydroCast

**Đo Vận tốc Mặt sông Không tiếp xúc chi phí thấp (LSPIV + 533 KB FP32 ONNX) & Ứng dụng Phân tích Vi môi trường Thủy lực (PHABSIM)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-HydroNet%20v7-EE4C2C.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20533%20KB%20FP32-005CED.svg)](https://onnxruntime.ai/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Flutter](https://img.shields.io/badge/Mobile-Flutter%20App-02569B.svg)](https://flutter.dev/)

[English](README.md) · [Tiếng Việt](README_VI.md)

**HydroCast (v7.1)** kết hợp **Thị giác máy tính cổ điển (DIS + khử chói SSIMS-Flow 2026 + bước nhảy thích nghi theo nhất quán Thuận–Nghịch)**, **Hiệu chuẩn phối cảnh chính xác bằng ma trận chiếu `K` / 3D-DLT**, **Deep Learning tiền huấn luyện (`NeuFlow v2` + `eWaSR-Lite` + tách nước góc nhìn thẳng đứng)**, và mạng **Residual Flow Refiner 4 kênh cho thiết bị biên (`HydroNet v7`, `127.491` tham số / `532,8 KB` FP32 ONNX, `0` nút BatchNorm sau gộp, huấn luyện theo hàm mất mát `A_EPE_Static` thắng ablation)** để chuyển video mặt sông thành trường vận tốc 2D ($\text{m/s}$), vùng nước quẩn *Eddy*, đường phân dòng *Current Seam* và bản đồ **PHABSIM HSI** thang tuyệt đối `0–100`.

---

## Kết quả chính đã kiểm chứng (v7.1 — Báo cáo trung thực theo script thực nghiệm)

- **Kiến trúc `HydroNet v7` (`core/hydrocast/hydronet_v7.py`, `edge_model/hydronet_v7.onnx`):**
  - Đầu vào 4 kênh gọn nhẹ `[u, v, g0, g1]` tự mở rộng bên trong đồ thị ONNX thành 10 kênh vật lý (warp song tuyến động không phụ thuộc kích thước + Sobel + biến đổi sóng con 2D Haar DWT bất biến chiếu sáng), dùng `BN+ReLU6` hiệu chuẩn đẳng hướng D4 (8 phép đối xứng) giúp gộp về **`0` nút BatchNorm**, sai khác số học PyTorch↔ONNX tối đa **`4,8e-7`** trên 3 kích thước động (`160×256`, `272×480`, `320×480`).
  - Huấn luyện **40 epochs trên RTX 4060 GPU** với hàm mất mát `A_EPE_Static` thắng ablation và tách camera tuyệt đối không rò rỉ (`460` mẫu Train / `78` mẫu Val: Bodart `01, 02, 05, 06` train, `03, 04` val, `07, 08` giữ kín; `200` mẫu giả lập không phân kỳ có bờ tĩnh; `40` mẫu sông thật `geul_hommerich_ortho` & `ngwerere_20191103`; loại hoàn toàn `bodart_article_cases`, `geul_control.mp4` và `Bandini`).
- **Đánh giá Exact-`K` trên Bodart `07+08` (`8.474` điểm chuẩn, `32` khối không gian `2m×2m`, cùng `max_pairs=12`):**
  - `dis_medium`: EPE = **`0,2156 m/s`** *(95% block CI: 0,1833–0,2534)*, MAPE = `11,61%`, rò rỉ bờ tĩnh = `0,2293 px`.
  - **`DIS-Med + HydroNet v7 FP32` (`532,8 KB`)**: EPE = **`0,2163 m/s`** *(95% block CI: 0,1860–0,2504; hiệu ghép cặp với `dis_medium` là `+0,0007 m/s`, CI `-0,0297..+0,0302` — ngang ngửa `dis_medium` và nhỉnh hơn `neuflow_v2` `40,2 MB` ở `0,2179 m/s`)*, **MAPE tốc độ thấp nhất `11,25%`** *(vượt cả `dis_medium` `11,61%` và `neuflow_v2` `12,79%`)*, **rò rỉ bờ tĩnh thấp nhất `0,1517 px`** *(giảm `-33,8%` so với `dis_medium`)* với kích thước nhỏ hơn **77×** `neuflow_v2`.
- **Kiểm chứng Xoay + Nắng chói (giả lập không phân kỳ, bỏ hoàn toàn đường vệt mã hóa vận tốc):**
  - **Rotated 90° Glare:** `dis_medium` `0,0666 m/s` (`4,56%` MAPE) → **`HydroNet v7` `0,0496 m/s` (`3,28%` MAPE, giảm `-25,6%` MAE)**.
  - **Rotated 180° Glare:** `dis_medium` `0,0676 m/s` (`4,61%` MAPE) → **`HydroNet v7` `0,0494 m/s` (`2,90%` MAPE, giảm `-26,8%` MAE)**.
- **Ablation 3 hạt giống có kiểm soát (`results/pinn_ablation_controlled.json`, seeds `[42, 137, 2026]`, 20 epochs):**
  - Áp đặt phạt phân kỳ 2D trên ảnh góc nghiêng (`C_+Div2D`, `λ_div=0,02`) **làm xấu EPE** (`0,3039 → 0,3551 m/s`) vì dòng chiếu phối cảnh không bảo toàn phân kỳ 2D → xác nhận thực nghiệm việc đặt `λ_div=0,0` ở bản v7.
  - `BN+ReLU6` cho phương sai giữa các hạt giống thấp hơn **6×** so với `GN+SiLU` (`±0,0199` vs `±0,1249 m/s`) và gộp được về `0` nút BN trong ONNX.
- **Đối chứng zero-shot ADCP/MFpro Bắc Âu (`Bandini et al. 2021`, `results/bandini_adcp_validation.json`):**
  - Bộ lọc trùng lặp SHA-256 tự phát hiện `Ätran/MFpro.mat` bị chép nhầm từ `Kilan/MFpro.mat`, loại khỏi MAE 4 sông đo trực tiếp và đối chứng riêng với `PIV.mat` (`46,6 m`): `HydroNet v7` đạt **`0,4646` vs `0,4034 m/s` (sai số `0,0612 m/s`, vượt `DIS-Medium` `0,1724 m/s`)**.
  - MAE 4 sông ADCP/MFpro hợp lệ: `DIS-Medium` `0,3967 m/s` → **`HydroNet v7` `0,3604 m/s`** (thắng tại `Kilan`, `Krokån`; kém hơn tại 2 điểm sông `Guden` bay cao tốc độ chậm).
- **Kiểm chứng chéo PHABSIM trên dữ liệu cá tự nhiên kèm đối chứng rỗng (`results/fish_field_validation.json`):**
  - Trên **13 suối Walloon** (`α = 0,85`, `3.590` cá): PHABSIM nhân cho $\rho = +0,4341$ ($p = 0,1383$), vượt hẳn `+depth` ($\Delta\rho = +0,5989$), nhưng **không vượt quy tắc đơn giản `-velocity`** ($\rho = +0,8022$; $\Delta\rho = -0,3681$).
  - Trên **1.406 ô đo Hagmayer** (`α = 1,0`): Top-25% HSI có `77,27%` cá vs `63,35%` ở Bottom-25% ($p = 5,4 \times 10^{-5}$, $\rho = +0,1370$), vượt `+depth` ($\Delta\rho = +0,3689$), nhưng **không vượt `-velocity`** ($\rho = +0,3626$; $\Delta\rho = -0,2256$).
  - *Giới hạn khoa học:* Số liệu trung bình theo đoạn sông chưa phản ánh cấu trúc tảng đá/nước quẩn 2D; thử nghiệm thực địa câu cá trực tiếp từ camera vẫn chưa thực hiện.
- **Lệnh kiểm thử & chạy chuẩn trên Windows:**
    ```powershell
    python -m compileall -q core web_app api tests
    python -m pytest -v
    python -m streamlit run web_app/app.py
    ```

Xem đầy đủ bảng số liệu, biểu đồ và hướng dẫn chi tiết tại [README.md](README.md).
