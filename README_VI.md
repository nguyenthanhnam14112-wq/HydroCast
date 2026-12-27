# HydroCast

**Đo Vận tốc Mặt sông Bằng AI Biên (`532,8 KB` FP32 ONNX) Kèm Cổng Kiểm soát Độ tin cậy (AUSE/ECE) & Bản đồ Vi môi trường PHABSIM**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20533%20KB%20FP32-005CED.svg)](https://onnxruntime.ai/)
[![PyTorch-Free Inference](https://img.shields.io/badge/Inference-Zero%20PyTorch-10B981.svg)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Flutter](https://img.shields.io/badge/Mobile-Flutter%20Scaffold-02569B.svg)](https://flutter.dev/)

[English](README.md) · [Tiếng Việt](README_VI.md) · [Hướng Nghiên cứu](docs/RESEARCH_DIRECTION.md) · [Tổng quan Kỹ thuật](docs/technical_overview.md)

**HydroCast (v7.3)** là hệ thống đo vận tốc mặt sông không cần PyTorch khi chạy thực tế, kết hợp **Hiệu chuẩn phối cảnh chính xác Exact-`K` / 3D-DLT**, **Thị giác máy tính cổ điển (`DIS` + khử chói nội suy phần trăm & CLAHE + bước nhảy thích nghi có tách mặt nước)**, mạng tinh chỉnh quang trắc–sóng con **`HydroNet v7` (`532,8 KB` FP32 ONNX, `127.491` tham số, `0` nút BatchNorm, tự trích xuất 10 kênh Sobel + 2D-Haar DWT ngay trong đồ thị ONNX, `55,48 ms` / `18,02 FPS` CPU ở `272×480`)** và **Cổng kiểm soát độ tin cậy không cần Ground Truth (Temporal Consistency QC + `HydroNet conf_map`)** — ứng dụng cho bản đồ **PHABSIM HSI** và truy vết đường thả mồi RK2.

---

## Kết quả Chính đã Kiểm chứng (`v7.3` — Báo cáo trung thực 100% theo JSON thực nghiệm)

### 1. Đánh giá Exact-`K` trên Bodart `07+08` (`8.474` điểm chuẩn, `32` khối `2m×2m`, `max_pairs=12`)

- **`DIS-Med + HydroNet v7 FP32` (`532,8 KB`):**
  - **Vector EPE:** **`0,2163 m/s`** *(95% block CI: `0,1860–0,2504`; ngang ngửa `dis_medium` `0,2156 m/s` và nhỉnh hơn `neuflow_v2` `40,2 MB` ở `0,2179 m/s`)*.
  - **Speed MAPE thấp nhất:** **`11,25%`** *(vượt `dis_medium` `11,61%` và `neuflow_v2` `12,79%`)*.
  - **Rò rỉ bờ tĩnh thấp nhất:** **`0,1517 px`** *(giảm **`-33,8%`** so với `dis_medium` `0,2293 px`)*, tốc độ toàn tuyến **`7,71 FPS`** CPU (nhanh hơn **7×** và gọn hơn **77×** `neuflow_v2` `1,11 FPS`; đánh đổi tốc độ so với `dis_medium` `50,94 FPS`).
  - *Lưu ý minh bạch:* 8 cảnh Bodart (`01..08`) cùng xuất phát từ 1 mô phỏng CFD Blender ở 8 góc máy khác nhau (tách góc máy, chưa phải tách sông).
- **20 cảnh giả lập giữ kín (`syn_locked_test`) & Kiểm tra đối xứng xoay D4 (nội phân bố, KHÔNG phải OOD):**
  - `syn_locked_test` (20 cảnh): giảm **`-26,4%`** EPE mặt nước (`0,5496 → 0,4045 px`) và **`-53,7%`** rò rỉ bờ (`0,1883 → 0,0872 px`).
  - Xoay 90° / 180° + nắng chói: giảm Vector EPE **`-25,6%`** và **`-26,8%`**.

### 2. Kiểm định Cổng Độ tin cậy Không cần Ground Truth — AUSE, AURG & ECE (`0%–99%`, `results/uncertainty_sparsification_ause.json`)

- **`HydroNet v7 + Temporal Consistency QC`:** **AUSE = `0,2675`**, **AURG = `+0,1716`** *(95% block CI so với Ngẫu nhiên `[-0,2626, -0,0844]`; giảm **`20,0%`** EPE khi giữ 50% điểm tin cậy nhất; $\rho = +0,4024$)* — vượt rõ rệt đường cơ sở cổ điển **`RAW dis_medium + Temporal QC (0 KB)`** (**AUSE = `0,3740`**, **AURG = `+0,0837`**, CI `[-0,2029, +0,0413]` không có ý nghĩa thống kê).
- **`HydroNet v7 Combined (conf * QC)`:** kéo sai số hiệu chuẩn 10 khoảng (**ECE**) từ `0,4422` xuống **`0,0909`**.

### 3. Kiểm chứng OOD trên 14 Video Sông Thật Đa Thời Tiết (`Zenodo 21047541` + `geul_control`, `results/diverse_real_rivers_ood.json`)

- Đánh giá zero-shot trên toàn bộ **13 video camera cố định** của Khan & Young (2026 — Ban ngày, Ban đêm, Ánh sáng yếu, Tuyết rơi, Nắng chói) + `geul_control.mp4`:
  - `HydroNet v7` đạt **rò rỉ bờ tĩnh thấp nhất (`0,0188 px`** vs `0,0236` `dis_medium` và `0,0303` `neuflow_v2`), **tỷ lệ đạt QC cao hơn (`18,2%` vs `15,4%`)** đồng thời biết từ chối khi trời tối (`0,0%` ở clip Ban đêm), **bám sát `NeuFlow v2` hơn `-14,2%`** (`0,2109` vs `0,2459 px`) và chạy CPU nhanh hơn **`8,7×`** (`5,63` vs `0,65 FPS`).

### 4. Ablation Không Lộ Tập Test, UAV Bắc Âu, Độ Sâu & Sinh thái học

- **Ablation 6 nhánh × 3 seed chỉ đánh giá trên Validation `03_side00 + 04_side01` (`results/pinn_ablation_controlled.json`):** `B_+SupGrad` (`0,3663 ± 0,0642 m/s`) và `C_+Div2D` (`0,3589 ± 0,0303 m/s`) cho sai số validation 20-epoch thấp hơn và phương sai nhỏ hơn 3× so với `A_EPE_Static` (`0,4719 ± 0,0970 m/s`), trong khi `BN+ReLU6` ổn định hơn `GN+SiLU` 2,2× (`±0,0970` vs `±0,2135`) và gộp được về `0` nút BN.
- **UAV Bắc Âu (`Bandini et al., 2022`, `results/bandini_adcp_validation.json`):** Tách mặt nước mở rộng theo màu LAB + chống rung UAV + cửa sổ 3 giây giảm ~40% MAE 4 sông (`DIS-Med = 0,2308 m/s`, `HydroNet v7 = 0,2490 m/s`; `Krokån` `v7 = 0,0868`, `Ätran` `v7 = 0,0202 m/s` vs PIVlab; báo cáo thẳng v7 kém hơn ở `Guden_GamleSkibelundvej` `0,2119` vs `0,0822` và `Guden_Svostrupvej` ít gợn sóng `0,6%` QC).
- **Độ sâu Manning có bảo vệ ghềnh (`results/bandini_depth_validation.json`):** MAE 5 sông giảm từ `0,378 m → 0,240 m` (vượt mốc hằng số `0,275 m`, với lưu ý cần biết trước độ sâu trung bình đoạn sông).
- **Sinh thái học sạch dữ liệu (`results/fish_field_validation.json`):** Walloon còn `3.549` cá sau khi loại `41` tôm hùm đất (không phải cá); Hagmayer sau khi bỏ `NaN` vắng mặt lưu vực và gộp cấp ô đo (`n_quadrats`) khôi phục tương quan tốc độ từng loài (`brachi` $\rho(-\text{v}) = +0,6777$, `gilli` $+0,5096$, `turru` $+0,3312$), và `GroupKFold` 5-fold cho **OOF ROC-AUC = `0,7263`** (2D thực nghiệm) vs `0,7163` (`-velocity`) vs `0,5940` (PHABSIM cá vược ngoài nhóm).

---

## Chạy Nhanh & Triển khai Web (Không cần PyTorch)

```powershell
# 1. Chạy Web App / API nhẹ (tương thích Streamlit Community Cloud, không cài PyTorch ~2 GB)
python -m pip install -r requirements.txt
python -m streamlit run web_app/app.py

# 2. Chạy đầy đủ bộ kiểm thử & benchmark (cần torch, onnx, pytest)
python -m pip install -r requirements-train.txt
python -m compileall -q core web_app api tests
python -m pytest -v -W error::UserWarning
```

Xem chi tiết toàn bộ bảng số liệu, biểu đồ và kiến trúc tại [README.md](README.md) và lộ trình nghiên cứu tại [docs/RESEARCH_DIRECTION.md](docs/RESEARCH_DIRECTION.md).
