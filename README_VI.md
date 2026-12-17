# HydroCast

**Đo Vận tốc Mặt sông Không tiếp xúc chi phí thấp (LSPIV + 216 KB INT8 ONNX) & Ứng dụng Phân tích Vi môi trường Thủy lực (PHABSIM)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-PINN%20U--Net-EE4C2C.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20216%20KB%20INT8-005CED.svg)](https://onnxruntime.ai/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Flutter](https://img.shields.io/badge/Mobile-Flutter%20Scaffold-02569B.svg)](https://flutter.dev/)

[English](README.md) · [Tiếng Việt](README_VI.md)

**HydroCast** kết hợp **Thị giác máy tính cổ điển**, **Hiệu chuẩn phối cảnh góc nghiêng (Oblique Orthorectification)**, **Deep Learning tiền huấn luyện (`NeuFlow v2` + `eWaSR-Lite` ONNX)**, **Machine Learning (`HistGradientBoostingRegressor`)**, và mạng **Physics-Informed U-Net độ phân giải gốc (`HydroNet v6`, 127K tham số / `534 KB` FP32 / `216 KB` INT8 ONNX)** để biến video mặt sông/suối thành bản đồ vận tốc 2D ($\text{m/s}$), vùng nước quẩn *Eddy*, đường phân dòng *Current Seam* và điểm ném mồi ngược dòng theo đường cong sinh học **PHABSIM/HSC**.

---

## Kết quả chính (v2.0 — DL + PINN + ML)

- **`dis_fast + HydroNet (PINN-ONNX)`:** Đạt **121,7 FPS** trên CPU (nhanh gấp **110×** so với `NeuFlow v2` `1,1 FPS`), giảm sai số vận tốc dưới trời nắng chói từ `0,2505 → 0,1515 m/s` (`-39,5%`), và đạt **Eddy F1 = 0,559**.
- **`NeuFlow v2` (Pretrained DL ONNX):** Đạt độ chính xác cao nhất trên tập nắng chói (`MAE = 0,1401 m/s`, `Eddy F1 = 0,624`).
- **`HistGradientBoostingRegressor` (Classical ML):** Dự đoán điểm HSI trực tiếp từ đặc trưng thủy lực với **MAE = `7,96 / 100`** và **$R^2 = 0,6787$**.
- **`eWaSR-Lite` (ONNX):** Tự động tách vùng nước / bờ / vật cản trên video sông thực tế `ngwerere_20191103.mp4`.
- **Giải pháp cho 3 giới hạn vật lý khó (v2.1):**
  - **Tách sóng gió ngược chiều (`3D-FFT Dispersion`):** Khi có sóng gió thổi ngược dòng (`amp=25, 50` trên dòng `+1,00 m/s`), các bộ Optical Flow thường bị lệch `0,50–0,87 m/s`, còn `3dfft_dispersion` vẫn thu hồi chuẩn **`+1,000 m/s`**.
  - **Đo độ sâu tương đối (nước trong nông):** Dùng tỷ số log kênh Xanh dương / Xanh lục (**Stumpf 2003**) tìm hốc sâu & bậc thềm đáy kèm cảnh báo bóng râm.
  - **Cơ chế tự nhận biết nước tĩnh (`Confidence Guard + Stillwater HSI`):** Kiểm tra nhất quán Thuận–Nghịch; nếu nước phẳng như gương sẽ tự chuyển sang chấm điểm theo **bóng râm + bờ/gốc cây + mép cỏ + bậc thềm đáy**.
- **Huấn luyện `HydroNet v6` trên RTX 4060 GPU với Ground Truth `.dat` gốc (v6.0):**
  - Đã nâng cấp lên **`HydroNet v6`** (`126.915` tham số, 8 kênh vật lý `[u, v, g0, g1, dg, warp_err, gx, gy]` chạy ở độ phân giải gốc không nén `256×160`), huấn luyện 60 epochs trên **RTX 4060 GPU** với **523 mẫu Train** (gồm **275 cặp Ground Truth `.dat` gốc** từ Bodart `01..05` + **180 cảnh giả lập nắng chói/mưa/nước đục/thiếu sáng** + **68 mẫu sông thật**), xuất **`hydronet_v6.onnx` (`534,2 KB`)** và **`hydronet_v6_int8.onnx` (`216,0 KB`)**.
  - **Vượt mặt `DIS-Medium` và cả `NeuFlow v2 (40,2 MB)` trên 3/4 bài test chuẩn (Vector EPE) và đứng #1 trên cả 4/4 bài về sai số tốc độ MAPE:**
    - `Bodart 08_oblique01`: **`0,3411 m/s` (19,4% MAPE) — #1** (thắng `DIS-Medium` `0,4323`, `NeuFlow v2` `0,4716`, `RAFT` `0,5956`).
    - `Rotated 90° Glare`: **`0,0973 m/s` — #1** (giảm `-52,2%` lỗi so với `DIS-Medium` `0,2036`, thắng cả `NeuFlow v2` `0,1079`).
    - `Rotated 180° Glare`: **`0,1024 m/s` — #1** (giảm `-49,9%` lỗi so với `DIS-Medium` `0,2042`, thắng cả `NeuFlow v2` `0,1233`).
    - `Bodart 07_oblique00`: **`8,5% MAPE` — #1 về độ chuẩn tốc độ** (thắng `NeuFlow v2` `12,6%` và `DIS-Medium` `14,8%`; Vector EPE bản INT8 đạt `0,2527 m/s`, gần ngang `DIS-Medium` `0,2448 m/s`).
  - **Hiệu chuẩn phối cảnh góc nghiêng (Oblique Perspective) trên Web App (`core/hydrocast/perspective.py` + `web_app/app.py`):** Hỗ trợ 4 điểm GCP mặt nước, mô hình góc nghiêng camera Zero-GCP (độ cao $H$, góc nghiêng $\theta$, FOV), hoặc nạp trực tiếp file `GRP_*.dat` để chiếu phẳng bird's-eye đo `m/s` chuẩn cả bờ gần lẫn bờ xa.
  - **Đường cong sinh học PHABSIM/HSC có trích dẫn khoa học (`habitat_score.py`):** Tích hợp bảng HSC từ `Raleigh et al. (1986)`, `WDFW (2022, n=638)`, `Stuber et al. (1982)` và `Yu et al. (2023)`.
- **Kiểm chứng đối chứng & Báo cáo trung thực (Ablation, ADCP, Độ sâu đáy & Cá tự nhiên):**
  - **Ablation có kiểm soát (`UNet_EPE_Only` vs `UNet_PINN_Grad_Cont`, cùng seed `42`, `25` epochs trên RTX 4060):** Thành phần vật lý PINN giảm lỗi trên tập val (`0,4148 → 0,4024 px`) và giảm **`-18,0%` EPE** trên cảnh góc nghiêng khó `Bodart 08` (`0,5369 → 0,4405 m/s`), đánh đổi nhẹ `+0,0058 m/s` trên `Bodart 07`. *(Lưu ý: `Bodart 07/08` là 2 video dựng Blender giữ lại, không báo cáo $p$-value phóng đại theo từng điểm ảnh.)*
  - **Đối chứng zero-shot 5 sông Bắc Âu (`Bandini et al. 2021`, Zenodo `5149856` — ADCP & OTT MFpro):** `HydroNet v6 INT8 (216 KB)` giảm MAE trung bình (`0,1967 → 0,1511 m/s`), **thắng ở 2/5 sông** (`Kilan`: `0,3681` vs `0,3600 m/s`, `Guden_Svostrupvej`) và **hòa/thua ở 3/5 sông** (`Guden_GamleSkibelundvej`, `Krokån`, `Ätran`).
  - **Kiểm chứng độ sâu nước đục (Manning) trên đáy thật (`depth_AT_Vsurf` của Bandini):** Cho tương quan thứ hạng tốt trên sông đáy êm (`Guden`: $\rho = +0,871$, `Ätran`: $\rho = +0,591$, `Svostrupvej`: $\rho = +0,532$), nhưng **thất bại ở ghềnh cạn chảy xiết** (`Krokån`: $\rho = -0,386$) và MAE tuyệt đối (`0,378 m`) kém hơn mức trung bình hằng (`0,275 m`) → chỉ dùng làm gợi ý tương đối, không thay thế sonar.
  - **Kiểm chứng chéo PHABSIM trên dữ liệu cá tự nhiên:** Trên **1.406 ô đo** (`Hagmayer et al. 2021`, Zenodo `4666547`), nhóm Top-25% HSI có tỷ lệ xuất hiện cá **`79,26%`** so với **`53,98%`** ở Bottom-25% (**+25,3 điểm %**, $p < 10^{-6}$). Trên **13 suối** (`Van Driessche et al. 2026`, Zenodo `22873133`), suối HSI cao có trung bình `383,86` cá vs `150,50` cá ($\rho = +0,5275, p = 0,064$). *(Lưu ý: đây là kiểm chứng công thức PHABSIM trên số đo tay, chưa phải kiểm chứng câu cá trực tiếp từ camera.)*
- **Lệnh chạy chuẩn trên Windows:**
    ```powershell
    python -m pytest -v
    python -m streamlit run web_app/app.py
    ```

Xem đầy đủ bảng số liệu, biểu đồ và hướng dẫn chi tiết tại [README.md](README.md).
