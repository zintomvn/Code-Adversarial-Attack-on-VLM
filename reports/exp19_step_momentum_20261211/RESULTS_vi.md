# Exp19 — kết quả bước cập nhật và momentum trên nền Exp16

**Kết quả:** hoàn tất 20/20 lượt (5 cặp × 4 nhánh × 300 bước). Hai nhánh momentum bị loại theo gate đã khóa; tăng alpha lên 2 không có momentum còn chưa rõ. Không nhánh nào đạt điều kiện đi tiếp. Giữ đối chứng alpha=1, momentum=0; chưa chạy thêm 20 cặp.

**Mục tiêu:** kiểm tra liệu bước cập nhật và momentum có giới hạn bộ tối ưu Exp16, giữ nguyên loss G+O, crops/photo views, ba surrogate CLIP, caption LLaVA độc lập và epsilon=16. Đây là chẩn đoán trên surrogate; chưa đo held-out, caption, AvgSim hoặc ASR.

Chạy MoLab 21:24:49–22:39:51 (+07), 11/12/2026; 75.0 phút gồm prefetch, smoke và phân tích. [Notebook chính chủ](https://molab.marimo.io/notebooks/nb_ST3mnHC73tUQAvKzGkhY9b). Hai lane kết thúc với mã 0, `state=complete`, không có lỗi.

## Trung bình trên đúng 5 cặp, bước 300

| Nhánh | D ↓ | ΔD so đối chứng | RMS (pixel) | ΔRMS | Hiệu suất đường đi muộn | Tỷ số hiệu suất | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `E19_a1_m0` | 0.192870 | — | 9.926 | — | 0.1613 | 1.000 | Đối chứng |
| `E19_a2_m0` | 0.198768 | +0.005897 | 10.347 | +0.421 | 0.1459 | 0.904 | **UNCLEAR** |
| `E19_a1_m09` | 0.208451 | +0.015580 | 12.119 | +2.192 | 0.4625 | 2.868 | **REJECT** |
| `E19_a2_m09` | 0.217484 | +0.024613 | 12.918 | +2.992 | 0.4001 | 2.480 | **REJECT** |

Hiệu suất đường đi muộn là trung bình bốn cửa sổ 25 bước kết thúc ở 225/250/275/300 trong code đã chạy; không phải tỷ số độ dời ròng trên một cửa sổ 100 bước.

- `E19_a2_m0`: ΔD=+0,005897 vượt gate đi tiếp ≤0,005; RMS chỉ tăng 0,421 <0,8 và tỷ số hiệu suất 0,904 <1,25. Chưa chạm gate loại (ΔD>0,015 hoặc ≥4/5 cặp tăng D>0,01), nên **UNCLEAR**.
- `E19_a1_m09`: ΔD=+0,015580 >0,015; 4/5 cặp tăng D>0,01, nên **REJECT** dù RMS và hiệu suất đường đi tăng.
- `E19_a2_m09`: ΔD=+0,024613 >0,015; 5/5 cặp tăng D>0,01, nên **REJECT**.

Momentum giảm đổi dấu và tăng độ phủ nhiễu, nhưng khoảng cách đích xấu hơn trên surrogate trong lượt này. Không được suy rằng attack transfer hoặc caption tốt/xấu hơn từ các proxy đó. Điều kiện “cả ba nhánh bị loại” chưa xảy ra, nên không bác bỏ phổ quát giả thuyết về bộ tối ưu.

## Các proxy khác (khác định nghĩa)

| Nhánh | G+O ngẫu nhiên cuối | Panel G+O cố định cuối | RMS góc16 | Tỷ lệ pixel lệch ≥15 | Đổi dấu muộn |
|---|---:|---:|---:|---:|---:|
| `E19_a1_m0` | -2.336091 | -2.382019 | 5.642 | 17.125% | 50.233% |
| `E19_a2_m0` | -2.320292 | -2.362648 | 8.158 | 15.658% | 50.567% |
| `E19_a1_m09` | -2.311643 | -2.347703 | 13.010 | 42.080% | 8.993% |
| `E19_a2_m09` | -2.256104 | -2.302034 | 14.003 | 51.293% | 9.023% |

## D cuối theo từng cặp

| FOA pair | a1/m0 | a2/m0 | a1/m0.9 | a2/m0.9 |
|---|---:|---:|---:|---:|
| 0000 | 0.175865 | 0.183065 | 0.182532 | 0.189009 |
| 0010 | 0.193670 | 0.206619 | 0.221544 | 0.238061 |
| 0011 | 0.192285 | 0.195573 | 0.207283 | 0.219097 |
| 0012 | 0.161298 | 0.164346 | 0.178157 | 0.173994 |
| 0018 | 0.241233 | 0.244235 | 0.252738 | 0.267258 |

## Xác minh

[Audit đầy đủ](FINAL_AUDIT.json) và [tính lại số liệu/gate từ metric từng cặp](INDEPENDENT_SUMMARY_CHECK.json). Kiểm tra local này chỉ dùng số liệu xuất, không chạy model.

- Trên MoLab: đủ 20 receipt complete, mỗi trace có chính xác bước 1–300 liên tiếp; 6.000 dòng production đều hữu hạn; linf trong trace ≤16.
- Trên MoLab: kiểm tra đủ 60 PNG tại bước 100/200/300; decoded linf so source ≤16; SHA256 của 20 ảnh cuối khớp receipt. Hash từng PNG được lưu trong audit.
- Đối chứng so Exp16 lưu: G/O bước 1 khớp đúng ở cả 5 cặp; sai lệch D cuối lớn nhất 0,003345 <0,02. Parity đạt trên cả 5 cặp.
- Các cặp FOA 0,10,11,12,18 được chọn thiên về ca khó; n=5 không phải ước lượng ASR đại diện. Không có kết quả held-out hoặc caption/judge mới.

## Provenance và artifact

- Bundle **đã thực thi**: `84cd704fc5aa1bed46e514e247a73ca42d3931b966fe346d0569480825eef137`.
- Runner **đã thực thi**: `f73c2c7340658713558bb4c11e2a0b15ca0ae3edd3aa4b29cf53686f467fa2c8` (`h57_ops_cur_zz20261211T140155Z_exp19.py`).
- `attack.py` đã chạy: `1461a712d03f9036475279c169b009bf8222e8075a23d905ee17ccd03606a5be`.
- `analyze.py` đã chạy: `9b928207daf1e7ba0d79396cef955347a9f02a1858a7eaad09a26d402b940bf4`.
- `BUILD_MANIFEST.json` local hiện trỏ bundle `48ab88550f7cc923eb2370e71d547a2e9389e24bb732b162b33bb81fd1518ec7`, là revision sau, **không phải bundle chạy lượt này**. Báo cáo này gắn với các hash remote ở trên; không chạy lại model hoặc thay code trong run gốc.
- ZIP kết quả nguyên gốc: `/marimo/exp19_step_momentum_20261211/exp19_results.zip`, 9,608,480 byte; SHA256 remote `33815752df55dd4b4d9e8ee52250e2130e41bb8f449bf369aa5c725d9ae9f081`. Archive còn trên MoLab; chưa xác minh bản ZIP đầy đủ local vì Chrome yêu cầu hộp thoại Save. Không gọi đó là export local hoàn tất.
- Summary, audit, metric từng cặp và hash PNG đã xuất local thành công trong `FINAL_AUDIT.json`. Artifact nguyên gốc không bị sửa. Biểu đồ `exp19_live_loss_vs_step.png` trước đó là snapshot dở dang 21:49:08, không phải figure cuối.
- Không tải weights về máy; không phát sinh lời gọi caption/judge.
