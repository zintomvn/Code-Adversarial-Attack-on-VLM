# Exp26 — đã khởi chạy 20 cặp trên MoLab

Đã upload runner qua kiểm tra độc lập và khởi chạy trên [notebook chính chủ](https://molab.marimo.io/notebooks/nb_ST3mnHC73tUQAvKzGkhY9b), tên **Exp26 — CERT — FOA20 — 20261212**. Dùng lại sandbox của Exp19 đã hoàn tất để tái sử dụng ba CLIP cache; giữ nguyên archive và dữ liệu Exp19.

**Mục tiêu nghiên cứu:** kiểm tra 10 spatial views, transport entity–relation và chi phí conflict bậc nhất trên 20 cặp FOA. Bốn nhánh là `E26A_10V`, `E26B_10V_OT`, `E26C_10V_ERT`, `E26D_10V_CERT`; mỗi nhánh 300 bước, epsilon16. Chưa có kết quả caption/AvgSim/ASR.

## Trạng thái đã quan sát

Lúc **01:18:47 (+07), 12/12/2026**: production chạy tốt, **4/80 lượt hoàn tất**. Smoke cả bốn nhánh đều **ok**; ba surrogate hiển thị **cached**, không cài package mới. Supervisor PID35388 khởi chạy 18:02:07Z ngày11/12, tức01:02:07(+07) ngày12/12.

| Lane | Cặp | Nhánh đang chạy | Bước | G | O | L_E | L_R | D | cos(O,L) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| a | 0000 | E26C_10V_ERT | 49/300 | -2,4753 | 0,0147 | 0,5835 | 0,2657 | 0,1803 | 0,0357 |
| b | 0001 | E26C_10V_ERT | 49/300 | -2,2211 | 0,1289 | 0,6790 | 0,3067 | 0,2575 | 0,1552 |

Hai lane cân bằng, mỗi lane10cặp ×4nhánh=40lượt: a chạy IDchẵn0–18, b chạy IDlẻ1–19. Tổng80lượt và24.000 dòng production dự kiến. Tại snapshot tốc độ1,62giây/bước, **thời gian còn lại của riêng lượt đang chạy** khoảng6phút45giây; đây không phải ETA toàn bộ thực nghiệm.

Smoke gate trong supervisor đã xác minh có đúng3bước/nhánh, G/O/D/linf hữu hạn, linf≤16; nhánh CERT phải có h_norm_G và h_norm_O dương ở mỗi bước. Notebook hiển thị cả4nhánh ok rồi mới vào production. Receipt số chi tiết nằm tại `/marimo/exp26_cert_20261212/run/smoke/smoke_checks.json`; chưa xuất receipt này local để giữ cell monitor đang chạy. Không thay đổi mã đã được verifier chấp thuận.

## Log trực tiếp và provenance

Dashboard thực sự đã render, cập nhật tại chỗ mỗi20giây: stage, UTC, completed/80, lane/arm/pair/step, G/O/L_E/L_R/D/cos(O,L), giây/bước, thời gian còn lại của lượt hiện tại và đuôi log ngắn. Monitor vẫn đang hoạt động khi bàn giao. [Snapshot giao diện đã lọc URL sandbox](MOLAB_VISIBLE_PROGRESS_20261211T181847Z.txt) · [Trạng thái có cấu trúc](MOLAB_EXECUTION_STATUS.json).

- Kiểm tra độc lập: [exp26_verifier_v1.json](exp26_verifier_v1.json),81/81CPUtests và hash/graph/bank/E16reference, kiểm tra tổng gradient từngview và gate16/20 đềuPASS. Haiku không có trong phiên; receipt ghi đúng model kiểm tra thực tế.
- Runner đã thực thi: `h57_ops_cur_zz20261211T180005Z_exp26.py`; SHA256 `8b2b806a41ec165b150703547c035b78a35c1eac1492524483ea6c0a5f1a6d8a`.
- Bundle đã thực thi: `32154291e9e1ddc25b0588055e8394ff5536272a343e441ee4630b9e496aec0a`.
- Root: `/marimo/exp26_cert_20261212`; status:`status.json`; supervisorlog:`logs/supervisor_20261211T180005Z.log`; lanelog:`logs/lane_a.log`, `logs/lane_b.log`.
- Fulltrace mỗi lượt được flush vào `run/<arm>/<FOA_ID_4digits>/trajectory.jsonl`.

Không khởi chạy trùng. Không tải weights về máy local, không cài package, không gọi caption/judge. Thực nghiệm chưa kết thúc; chưa cập nhật tóm tắt kết quả giả thuyết trong reports/README.md.
