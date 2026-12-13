# Exp27 — đã khởi chạy trên MoLab

Kiểm tra lúc **11:20:24 (+07), 12/12/2026**: production đang chạy, ba lane hoạt động, chưa thấy lỗi hoặc OOM. Tổng kế hoạch **40 cặp FOA 20–59 × 3 nhánh × 300 bước = 120 lượt**, 36.000 dòng production.

- Verifier độc lập: **100/100 PASS**, 183,173 giây, trên snapshot ZIP bất biến; receipt `exp27_verifier_v1.json`.
- Smoke GPU: cặp 20, ba bước, cả A/B/C hiển thị **ok** trước khi chuyển sang lanes. Numeric receipt còn trên MoLab, chưa export riêng tại thời điểm bàn giao.
- Lane a: A/0020, bước 12/300, G −2,0125; O 0,2216; D 0,2453.
- Lane b: A/0021, bước 12/300, G −1,6155; O 0,2438; D 0,4010.
- Lane c: A/0022, bước 13/300, G −1,9644; O 0,2420; D 0,2711.
- Notebook hiển thị log mỗi 20 giây, heartbeat 0 giây; bảng gồm lane/cặp/nhánh/bước/loss và thời gian còn lại của lượt hiện tại. Không suy ETA toàn bộ từ cột này.

Notebook: https://molab.marimo.io/notebooks/nb_ST3mnHC73tUQAvKzGkhY9b . Supervisor PID 11822, bắt đầu khoảng 04:19:04 UTC (11:19:04 +07). Runner `h57_ops_cur_zz20261212T041238Z_exp27.py`, SHA256 `f3b1a64d62849b8b75abadc67cb4e25a3f54353dc7c20d4775000082e9381dd6`; bundle `fa4c43f23bda0687d87803919953b133a217a3e4b12013a3bd5a65a1a9352e77`.

Ba surrogate đã có cache và được kiểm tra hash. Ba package người dùng duyệt đã cài trong MoLab: bitsandbytes 0.51.0, accelerate 1.16.0, sentencepiece 0.2.3; NF4 CUDA đạt, stack cũ không đổi. Sau attack, supervisor tự đo ba held-out rồi tạo 160 caption mỗi VLM bằng Qwen3-VL và InternVL3; **không gọi judge/API**.

Cơ chế export dùng link data URI chứa byte ZIP và SHA, đã thử giải mã/CRC thực tế. Checkpoint được nhúng khi có cặp hoàn tất; lúc bàn giao chưa cặp production nào hoàn tất. Giữ monitor đang chạy để output tiếp tục cập nhật. Khi xong vẫn phải tải và audit raw receipt/log/PNG, không coi bảng tổng hợp là audit toàn bộ.

Log đầy đủ: `/marimo/exp27_ert_transfer_20261212/logs/`, trace từng bước: `run/<arm>/<pair:04d>/trajectory.jsonl`. Trạng thái chi tiết: `MOLAB_EXECUTION_STATUS.json`. Không tải weights hoặc chạy pretrained trên local.

