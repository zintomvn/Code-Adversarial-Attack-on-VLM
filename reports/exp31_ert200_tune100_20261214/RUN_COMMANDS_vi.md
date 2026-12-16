# Exp31 ERT200 + tuning100 — lệnh chạy MoLab

## Mục tiêu nghiên cứu

Tái lập ERT 300 bước trên 200 cặp FOA (ID 0–199), sau đó chạy 10 biến thể OFAT của 5 tham số gradient/loss/feature trên 100 cặp (ID 0–99). Surrogate CLIP tối ưu; không đổi augmentation, ảnh đầu vào, backbone hay giao thức benchmark. Cùng một release đã khóa hash được dùng xuyên suốt.

## Trạng thái đang tiếp tục

- Shard baseline cũ ID 0–49 đang chạy độc lập trong MoLab. Không khởi chạy lại dải này.
- ID 0–18 đã có ZIP đã xác minh trong Drive `exp29`.
- Người dùng đã hoàn tất bước OAuth trên MoLab; chỉ đánh dấu Drive sẵn sàng sau khi cell probe ghi rồi đọc lại đúng SHA.
- Runner một tệp: `/marimo/run_exp31_longrun.py`; release: `/marimo/exp31_bundle_20261214/exp31/release`; output chung: `/marimo/exp31_bundle_20261214/run`.
- ID là khoảng nửa mở: `--id-start 19 --id-end 50` bao gồm 19–49.

## 1. Đưa shard cũ ID 19–49 lên Drive

Chạy sau khi PID1830 hoàn tất đủ ID 0–49 và sau khi Drive probe PASS. ID 0–18 đã được lưu trong ZIP trước đó; lệnh này không tải file riêng nào về máy local.

```bash
python -u /marimo/run_exp31_longrun.py \
  --release-dir /marimo/exp31_bundle_20261214/exp31/release \
  --output-dir /marimo/exp31_bundle_20261214/run \
  --id-start 19 --id-end 50 --configs baseline \
  --export-range \
  --sync-archive /marimo/exp31_bundle_20261214/run/exports/exp31_baseline_0019_0049.zip \
  --log-file /marimo/exp31_bundle_20261214/baseline_shard00.log
```

Runner kiểm tra receipt hoàn tất, CRC và SHA từng thành viên ZIP; Drive được đọc lại và so SHA toàn archive sau upload.

## 2. Chạy baseline ID 50–199

```bash
python -u /marimo/run_exp31_longrun.py \
  --release-dir /marimo/exp31_bundle_20261214/exp31/release \
  --output-dir /marimo/exp31_bundle_20261214/run \
  --id-start 50 --id-end 200 --configs baseline \
  --log-seconds 20 --checkpoint-seconds 300 --session-hours 10.5 \
  --drive-token cache
```

Nếu phiên MoLab dừng theo giới hạn thời gian, chạy lại đúng lệnh. Runner phục hồi checkpoint Drive đã hoàn chỉnh theo task fingerprint và tiếp tục phần còn thiếu. Log heartbeat xuất ra console mỗi 20 giây; checkpoint Drive chứa state, trajectory JSONL, ảnh adversarial, receipt, progress log và ảnh endpoint có sẵn.

## 3. Tuning trên ID 0–99

Chỉ bắt đầu sau khi baseline ID 0–199 đã hoàn tất và ID 0–49 đã được archive lên Drive.

```bash
python -u /marimo/run_exp31_longrun.py \
  --release-dir /marimo/exp31_bundle_20261214/exp31/release \
  --output-dir /marimo/exp31_bundle_20261214/run \
  --id-start 0 --id-end 100 --configs tune \
  --log-seconds 20 --checkpoint-seconds 300 --session-hours 10.5 \
  --drive-token cache
```

`tune` chạy 10 biến thể, mỗi biến thể 100 ID; không chạy baseline lần nữa. Nếu phải chia nhiều máy, dùng các dải rời nhau, ví dụ máy A `--id-start 0 --id-end 50`, máy B `--id-start 50 --id-end 100`. Không giao cùng cặp/config cho hai máy cùng lúc.

## Cấu hình và lưu trữ

- Drive folder ID: `1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2`; prefix checkpoint: `exp31-longrun-v2`.
- Không dùng `--allow-model-downloads`; runner chỉ dùng snapshot surrogate đã có trong MoLab.
- Log lệnh cũ: `/marimo/exp31_bundle_20261214/baseline_shard00.log`.
- Không xác nhận lưu Drive cho tới khi probe hoặc checkpoint báo readback SHA PASS.
