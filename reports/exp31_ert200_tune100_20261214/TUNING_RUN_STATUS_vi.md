# Exp31 tuning OFAT — trạng thái chạy trên MoLab (17/12/2026)

## Mục tiêu nghiên cứu

Đo độ nhạy của ERT 300 bước theo từng tham số (mỗi biến thể đổi đúng một tham số) trên FOA ID 0–99, ε=16. Surrogate CLIP tối ưu. Plan chọn cấu hình theo surrogate D. Held-out chỉ đo sau khi khoá. `rho_low`, `rho_high` và baseline đã xong, không chạy lại.

## Đang chạy

- Notebook: `Exp31 ERT200 + OFAT100 data setup v3` (MoLab, RTX Pro 6000).
- Khởi chạy lại lúc khoảng 04:18 UTC (11:18 giờ VN), `--session-hours 10.5`.
- Thứ tự: `lambda_low, lambda_high, rel_cost_low, rel_cost_high, heat_tau_low, heat_tau_high, entity_mass_low, entity_mass_high`.

| Lane | ID | PID |
|---|---|---|
| A | 0–33 | 12784 |
| B | 34–66 | 12785 |
| C | 67–99 | 12786 |

- Output: `/marimo/exp31_bundle_20261214/run/<config>/<cặp>/`; log: `.../logs/tune_r4_{A,B,C}.log`.
- Checkpoint: `LocalBackend` tại `run/store` (mỗi 300 s). **Không có bản sao trên Drive hay local.**
- Chưa kiểm chứng `run/` còn lại sau khi sandbox bị thu hồi.

## Cập nhật 12:45 UTC (19:45 giờ VN): kết quả đã mất

Sandbox khởi động lại khoảng 12:28 UTC. `run/` chỉ còn `cache/`, không còn `logs/`, không còn receipt nào; `exp31/release` và `exp31_model_cache` cũng mất. Còn `exp31_lane.py`, `run_exp31_longrun_r3.py`. **Không có cặp nào dùng lại được.** `/marimo` không giữ output qua lần khởi động lại: lần chạy sau phải có bản sao ra ngoài (Drive hoặc local).

## Tiến độ lúc 05:29 UTC (12:29 giờ VN)

3 lane đang chạy, không có Traceback. Đã xong 18 cặp: `lambda_low` 16/100, `rel_cost_low` 1, `entity_mass_low` 1. Đang chạy cặp 6 (A), 39 (B), 72 (C).

## Tốc độ đo được

2,43 s/bước mỗi lane khi chạy 3 lane, tức khoảng 250 s/cặp gộp. Một biến thể 100 cặp mất khoảng 7 giờ, 8 biến thể khoảng 55 giờ. VRAM 67 GB.

## Sanity trước khi chạy (cặp 0, 6 bước, `sanity/r4`)

- Baseline khớp lần chạy cũ: D bước 1 = 0,484802; D bước 6 = 0,294755.
- Cả 8 biến thể chỉ đổi đúng một tham số (`entity_mass_*` kéo theo `SCENE_MASS` = 1 − `ENTITY_MASS`).
- L∞ = 6 sau 6 bước, 9 ảnh adv có SHA khác nhau.
- Runtime: torch 2.11.0, transformers 5.20.1, numpy 2.4.6.

## Chạy tiếp ở phiên mới

Chạy lại cell bắt đầu bằng `import os as _os, sys as _sys, subprocess as _sp, time as _t` trong notebook. Cell này dừng lane đang chạy rồi khởi chạy lại; cặp đã xong được bỏ qua, cặp dở khôi phục từ checkpoint. Cần có sẵn:

- `/marimo/run_exp31_longrun_r3.py` (SHA256 `f8d80d2b…`).
- `/marimo/exp31_bundle_20261214/exp31/release` (nếu mất: giải nén `exp31/release/*` từ `/marimo/exp31_molab_bundle_0_199.zip`, SHA256 `4849ed1f…`).
- `/marimo/exp31_model_cache` (3 CLIP, 6,3 GB; nếu mất: thêm `--allow-model-downloads` cho lần chạy đầu, tải trong MoLab).
- `/marimo/exp31_lane.py`:

```python
import sys
sys.path.insert(0, '/marimo')
import run_exp31_longrun_r3 as r
r.VARIANTS = tuple(sys.argv[1].split(','))
r.STEPS = int(sys.argv[2])
m = r.materialize_frozen_base
r.materialize_frozen_base = lambda root: m(root / sys.argv[3])
r.connect = lambda a: r.CheckpointStore(r.LocalBackend(a.output_dir / 'store'))
r.main(sys.argv[4:] + ['--configs', 'tune'])
```

`experiments/exp31_ert200_tune100_20261214/launch_tune_lane.py` không được dùng cho lần chạy này.
