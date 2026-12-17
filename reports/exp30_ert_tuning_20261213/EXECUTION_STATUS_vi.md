# Exp30 — ghi nhận preflight và triển khai MoLab

Ngày 13/12/2026. **Lưới dịch crop cũ đã dừng theo thay đổi phạm vi.** Mục tiêu hiện tại là khảo sát từng tham số ERT độc lập trên FOA20–27, giữ nguyên augmentation Exp28, theo [thiết kế tham số](DESIGN_vi.md). Các thông tin triển khai bên dưới là lịch sử của pilot dịch crop đã bị thay thế.

Coder đã gửi SIGTERM cho scheduler PID2919 và ba worker PID2923/2924/2925, chỉ thuộc release cũ `10cf9a9ae52e6190` trong notebook Exp30. Kiểm lại sau 2 giây xác nhận `remaining=[]`; receipt dừng được lưu trên MoLab tại `STOPPED_OLD_SPATIAL_GRID.json`. Có **9/56 lượt hoàn tất** (`plain`, `paired0`, `shift` trên cặp20–22) và **3 lượt bị ngắt** ở cặp23. Tệp kết quả được giữ lại, các lượt ngắt không được tính hoàn tất. Dữ liệu này không dùng làm đối chứng hoặc kết quả cho nghiên cứu tham số mới.

Bundle tham số mới đang được chuẩn bị và kiểm thử; chưa khởi chạy lưới mới. Runtime sẽ được ước tính từ smoke đúng release mới trước khi quyết định chạy đầy đủ. Không có trở ngại công cụ agent được ghi nhận trong lượt điều phối này.

[Notebook Exp30 riêng](https://molab.marimo.io/notebooks/nb_P9S5Jo7jh6Cq2TbKVHf2se) được tạo mới; không chạy lại notebook Exp27/28. Preflight lúc **16:12:33 UTC** ghi nhận RTX PRO6000 Blackwell, 97.887 MiB VRAM tổng và 97.252 MiB trống, không có compute process. Môi trường có Torch2.11.0, torchvision0.26.0, transformers5.20.1 và huggingface_hub2.2.0. Sandbox ban đầu không có code/input Exp28 hoặc cache model.

Bundle độc lập được đưa vào notebook mới. Ba surrogate CLIP đã pin revision được tải thành công **trực tiếp trong MoLab**, dùng cache `/marimo/exp30_model_cache`; không tải, nạp hoặc xuất trọng số về máy local. Đã sửa `PYTHONPATH` để subprocess tìm đúng module trong `ROOT/code`; thay đổi đường import không đổi SHA bundle khoa học đã kiểm. Pilot không dùng caption model hoặc API trả phí.

Smoke kỹ thuật của thiết kế cũ, FOA20–21 × 7 cấu hình × 3 bước, đã hoàn tất **14 lượt trên 3 lane**. Audit ZIP riêng của cấu hình `plain` đạt. Kết luận audit chi tiết nằm trong tài liệu kiểm chứng; smoke này không thay thế smoke của release tham số giữ augmentation gốc.

Xem [kiểm chứng độc lập](VERIFICATION_vi.md) để biết phạm vi audit và kết luận mới nhất; [README](README.md) dẫn tới thiết kế và kết quả hiện hành, còn [hướng dẫn chạy](../../experiments/exp30_ert_tuning_20261213/README.md) ghi đường thực thi và cách xuất artifact không kèm cache model.


## Parameter-only grid launched (scheduler PID7759)

Release `fd4ad062e9681c68605472bc5a59469645e1ec1897f83fab12efd1f33800d3c4` passed independent smoke audit: **22/22 tasks, 66/66 trajectory rows**, valid PNG pixels and frozen E/R measurement references. Baseline PNG bytes match the unchanged Exp28 attack on **2/2** FOA pairs at three steps. Local smoke archive `outputs/exp30_ert_tuning_20261213/parameters_smoke.zip` SHA256 `d49c70215657bf5ce0c77db20528dd30a5ac745c1f1fb123dde91d9fff520a53` preserves all evidence and original parity controls.

The **88-task, 4,400-step** grid started **2026-12-13 16:40:42 UTC**, with three configuration workers, scheduler SHA256 `23205799c732dd8e0fa07832f76a1a72e9b6f08f43bf2dfe13da105f3fe40c3a`. Estimated duration is 70?85 minutes, subject to actual GPU contention. Root: `/marimo/exp30_ert_parameters_20261213/fd4ad062e9681c68`. All three pinned CLIPs use remote-only cache `/marimo/exp30_model_cache`; no weights are exported. Per-config archives verify CRC/member hashes; combined local mirror and independent audit follow completion. No caption or paid API calls. Ranking is unavailable until all88 tasks complete.

Current runnable instructions: [parameter pilot](../../experiments/exp30_ert_tuning_20261213/PARAMETERS_README.md). New standalone notebook: `outputs/exp30_ert_tuning_20261213/exp30_parameters_molab_notebook.py`. Old spatial artifacts remain separate and excluded from OFAT analysis.

## Full parameter grid complete; artifact audit pending

**88/88 endpoints and4,400/4,400 steps completed**, scheduler `grid_complete` at **2026-12-13 17:41:07 UTC**, runtime60minutes25seconds from16:40:42UTC. All11configurations retained, with no attack failures, API calls or additional experiments. GPU returned to0MiB after completion. Per-config archives completed CRC/member-hash checks.

Full local mirror: `outputs/exp30_ert_tuning_20261213/parameters_full88.zip`, **89,869,542bytes**, SHA256 `32a260bbabd4ca0e67b7a7f635a9cf483f73f0311143dba8bac47b4bfa362539`; remote and local SHA match, ZIP CRC passes. Contains all88PNGs, receipts,4,400trajectory rows, protocols, clean-image references and frozen E/R diagnostics. Summary saved separately at `outputs/exp30_ert_tuning_20261213/screen_steps50.json` (31,514bytes, SHA256 `c3ecc406e97532c1497c55b4ec0b2d83c81ab2a7cecebc8a81f3af1387f074e4`). Independent full artifact audit requested before scientific conclusions. These are surrogate-only50-step dev results, not VLM AvgSim/ASR.
