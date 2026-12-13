# Exp22 — trạng thái triển khai MoLab

## Hoàn tất lúc 18:10:17 ngày 04-12-2026

Đã xong 20/20 attack, 60 caption mới và 60 điểm mới cho ba VLM. AvgSim E22A2 **0.7167**, ASR≥0,5 **55/60**; baseline **0.7300**, **56/60**; Exp1 **0.7383**, **59/60**. Persistent checkpoint 20/20 và evaluation snapshots được lưu, không có lỗi persistence. ZIP đã tải về local và xác minh đầy đủ. Xem [kết quả cuối](RESULTS.md), [kiểm tra kết quả](final_results_check.json) và [trạng thái cuối](current_status.json).

Các mục dưới đây là lịch sử triển khai/khôi phục, không phải trạng thái hiện tại.

## Cập nhật trực tiếp lúc 18:09:05, ngày 04-12-2026

Attack đã hoàn thành **20/20 mẫu, 6.000 dòng trajectory**, strict verifier đạt. Tất cả 20 checkpoint hoàn chỉnh đã được đọc lại từ disk cache; persistence không có lỗi. Attack kết thúc khoảng 16:14 Bangkok.

Launcher evaluation cũ bị dừng trước khi sinh caption vì truyền `--fixed-baseline-cache-root` vào evaluator chưa hỗ trợ cờ này. Đã khôi phục riêng evaluation bằng wrapper ngoài thư mục code đóng băng; không sửa attack, adapter hoặc chạy lại ảnh adversarial. Review độc lập và model-free cache preflight đã xác minh reference/benchmark cache chính xác cho cả ba VLM. Supervisor `58974`, evaluator `58975` đang chạy; notebook hiển thị `caption_evaluate` và cập nhật 10 giây/lần.

Qwen3-VL đã xong 20 caption adversarial và 20 điểm: AvgSim **0.7350**, ASR≥0.5 **19/20**, so baseline Qwen **0.7250**, **18/20**. Đây mới là kết quả một VLM. InternVL đang tải checkpoint trực tiếp trong MoLab; GPT-5 còn chờ. Chưa có điểm pooled ba VLM. Thời gian hoàn tất phụ thuộc load model và API; chưa có ETA được đảm bảo.

[Trạng thái mới nhất](current_status.json) · [Provenance wrapper khôi phục](evaluation_recovery_provenance.json) · [Review khôi phục](EVALUATION_RECOVERY_REVIEW.md). Phần bên dưới lưu mốc triển khai ban đầu, không phải tiến độ hiện tại.

## Mốc triển khai ban đầu

Kiểm tra lúc **14:34:32 ngày 04-12-2026, giờ Bangkok**. Pipeline PID `19232`, worker `20914` đang chạy **E22A2_OSRT_projected_euclidean**, cùng 20 cặp FOA × 300 bước. Log mới nhất: cặp `0000`, bước `250/300`, fixed distance `0.1669380069`. Caption và judge chưa bắt đầu; chúng được xếp sau khi attack đủ 20 mẫu và verifier đạt.

[Notebook đang chạy](https://molab.marimo.io/notebooks/nb_i3ncXds1evRTzCCSjVY77d). Đã giữ đúng ba cell Exp22: tiến độ, định nghĩa persistence/setup và tiện ích xuất checkpoint. Code được thu gọn, notebook đã lưu, bảng tiến độ cập nhật 10 giây/lần. Nguồn ba cell cũ đã lưu trước khi thay; không xóa artifact thí nghiệm trước.

## Gate và nhánh được chạy

Tám GPU smoke runs, 24 dòng trajectory, bốn strict verifiers và tám lần đọc lại checkpoint qua disk cache/ZIP đều đạt; không có lỗi persistence tại mốc kiểm tra. Review độc lập chỉ cho phép A2: tỷ lệ actual update thay đổi `0.0760644743`, vượt ngưỡng `0.01`. C đạt `0.000626682949`, không đạt và được đánh dấu inactive. Giữ nguyên lambda; không chạy production C trong cấu hình này. Đây là gate ảnh hưởng số học, chưa phải kết quả caption hoặc hiệu quả ASR.

## Checkpoint và bản sao

Root MoLab: `/marimo/osrt_exp22_slcg_20261204`.

Checkpoint đang cập nhật mỗi 10 bước: `/marimo/osrt_exp22_slcg_20261204/production/E22A2_OSRT_projected_euclidean/E22A2_OSRT_projected_euclidean/0000/checkpoint.pt`. Lưu delta, lịch sử controller, frozen feature panel và trace SHA; không chứa encoder weights. Watcher lưu persistent cache và đọc lại thực tế trước khi ghi trạng thái thành công.

Bản sao local của bước 160: `C:/Users/Mario/Documents/ResearchReports/osrt_exp22_slcg_20261204/local_backup_0000_step160.zip` — 7,957,502 byte, SHA `35e458f6b038523bd9f4a67d8d325fa208db4fd30d18f40058a98ad777aca500`. Đã kiểm tra CRC, SHA từng member, đọc optimizer state bằng CPU, đối chiếu trace hash, step 160 và delta L∞=16. Không tải weights model về local.

## Thời gian và chi phí

Đo 10 bước thông thường ở mẫu đầu: **1.0333 giây/bước**. Ngoại suy lúc 14:31 còn khoảng **1.70 GPU-giờ attack**; dự trù khoảng 1 giờ 45 phút–2 giờ tính thêm probe và overhead. Đây là ước lượng từ mẫu đầu, không phải thời hạn hoàn thành được đảm bảo.

Sau attack, queue sinh 20 caption mới cho mỗi Qwen3-VL, InternVL3 và GPT-5; tổng 60 caption mới và 60 điểm judge gpt-4o-mini. Reference clean-target và baseline captions/scores dùng cache gốc đã xác minh, không sinh lại. Thời gian caption/judge và các lần retry chưa được đo.

GPU thực tế: RTX PRO 6000 Blackwell, 97,887 MiB; mốc 14:31 dùng 8,813 MiB, utilization 89%. Giao diện compute không hiển thị đơn giá hoặc quota phiên còn lại. Vì vậy chưa có ước lượng USD đáng tin cậy: chi phí GPU là GPU-giờ thực tế nhân đơn giá tài khoản, cộng API theo usage thực tế.

## Provenance

Bundle SHA `25739a48f8d19e02d6522bfe845377816663d551905eba9d506a0ff386c4fe22`; manifest SHA `70c2c763f95b4f5d1c9afd102b84973e6877593c81935f6adba2dfdb66c61396`. [Review pilot](ACTUAL_PILOT_REVIEW.md), [trạng thái chi tiết](current_status.json), [biên nhận triển khai/UI](launch_receipt.json).
