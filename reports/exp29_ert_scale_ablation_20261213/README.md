# Exp29 — kế hoạch ERT quy mô1.000 và ablation

Trạng thái: **đã thiết kế, chưa chạy**.

- [Thiết kế nghiên cứu](DESIGN_vi.md): cohort100/200/500/1000, Full+9ablation, đánh giá4VLM, thống kê và ngân sách.
- [Hợp đồng triển khai](IMPLEMENTATION_SPEC.md): input release, exact resume, scheduler, Drive ACK, kiểm thử và log.
- [Giao thức checkpoint chính thức](CHECKPOINT_PROTOCOL_vi.md): lưu từng ảnh lên Drive, kiểm SHA, khôi phục phiên mới và deadline dưới12giờ.
- [Cấu hình/mốc máy đọc](STUDY_PLAN.json).
- [Phân tích ablation chi tiết](ABLATION_DESIGN_DRAFT_vi.md).
- [Thiết kế checkpoint và nguồn chính thức](CHECKPOINT_DESIGN_DRAFT_vi.md).

Drive đích đã được user chỉ định: https://drive.google.com/drive/folders/1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2 . Chưa kết nối hoặc thử quyền ghi trong lượt thiết kế này.

Không dùng `/marimo` làm nơi lưu duy nhất. PNG cuối phải được upload và xác minh từ Drive ngay sau mỗi pair; chỉ khi đó task mới là `COMPLETE_REMOTE`. Đây là điều kiện bắt buộc trước thực nghiệm, sau sự cố mất ảnh Exp28.
