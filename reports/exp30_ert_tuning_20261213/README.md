# Exp30 • Độ nhạy tham số ERT

**Phạm vi hiện tại** chỉ thay từng tham số trong gradient, hàm mất mát và đặc trưng cục bộ. Giữ nguyên toàn bộ biến đổi ảnh, mô hình, đầu vào và fusion của Exp28. [Thiết kế hiện hành](DESIGN_vi.md) dùng một đối chứng và mười biến thể trên cùng tám cặp FOA 20–27. Mục tiêu là đo ảnh hưởng riêng của từng tham số ở bước 50.

**[Smoke OFAT đạt 22/22 lượt](VERIFICATION_PARAMETERS_vi.md)** trên hai cặp, ba bước. Hai ảnh đối chứng khớp từng byte với mã nền Exp28. Chưa suy ra thứ hạng ở bước 50 từ các lượt này.

**Đã dừng lưới dịch crop cũ.** Có 9/56 lượt hoàn tất và 3 lượt dở dang ở cặp 23. Không dùng các lượt này làm dữ liệu OFAT. Xem [trạng thái khi dừng](EXECUTION_STATUS_vi.md).

| Tài liệu | Vai trò |
|---|---|
| [Thiết kế OFAT](DESIGN_vi.md) | Năm tham số, hai mức quanh từng giá trị gốc, đối chứng ERT chung và các phép kiểm |
| [Kiểm chứng lưới tham số](VERIFICATION_PARAMETERS_vi.md) | Mã gốc, chuẩn đo cố định, tính toàn vẹn của ZIP và kết quả từng bước |
| [Phân tích Exp27–28](ANALYSIS_vi.md) · [Dữ liệu hồi cứu](SAVED_AUDIT.json) | Căn cứ để tách điểm surrogate khỏi đánh giá caption |
| [Exp28](../exp28_head2head_20261212/RESULTS_vi.md) · [Exp29](../exp29_ert_scale_ablation_20261213/DESIGN_vi.md) | Phương pháp gốc và kế hoạch ablation riêng, giữ nguyên |

Bank LLaVA độc lập. Chỉ surrogate CLIP được dùng để sàng lọc. Trong benchmark, gpt-4o-mini so caption ảnh đánh giá với caption ảnh đích sạch của chính VLM tương ứng. Pilot không đánh giá caption.

## Hồ sơ cũ ngoài phạm vi

[Thiết kế dịch crop đã thay thế](DESIGN_SPATIAL_SUPERSEDED_vi.md), [hình học](GEOMETRY.json), [kiểm chứng smoke](VERIFICATION_vi.md) và [trạng thái thực thi cũ](EXECUTION_STATUS_vi.md) thuộc lưới bảy cấu hình đã tắt quang học. [Đề xuất E–A–R](MECHANISM_vi.md) và [đánh giá novelty](NOVELTY_vi.md) được lưu làm tài liệu nghiên cứu. Không triển khai các đề xuất này hoặc dùng kết quả smoke cũ để xác nhận lưới hiện hành.

**Parameter grid running:** independent22-task smoke and2/2original baseline PNG parity PASS. The88-task,50-step OFAT grid started2026-12-13 16:40:42UTC on three lanes with release `fd4ad062?`; see [live execution status](EXECUTION_STATUS_vi.md). No full-grid ranking yet.

**Grid complete:**88/88endpoints,4,400steps finished2026-12-13 17:41:07UTC. Full image/trajectory ZIP and screenJSON are mirrored locally with verified hashes; independent full artifact audit is pending. See [execution status](EXECUTION_STATUS_vi.md).
