# Review độc lập actual MoLab pilot Exp22

Ngày 04-12-2026. Kết luận: **chỉ cho phép E22A2 tiếp tục production; E22C không đạt gate và không tự tăng lambda**. Đây là quyết định về số học và mức tác động, chưa có bằng chứng hiệu quả caption.

| Arm | Mean actual projected update thay đổi | Ngưỡng đã khóa | Quyết định |
|---|---:|---:|---|
| E22A2_OSRT_projected_euclidean | 0,07606447425981362 (7,60645%) | ≥0,01 | Cho phép 20 cặp × 300 bước |
| E22C_OSRT_projected_profile | 0,0006266829489807909 (0,062668%) | ≥0,01 | Không chạy production cấu hình này |

Đã tính lại từ toàn bộ 24 dòng của 8 smoke runs, mỗi arm chính có 6 dòng để tính materiality. Cả hai có local gradient khác zero; C vẫn đổi update quá ít ở lambda=1. Không suy ra mọi centered metric đều vô ích: hai metric chưa được cân bằng độ mạnh và profile có trace nhỏ theo cấu trúc đã phân tích.

Review xác minh 8 receipt, 4 strict-verifier reports, 36 file SHA được xuất, source pins, protocol fingerprint, sequence, teacher equality và q/mask equality A2/C, D/Z baseline-update PNG parity, finite/budget/ROI. Tám durability records khớp receipt, ZIP và cache-pickle hash với báo cáo đọc lại thực tế ở MoLab.

Small export không chứa 8 checkpoint.pt; **không có kiểm tra local đối với byte checkpoint**. Bằng chứng checkpoint ở quyết định này là strict verifier và actual MoLab disk-pickle/ZIP CRC/member-SHA readback được ghi trong artifact. Đây không phải model weights; chúng vẫn giữ ở MoLab.

Release nội bộ đã ghi approved=true, chỉ một allowed config, gắn machine gate SHA `58a795589bf67c22ddd0efaca0fe595c4e301f9ef07311d3e7b6eaf156c2bbad` và code manifest SHA `70c2c763f95b4f5d1c9afd102b84973e6877593c81935f6adba2dfdb66c61396`. Deployment agent áp release atomically; trạng thái worker production phải xác nhận riêng.

Nguồn local: `C:/Users/Mario/Documents/ResearchReports/osrt_exp22_slcg_20261204/pilot_review/`. [Số liệu và trace hashes](ACTUAL_PILOT_REVIEW.json), [protocol](RUN_PROTOCOL.md), [source/CPU review](CPU_REVIEW.md). Chưa sinh caption hoặc chấm điểm từ pilot để chọn arm.
