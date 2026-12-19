# Nghiên cứu cải tiến transfer sau Exp22

Mục tiêu là tăng đồng thời AvgSim và ASR so với baseline OSRT + Local OT và Exp1. Đợt này chỉ phân tích dữ liệu đã có và thiết kế thực nghiệm; chưa sửa attack hay khởi chạy model.

- [Thiết kế Exp23/Exp24](DESIGN_vi.md): ưu tiên kiểm tra budget cho local theo bước G/O thực, rồi tách representation trước projection.
- [Audit 6.000 dòng, 120 finite probes và từng mẫu](EXP22_AUDIT.md).
- [Đối chiếu paper, công thức và giới hạn novelty](PRIOR_ART_AND_REVIEW.md).
- [Bảng từng mẫu](per_pair_metrics.csv), [metrics và source SHA](exp22_metrics.json), [script tái lập](analyze_exp22.py).

Phát hiện quan trọng: local hoạt động rõ và thắng local objective, nhưng thường lấy bớt tiến bộ G/O so với bước base. Local Euclidean trên unit patches có gradient tương đương weighted cosine attraction, chưa tạo ràng buộc cấu trúc. Chưa có bằng chứng anisotropy population hoặc quan hệ nhân quả từ trade-off tới caption regression.

Hướng được đề xuất là Exp23 với finite-step budget, giữ nguyên crop và OSRT; không tăng lambda để ép local mạnh hơn. Đây là candidate có thể bác bỏ, chưa phải phương pháp đã chứng minh vượt baseline hoặc đã xác nhận novelty.
