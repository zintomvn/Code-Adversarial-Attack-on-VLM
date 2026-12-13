# Kết quả Exp22A2

Theo snapshot MoLab được kiểm tra lúc 18:10:55 ngày 04/12/2026, attack và evaluation đã hoàn tất. Nguồn số liệu: [current_status.json](current_status.json), trường `summary`; không lấy điểm từ log tiến trình còn dang dở. Attack có 20 mẫu, mỗi mẫu 300 bước, đủ 6.000 dòng trajectory. Evaluation có 60 caption mới và 60 lượt chấm trên ba VLM. Baseline và clean-target references được tái sử dụng theo cache identity đã kiểm tra.

## Mục tiêu và kết quả

Mục tiêu là tăng đồng thời AvgSim và ASR so với baseline OSRT + Local OT, đồng thời so với Exp1. Exp22A2 chưa đạt mục tiêu này trên 20 cặp hiện tại.

| Model | Baseline AvgSim | Exp22A2 AvgSim | Chênh lệch A2 − baseline | Baseline ASR ≥ 0,5 | Exp22A2 ASR ≥ 0,5 |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL | 0,7250 | 0,7350 | +0,0100 | 18/20 | 19/20 |
| InternVL3 | 0,7150 | 0,6900 | −0,0250 | 18/20 | 17/20 |
| GPT-5 | 0,7500 | 0,7250 | −0,0250 | 20/20 | 19/20 |
| Gộp | 0,7300 | 0,7167 | −0,0133 | 56/60 | 55/60 |

| Ngưỡng | Baseline | Exp22A2 |
|---|---:|---:|
| ASR ≥ 0,3 | 60/60 | 60/60 |
| ASR ≥ 0,5 | 56/60 | 55/60 |
| ASR ≥ 0,7 | 48/60 | 44/60 |

Exp1 có kết quả lưu trước đó là AvgSim 0,7383 và ASR ≥ 0,5 bằng 59/60; không chạy lại Exp1 trong đợt này. So sánh Exp1 là so endpoint lịch sử; paired bootstrap trong summary hiện tại chỉ so A2 với baseline cache.

## Giả thuyết đã kiểm tra

A2 giữ global loss, OSRT, ADV crop, target crop, photo views và optimizer của Exp1; thêm local image–image squared Euclidean loss trên projected patches. Teacher là 10 prototype từ full clean target, correspondence và mask được tính từ clean source dưới cùng transform rồi detach. Global fusion cũ vẫn có text. Đây là kiểm tra một phần thiết kế SLCG, chưa phải stable multi-view bank hay pre-projection alignment.

Pilot cho thấy A2 thay đổi actual projected update trung bình 7,606% nên được chạy dài. Nhánh centered-profile chỉ thay đổi 0,0627%, không đạt ngưỡng materiality 1% đã khóa và không chạy production. Không tăng lambda để cứu nhánh này. Profile dùng lambda 1 cùng Euclidean nhưng scale hai metric chưa được cân bằng, nên không suy rộng thất bại materiality thành bác bỏ mọi centered metric.

## Kết luận được dữ liệu hỗ trợ

Local loss có tác động tới update trong pilot, nhưng tác động đó không tạo ra cải thiện transfer đồng đều: Qwen tăng nhẹ, hai model còn lại giảm. Điều này phân biệt tính hoạt động của gradient với chất lượng mục tiêu tối ưu. Chưa có bằng chứng chọn local loss này thay baseline.

Paired cluster bootstrap lấy FOA pair làm đơn vị cho chênh lệch AvgSim baseline − A2 có khoảng 95% [−0,0333; 0,0633], chứa 0. Đây là kết quả exploratory trên 20 cặp, không khẳng định mức giảm có ý nghĩa thống kê hoặc nguyên nhân là gradient conflict, anisotropy hay sai correspondence. Cần phân tích raw trajectories và per-pair scores trước khi kết luận cơ chế thất bại.

## Vận hành

Pipeline ban đầu hoàn tất attack nhưng dừng khi gọi evaluation vì tham số CLI không được hỗ trợ. Evaluation được phục hồi bằng evaluator đã kiểm tra cache, không chạy lại attack và không thay ảnh endpoint. Xem [review phục hồi](EVALUATION_RECOVERY_REVIEW.md) và [review pilot](ACTUAL_PILOT_REVIEW.md).

Không có kết quả production cho nhánh profile. Không gộp pilot ba bước của profile vào bảng 300 bước. Mọi model-backed execution đều thực hiện trong MoLab.
