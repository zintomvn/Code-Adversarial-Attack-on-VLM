# Context chẩn đoán từng experiment 300 bước

Mục tiêu: phân tích lỗi semantic và quá trình tối ưu từ artifact đã lưu, để làm context cho các nghiên cứu tiếp theo. Không chạy model hoặc sửa optimizer. Baseline và Exp1 là các mốc so sánh; “run hoàn tất” không đồng nghĩa “attack thành công”.

**Bắt đầu từ [báo cáo tổng hợp và so sánh cùng sample](SYNTHESIS.md)**, sau đó mở report riêng bên dưới. Đã có11 report và bảng20 sample/report. Có42.000 dòng raw được phân tích trực tiếp ở7 nhánh 300 bước: Exp4.1/11/12/12C/15/16/18. Baseline/Exp1/Exp2/Exp3 không có full raw trajectory tại local; chỉ dùng endpoint, compact hoặc snapshot đúng provenance.

Phạm vi giữ đúng danh sách đã lọc: baseline, Exp1/2/3/4.1/11/12/12C/15/16/18. Không phân tích lại Exp13/14 600 bước, Exp4/5/6 gặp vấn đề, Exp7 sai geometry hoặc pilot n2. [Protocol và định nghĩa](ANALYSIS_PROTOCOL.md).

| Report | Trọng tâm |
|---|---|
| [Baseline](BASELINE.md) | LocalOT, nguồn ảnh/điểm và giới hạn thiếu gradient trajectory |
| [Exp1](E1.md) | Control ASR cao, loss compact và mẫu khó |
| [Exp2](E2.md) | Visual anchor, cache khác và mức can thiệp |
| [Exp3](E3.md) | Text centroid, regret và bất đồng caption bank |
| [Exp4.1](E4_1.md) | Resolution, curve từng mẫu và gradient/pixel |
| [Exp11](E11.md) | Bước nhỏ, tốc độ tối ưu và actual-step harm |
| [Exp12](E12.md) | Cutoff text, image/text cosine theo trạng thái |
| [Exp12C](E12C.md) | Image attraction control, text còn trong OSRT/controller |
| [Exp15](E15.md) | Spatial support rộng, curve và transfer |
| [Exp16](E16.md) | Valid-pixel projection, magnitude và regression |
| [Exp18](E18.md) | Photo nhẹ, gradient agreement và proxy–caption gap |

## Cách đọc các kết quả

Mỗi report phải ghi coverage nguồn trước khi diễn giải: có raw300steps, selected snapshot hay compact statistic; cột thiếu phải là NA. Các file raw được xác minh bằng SHA, không nội suy curve thiếu. Các hình dùng loss G/O và fixed D riêng biệt vì khác thang đo và đôi khi khác objective.

Score>=0,5 là thành công benchmark trên mỗi VLM. Cùng20image pairs tạo60model×pair scores, nhưng chỉ có20trajectory độc lập trong mỗi experiment. Một curve có thể cho caption tốt trên VLM này và thất bại trên VLM khác. Group3/3success và có ít nhất1failure chỉ là stratification mô tả; không quy kết nhân quả từ group nhỏ.

G/O thay crop, target crop và detached model weights theo bước. Raw loss tăng một bước không chứng minh diverge. Fixed D, late standard deviation, regret, t50/t90 và finite probes giải thích các khía cạnh khác nhau; không dùng chúng để khẳng định local minimum khi chưa có kiểm tra stationary objective.

Gradient norm ổn định không đồng nghĩa hướng ổn định. Negative G/O cosine không đồng nghĩa bước thực làm tăng component loss. Bound occupancy không đồng nghĩa pixel bị khóa. Visible PNG perturbation không khôi phục được latent delta đã bị image clamp. Không suy anisotropy/collapse khi không có feature vectors.

Reference là clean-target caption của chính từng VLM; judge gpt-4o-mini. Bank attack độc lập LLaVA. Exp2 có baseline-cache caveat riêng; không gộp baseline khác cache để giải thích hiệu ứng.
