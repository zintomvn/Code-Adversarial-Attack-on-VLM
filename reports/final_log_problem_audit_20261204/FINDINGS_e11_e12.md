# Quét lại log Exp11, Exp12 và Exp12C

Ngày 04/12/2026. Đây là kiểm tra CPU trên artifact đã lưu, không chạy encoder, attack, caption hoặc judge. Mục tiêu là xác định vấn đề có bằng chứng liên quan đến ASR và AvgSim, đồng thời giữ rõ giới hạn nhân quả.

## Bằng chứng đã quét đủ dữ liệu

- Mỗi experiment có đủ 20 cặp, ID liên tục từ 0000 đến 0019, mỗi cặp đủ 300 bước: tổng cộng **18.000 dòng của 60 lượt chạy**.
- Kiểm tra lại **26 SHA nguồn cho mỗi experiment**, gồm 20 trajectory và các nguồn caption/control đi kèm; tất cả khớp. Đây là 78 lượt kiểm tra SHA, có nguồn control dùng chung giữa các experiment.
- Mọi số thực trong toàn bộ các dòng đều hữu hạn. Thứ tự bước, arm, pair, fingerprint trong mỗi trajectory đều hợp lệ. Beta bằng 1; không dùng Local OT; delta không vượt 16; mỗi bước có 5 gradient views và 10 ordinary forwards như cấu hình.
- Không đọc experiment 600 bước, pilot n2 hoặc các run có geometry không hợp lệ trong lần quét này.

[Kết quả máy đọc được và SHA từng nguồn](group_e11_e12.json) · [Script tái lập](scan_e11_e12.py). Caption/reference và bảng 20 mẫu đầy đủ nằm trong [E11](../per_experiment_diagnostics_20261204/E11.md), [E12](../per_experiment_diagnostics_20261204/E12.md), [E12C](../per_experiment_diagnostics_20261204/E12C.md).

## Kết quả và vấn đề quan sát được

| Experiment | AvgSim | ASR ≥ 0,5 | Mean D300 | Regret cuối so với best D | Cặp có ít nhất một VLM không đạt |
|---|---:|---:|---:|---:|---:|
| E11: alpha 0,5 | 0,67500 | 53/60 | 0,198649 | 0,001631 | 5/20 |
| E12: text hinge | 0,72000 | 57/60 | 0,196575 | 0,004456 | 2/20 |
| E12C: image attraction trong G | 0,69667 | 56/60 | 0,209161 | 0,004157 | 4/20 |
| Exp1 đối chứng | 0,73833 | 59/60 | xem compact audit theo từng cặp | không tái tính từ log trong lần quét này | 1/20 |

E11 vẫn giảm distance trung bình 0,006991 trong 50 bước cuối; bước tốt nhất trung bình là 291,05. Tối ưu chưa dừng theo proxy ở cuối run, nhưng điều đó không chứng minh thêm bước sẽ cải thiện caption. E11 giảm alpha trong khi giữ số bước, nên thay đổi cả độ phân giải cập nhật và ngân sách chuyển động danh nghĩa. Không quy mọi giảm điểm cho local minimum.

E12 và E12C đều không vượt Exp1. Trong E12, nhóm 2 cặp có lỗi còn có **distance tốt hơn** nhóm 18 cặp đạt cả ba VLM: D300 bằng 0,181509 so với 0,198249; target-image cosine là 0,906038 so với 0,883198. Đây là phản ví dụ cụ thể cho việc dùng distance thấp hoặc image cosine cao để nhận diện cặp thành công. Nhóm lỗi chỉ có 2 cặp, nên không dùng chênh lệch này để suy luật tổng quát.

E12C chỉ bỏ text attraction khỏi G; source/target fusion của OSRT và controller vẫn có text. Vì vậy kết quả không phải thử nghiệm loại bỏ toàn bộ text khỏi pipeline. Mặt khác, E12 cao hơn E12C về AvgSim không chứng minh ngưỡng hinge đã tốt hơn fusion gốc, vì cả hai vẫn thua Exp1.

## Phản ví dụ đối với cách diễn giải gradient conflict

| Experiment | Bước có raw G/O cosine âm | Quan sát có applied-step harm | Raw cosine âm nhưng applied step vẫn đi xuống cho cả G và O |
|---|---:|---:|---:|
| E11 | 45,42% của 6000 | 103/6000 | 2622 bước |
| E12 | 50,78% của 6000 | 1/100 probe | 37 probe |
| E12C | 56,82% của 6000 | 0/100 probe | 47 probe |

Applied-step harm dùng tiêu chí **cos(g_component, actual_step) > 1e−6**, khi hai norm khác không. Đây là đạo hàm theo hướng bậc nhất, không phải loss thực sau một bước hữu hạn. E12/E12C chỉ có 5 vị trí probe mỗi cặp; không ngoại suy tỷ lệ trên 100 probe thành tỷ lệ trên toàn bộ 6000 bước.

Finite probe đo lại loss với cùng crop, photo, target reference và trọng số đã detach. Trong 100 probe của E11, G tăng hơn 1e−5 ở 0 probe, O ở 2 probe. E12 có Goriginal/Gcal/Gimage tăng ở 0 probe, Gtext ở 3 probe và O ở 1 probe. E12C có Goriginal/Gcal/Gimage tăng ở 0 probe, Gtext ở 12 probe và O ở 1 probe. Gtext ở đây là **hinge-text diagnostic**, không phải một loss text không ngưỡng; trong E12C nó không được tối ưu.

Ví dụ E12C tại pair 0005, bước 299: O tăng 0,021383 trong khi Goriginal giảm 0,117127. Nhưng tại nhiều probe khác, cả G và O cùng giảm. Những trường hợp này cần phân tích riêng; không đủ căn cứ để coi conflict là vấn đề chính của mọi mẫu hoặc tự động áp PCGrad.

OSRT vẫn có ảnh hưởng lên cập nhật: ở 50 bước cuối, bỏ O làm thay đổi 11,34% / 12,14% / 13,13% phần tử cập nhật của E11/E12/E12C. Đây là counterfactual tại cùng trạng thái, không phải bằng chứng rằng toàn bộ thay đổi đó có ích cho caption.

## Pixel, giới hạn và nội dung caption

E11/E12/E12C có tỷ lệ raw delta ở biên cuối lần lượt 5,04% / 9,75% / 9,79%. Tỷ lệ bị chặn theo hướng đi ra ngoài biên ở 50 bước cuối là 2,41% / 4,15% / 4,17%; phần tử thực sự đổi là 64,65% / 62,07% / 62,05%. Không có bằng chứng toàn bộ ảnh đã bị khóa tại biên. Pixel ở biên vẫn có thể đi vào trong miền khả thi.

Các cặp có ít nhất một VLM không đạt là E11: 0000, 0007, 0009, 0016, 0019; E12: 0000, 0007; E12C: 0000, 0007, 0011, 0019. Caption đã lưu ở pair 0000 thường giữ chủ thể chó nhưng mất tương tác với người hoặc nhầm đồ chơi; pair 0007 còn mô tả mặt tiền/tường/sign thay vì toàn cảnh phố. Đây là lỗi nội dung cụ thể; các báo cáo riêng giữ nguyên caption và reference để kiểm tra. Không gán các lỗi này cho crop, anisotropy hay một component gradient khi chưa có counterfactual phù hợp.

## Các phép đo còn thiếu và bước kiểm tra có căn cứ

Log không có full embedding vectors, covariance, eigenvalues hoặc hubness, nên chưa đo được anisotropy hay sự chi phối của vài chiều. Log cũng thiếu vector gradient từng pixel qua thời gian, mask clamp từng view và attribution từng view ở các arm này. Không dùng scalar cosine để khôi phục những đại lượng đó.

Các hướng đo tiếp theo có căn cứ là: kiểm tra khả năng phân biệt target với nội dung sai nhưng gần nghĩa trên calibration độc lập; lưu gradient support và mask clamp thực để xác định vùng cập nhật; giữ probe cùng trạng thái khi kiểm tra trade-off G/O. Đây là đề xuất đo lường, không phải cam kết rằng một loss hoặc phép sửa gradient mới sẽ tăng ASR/AvgSim.
