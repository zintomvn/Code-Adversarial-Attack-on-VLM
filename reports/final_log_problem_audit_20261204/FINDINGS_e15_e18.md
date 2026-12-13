# Kiểm tra toàn bộ log E15, E16, E18

Đã đọc **18.000/18.000 dòng gốc**: mỗi arm 20 cặp × 300 bước; đủ thứ tự bước, đúng pair/arm và SHA-256 khớp manifest phân tích trước. Không phát hiện số thực NaN/Inf, beta khác 1, Local OT bật nhầm, số gradient view khác 5, delta L∞ vượt 16 hay gradient ngoài crop union. Các cosine `null` khi gradient bằng 0 được giữ nguyên, không biến thành cosine 0; thống kê view-pair âm chỉ tính trên cosine có định nghĩa. Không chạy model, API, attack hoặc render lại biểu đồ.

[group_e15_e18.json](group_e15_e18.json) chứa 60 SHA nguồn, digest tập nguồn, toàn bộ kiểm tra, metric từng pair và các caption regression. [scan_e15_e18.py](scan_e15_e18.py) tái lập từ dữ liệu local.

## Vấn đề nổi bật: proxy tốt chưa đồng nghĩa caption đúng

| Arm | mean D300 | mean endpoint regret | Pearson fixed fused cosine ↔ mean judge, n=20 | Spearman |
|---|---:|---:|---:|---:|
| E15 | .18625 | .00464 | .0906 | .2252 |
| E16 | .18734 | .00474 | .0906 | .1568 |
| E18 | .18362 | .00498 | .1268 | .1273 |

Đây là tương quan **20 cặp**, không dùng 6.000 dòng làm các quan sát độc lập. Tương quan yếu trong tập này, chưa phải kiểm định bằng chứng về nguyên nhân. E18 có D cuối thấp nhất nhưng mean judge thấp nhất (.705, so với E15 .72167 và E16 .74333). Không dùng proxy để tuyên bố semantic transfer đã tốt hơn.

Ví dụ các pair có full fused cosine cuối cao nhưng caption vẫn yếu:

- **E15 pair 0:** cosine .82230, mean judge .43333. InternVL reference nói chó cắn tay người; caption mới đổi thành đồ chơi trên sofa, điểm .4 so với E1 .9.
- **E16 pair 10:** cosine .80877, mean judge .53333. GPT-5 .4 so với E1 .7: vẫn có thuyền, nhưng bờ hồ/trees/shore trong reference đổi thành crowded marina/masts/covers.
- **E18 pair 9:** cosine .82747, mean judge .5. InternVL .4 so với E1 .9: two dogs/snow/wrestling đổi thành one dog/foam/wooden floor.
- **E18 pair 7:** cosine .83295, mean judge .56667; Qwen .8 nhưng InternVL .4. Cùng ảnh và proxy không bảo đảm chuyển giao đồng đều qua VLM.

Khuyến nghị dựa trên quan sát: khi báo cáo tối ưu, luôn giữ cặp proxy–caption ở từng mẫu và từng model, thay vì chỉ mean cosine. Không lấy caption/reference của model đánh giá làm mục tiêu tối ưu lại benchmark.

## Conflict, mức ảnh hưởng view và bước cập nhật thật

Các giá trị dưới đây dùng **tất cả 6.000 bước/arm**, không chỉ endpoint hoặc 50 bước cuối.

| Arm | View-pair cosine âm (có định nghĩa) | Actual step làm G tăng bậc nhất | Actual step làm O tăng bậc nhất | LOO update-change view 0→4 |
|---|---:|---:|---:|---|
| E15 | 23.16% | .0167% | 1.3833% | 14.73%, 14.70%, 14.20%, 9.30%, 5.26% |
| E16 | 12.60% | .0167% | 1.5000% | 7.91%, 7.67%, 7.89%, 5.94%, 4.04% |
| E18 | 10.97% | 0% | 2.2000% | 6.43%, 6.09%, 5.91%, 5.73%, 5.77% |

Actual ascent dùng cos(g_component, delta_after−delta_before)>1e−6; không phải cosine giữa hai raw gradient. Không có finite same-view loss probes nên không kết luận scalar loss thật tăng sau bước đó. Xung đột giữa view phổ biến hơn nhiều so với actual ascent của G/O; không thể suy “gradient conflict là nguyên nhân thất bại” từ riêng tỷ lệ cosine âm.

Mean norm gradient mỗi view (đã chia 5), view 0→4:

- E15: .000854, .000888, .000983, .001026, .001127.
- E16: .000965, .001015, .001101, .001079, .001166.
- E18: .001050, .001052, .001096, .001095, .001145.

Trong E15/E16, view 4 có norm lớn nhất nhưng bỏ view 4 làm ít phần tử update thay đổi nhất. **Norm không thay thế được ảnh hưởng lên sign/projection.** LOO chỉ là counterfactual của một bước tại cùng delta, không phải ablation chạy lại toàn bộ attack và không đo lợi ích caption nhân quả. Không có temporal gradient vector; không suy sự quay hướng qua các bước từ norm.

## Phân phối pixel và projection

| Arm | Crop union | Gradient nonzero | Delta changed | Visible changed | Mean absolute visible step (pixel) | Hidden out-of-range sau update | Blocked |
|---|---:|---:|---:|---:|---:|---:|---:|
| E15 | 100.00% | 93.41% | 88.90% | 87.82% | .87816 | 4.2863% | 4.5181% |
| E16 | 68.02% | 68.02% | 64.71% | 64.71% | .64709 | 0% | 3.3083% |
| E18 | 68.02% | 66.32% | 63.62% | 62.83% | .62829 | 3.5529% | 2.7026% |

Fractions cập nhật đếm pixel-channel elements; crop union là diện tích hình học. E15 có năm vị trí crop nên union toàn ảnh, nhưng gradient vẫn đi qua crop, không phải bỏ crop. E16 không mở rộng crop: chỉ chiếu delta vào giao epsilon-box và valid-image box, vì vậy loại hidden out-of-range theo thiết kế và số liệu xác nhận. Blocked của E16 bao gồm valid-image box, không đồng nghĩa epsilon occupancy.

E16 làm perturbation hữu hình khớp delta update (cả hai 64.71%); E15/E18 có delta update bị image clamp che một phần. Đây là thay đổi cơ chế pixel đã đo được. Nhưng lợi thế E16 so với Local OT tập trung ở InternVL, không đủ kết luận loại hidden pixels làm tăng transfer nhân quả hay tăng ở mọi VLM.

Mean photometric clipping theo view 0→4:

- E15: 3.06%, 3.06%, 8.48%, 39.81%, 70.57%.
- E16: 0%, 0%, 5.36%, 36.73%, 67.50%.
- E18: 2.46%, 3.13%, 7.86%, 15.54%, 24.13%.

E18 giảm clipping của các view sáng và giảm tỷ lệ view-pair conflict nhưng vẫn giảm AvgSim. Vì vậy “ít clipping/xung đột hơn” chưa phải tiêu chuẩn đủ để chọn method. Cần tách chất lượng gradient surrogate khỏi khả năng giữ object/action/relation qua model đánh giá.

## Regression so với comparator đúng

| Arm | Δmean so Local OT: Qwen / Intern / GPT | Δmean so E1: Qwen / Intern / GPT | ASR regression IDs so E1 |
|---|---|---|---|
| E15 | −.010 / +.020 / −.035 | +.010 / −.020 / −.040 | Qwen 7,13; Intern 0; GPT 0,11 |
| E16 | +.015 / +.055 / −.030 | +.035 / +.015 / −.035 | Intern 7,16; GPT 10 |
| E18 | +.010 / −.030 / −.055 | +.030 / −.070 / −.060 | Intern 7,9; GPT 13 |

E16 tăng mean so với E1 chỉ .005 pooled, trong khi mất ba trường hợp ASR. InternVL pair 16 .5→.4 là thay đổi sát ngưỡng: hai caption đều nói wire baskets/oranges và đều thiếu blue woven basket/lemon của reference. Không nên diễn giải mọi chênh lệch .1 thành một cơ chế semantic rõ ràng.

Kết quả ưu tiên giải quyết: **mismatch giữa proxy và nội dung caption**, tác dụng view đo bằng actual update thay vì norm, và phần bước delta bị clamp che đi. Chưa có bằng chứng từ log này về anisotropy, collapse, local minimum hay gradient temporal direction; cũng chưa có ablation đủ để gán từng regression cho một thành phần loss. Các trường hợp và caption nguyên văn có trong JSON; không thêm judge mới.
