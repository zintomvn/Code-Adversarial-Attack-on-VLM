# Exp23 — Kết quả đo hồi cứu về fusion và plateau

Đã kiểm SHA-256, thứ tự bước và ID của 12.000 dòng log Exp1/Exp16. Chạy bằng CPU trên log và embedding đã lưu. Các kết quả dưới đây là phép đo hình học và truy hồi ảnh sạch. [Mã tái lập](measure_retrospective.py) · [Số liệu từng ID](retrospective_results.json)

## Embedding có bị giữ trong một vùng hẹp?

Xét bán kính góc của vùng nhỏ nhất chứa các embedding trong cửa sổ. Với mỗi bước, log cho góc cực \(\theta_k=\arccos(1-D_k)\) so với trục fusion cố định trong không gian ghép ba encoder. Mọi vùng chứa toàn bộ điểm đều có bán kính ít nhất \((\max\theta-\min\theta)/2\). Đây là cận dưới chặt: có thể dựng tất cả điểm trên một kinh tuyến và chọn tâm ở giữa hai góc cực trị. [Thiết kế phép đo](DESIGN_vi.md)

| Cửa sổ cuối | Trung vị cận dưới Exp1 | Trung vị cận dưới Exp16 | Cặp bác bỏ bán kính ≤ 1° ở Exp1 | Cặp bác bỏ bán kính ≤ 1° ở Exp16 |
|---:|---:|---:|---:|---:|
| 25 bước | 0,418° | 0,367° | 0/20 | 0/20 |
| 50 bước | 0,498° | 0,523° | 1/20 | 3/20 |
| 100 bước | 0,788° | 0,814° | 6/20 | 7/20 |

Ngưỡng 1° là mốc minh họa. Trên cả 40 quỹ đạo, cận dưới dương trong 50 bước cuối, nên **bác bỏ giả thuyết vector đứng yên tuyệt đối** trong cửa sổ đó. Riêng cặp 0011 có đường kính góc tương thích với log từ **0,566° đến 72,034°** ở Exp1 và **0,680° đến 72,228°** ở Exp16. Hai khoảng đều cho phép vector ở trong một cụm nhỏ hoặc đổi hướng đáng kể. Kết luận về độ rộng cụm thật cần Gram matrix của embedding liên tiếp. [Dữ liệu từng cửa sổ](retrospective_results.json)

Tài liệu về CLIP quan sát cấu trúc hình nón hoặc lớp vỏ ellipsoid trên **phân bố nhiều mẫu**. Ở đây giả thuyết liên quan đến **chuyển động của một mẫu qua nhiều bước**. Log vô hướng chỉ đo phương hướng về fusion và bỏ thông tin quay quanh trục. [Mind the Gap](https://arxiv.org/abs/2203.02053) · [The Double-Ellipsoid Geometry of CLIP](https://proceedings.mlr.press/v267/levi25b.html)

## Biểu diễn fusion nào truy hồi ảnh tốt hơn?

Dùng 15 ảnh được đánh dấu target trong split `eda_holdout` của GT-EDA, encoder L/14 đã lưu, ảnh crop làm query, ảnh đầy đủ làm gallery và caption generic đầu tiên của LLaVA cho mỗi ảnh. Đây là archive ảnh sạch độc lập với panel 20 cặp FOA. Phép đo đếm một lượt đúng khi ID thật đứng đầu duy nhất.

| Biểu diễn | Đúng top-1 | Hạng trung bình |
|---|---:|---:|
| Ảnh | 15/15 | 1,00 |
| Caption | 15/15 | 1,00 |
| Fusion vector 0,6 ảnh + 0,4 text | 15/15 | 1,00 |
| Gộp hai thứ hạng với trọng số 0,6/0,4 | 15/15 | 1,00 |

**Kết quả hòa ở cả hai chỉ số.** Gallery này đạt trần, nên chưa xác định được cách fusion nào phân biệt tốt hơn. Số đo cũng chưa chọn được fusion cho tối ưu pixel. Trong phân tích FOA đã có, cosine đối xứng có ưu điểm tự so ảnh đích đạt đúng 1, còn tương quan với AvgSim thấp hơn fusion gốc ở cả E11, E12 và E12C. [Phân rã fusion và tương quan với AvgSim](../fusion_error_geometry_20261205/REPORT_vi.md)

## Kết luận về cosine và loss

Trên ba endpoint Exp16 đã lưu, cosine giữa gradient của monitor toàn ảnh và gradient của loss trên các view nằm trong khoảng **−0,0067 đến +0,0308**. Tại 0000 và 0010, phép đo hữu hạn đã ghi nhận loss giảm cùng lúc khoảng cách toàn ảnh tăng. **Bác bỏ suy luận loss giảm thì cosine toàn ảnh nhất thiết tăng.** Dữ liệu chưa xác định liệu vùng khả thi có chứa ảnh đạt cosine 1, hay liệu hình nón là nguyên nhân của điểm caption thấp. [Đối chứng tại các endpoint](../proxy_failure_mechanism_20261205/MDIAG01_RESULTS.md)
