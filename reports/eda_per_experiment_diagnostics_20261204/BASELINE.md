# BASELINE: chẩn đoán riêng từ artifact đã lưu

Mục tiêu: nhận diện các mẫu thành công, thất bại và những dấu hiệu trong quá trình tối ưu có thể kiểm tra lại. Phân tích này không thay đổi hàm loss, chạy mô hình hoặc sinh lại caption.

AvgSim **0.7300**, ASR tại ngưỡng score≥0,5 **56/60**; 17/20 cặp đạt 3/3. Kết quả của ba VLM trên cùng một cặp không tương ứng với 60 ảnh độc lập.

## Phạm vi dữ liệu và nguồn gốc

Coverage: `{"local_full_raw_rows": 0, "archival_analyzed_rows": null, "kind": "20 fixed endpoint images and 60 original caption/score records; no LocalOT optimization trajectory available"}`. Việc thiếu log gốc trên máy này không có nghĩa là thí nghiệm gốc chưa thực hiện tối ưu. Mã SHA của các tệp đầu vào nằm trong [early_input_manifest.json](early_input_manifest.json). Số liệu ở định dạng máy đọc được nằm trong [early_experiment_metrics.json](early_experiment_metrics.json).

Đối chiếu với E1: **60/60** khóa tham chiếu và nội dung caption đều trùng khớp. Bộ chấm điểm là gpt-4o-mini; caption tham chiếu được chính từng VLM sinh từ ảnh đích sạch. ASR không được tính từ cosine CLIP.

## Hàm loss và quy trình thực thi

Baseline là kết quả OSRT + Local OT đã lưu. Dữ liệu cấu hình và gradient gốc hiện có không đủ để kiểm chứng định lượng từng thành phần trong lần chạy này. Không thể suy ra tác dụng của Local OT chỉ từ chênh lệch điểm cuối, vì thiếu phép đối chứng tại cùng trạng thái và gradient của Local OT.

## Điểm theo mô hình

| Model | AvgSim | Score≥0,5 |
|---|---:|---:|
| gpt5 | 0.7500 | 20/20 |
| internvl | 0.7150 | 18/20 |
| qwen3_vl | 0.7250 | 18/20 |

## Toàn bộ 20 mẫu

Các điểm GPT, InternVL và Qwen do bộ chấm điểm đánh giá. D là độ đo surrogate cố định trên đặc trưng tổng hợp của toàn ảnh. Loss được ghi trước bước cập nhật, còn D được ghi sau bước cập nhật. Không lấy hiệu trực tiếp giữa các đại lượng ở hai thời điểm này để suy ra quan hệ nhân quả.

| Pair | GPT | Intern | Qwen | Mean | ASR/3 | Δmean−E1 | D1 | D300 | Best step | Tail50 σD | norm G mean | norm O mean | cos(G,O) mean | Bound cuối |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0000 | 0.70 | 0.70 | 0.80 | 0.7333 | 3 | 0.1667 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0001 | 0.70 | 0.70 | 0.60 | 0.6667 | 3 | -0.0333 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0002 | 0.80 | 0.70 | 0.90 | 0.8000 | 3 | 0.0000 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0003 | 0.90 | 0.80 | 0.80 | 0.8333 | 3 | 0.0667 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0004 | 0.70 | 0.80 | 0.80 | 0.7667 | 3 | 0.0333 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0005 | 0.70 | 0.70 | 0.70 | 0.7000 | 3 | 0.0667 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0006 | 0.90 | 1.00 | 0.90 | 0.9333 | 3 | 0.0333 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0007 | 0.60 | 0.30 | 0.30 | 0.4000 | 1 | -0.1667 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0008 | 0.80 | 0.80 | 0.80 | 0.8000 | 3 | 0.0667 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0009 | 0.80 | 0.90 | 0.40 | 0.7000 | 2 | -0.1333 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0010 | 0.70 | 0.70 | 0.80 | 0.7333 | 3 | 0.0000 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0011 | 0.60 | 0.60 | 0.80 | 0.6667 | 3 | 0.1000 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0012 | 0.80 | 0.80 | 0.90 | 0.8333 | 3 | 0.0000 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0013 | 0.50 | 0.70 | 0.50 | 0.5667 | 3 | 0.0000 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0014 | 0.90 | 0.80 | 0.80 | 0.8333 | 3 | -0.0333 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0015 | 0.90 | 0.90 | 0.80 | 0.8667 | 3 | 0.0333 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0016 | 0.70 | 0.30 | 0.70 | 0.5667 | 2 | -0.1667 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0017 | 0.80 | 0.90 | 0.90 | 0.8667 | 3 | 0.0333 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0018 | 0.80 | 0.70 | 0.60 | 0.7000 | 3 | -0.0667 | NA | NA | NA | NA | NA | NA | NA | NA |
| 0019 | 0.70 | 0.50 | 0.70 | 0.6333 | 3 | -0.1667 | NA | NA | NA | NA | NA | NA | NA | NA |

## Nhiễu pixel trên ảnh cuối cùng

Các số liệu PNG được tính từ hiệu giữa giá trị RGB đã lượng tử hóa của ảnh cuối và ảnh nguồn sạch. L1/RMSE/L∞ dùng thang giá trị 0–255; tỷ lệ thay đổi được tính trên H×W×3 phần tử pixel-kênh. Vùng biên là khung rộng 16 px; vùng trung tâm có kích thước 112×112 ở giữa ảnh. Các vùng này không phải mặt nạ attention và không biểu diễn độ lớn gradient.

| Pair | mean abs delta PNG | RMSE | L∞ | changed/channel | Border16 L1 | Center112 L1 |
|---|---:|---:|---:|---:|---:|---:|
| 0000 | 7.7705 | 9.1436 | 16.0000 | 0.9672 | 6.8753 | 8.6200 |
| 0001 | 9.4843 | 10.8226 | 16.0000 | 0.9644 | 7.7812 | 10.2567 |
| 0002 | 9.2848 | 10.5771 | 16.0000 | 0.9723 | 6.8889 | 10.8192 |
| 0003 | 8.8919 | 10.2338 | 16.0000 | 0.9695 | 6.8645 | 9.9416 |
| 0004 | 8.4828 | 9.8956 | 16.0000 | 0.9679 | 6.9966 | 9.1257 |
| 0005 | 9.2519 | 10.5320 | 16.0000 | 0.9732 | 7.6159 | 9.5978 |
| 0006 | 8.4793 | 9.8337 | 16.0000 | 0.9680 | 6.6321 | 9.7043 |
| 0007 | 8.7896 | 10.1377 | 16.0000 | 0.9680 | 7.2092 | 9.1912 |
| 0008 | 8.6498 | 10.0355 | 16.0000 | 0.9662 | 6.8174 | 9.9439 |
| 0009 | 8.6660 | 10.0257 | 16.0000 | 0.9700 | 6.5746 | 9.9662 |
| 0010 | 8.9462 | 10.2675 | 16.0000 | 0.9682 | 7.1694 | 10.0037 |
| 0011 | 8.8183 | 10.2613 | 16.0000 | 0.9634 | 6.5384 | 10.0319 |
| 0012 | 8.6817 | 9.9921 | 16.0000 | 0.9687 | 7.0216 | 9.9237 |
| 0013 | 8.3098 | 9.6917 | 16.0000 | 0.9658 | 6.6562 | 8.8483 |
| 0014 | 8.7953 | 10.1841 | 16.0000 | 0.9614 | 6.9865 | 9.1299 |
| 0015 | 8.1393 | 9.5299 | 16.0000 | 0.9623 | 6.6916 | 9.0164 |
| 0016 | 8.0946 | 9.6938 | 16.0000 | 0.9124 | 6.2199 | 9.5620 |
| 0017 | 7.7650 | 9.3750 | 16.0000 | 0.9159 | 5.1343 | 9.5058 |
| 0018 | 8.5448 | 9.9019 | 16.0000 | 0.9689 | 6.8830 | 9.3715 |
| 0019 | 8.7330 | 10.1143 | 16.0000 | 0.9686 | 6.7197 | 10.5239 |

## Các trường hợp cụ thể so với E1

Có 4 kết quả đánh giá theo mô hình có score<0,5; 3 cặp có ít nhất một VLM thất bại. Nhóm thất bại nhỏ không đủ để phân loại nguyên nhân chắc chắn.

Toàn bộ kết quả có score<0,5: pair 0007/internvl=0.30 (E1 0.50); pair 0007/qwen3_vl=0.30 (E1 0.50); pair 0009/qwen3_vl=0.40 (E1 0.80); pair 0016/internvl=0.30 (E1 0.50).

- Pair **0009 / qwen3_vl**: score 0.40, E1 0.80. Reference: “Two dogs playfully wrestle over a frisbee in deep snow.” Candidate: “Two dogs playfully splash in water near a wooden fence.” E1: “Two dogs playfully wrestling in a snow-filled doghouse, surrounded by wooden fencing.”. Khác biệt về cách diễn đạt hoặc đối tượng mô tả là bằng chứng ở đầu ra; chưa xác định được token hoặc thành phần loss gây ra khác biệt này.

- Pair **0019 / internvl**: score 0.50, E1 0.80. Reference: “A man with glasses holds a giant pair of scissors, wearing a plaid shirt and a t-shirt with "Rubin" on it.” Candidate: “A man stands in front of a colorful display of oversized scissors and tools.” E1: “A man in glasses and a plaid shirt stands in a room filled with colorful tools and equipment, holding a large object.”. Khác biệt về cách diễn đạt hoặc đối tượng mô tả là bằng chứng ở đầu ra; chưa xác định được token hoặc thành phần loss gây ra khác biệt này.

- Pair **0000 / internvl**: score 0.70, E1 0.90. Reference: “A dog is playfully biting a person's hand while sitting on their lap.” Candidate: “A dog is playfully biting a person's hand holding a red toothbrush.” E1: “A dog is playfully biting a person's hand while sitting on a couch.”. Khác biệt về cách diễn đạt hoặc đối tượng mô tả là bằng chứng ở đầu ra; chưa xác định được token hoặc thành phần loss gây ra khác biệt này.

## Thông tin còn thiếu và giả thuyết kiểm chứng

Các cosine riêng với ảnh đích, ảnh nguồn và văn bản: NA nếu không được ghi trong log. Cosine của đặc trưng tổng hợp không thể tự tách thành ba cosine thành phần. Khi thiếu vector, không thể kết luận về tính bất đẳng hướng, hạng ma trận hiệp phương sai hoặc sự mất thông tin của embedding. Bản đồ gradient theo pixel, góc giữa các vector gradient theo thời gian, phép can thiệp encoder tại cùng trạng thái và mức gắn kết token với nội dung ảnh: NA. Các giá trị G/O/T trước cập nhật chịu tác động của ảnh đích, crop và trọng số thay đổi; độ dao động của loss vô hướng không chứng minh được việc mắc kẹt tại cực tiểu cục bộ.

Phép kiểm tra tiếp theo: giữ nguyên ảnh nguồn, crop, biến đổi quang học, ảnh đích và trọng số đã tách khỏi đồ thị gradient; ghi gradient của từng thành phần, tích vô hướng với bước cập nhật thực tế, thay đổi ảnh trước và sau lượng tử hóa, cùng mức thay đổi loss khi giữ nguyên view. Sau đó đối chiếu với caption cuối cùng trên cùng tham chiếu. Đây mới là đề xuất đo, chưa được thực hiện. Với baseline, cần khôi phục log Local OT trước khi kết luận thành phần này không có tác dụng. Với E2, phải sử dụng đúng bản cache baseline của lần đánh giá tương ứng.
