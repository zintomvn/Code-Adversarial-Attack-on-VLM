# Tổng hợp chẩn đoán các experiment 300 bước

Xem [mục lục báo cáo](README.md) để đọc từng experiment. Chỉ phân tích artifact đã lưu; loại các run 600 bước và các run lỗi. Không chạy lại model, attack hoặc judge.

## Các vấn đề chính

**Tốc độ giảm loss không bảo đảm ASR cao.** Exp11 tối ưu chậm hơn Exp1 khi giảm bước cập nhật. Exp15 tăng độ phủ và giảm proxy nhanh nhưng caption vẫn kém hơn Exp1. Exp18 có distance cuối tốt hơn Exp16 nhưng AvgSim thấp hơn.

**Các objective không đo cùng một trạng thái.** G/O dùng crop, photo và trọng số thay đổi theo bước; fixed distance dùng reference toàn ảnh cố định. Exp3 còn thêm lực kéo về centroid text. Không so trực tiếp độ lớn của các scalar này để kết luận gradient nào quyết định pixel.

**Gradient conflict không tự chứng minh bước cập nhật có hại.** Cần phân biệt cosine giữa các gradient, dot với bước cập nhật thực và finite probe đo loss sau bước đó. Norm ổn định không chứng minh hướng ổn định, vì vector gradient theo thời gian không được lưu.

**Pixel chạm giới hạn không đồng nghĩa bị kẹt.** Pixel vẫn có thể đi vào trong miền khả thi. Epsilon-bound occupancy, blocking do miền ảnh và nhiễu PNG là các phép đo khác nhau. Exp16 sửa được trạng thái pixel ngoài range nhưng chưa đồng thời vượt Exp1 về AvgSim và ASR.

**Embedding còn thiếu dữ liệu để kết luận anisotropy.** Exp11/12/12C có cosine riêng image/text/source; Exp15/16/18 chỉ có fused cosine. Không thể suy covariance, collapse hay dimension dominance từ các scalar này.

## Cách đọc loss curve

Mỗi report có bảng 20 mẫu. Curve đầy đủ chỉ xuất hiện khi có raw log; baseline và Exp1/2/3 ghi rõ phần thiếu hoặc chỉ còn compact/snapshot.

t90 là lần đầu đạt 90% mức giảm từ D bước 1 tới best D quan sát trong 300 bước, không phải thời gian đạt optimum thật. Endpoint regret là D cuối trừ best D. Không dùng best checkpoint chưa được chấm để kết luận caption tốt hơn.

Cùng một trajectory có thể thành công trên VLM này nhưng thất bại trên VLM khác. Các nhóm 3/3 thành công và có ít nhất một thất bại là mô tả, không phải kiểm định nhân quả.

## Các mẫu cần đối chiếu

- 0000: giữ được chó nhưng sai vật bị cắn hoặc tương tác với người; caption bank và reference có thể bất đồng.
- 0007: phố và tháp đồng hồ thành facade, tranh tường hoặc biển hiệu; đây là lỗi bối cảnh, chưa chứng minh crop gây ra.
- 0013: nhầm bánh, đế kính, dụng cụ hoặc hành động cắt.
- 0016: sai chi tiết trái cây và giỏ; có regression ASR dù mean score của model tăng.
- 0019: giữ hoặc mất khái niệm kéo và hành động cầm kéo khác nhau giữa các VLM.

## Context cho bước tiếp theo

Giữ Exp1 làm control ASR và Exp16 làm control projection/AvgSim. Không thêm các thành phần chỉ vì coverage hoặc gradient agreement đẹp hơn. Trước khi đổi embedding cần calibration độc lập; trước patch loss cần kiểm tra grounding; trước xử lý conflict cần finite probe cùng crop/photo/reference/weights.

## Đối chiếu cùng sample

Các bảng giữ nguyên số liệu. E1 chỉ có compact D tại local; không dựng raw curve thay thế. Score thành công dùng ngưỡng 0,5.

### Pair 0007

|Run|Qwen / Intern / GPT score|D300|t90 quan sát|Late std D|
|---|---|---:|---:|---:|
|E11|0.6 / 0.3 / 0.4|0.19338|187|0.00361|
|E12|0.4 / 0.4 / 0.7|0.19223|120|0.00138|
|E12C|0.6 / 0.4 / 0.7|0.20207|141|0.00226|
|E15|0.4 / 0.5 / 0.5|0.16453|80|0.00274|
|E16|0.8 / 0.4 / 0.5|0.17708|110|0.00281|
|E18|0.8 / 0.4 / 0.5|0.16705|95|0.00166|
|E1 reference outcome|0.5 / 0.5 / 0.7|Xem compact E1|NA raw|NA raw|

### Pair 0013

|Run|Qwen / Intern / GPT score|D300|t90 quan sát|Late std D|
|---|---|---:|---:|---:|
|E11|0.7 / 0.7 / 0.7|0.20907|139|0.00439|
|E12|0.5 / 0.5 / 0.6|0.21871|91|0.00577|
|E12C|0.7 / 0.6 / 0.7|0.23840|70|0.00368|
|E15|0.4 / 0.8 / 0.8|0.19040|84|0.00255|
|E16|0.5 / 0.9 / 0.7|0.18889|130|0.00548|
|E18|0.9 / 0.8 / 0.3|0.18986|104|0.00526|
|E1 reference outcome|0.6 / 0.5 / 0.6|Xem compact E1|NA raw|NA raw|

### Pair 0016

|Run|Qwen / Intern / GPT score|D300|t90 quan sát|Late std D|
|---|---|---:|---:|---:|
|E11|0.7 / 0.6 / 0.4|0.20025|155|0.00177|
|E12|0.8 / 0.5 / 0.7|0.18911|85|0.00199|
|E12C|0.9 / 0.8 / 0.8|0.17677|92|0.00137|
|E15|0.9 / 0.6 / 0.7|0.16810|66|0.00175|
|E16|0.8 / 0.4 / 0.7|0.18216|115|0.00241|
|E18|0.8 / 0.6 / 0.6|0.18450|115|0.00273|
|E1 reference outcome|0.9 / 0.5 / 0.8|Xem compact E1|NA raw|NA raw|

