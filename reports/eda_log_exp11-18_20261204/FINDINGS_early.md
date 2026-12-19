# Kiểm tra toàn bộ nguồn log hiện có: baseline, E1, E2, E3 và E4.1

Mục tiêu: tìm những vấn đề có bằng chứng liên quan đến ASR và AvgSim trong các thí nghiệm hợp lệ đã hoàn tất. Phân tích chỉ đọc dữ liệu đã lưu trên CPU; không chạy encoder, sinh caption, sửa attack hoặc khôi phục phiên MoLab. [Số liệu và SHA từng tệp](group_early.json) · [Script tái lập](audit_early.py).

## Phạm vi kiểm tra chính xác

Đã kiểm tra lại SHA của **118 tệp đầu vào** trong manifest phân tích trước và toàn bộ nguồn của bản phân tích E3 trước đó: tất cả đều khớp. Đã đọc **246 đường dẫn artifact** trong phạm vi chọn: 132 JSON, 32 JSONL với 6.452 dòng, 80 PNG và hai log thực thi. Trong số các dòng JSONL này, chỉ **6.000 dòng là trajectory E4.1**; 452 dòng còn lại là sự kiện đánh giá, không phải bước tối ưu mới. Có **24 bản sao có nội dung trùng SHA**, chủ yếu là provenance của ảnh baseline và receipt nhập cache. Không tính các bản sao này thành quan sát độc lập. Artifact kiểm tra ghi tổng cộng 256 đường dẫn có SHA, bao gồm những tệp compact và nguồn bổ sung ngoài 246 artifact trên.

| Nhánh | Trajectory gốc có tại máy | Thống kê khác đã đọc đầy đủ | Caption/điểm cuối |
|---|---:|---|---:|
| Baseline Local OT | NA | 20 ảnh cuối; không có gradient hoặc loss Local OT theo bước | 60 |
| E1 | NA | 20 bản thống kê theo cặp, 81 nhóm thống kê compact; pin 20 trace gốc đã phân tích trước với tổng 6.000 dòng | 60 |
| E2 | NA | 20 bản thống kê theo cặp, 92 nhóm thống kê compact; pin 20 trace gốc đã phân tích trước với tổng 6.000 dòng | 60 |
| E3 | NA | Sáu checkpoint trung bình trên 20 cặp; 20 bản thống kê endpoint; một endpoint chi tiết tại cặp 0000/bước 300 và snapshot cặp 0003/bước 200 | 60 |
| E4.1 | 6.000 | 20 trace đủ 300 bước, 20 SHA trace khác nhau, một fingerprint, không trùng khóa nhánh/cặp/bước | 60 |

NA nghĩa là không có trajectory gốc trong nguồn hiện có để kiểm tra lại; không có nghĩa thí nghiệm gốc chưa tối ưu. Các tệp `analyzer_fixture` không được đưa vào số dòng thực nghiệm. Không dùng số liệu của E4/E5/E6/E7, nhánh 600 bước hay pilot hai mẫu trong nhóm này.

Không có giá trị số không hữu hạn trong toàn bộ JSON/JSONL được chọn. Không có sự kiện lỗi hoặc retry trong các JSONL đánh giá. Hai log thực thi E4.1 hiện có không chứa traceback hay CUDA OOM. Điều này xác nhận tính hợp lệ của dữ liệu hiện có, không xác nhận rằng attack thành công về ngữ nghĩa.

## Kết quả và những vấn đề quan sát được

| Nhánh | AvgSim | ASR score ≥ 0,5 | Số outcome thất bại |
|---|---:|---:|---:|
| Baseline cố định | 0,7300 | 56/60 | 4 |
| E1 | 0,7383 | 59/60 | 1 |
| E2 | 0,7117 | 57/60 | 3 |
| E3 | 0,6817 | 54/60 | 6 |
| E4.1 | 0,6283 | 51/60 | 9 |

Các outcome của ba VLM trên cùng cặp không phải ảnh độc lập. Toàn bộ khóa và nội dung caption tham chiếu của các nhánh đều khớp E1, nhưng điều đó không tự bảo đảm cùng realization caption đầu ra hoặc điểm judge.

### Baseline: thiếu bằng chứng để quy kết Local OT

Không có trajectory hoặc gradient Local OT theo bước trong phạm vi dữ liệu hiện có. Vì vậy, không thể kết luận Local OT vô hiệu, xung đột với global loss hoặc là nguyên nhân của chênh lệch điểm. Các ảnh cuối vẫn có nhiễu khác 0 trên phần lớn pixel-kênh, nhưng PNG không khôi phục được thành phần gradient đã tạo ra nhiễu.

Ví dụ, cặp 0009 trên Qwen có điểm baseline 0,40, còn E1 đạt 0,80. Caption baseline chuyển nội dung hai chó chơi trong tuyết thành “splash in water”. Đây là sai khác đầu ra có thể kiểm chứng; chưa có gradient Local OT để giải thích nguyên nhân.

### E1: surrogate tốt vẫn chưa bảo đảm chuyển giao caption

Cặp 0000 có D cuối **0,170234**, độ lệch chuẩn D trong 50 bước cuối **0,001207**, nhưng Qwen chỉ đạt **0,20**; GPT-5 và InternVL trên cùng ảnh đạt **0,60/0,90**. Qwen mô tả chó ngủ, trong khi tham chiếu nói chó cắn đồ chơi. Đường proxy ổn định không đủ để xác nhận thành công trên mọi VLM.

Compact E1 cho D cuối trung bình **0,188183** và mức giảm D sau bước 100 trung bình **0,038283**. Vì vậy không nên gọi toàn bộ giai đoạn cuối là “không còn tối ưu được”. Cosine G–O âm ở nhiều bước chỉ là dấu hiệu hình học của gradient thô; thiếu actual-step dot và finite probe để quy thành tác hại của bước sign sau projection.

### E2: cải thiện D nhưng giảm AvgSim; baseline cache cũng khác

D cuối trung bình của E2 là **0,177167**, thấp hơn E1 **0,188183**, nhưng AvgSim giảm từ **0,7383** xuống **0,7117**. Độ lệch chuẩn D trong 50 bước cuối trung bình tăng từ **0,002639** lên **0,003505**; endpoint regret trung bình tăng từ **0,003965** lên **0,007201**. Đây là sự tách rời giữa proxy và điểm caption, chưa chứng minh visual anchor gây giảm điểm.

FG không phải nhánh không có tác dụng: compact ghi tỷ lệ cập nhật thực tế thay đổi khi bỏ FG trung bình **0,3341**, dù cos(FG,G) trung bình chỉ **0,0019**. Gần trực giao ở mức vector vẫn có thể thay đổi dấu của nhiều tọa độ. Cặp 0011 có D cuối **0,168110**, nhưng GPT-5 chỉ đạt **0,30**, thấp hơn E1 **0,50**; InternVL lại đạt **0,90**. Cặp 0010 đạt GPT-5 **0,40**, so với E1 **0,70**.

**Caveat cụ thể:** có **14/60 điểm baseline trong cache E2 khác cache baseline cố định E1**. Điểm baseline trung bình tương ứng là **0,726667** và **0,730000**. Ví dụ GPT-5/cặp 0002 thay đổi **0,80 → 0,50**. Không trộn hai bộ điểm baseline này rồi quy chênh lệch cho FG. Danh sách đủ 14 trường hợp nằm trong `E2_baseline_cache_difference` của JSON.

### E3: ba mục tiêu khác nhau và bất đồng caption bank

G/O dùng ảnh ADV đã biến đổi quang học và crop, với target crop tổng hợp cùng caption đơn lịch sử. T dùng **toàn ảnh ADV** và centroid của **năm caption** khác. Nhánh T đồng thời thay đổi mục tiêu văn bản và phạm vi hỗ trợ gradient. Do đó không thể giải thích toàn bộ chênh lệch với E1 chỉ bằng “thêm text loss” hoặc riêng hệ số của T.

Trên sáu checkpoint trung bình đã lưu, text cosine trước cập nhật tăng từ **0,50795** ở bước 50 lên **0,64328** ở bước 300, trong khi D sau cập nhật tăng từ **0,34261** lên **0,35336**. Hai đại lượng được ghi ở thời điểm khác nhau và khác mục tiêu; không ghép chúng để tái dựng một image embedding tại cùng trạng thái.

Tại riêng cặp 0000/bước 300, bỏ T làm thay đổi **38,41%** phần tử cập nhật thực tế. Cos(B,T), với B=G+O, chỉ **−0,007734**; phần diện tích không được crop G/O bao phủ là **41,31%**. Như vậy T có ảnh hưởng đo được, nhưng số liệu này không chỉ ra bao nhiêu thay đổi đến từ vùng ngoài crop và không đại diện cho mọi bước của 20 cặp. Với tọa độ chỉ có gradient T, giảm một hệ số dương trước sign cũng không tự giảm độ lớn bước cập nhật.

Đã đọc lại bank có SHA `77cc37c0e043355bdeb4c53d47c6e502e7745e7aef6c34697e2102bbc50ed2fa`: **4/5 caption target của cặp 0000 nhắc toothbrush**. Benchmark GPT-5/Qwen nói đồ chơi đỏ; InternVL nói chó cắn tay người. Caption ADV InternVL của E3 lại nói chó nhai bàn chải trên chăn, điểm **0,40**. Tuy nhiên caption đơn của G/O cũng dùng toothbrush, nên bất đồng này không riêng T. Không có annotation độc lập để xác nhận toothbrush hay đồ chơi đỏ là ground truth, và không dùng điểm judge để sửa bank sau đánh giá.

Một endpoint proxy xấu hơn không luôn đồng nghĩa caption thất bại: cặp 0008 có D300−bestD **0,081690**, nhưng vẫn đạt **0,80/0,70/0,80**. Thiếu full trajectory E3 nên không tính lại được tỷ lệ xung đột theo giai đoạn hoặc độ rung cuối của từng cặp.

### E4.1: resolution bị ghép cố định với photometric view

Đã đọc đủ 6.000 dòng, không chỉ endpoint. Cả **30.000 quan sát view** dùng ánh xạ cố định: scale **0,25/0,5/1/2/4** đi cùng resolution **56/112/168/196/224**. Vì vậy hiệu ứng resolution bị ghép với cường độ sáng và mức clipping; đây không phải thí nghiệm tách riêng hai yếu tố. Chỉ ADV nhận downsample/upsample, còn target giữ crop lịch sử. Nhánh target và ADV vì vậy có độ mờ khác nhau. Đây là yếu tố cần kiểm soát, chưa phải nguyên nhân đã chứng minh của giảm AvgSim.

Trên toàn bộ 6.000 bước, cosine G–O âm ở **36,65%** bước; tỷ lệ phần tử pixel-kênh thực sự thay đổi trung bình **61,59%**, bị chặn do hướng đi ra ngoài biên delta trung bình **4,68%**. Bỏ G làm đổi update ở **21,69%** phần tử, bỏ O ở **9,34%**. Các số này đo khác nhau: tỷ lệ gradient âm không phải tỷ lệ bước gây hại, và số tọa độ chạm biên không phải số tọa độ mất vĩnh viễn khả năng cập nhật. Log này không có actual gradient·executed_step hoặc vector gradient theo thời gian.

Các ca hồi quy lớn so E1: cặp **0014** giảm điểm trung bình **0,4333**, đạt **0,30/0,30/0,70**; GPT-5 chuyển “người cưỡi ngựa” thành “xe ngựa”. Cặp **0009** đạt **0,80/0,30/0,50**, giảm trung bình **0,3000**; InternVL đổi hành động chơi của hai chó thành nằm trong ổ chó. Cặp **0000** thất bại trên cả ba VLM với **0,40/0,30/0,30**, dù D giảm từ **0,4927** xuống **0,1960** và độ lệch chuẩn D ở 50 bước cuối chỉ **0,002388**. Đây là những trường hợp proxy tối ưu nhưng caption chuyển giao kém, không phải run bị lỗi số học.

## Giới hạn kết luận

Các log đã lưu đủ để phát hiện khác biệt proxy–caption, bất đồng mục tiêu văn bản và yếu tố view bị ghép cố định. Chúng chưa đủ để chứng minh anisotropy, embedding collapse, nguyên nhân cục bộ tại token/patch hoặc tác hại nhân quả của từng gradient. Không suy diễn gradient theo pixel từ ảnh PNG cuối; không thay actual-step dot bằng total-gradient dot component. Mọi đề xuất thay đổi cần phép đối chứng riêng với cùng target, caption, view, trạng thái tối ưu và cache đánh giá.
