# Audit Exp7 và Exp4.1 so với Exp1

Phạm vi: diff source thực tế, frozen code xuất từ MoLab và 40 trajectory × 300 bước đã tải về. Không chạy model hoặc sửa attack trong audit này. Số liệu và SHA từng trajectory nằm trong [implementation_audit_metrics.json](implementation_audit_metrics.json).

## Sai yêu cầu ở Exp7

Người dùng không yêu cầu bỏ crop adv. Bản đã chạy thay `cropped=source_crop(view)` bằng `cropped=view`. Đây là diễn giải sai của assistant. Kết quả Exp7 này không kiểm tra được việc giữ crop để tính loss nhưng đổi cách phân bố gradient/cập nhật lên ảnh gốc. Kết quả gốc vẫn được giữ để đối chiếu, không đổi tên hoặc sửa receipt/protocol lịch sử.

Câu giải thích trước đó của assistant về “resize gradient để phân bố lên toàn ảnh” chỉ là một cách diễn giải khả dĩ, chưa phải protocol đã được người dùng xác nhận; không được tự triển khai tiếp theo diễn giải đó.

## Những gì thực sự đổi

| Thành phần | Exp7 đã chạy | Exp4.1 đã chạy |
|---|---|---|
| View adv lấy gradient | Full photometric frame thay vì random crop | Photo → random crop resize224 như Exp1 → resizeR → resize224 |
| Brightness và RGB | Giữ năm scale 0,25/0,5/1/2/4, RGB gain có seed | Giữ, nhưng ghép cố định scale với R theo cùng index |
| R | Không có multi-resolution | 56/112/168/196/224 |
| Target trong loss | Vẫn random target crop của Exp1 | Vẫn random target crop, không down/up theo R |
| Model-weight controller | Giữ công thức, nhưng history và gradient thấy cùng ảnh nên trọng số gần đều | Giữ công thức, rewards khác vì gradient view bị down/up |
| Nhiễu và update | Delta cùng kích thước ảnh; autograd từ full view | Delta cùng kích thước ảnh; autograd qua crop và resize, không resize thủ công gradient |

Đổi code ngoài các nhánh này là chọn config, metadata, verifier, logging gradient/geometry và orchestration. Hàm diagnostics dùng no_grad và tensor tách, không ghi ngược vào delta hoặc gradient của optimizer.

## Những gì không đổi

models.py, core.py, artifact_utils.py và cả ba file vendor khớp byte/SHA với Exp1. Giữ input/bank pins, ba CLIP/revision, image normalizer, single-caption text embedding, fusion 0,6 image + 0,4 text, source reference toàn ảnh sạch, target crop seed và lịch photo/RGB seed. G vẫn negative weighted model sum, O vẫn model mean, trung bình năm views. Beta=1, alpha=1 pixel, epsilon=16, momentum=0, 300 bước. Không thêm Local OT, text-centroid hoặc fine-grained loss. Cách clamp/save giữ nguyên. Reference evaluation của cả 120 dòng mới khớp cache Exp1, baseline captions và scores không tái sinh.

## Hệ quả đã đo của việc bỏ crop ở Exp7

1. **Controller thực tế gần mất khả năng phân biệt model ở gradient stage.** Full-history forward và gradient forward nhận cùng photo nên rewards gần như giống nhau. Sau history update, tỷ số trong controller là r/(r+1e-8), gần 1. Trên 6.000 bước × 5 views × 3 weights của Exp7, mean abs(weight−1)=3,853e−10; max=3,018e−8. Đây là thay đổi hành vi có thật dù không sửa công thức controller. Exp4.1 có mean abs(weight−1)=0,02923.
2. **Bỏ stochastic spatial view adv.** Năm photo vẫn còn nhưng không còn crop adv đổi theo bước; target vẫn crop. Encoder Jacobian, hướng G/O và quan hệ với reference đều đổi. Full adv so cropped target không tự động là lỗi reference, nhưng không còn là geometry của Exp1.
3. **G và O thường chống nhau ở cuối Exp7.** Trên bước 201–300 của 20 mẫu, cosine gradient G/O trung bình −0,2894; 86,7% dòng âm. Exp4.1 tương ứng +0,0688 và 42,0%. Đây là thống kê mô tả raw gradient, không chứng minh rằng conflict gây ra bao nhiêu điểm giảm hoặc actual sign step làm loss nào tăng.
4. **Không phải optimizer ngừng cập nhật.** Exp7 có mean fixed distance 0,5792 → 0,1508, step300 còn 91,06% phần tử delta thay đổi và chỉ 5,25% bị outward-blocked. Nó tối ưu proxy rõ nhưng caption AvgSim chỉ 0,2033. Không được gán thất bại cho gradient bằng 0 hay toàn ảnh bị kẹt ở epsilon.

Không có ablation tách từng hệ quả, nên chưa được khẳng định trọng số gần đều, mất crop diversity hoặc G/O conflict là nguyên nhân duy nhất của thất bại.

## Những điểm cần công khai của Exp4.1

Exp4.1 giữ crop đúng như đã thống nhất, nhưng multi-resolution được hiện thực cụ thể bằng down/up ảnh đầu vào; không tạo encoder/token pyramid hay tính gradient ở kích thước native rồi trải thủ công lên ảnh gốc.

| View | Brightness | Resolution |
|---|---:|---:|
| 1 | 0,25 | 56 |
| 2 | 0,5 | 112 |
| 3 | 1 | 168 |
| 4 | 2 | 196 |
| 5 | 4 | 224 |

Do ghép cố định theo index, view tối nhất cũng có sampling thấp nhất. View224 có brightness4 nên có thể saturation theo clamp như photo gốc. Đây là tương tác cụ thể của resolution và brightness; chưa có ablation permutation để kết luận nó gây giảm điểm. Resize56 rồi lên224 có thể lọc chi tiết, và target không có cùng degradation. Các cơ chế này là giả thuyết hợp lý, chưa là quan hệ nhân quả đã xác minh.

Mean distance Exp4.1 giảm 0,6114 → 0,2186 nhưng AvgSim chỉ 0,6283, dưới Exp1 0,7383. Không có bằng chứng đã đổi loss, caption bank hay model để gây chênh lệch này. Test all224 khớp Exp1 trong arithmetic fixture chứng minh consistency của implementation, không bảo đảm lựa chọn resolution có hiệu quả trên VLM.

## Hướng sửa quy trình

Giữ crop trong forward tính loss của Exp7; viết rõ toán tử ánh xạ gradient/cập nhật muốn so sánh trước khi tạo cấu hình thay thế. Không dùng kết quả E7 sai yêu cầu làm kết luận cho phép so sánh này. Với Exp4.1, có thể kiểm tra riêng permutation scale–resolution hoặc cùng photo cho các resolution, nhưng đó là protocol mới, không âm thầm thay đổi bản đã chạy. Không tự chạy lại trong audit này.
