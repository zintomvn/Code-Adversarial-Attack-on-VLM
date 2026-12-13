# Exp26 — CERT: ghép local theo entity–relation, tránh conflict với OSR

Ngày 12/12/2026. Trạng thái: đã thiết kế, **chưa chạy**. Dùng số 26 vì Exp20–25 đã là tên của thiết kế hoặc lượt chạy cũ.

**Mục tiêu:** kiểm tra trên 5 cặp xem loss và gradient có tối ưu không khi (1) tăng lên 10 spatial view, (2) ghép local theo entity–attribute–relation của ảnh đích, (3) loại các cặp ghép ngược hướng với G hoặc O ngay trong transport. Chưa kết luận được AvgSim/ASR.

## 1. Ba vấn đề, đo lại trên log

| Vấn đề | Bằng chứng | Kết luận |
|---|---|---|
| Gradient conflict | Exp22, 20 cặp, bước 151–300: cos(O, local) = −0,156 [−0,179; −0,134], âm ở **20/20 cặp** và 75% số bước. cos(G, O) = +0,015 [−0,045; 0,075]. | Conflict nằm giữa **local và OSR**, không phải G và O. PCGrad cho G–O sẽ sửa sai chỗ. |
| Chưa có spatial crop | Exp16: 5 view dùng chung 1 crop mỗi bước. Exp15 (5 crop khác nhau): cặp view có cosine âm tăng từ 12,6% lên 23,2%, D gần như không đổi (0,1863 so với 0,1873). | Tăng lên 10 crop phải đi kèm đo conflict giữa các view. |
| Compositional drift | n=100: cặp 8, 39, 61, 99 giữ được vật thể nhưng mất quan hệ hoặc bị nền chiếm chỗ. Exp1/Exp16 không có local loss; Local OT chia khối lượng đều cho 10 cụm, không phân biệt vật chính và nền. | Mỗi entity của ảnh đích phải được bảo đảm một phần khối lượng transport. |

Exp19 đã loại momentum và chưa thấy lợi ích của bước lớn, nên Exp26 giữ α=1, μ=0.

**Cách giải thích đang kiểm tra:** Exp22 chọn cặp ghép theo độ giống với ảnh nguồn sạch. Vùng nguồn vốn giống vùng đích nào thì ghép vào đó (thường là nền), nên local giữ lại cấu trúc nguồn trong khi OSR đẩy ra khỏi nguồn. Đây là giả thuyết, chưa chứng minh.

## 2. Ý tưởng

> Local OT chọn cặp ghép theo *độ giống*. CERT chọn cặp ghép theo *độ giống, đúng bố cục, và không cản G hoặc O*.

1. **Nút = entity kèm attribute.** Lấy từ caption LLaVA độc lập của ảnh đích ("two white horses", "red feathers", "a carriage"), định vị trên patch ảnh đích, thêm 4 nút bối cảnh. Entity nhận 60% khối lượng, bối cảnh 40%.
2. **Cạnh = relation.** Khi ghép, vị trí tương đối giữa các entity phải khớp ảnh đích. Loss khớp thêm vector hiệu giữa hai entity.
3. **Phía đích bắt buộc, phía nguồn nới lỏng.** Entity nào của đích cũng phải được ghép; patch nguồn không hợp thì được bỏ.
4. **Conflict trong chi phí transport.** Với patch i và nút k, so hướng kéo i→k với hướng giảm của G và của O tại chính token đó. Ngược hướng thì tăng chi phí, khối lượng tự chuyển sang cặp khác.

Công thức: `C = C_giống + 0,5·C_bố cục + C_conflict`, `T* = Sinkhorn(C)`; `L = Σ T*(1 − cos) + 0,5·L_relation`. T* không nhận gradient. Gradient local được chuẩn về 0,3 lần norm của G+O ở mọi nhánh có local, nên khác biệt giữa các nhánh không phải do trọng số.

Phần caption chỉ quyết định *vùng nào quan trọng*; nội dung cần khớp vẫn là đặc trưng ảnh. Lý do: điểm judge đi theo độ khớp với ảnh đích (ρ=+0,41/+0,33), yếu hơn nhiều với caption (+0,11/+0,12), và tăng trọng số caption (T60, MC3, CTPL) đều không giúp.

## 3. Độ mới

| Paper | Đã có | Exp26 khác ở |
|---|---|---|
| FOA, [IAU-FOA](../../papers/IAU-FOA_2026.md) | OT giữa các cụm, khối lượng đều; nới ràng buộc theo *độ giống* | Khối lượng theo entity; nới theo *conflict gradient*; đích bắt buộc |
| [MPCAttack](../../papers/MPCAttack.md) | Contrastive trên đặc trưng global ghép | Không có local hay relation |
| [O-Attack](../../papers/O-Attack.md) | Nhiều lớp, dropout, đồng thuận trung bình–phương sai; 10 view | Không có ghép patch. **10 view không phải điểm mới** |
| [PRAF](../../papers/PRAF-Attack.md) | Gradient để chọn *lớp*; patch cùng vị trí | Gradient để chọn *cặp patch–entity*; không cần cùng vị trí |
| [SPARK](../../papers/SPARK.md) | Mạng sinh điểm khởi tạo | Không liên quan |
| [DFRA, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149920) (mới, chưa có trong papers) | Khớp ma trận Gram và attention giữa các vùng; mask chung | **Relation đã có người làm.** CERT dùng relation để ràng buộc transport giữa các entity |
| [TGGR, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/37436) | Bỏ phần gradient ảnh ngược với text, sau khi tính | CERT tránh conflict trước khi sinh gradient, ở mức cặp token |
| [GDA](https://arxiv.org/html/2602.09431) | Cụm từ caption → tập patch, untargeted | Định vị cụm từ không phải điểm mới |

**Điểm có thể nhận là mới:** dùng tính tương thích bậc nhất với G và OSR làm chi phí transport giữa patch và entity đích. Tìm kiếm đã làm là có giới hạn; chưa đọc được toàn văn TGGR và DFRA (chỉ slide), nên chưa thể khẳng định là đầu tiên.

## 4. Bốn nhánh

| Nhánh | 10 view | Local | Entity–relation | Conflict | Trả lời câu hỏi |
|---|:-:|:-:|:-:|:-:|---|
| `E26A_10V` | ✓ | | | | 10 view có tốt hơn Exp16 không? |
| `E26B_10V_OT` | ✓ | OT khối lượng đều, 10 cụm | | | Local thường có conflict với OSR không? |
| `E26C_10V_ERT` | ✓ | ✓ | ✓ | | Entity–relation có giữ bố cục tốt hơn không? |
| `E26D_10V_CERT` | ✓ | ✓ | ✓ | ✓ | Chi phí conflict có giảm conflict thật không? |

Exp16 không chạy lại: đã có khoảng cách D cuối và ảnh của đúng 5 cặp. Năm cặp FOA 0, 10, 11, 12, 18, như Exp19. 300 bước, ε=16, chiếu pixel hợp lệ như Exp16. 10 view = 5 mức sáng × 2, **mỗi view một crop riêng**; đích là trung bình 10 crop của ảnh đích, cùng kỳ vọng với một crop nhưng ít nhiễu hơn. `E26B` là OT kiểu FOA, không trùng từng byte với baseline Local OT.

## 5. Quy tắc quyết định (khóa trước khi chạy)

Ở bước 300; conflict lấy trung bình bước 151–300. "Độ phục hồi" = (ảnh tấn công − ảnh nguồn)/(ảnh đích − ảnh nguồn), đo cùng một cách ở mọi nhánh.

| Giả thuyết | Đạt khi | Loại khi |
|---|---|---|
| H1: 10 view tốt hơn Exp16 | khoảng cách D của nhánh 10V thấp hơn ≥0,005 | cao hơn ≥0,005 |
| H2: CERT giảm conflict local–OSR | cos(O, local) của CERT cao hơn OT ≥0,05 trung bình **và** cao hơn ERT ở ≥4/5 cặp | CERT không cao hơn OT |
| H3: giữ bố cục tốt hơn | độ phục hồi entity và relation của CERT cao hơn 10V ≥0,05, ở ≥4/5 cặp, **và** khoảng cách D không xấu hơn quá 0,01 | entity hoặc relation không cao hơn 10V |

- **H2 và H3 đạt:** chạy 20 cặp có caption, so Local OT.
- **H2 đạt, H3 không:** conflict giảm nhưng không giúp bố cục; dừng local loss trên ba CLIP này.
- **H2 không đạt:** ý tưởng chính sai; không chỉnh tham số để cứu.

G, O, D và độ phục hồi đều đo trên ba CLIP dùng để tối ưu, nên chỉ quyết định có chạy tiếp hay không. Nếu MoLab đã có sẵn CLIP-L/14-336 hoặc SigLIP2, chương trình đo thêm trên đó; không tải mới. Ở lượt 20 cặp, mỗi VLM tự mô tả ảnh đích sạch làm chuẩn và gpt-4o-mini chấm.

## 6. Rủi ro

- **Lịch sử không thuận lợi:** SPAN, CTPL, MC3, LOCAL_NCE và Exp22 đều không cải thiện. Khả năng H3 trượt là đáng kể.
- **Conflict chưa chắc là nguyên nhân gây lỗi caption.** Phân tích 250 cặp không thấy conflict G–O dự báo điểm. Conflict local–O chưa từng được kiểm tra với điểm.
- **Định vị entity bằng CLIP còn nhiễu**, nhất là B/32 (49 patch). Chương trình lưu ảnh heatmap để xem bằng mắt.
- **Relation chỉ gồm vị trí tương đối và hiệu đặc trưng.** Hành động như "cutting" không được biểu diễn trực tiếp.
- Đồ thị entity của 5 cặp do tôi tách tay từ caption LLaVA; cần tự động hóa trước khi mở rộng.
