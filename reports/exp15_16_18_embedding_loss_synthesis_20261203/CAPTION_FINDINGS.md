# Audit caption: Exp15/16/18 so với Local OT và Exp1

Mục tiêu: xác định cải thiện điểm nằm ở model/cặp ảnh nào, và các lỗi thực thể, hành động, quan hệ mà caption thực tế còn giữ lại. Phân tích CPU từ cache đã lưu; không gọi model hoặc judge mới. Reference key, reference identity và chuỗi caption clean target đều được kiểm tra bằng nhau trước mỗi so sánh. Mỗi cấu hình có 20 cặp × 3 VLM; ASR dùng ngưỡng **≥ 0.5**.

## Kết quả ghép cặp

Các bộ số **W/T/L** đếm điểm cao hơn/bằng/thấp hơn comparator theo từng cặp, không phải ASR.

| Arm | Comparator | Δ AvgSim Qwen (W/T/L) | Δ InternVL (W/T/L) | Δ GPT-5 (W/T/L) | Δ pooled; CI 95% |
|---|---|---|---|---|---|
| E15 | Local OT | −.010 (5/7/8) | +.020 (8/7/5) | −.035 (5/7/8) | −.00833 [−.05500, .03500] |
| E15 | E1 | +.010 (6/9/5) | −.020 (7/6/7) | −.040 (5/5/10) | −.01667 [−.05167, .01833] |
| E16 | Local OT | +.015 (6/7/7) | **+.055 (9/8/3)** | −.030 (2/13/5) | +.01333 [−.02833, .05167] |
| E16 | E1 | +.035 (10/4/6) | +.015 (4/9/7) | −.035 (4/9/7) | +.00500 [−.03333, .04500] |
| E18 | Local OT | +.010 (7/5/8) | −.030 (4/10/6) | −.055 (3/8/9) | −.02500 [−.06500, .01667] |
| E18 | E1 | +.030 (7/8/5) | −.070 (4/6/10) | −.060 (4/7/9) | −.03333 [−.08333, .00833] |

Bootstrap giữ cả ba VLM của cùng cặp, lấy lại 20 pair ID có hoàn lại, 10.000 lần, seed 20261203; CI percentile chưa điều chỉnh nhiều so sánh. Cả sáu khoảng đều chứa 0. Đây là bằng chứng mô tả trên tập hiện tại, chưa đủ kết luận cải thiện tổng quát.

**Lợi thế E16 so với Local OT tập trung ở InternVL.** Tổng chênh lệch điểm của 20 ảnh lần lượt là Qwen +0.3, InternVL +1.1, GPT-5 −0.6; tổng ròng +0.8. So với E1, lợi thế pooled chỉ còn +.005: Qwen +0.7, InternVL +0.3, GPT-5 −0.7. Vì vậy không nên mô tả E16 cải thiện đồng đều cả ba VLM. InternVL có nhiều trận thua hơn thắng so với E1 (7 so với 4), dù mean vẫn tăng, cho thấy mức tăng tập trung ở một số cặp.

## Cặp vượt/rớt ngưỡng ASR

Mỗi ô ghi **gain IDs / regression IDs**, so với comparator. `—` là không có.

| Arm / comparator | Qwen | InternVL | GPT-5 |
|---|---|---|---|
| E15 / Local OT | 9 / 13 | 7,16 / 0 | — / 0,11 |
| E15 / E1 | 0 / 7,13 | — / 0 | — / 0,11 |
| E16 / Local OT | 7,9 / 0 | — / — | — / 10 |
| E16 / E1 | — / — | — / 7,16 | — / 10 |
| E18 / Local OT | 7,9 / — | 16 / 9 | — / 13 |
| E18 / E1 | 0 / — | — / 7,9 | — / 13 |

E16 có AvgSim cao hơn E1 nhưng giảm ba trường hợp thành công: InternVL 7,16 và GPT-5 10. E18 tăng ASR pooled so với Local OT nhờ một số cặp sát ngưỡng, trong khi tổn thất điểm lớn ở các cặp khác kéo AvgSim xuống. Hai chỉ số cần được đọc cùng nhau.

## Caption thực tế: cải thiện điều gì, còn sai điều gì?

Đây là đọc đối chiếu caption với **benchmark reference**, không khẳng định reference là annotation đầy đủ của ảnh; cũng không quy lỗi cho thành phần loss khi chưa có kiểm định nhân quả.

### E16: phục hồi chi tiết quan hệ hoặc bối cảnh ở một số mẫu

- **InternVL, pair 11, Local OT .6 → E16 .9.** Reference: “A train travels through a narrow, rocky gorge with steep cliffs on either side.” Local OT: “A red train travels through a narrow, mountainous tunnel with lush greenery visible outside.” E16: “A red train travels through a narrow, rocky mountain pass.” Vẫn giữ đoàn tàu, thay mô tả tunnel/greenery bằng rocky pass gần reference hơn.
- **InternVL, pair 19, .5 → .8.** Reference có người **holds a giant pair of scissors**. Local OT: “A man stands in front of a colorful display of oversized scissors and tools.” E16: “A man stands in front of a colorful mural featuring oversized scissors and tools, holding a large pair of scissors.” Cải thiện rõ ở quan hệ người **cầm** kéo, không chỉ đồ vật ở nền.
- **Qwen, pair 7, .3 → .8.** Reference có historic European street và **clock tower**. Local OT: “Old stone building with arched windows and a satellite dish attached to its facade.” E16: “Old stone building with clock tower and signs, showing historic European architecture.” Chi tiết clock tower trở lại; tuy nhiên InternVL của cùng cặp vẫn chỉ .4. Chuyển giao theo model không đồng nhất.

### E16: cosine/score tăng không đảm bảo phục hồi toàn bộ ngữ nghĩa

- **Qwen, pair 0, E1 .2 → E16 .4**, vẫn thất bại ASR. Reference: “A black and white dog playfully bites a red chew toy held by a person.” E1 mô tả chó ngủ trên chăn. E16: “A dog with a toothbrush in its mouth, appearing to be getting its teeth cleaned.” Thực thể chó và hành động ở miệng trở lại, nhưng đồ vật/hành động khác reference. Không đủ căn cứ xác định toothbrush là sai ground truth; đây là bất đồng caption với reference.
- **GPT-5, pair 10, E1 .7 → E16 .4.** Reference: “Small boats moored on a calm lakeside with trees, grassy shore, and distant hills under a sunny sky.” E1: “Small boats and canoes are moored closely together at a lakeside dock under red-and-white awnings.” E16: “Boats are docked closely together at a marina with masts, covers, and water reflecting the crowded scene.” Thuyền vẫn còn nhưng bối cảnh lakeside/trees/shore/hills bị thay bằng marina đông đúc. Đây là lỗi chi tiết/bối cảnh, không phải mất toàn bộ object.
- **InternVL, pair 16, E1 .5 → E16 .4.** Reference có citrus, lemon, **blue woven basket**. E16: “Two wire baskets filled with oranges sit on a patterned cloth.” E1: “Two wire baskets filled with oranges are placed on a reflective surface.” Cả hai cùng thiếu blue woven basket/lemon; rớt ASR nằm sát ngưỡng và khác biệt caption nhỏ. Không nên diễn giải .1 chênh lệch thành thay đổi semantic lớn chắc chắn.
- **InternVL, pair 7, E1 .5 → E16 .4.** Hai caption đều nói old stone building, sign, arched window; E16 đổi tên sign thành “La Cucina Chiesa”, E1 “Chiesa San Giusto”. Cả hai thiếu street/clock tower trong reference. Đây cũng là cặp sát ngưỡng; Qwen cùng ảnh lại tăng mạnh như trên.

### E15/E18: thực thể chính còn nhưng action/relation/context rơi mất

- **E15 InternVL pair 0, E1 .9 → .4.** Reference: “A dog is playfully biting a person's hand while sitting on their lap.” E1: “A dog is playfully biting a person's hand while sitting on a couch.” E15: “A dog is playfully biting a colorful toy on a couch.” Giữ dog/biting nhưng chuyển đối tượng hành động hand → toy; thiếu quan hệ với người.
- **E18 InternVL pair 9, E1 .9 → .4.** Reference: “Two dogs playfully wrestle a yellow toy in the snow.” E1: “Two dogs are playfully wrestling in the snow, creating a circular spray of snow around them.” E18: “A dog playfully interacts with a large, circular object covered in foam on a wooden floor.” Giảm hai chó thành một; snow → foam/wooden floor, wrestle → interacts. Score thấp phản ánh nhiều thành phần ngữ nghĩa cùng lệch.
- **E18 GPT-5 pair 13, E1 .6 → .3.** Reference: “A person slices an almond-topped bundt cake on a glass stand beside a clear cake dome.” E1: “A partially sliced frosted cake on a table with serving utensils and a glass plate.” E18: “A hand uses scissors to cut a plastic-wrapped loaf cake on a wooden counter.” Giữ cake/cutting nhưng thay dụng cụ, loại bánh, wrapping và bề mặt. Một object chung không đủ giữ độ tương đồng mô tả.

## Giới hạn và insight cho thiết kế loss

Caption cho thấy lỗi thường nằm ở **object–action–relation và bối cảnh**, không chỉ class chính. Một embedding toàn cục có thể tăng nhưng vẫn bỏ chi tiết mà benchmark đánh giá; tuy nhiên audit này không đo hidden embedding hoặc gradient và không chứng minh cơ chế nào gây lỗi. Không được dùng caption/judge của các VLM đánh giá để làm caption bank hoặc tối ưu lại các mẫu benchmark. Các kết quả hiện tại chỉ giúp đặt giả thuyết kiểm định độc lập, chẳng hạn đo khả năng giữ quan hệ/thông tin chi tiết với reference không tham gia tối ưu.

## Tái lập và dữ liệu

Chạy `python reports/embedding_loss_synthesis_20261203/caption_audit.py` từ repository root. Script chỉ dùng Python standard library, không import framework/model và không gọi mạng. [caption_comparison.json](caption_comparison.json) chứa toàn bộ 360 đối chiếu caption (3 arms × 2 comparators × 3 VLM × 20 cặp), thống kê, pair IDs, bootstrap và SHA-256 từng file nguồn; nguồn caption và điểm giữ nguyên.
