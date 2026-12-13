# Exp3: loss, gradient và khoảng cách tới target

**Kết luận có bằng chứng:** text-centroid loss T có ảnh hưởng đáng kể đến cập nhật pixel, nhưng tăng text cosine chưa đi kèm cải thiện tương ứng của cosine full-image/fused target. Chưa đủ dữ liệu để kết luận T gây giảm điểm caption hoặc gây embedding collapse.

## Phạm vi dữ liệu

Chưa khôi phục được 6.000 dòng trajectory gốc. Phân tích hiện dùng sáu checkpoint trung bình trên 20 cặp (1, 10, 50, 100, 200, 300), bảng D1/D300/bestD của 20 cặp, một dòng đầy đủ pair 0000 bước 300 và snapshot pair 0003 bước 200. Đã khôi phục và ghép đủ 60 score Exp3 cùng reference/candidate caption, và 60 score baseline. Các số này là log/cache của lần chạy cũ, không phải lần chạy model mới. `input_manifest.json` ghi SHA256 dữ liệu đầu vào.

Không tính hoặc suy diễn phase 1–25/26–150/151–300, tỷ lệ xung đột qua toàn bộ bước, best-step hay dao động last-50 từ sáu checkpoint. Không coi 6.000 bước là 6.000 mẫu độc lập. Đơn vị đánh giá là 20 cặp ảnh.

**Căn chỉnh thời gian:** G/O/T, text cosine, view cosine và gradient ở dòng k đo trước update, tại delta(k−1). `fixed_distance_after` đo sau update, tại delta(k). Vì vậy text cosine và fused cosine cùng dòng không được dùng để tái dựng hình học của cùng một image embedding. Với đủ trajectory, text cosine dòng k+1 mới cùng delta với distance dòng k.

## Công thức và mục tiêu

Exp3 giữ global G và OSRT O của Exp1, thêm T = mean trên ba surrogate của `1 − cos(full_adv, normalized_centroid_5_target_captions)`, hệ số 1. G dùng năm view brightness + một crop ADV dùng chung mỗi bước; O cùng view đó, beta=1. Target G/O có crop riêng, fusion 0,6 image + 0,4 caption gốc. T dùng full image, không crop và năm caption centroid khác với caption đơn của G/O.

Gradient tổng là g = gG + gO + gT; update thực tế là `clip(delta − sign(g), −16,16)`. Hệ số loss bằng nhau không có nghĩa đóng góp gradient bằng nhau. Giá trị scalar G âm và T dương cũng không trực tiếp đo ảnh hưởng đến update.

## Diễn biến tại sáu checkpoint

| Bước | T trước update | Text cosine trước update | D full sau update | Cosine fused sau update | Cosine target các view | T/G: tỷ số norm trung bình |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,88938 | 0,11062 | 0,59073 | 0,40927 | 0,42379 | 0,6925 |
| 10 | 0,68991 | 0,31009 | 0,44726 | 0,55274 | 0,49015 | 0,3020 |
| 50 | 0,49205 | 0,50795 | 0,34261 | 0,65739 | 0,67650 | 0,3372 |
| 100 | 0,42743 | 0,57257 | 0,34905 | 0,65095 | 0,73133 | 0,5081 |
| 200 | 0,38019 | 0,61981 | 0,34707 | 0,65293 | 0,75569 | 0,4384 |
| 300 | 0,35672 | 0,64328 | 0,35336 | 0,64664 | 0,76271 | 0,7716 |

T tiếp tục giảm sau bước 50, và view target cosine tiếp tục tăng, trong khi full fused cosine giảm từ 0,65739 xuống 0,64664. Đây là dấu hiệu các proxy đang tiến theo những mục tiêu khác nhau, không phải bằng chứng nhân quả chống lại T. D tại bước 50 chỉ là thấp nhất trong sáu checkpoint trung bình đã lưu, không phải global minimum của đường chạy.

Tỷ số norm trung bình T/G cuối chạy khoảng 0,772, so với 0,337 tại bước 50. Đây là **tỷ số của hai norm đã lấy trung bình**, không phải trung bình tỷ số của 20 mẫu. Không có cơ sở tính T/B toàn tập từ cosine G–O trung bình: phải ghép norm và dot đúng từng mẫu.

## Bằng chứng pixel thực tế: pair 0000, bước 300

- norm T = 0,0007029; norm G = 0,0016601; T/G = 0,4234. Với B = G+O, norm B = 0,0017539 và T/B = 0,4008.
- cos(G,T) = −0,004642; cos(O,T) = −0,005272; cos(B,T) = −0,007734: gần vuông góc, hơi âm. Không được diễn giải là xung đột hướng mạnh trên toàn vector.
- Nếu bỏ T ngay tại trạng thái này, **38,41% phần tử pixel-channel có update thực tế khác**; sign tổng đổi 39,88%. T vì vậy không phải thành phần vô tác dụng.
- Trong các tọa độ cả hai gradient khác 0, G/T trái dấu 49,75%; O/T trái dấu 50,34%. Vector gần vuông góc vẫn có rất nhiều tọa độ trái dấu.
- Crop G/O không phủ 41,31% diện tích ở bước này; T có nhánh full image. Một phần ảnh hưởng của T có thể là mở rộng vùng cập nhật, không chỉ đổi hướng trong crop. Log scalar không tách riêng được bao nhiêu sign flip nằm ngoài crop.
- 8,49% tọa độ đang ở bound, nhưng chỉ 3,73% bị chặn vì yêu cầu đi ra ngoài bound. Không thể nói toàn bộ pixel ở bound đã mất khả năng cập nhật. Tỷ lệ image ngoài [0,255] trước encoder là 23,14% tại riêng snapshot này; không đại diện cho toàn bộ 20 mẫu.

Các tỷ lệ update trên đo **phần tử delta theo kênh màu**, sau delta-only projection; không bảo đảm cùng tỷ lệ pixel nhìn thấy thay đổi trong PNG đã clamp hoặc trong input encoder. Đặc biệt vùng source+delta ngoài [0,255] có thể bị clamp tiếp.

`total_gradient_dot_component` dương cho G/O/T tại snapshot này. Điều đó chỉ nói hướng `−g` là descent direction cục bộ của từng thành phần trong plain GD vô cùng nhỏ; không chứng minh update sign + projection giảm từng loss. Leave-one-out pixel update là counterfactual tại cùng một bước, không phải ablation chạy lại 300 bước hay tác động đến caption.

Snapshot pair 0003 bước 200 cho kết quả tương tự về độ lớn ảnh hưởng: T/G = 0,7279; T/B = 0,6469; cos(B,T) = −0,004787; bỏ T đổi 38,19% update. Hai snapshot không đủ đại diện cho toàn bộ dữ liệu.

**Cơ chế cần ưu tiên kiểm tra:** tại tọa độ ngoài crop có gB = gG+gO = 0, với mọi lambda > 0, `sign(gB + lambda*gT) = sign(gT)`. Do đó giảm weight hoặc norm-cap T không giảm độ lớn bước trên tọa độ chỉ có T: bước vẫn alpha=1 nếu gT khác 0 và chưa bị projection chặn. Norm cap chỉ có thể điều chỉnh cạnh tranh hướng trong vùng có gradient khác cùng hoạt động. Muốn kiểm soát chuyển động chỉ do T cần kiểm tra riêng T dùng cùng crop, spatial gate hoặc step map sau sign. Các lựa chọn này cần ablation riêng; không suy diễn rằng toàn bộ 38,41% thay đổi là ngoài crop.

## Caption và kết quả cuối

Summary đã lưu cho Exp3: GPT-5 0,730; InternVL 0,665; Qwen3-VL 0,650; pooled 0,68167 và ASR≥0,5 = 90%. Baseline Local OT tương ứng 0,750 / 0,715 / 0,725; pooled 0,730 và ASR≥0,5 = 93,33%. Reference là caption clean target do chính VLM được chấm sinh; judge gpt-4o-mini.

Chênh lệch này cho thấy toàn bộ cấu hình Exp3 chưa vượt baseline trong lần chạy, nhưng không tách riêng hiệu ứng T khỏi các thành phần khác. Trên 60 so sánh pair×VLM, Exp3 thắng 14, thua 32 và hòa 14. Khi trung bình ba VLM trước rồi so 20 cặp, Exp3 thắng 4, thua 13 và hòa 3.

**Cosine surrogate cuối chạy chưa dự báo được caption tốt hơn trong tập này:** Pearson giữa `1−D300` và điểm caption trung bình ba VLM là −0,02067 trên n=20. Đây là liên hệ gần 0 của proxy fused-target, không phải tương quan text-centroid cosine (không có text cosine cuối từng mẫu). Không có kiểm định ý nghĩa hay kết luận áp dụng ngoài 20 cặp. Tương quan giữa regret `D300−bestD` và điểm caption là +0,37935; vì vậy không thể dùng best-D để khẳng định caption tốt hơn nếu chưa caption checkpoint đó.

Cả 20 mẫu có D300 thấp hơn D1, nhưng cả 20 đều có D300 lớn hơn bestD đã ghi. Regret trung bình 0,05307. Bảng `per_pair.csv` giữ D1/D300/bestD, pixel magnitude, ba score, baseline và chênh lệch. `captions_scores.csv` giữ đủ reference/candidate để đọc trực tiếp thông tin nào được giữ hoặc mất; không tự động gắn nhãn “mất ngữ nghĩa” chỉ từ cosine.

### Ba ví dụ nội dung cụ thể

Caption bank năm câu có SHA256 `77cc37c0e043355bdeb4c53d47c6e502e7745e7aef6c34697e2102bbc50ed2fa`, khớp pin Exp3. Đây là năm câu sinh từ cùng LLaVA, không phải năm mô hình độc lập.

- **Pair 0000:** bốn trong năm câu bank nhắc toothbrush; câu còn lại nói chó ngồi trên bàn với bàn tay người. Reference GPT-5 và Qwen nói red toy; reference InternVL nói chó cắn tay người. Adv InternVL lại nói “chewing on a toothbrush while lying on a blanket”; Qwen chuyển thành chó ngủ. Score lần lượt GPT-5/InternVL/Qwen = 0,4/0,4/0,2. Đây là bất đồng có hệ thống giữa bank và benchmark reference; centroid không tự giải quyết bất đồng nhờ lấy trung bình. Chưa có annotation độc lập để khẳng định toothbrush hay red toy là ground truth. Caption đơn của G cũng dùng toothbrush, nên bất đồng này không riêng T. Không dùng judge để sửa bank sau khi xem điểm.
- **Pair 0007:** bank có nội dung clock/street phù hợp target. Adv GPT-5 giữ narrow European street, balconies, clock (0,8), Qwen giữ clock tower nhưng mất street/colorful buildings (0,7), InternVL chỉ còn old building, clock, balcony/statue (0,4). Cùng tín hiệu surrogate vẫn chuyển giao khác nhau theo VLM.
- **Pair 0014:** bank mô tả riding horse phù hợp target. GPT-5 và Qwen adv vẫn giữ rides horse (0,8), InternVL chuyển quan hệ thành stands near a horse (0,7). Bank đúng object/action chưa bảo đảm mọi model giữ quan hệ hành động. Không thể quy nguyên nhân riêng cho T từ một caption cuối.

## Ưu tiên kiểm tra tiếp theo

### Embedding: điều gì đo được và chưa đo được

Ba nhóm cosine khác mục tiêu: G kéo feature của crop/brightness ADV tới fused target đã crop + caption đơn; T kéo full ADV tới centroid năm text; distance đo full ADV tới fused full target + caption đơn cố định. Giá trị cao của một nhóm không có tính chất bảo đảm hai nhóm còn lại cùng tăng. Các vector raw/unit embedding không được lưu, nên không tính được spectrum, covariance, common direction hoặc góc image–text thực của từng mẫu từ log này. Unit norm bằng 1 là chuẩn hóa theo thiết kế, không phải bằng chứng collapse. D300 nằm trong khoảng 0,26975–0,40556 cũng không chứng minh được hình học phân bố vector. Muốn kiểm tra cần đo riêng trong MoLab với encoder held-out; phân tích hiện không tạo các phép đo mới.

1. Cố định cùng caption/reference/view để tách tác động do đổi caption semantics khỏi tác động do weight T; so với Exp1 cùng cặp, seed và budget.
2. Ablate norm cap T theo một tỷ lệ của norm G thay vì coi lambda=1 là cân bằng gradient. Đây là giả thuyết thử nghiệm, chưa có bằng chứng cải thiện điểm caption.
3. Có thể thử hinge text alignment được hiệu chuẩn từ cosine clean target–text, tránh ép cosine tới 1 khi image/text tự nhiên không đạt mức đó. Cần đo reference surrogate trong MoLab trước.
4. Chỉ nghiên cứu whitening sau khi có covariance và spectrum của embedding độc lập. Log hiện tại không chứng minh anisotropy hay collapse. Contrastive text margin với negative độc lập cũng chỉ là giả thuyết, cần lọc false negative và không dùng judge làm feedback optimizer.

Không đổi code attack hoặc chạy thêm model trong phân tích này. Script `src/exp/analysis/exp3_diagnostics.py` có chế độ strict cho đủ 20×300 dòng và `--partial --audit-root` cho phạm vi audit hiện có; strict mode từ chối dữ liệu thiếu.

## Nguồn nghiên cứu để đặt giả thuyết

[PCGrad](https://arxiv.org/abs/2001.06782) nghiên cứu can thiệp gradient đa mục tiêu; không chứng minh rằng projection gradient T sẽ cải thiện targeted VLM caption trong cấu hình này. [The Double-Ellipsoid Geometry of CLIP](https://proceedings.mlr.press/v267/levi25b.html) là nguồn về hình học hai modality; không thay thế việc đo covariance/spectrum của checkpoint và bộ ảnh đang dùng. Những nguồn này hỗ trợ thiết kế phép kiểm tra, không phải bằng chứng thực nghiệm mới của Exp3.
