# Exp22: local hoạt động thật, nhưng chưa cải thiện transfer

Mục tiêu audit: tìm nguyên nhân có bằng chứng cho kết quả Exp22 trước khi thiết kế lại. Đọc **đủ 20 mẫu × 300 bước = 6.000 dòng**, 120 finite-current-panel probes và 60 điểm caption mới. Không chạy encoder, attack, caption hoặc judge. Source SHA, toàn bộ từng mẫu và từng probe ở [exp22_metrics.json](exp22_metrics.json); bảng phẳng ở [per_pair_metrics.csv](per_pair_metrics.csv); tái lập bằng [analyze_exp22.py](analyze_exp22.py).

**Kết luận chính:** local không vô hiệu. Nó thay khoảng 8,26% phần tử cập nhật ở last50, giảm local loss tốt hơn baseline step trong cả 120 probes, nhưng làm G/O kém hơn baseline candidate ở nhiều probe. Đó là trade-off surrogate đo được; không chứng minh trade-off này gây giảm caption. Endpoint chưa vượt E1 hoặc Local OT.

## 1. Phạm vi đúng của thí nghiệm

Production chỉ có **E22A2 projected Euclidean**, không có endpoint C/profile: gate đã loại profile do ảnh hưởng update quá nhỏ ở lambda cố định. Không dùng kết quả A2 để bác bỏ hoặc xác nhận toàn bộ SLCG centered geometry, pre-projection hay stable multi-view teacher bank. Teacher thực tế là full-target K10; năm target views chỉ chẩn đoán. Nhánh local hoàn toàn image–image; G/O/controller vẫn giữ global text fusion E1, nên không gọi toàn pipeline image-only.

Các patch đều unit-normalized; q=WT giữ nguyên norm, không normalize lại. Loss local là masked patch mean của .5 SUM_d(p−q)², trung bình qua ba surrogate và năm views; lambda1 cố định. W và top50%-margin mask tính từ clean source dưới đúng current crop/photo, không phụ thuộc delta. Mask này không chứng nhận objectness/semantic correctness. G/O/local/cosine đo trước update; D đo full ảnh sau update. G/O/local thay theo crop/photo/teacher query từng bước, vì vậy slope dưới đây mô tả trajectory, không chứng minh stationary convergence.

## 2. Local mạnh và ảnh hưởng update ngày càng lớn

| Pha | G | O | local | D post | norm G | norm O | norm local | local/base norm | update thay so base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–25 | −1.52887 | .45159 | .30511 | .49720 | .004319 | .001782 | .002425 | .5263 | 6.05% |
| 26–150 | −2.17145 | .13302 | .27895 | .25260 | .002505 | .001239 | .001593 | .5941 | 7.11% |
| 151–300 | −2.33712 | .06677 | .26707 | .19312 | .001909 | .001090 | .001407 | .6860 | 8.08% |
| 251–300 | −2.35394 | .05956 | .26541 | .18722 | .001823 | .001077 | .001446 | .7156 | 8.26% |

Base là gG+gO; tỷ số là mean từng bước, không phải tỷ số hai norm trung bình. Local làm update thực sau sign/projection khác base, không chỉ khác vector liên tục. Mean L1 chênh lệch update last50 là .15701 đơn vị pixel trên mỗi pixel-channel element.

Mean D bước1→300: **.60834→.18597**, min quan sát trung bình .18199, endpoint regret .00397. Mean last50 D slope −.00009818/bước; G slope −.00040210, O −.00011709, local −.00002223. Mean local bước1→300 .31010→.26578; **10/20 mẫu có local slope last50 dương**, nên đường mean không đại diện mọi mẫu. Không gọi jitter hoặc slope nhỏ là local minimum.

Last50 cosine mean: G–local +.04099, O–local **−.15671**, base–local −.04392; base–local âm ở 55,7% bước. Các con số này xác nhận xung đột hướng liên tục tồn tại, nhưng bằng chứng finite-step dưới đây đáng tin hơn để nói về hệ quả tối ưu.

## 3. Finite probes: local giảm tốt hơn nhưng trả giá ở G/O

Đúng **120 observations = 20 mẫu × các bước1/3/10/50/150/299**. Trong mỗi probe, giữ cùng current crop/photo, fused target, OSRT direction, controller weights và clean W/mask. Trước update, finite-current-panel G/O/local khớp log train tuyệt đối: max sai khác **0**. Không trộn với fixed-step1 panel; panel cố định chỉ phục vụ chẩn đoán convergence.

| Objective, càng thấp càng tốt | mean(with-local − base candidate) | with-local tốt hơn base | kém hơn base | actual with-local tăng so before | base tăng so before |
|---|---:|---:|---:|---:|---:|
| G | +.00150510 | 36/120 | 84/120 | 0/120 | 0/120 |
| O | +.00331445 | 5/120 | 115/120 | 3/120 | 1/120 |
| local A2 | **−.00534609** | **120/120** | 0/120 | 10/120 | 53/120 |

So base, thêm local cải thiện local ở mọi probe nhưng thường giảm mức tiến bộ của G và O. G vẫn giảm ở cả120 bước actual; không diễn giải “G kém base” thành “G tăng”. O thực sự tăng ở3 probes; local thực sự tăng ở10 probes dù vẫn tốt hơn candidate base. Tổng mean chênh lệch G+O+local là khoảng −.00052655: objective tổng có thể thích bước đó trong khi held-out caption không tăng.

Đây là đối chứng **một bước tại cùng trạng thái** và chỉ sáu bước đã đăng ký mỗi mẫu; không phải chạy lại trajectory E1 từ đầu, không phải tần suất finite loss increase trên toàn 6.000 bước. Không dùng nó để gán giảm AvgSim nhân quả cho O conflict hoặc teacher.

## 4. Teacher chưa collapse số học, nhưng supervision khá diffuse

Ở last50, mean entropy W **2.13065** so với log 10=2.30259; exp(mean entropy)=**8.42**. Đây là mô tả độ phân tán trọng số, không phải có 8,42 object. Mean số prototype có top1 assignment là6.20/10; reliable fraction .5034 (B32 có số patch lẻ nên lớn hơn.5); q norm .84804; query variance tổng theo chiều .00817; margin top1–top2 .02974. Chúng gần ổn định giữa các pha vì query chỉ phụ thuộc clean image/crop/photo.

Tất cả60 teacher model–pair có centered rank9, centered energy từ1.88490 đến4.86297; off-diagonal prototype cosine mean .63602, range .45967–.79057. Đây không phải teacher bằng hằng số; cũng không chứng minh prototypes là concepts đúng. Thiếu uniform/shuffled-W production controls và annotation độc lập nên chưa biết correspondence mang thông tin hữu ích hơn query trung bình bao nhiêu.

Với unit p và q chưa normalize:

`0.5 ||p−q||² = 0.5(1+||q||²) − p·q`.

Khi q detach, local là attraction về hướng barycenter với độ mạnh phụ thuộc norm q. Nó không tự tạo ràng buộc object/action/relation; entropy tương đối cao có thể trộn nhiều prototype. Đây là giả thuyết giải thích cần control, không kết luận “teacher collapse” hoặc lỗi semantic đã được chứng minh. Không tăng lambda chỉ để giảm local hơn: nó đã có tác dụng và đã đánh đổi G/O.

Teacher metadata mới cũng có **clean source–target image cosine tại delta0**: mean .45127, range .22094–.66277 trên 20 pair×3surrogate. Đây là bằng chứng image-only ban đầu thực sự, khác D bước1 fused. Không có random-gallery distribution, vectors hoặc covariance nên chưa biết mức đó cao bất thường hay anisotropy; không gọi đây là modality gap.

## 5. Saturation: chưa có bằng chứng pixel đóng băng hàng loạt

Raw epsilon-bound fraction cuối trung bình **9,83%**, last50 mean9,72%; visible candidate đổi61,12% phần tử ở last50. Local gradient ngoài crop union bằng0 toàn 6.000 dòng. Perturbation vẫn đi qua crop, không bị phóng ra toàn ảnh.

Các log Exp22 không lưu photometric clamp masks, outward-blocked fraction hoặc valid-image hidden out-of-range ở từng bước. Không lấy raw epsilon occupancy làm blocked fraction; không gọi38,88% còn lại là “pixel chết”. Visible changed chỉ nói phần tử ảnh clamp thay đổi, không cho biết bao nhiêu gradient bị clipping. Mọi tỷ lệ cập nhật ở đây đếm pixel-channel elements, không phải pixel RGB độc lập.

## 6. Endpoint và regressions theo model

| Model | Exp22 AvgSim / ASR≥.5 | Local OT | E1 | W/T/L so Local OT | W/T/L so E1 |
|---|---|---|---|---|---|
| Qwen3-VL | .735 / 19/20 | .725 /18/20 | .705 /19/20 | 8/5/7 | 7/10/3 |
| InternVL | .690 /17/20 | .715 /18/20 | .755 /20/20 | 6/8/6 | 3/9/8 |
| GPT-5 | .725 /19/20 | .750 /20/20 | .755 /20/20 | 7/4/9 | 6/6/8 |
| Pooled | **.71667 /55/60** | **.730 /56/60** | **.73833 /59/60** | 21/17/22 | 16/25/19 |

Ghép theo cùng pair và reference key/caption. Δmean Exp22–Local OT −.01333, bootstrap95% [−.06333,.03167]; Exp22–E1 −.02167, CI[−.06000,.01833]. Resample 20 pair ID, giữ 3 VLM mỗi pair, 10.000 lần seed 20261204; chưa chỉnh nhiều so sánh. Không khẳng định khác biệt ổn định ngoài 20 pair.

ASR so E1: Qwen không gain/regression; InternVL mất pair0,7,16; GPT mất pair7. So Local OT: Qwen gain7,9 nhưng mất0; Intern mất0; GPT mất7. Lợi thế Qwen không bù tổn thất InternVL/GPT.

### Mẫu0: surrogate tốt nhưng semantic relation thất bại

D300=.16497 (fused cosine≈.83503), mean judge=.4; local/base norm mean .70315, update khác base7,04%.

- Qwen reference: “A black and white dog playfully bites a red chew toy held by a person.” Exp22: “A dog cuddles a cat, both resting together on a textured surface.” Điểm .3, Local OT .8, E1 .2. Thêm cat và đổi hành động; dù hơn E1.1, vẫn thất bại ASR.
- InternVL reference: “A dog is playfully biting a person's hand while sitting on their lap.” Exp22: “A dog is chewing on a blue object while lying on a couch.” .4 so E1.9: mất tương tác với tay người.

### Mẫu7: khác model trên cùng ảnh

D300=.17224, mean judge .53333; local/base norm mean .69231, update khác base8,69%. GPT reference có narrow street/buildings/balconies/church clock tower. Exp22: “Stone building with arched window and multiple shop signs, including a red cross pharmacy sign on the street corner.” .4 so E1.7; clock/balcony bị thay bằng sign/pharmacy. InternVL cũng dưới ngưỡng; Qwen vẫn thành công. Không thể lấy proxy hoặc một model để kết luận chuyển giao chung.

### Mẫu14 và19: object còn, quan hệ/action rơi mất

- InternVL pair14 reference có man in hat **rides a horse**. Exp22: “A horse stands in front of a building with people watching, under a sunny sky.” .5 so E1.9: giữhorse nhưng bỏrider/riding. Đây là tụt mean dù vẫn vượt ngưỡng.
- GPT pair19 reference: “A smiling man in glasses holds an oversized pair of scissors indoors.” Exp22: “A person stands in a shop display of large, colorful scissors and cutting tools.” .6 so E1.9: display giữscissors nhưng mất quan hệholding. Không coi prototype top1 margin là chứng nhận các quan hệ này đã được học.

## 7. Điều có thể thay đổi và điều chưa được phép kết luận

**Đã chứng minh trong log:** local không phải no-op; current finite step thường ưu tiên local hơn G/O; descriptor không collapse hằng số; clean-query supervision khá diffuse; caption transfer chưa tăng. Vì vậy “thêm local lớn hơn” hoặc “sửa optimizer vì gradient không tới pixel” không phải bước tiếp theo được bằng chứng hỗ trợ.

**Giả thuyết cần kiểm định riêng:** barycenter alignment chủ yếu giữ appearance chung thay vì relation; mask ưu tiên patch dễ/đậm background; raw metric Euclidean/scale chưa phù hợp; hoặc local tăng overfit surrogate. Chưa có negative teacher controls/held-out features/raw maps để chọn một nguyên nhân. Profile C không có production nên không có đối chứng đầy đủ metric; không so Euclidean với centered profile như hai endpoint đã chạy.

**Chưa chứng minh:** anisotropy, modality gap, local minimum, temporal gradient oscillation hoặc saturation làm mất semantic. Không có vector/covariance để đo chúng. Không dùng caption benchmark để xây concept/negative rồi tối ưu lại cùng 20 mẫu. Bất kỳ redesign nào cần giữ baseline và thay một cơ chế có đối chứng, đo cả finite G/O/local lẫn endpoint held-out, trước khi gọi là cải thiện.
