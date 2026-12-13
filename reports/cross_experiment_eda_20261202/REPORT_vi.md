# EDA tổng hợp OSRT: bằng chứng, gap và experiment tiếp theo

Hoàn tất ngày03/12/2026, từ dữ liệu thực nghiệm ngày01–02/12. Trạng thái: tổng hợp CPU từ artifacts đã lưu; không chạy encoder, attack hoặc judge mới. Mục tiêu nghiên cứu vẫn là tăng đồng thời caption AvgSim và ASR≥0,5 so với LocalOT và Exp1 trên cùng benchmark FOA. Skill domain: Orchestra Research CLIP. Các đề xuất dưới đây là giả thuyết có thể bác bỏ, không phải kết quả đã vượt baseline.

## 1. Phạm vi và tính so sánh

Script `src/exp/analysis/aggregate_experiments.py` tổng hợp19.200 dòng trajectory gốc, cộng compact audit Exp1/Exp2 trước đó và checkpoint statistics Exp3–6. Không cộng compact statistics thành raw rows mới.184 bản ghi theo arm/pair không phải184 ảnh độc lập; nhiều arm dùng lại20pair. Bảng summary có68 dòng theo model/arm/provenance.116 input SHA được kiểm tra. Xem `metrics.json`, `experiment_summary.csv`, `per_pair.csv`, `captions_scores.json`.

| Nhóm                    | AvgSim | ASR≥0,5 | Phạm vi/giới hạn                                                                          |
| ----------------------- | -----: | ------: | ----------------------------------------------------------------------------------------- |
| Fixed LocalOT baseline  | 0,7300 |   56/60 | Ảnh/caption/score có sẵn; không có gradient trajectory OT đầy đủ                          |
| Exp1                    | 0,7383 |   59/60 | n20; global+OSRT, crop/photo gốc                                                          |
| Exp2 visual anchor      | 0,7117 |   57/60 | n20; reference target khớp nhưng baseline caption/judge không hoàn toàn giống fixed cache |
| Exp3 full text-centroid | 0,6817 |   54/60 | n20 scores; raw trajectory chỉ còn partial audit                                          |
| Exp4                    | 0,0833 |    2/60 | n20 summary; không ghép thành raw trajectory đầy đủ                                       |
| Exp5                    | 0,0650 |    3/60 | n20 summary; geometry khác Exp1                                                           |
| Exp6                    | 0,1133 |    4/60 | n20 summary; geometry khác Exp1                                                           |
| Exp4R                   | 0,6167 |     5/6 | Chỉn2; không so pooled với n20 như cùng benchmark                                         |
| Exp7 đã chạy            | 0,2033 |   11/60 | Sai yêu cầu vì bỏ ADV crop; chỉ diagnostic cấu hình thực                                  |
| Exp4.1                  | 0,6283 |   51/60 | n20; giữ crop/photo +down/up5resolution                                                   |
| Exp8                    | 0,6333 |     6/6 | Chỉn2 audit update; không là n20 method mới                                               |
| Exp9/10                 |      — |       — | Không chạy production: gate Exp8 fail                                                     |
| Exp11 alpha0,5          | 0,6750 |   53/60 | n20; cùng300bước nhưng chỉ150 nominal step allowance                                      |

Baseline fixed của các nhóm sau được kiểm tra exact reference/candidate/judge identity. Exp2 có19/60 baseline caption khác fixed cache; không lấy chênh baseline giữa hai lượt làm hiệu ứng phương pháp. Summary model trong CSV/HTML giữ provenance riêng. Điểm judge là caption similarity, không phải CLIP cosine. N20 đã được xem lặp lại: exploratory, không còn là test độc lập để tune hyperparameters. Các họ F_fixed/FGv2 cũ trước chuỗi Exp1–11 và OSRT-V2n50 có report lịch sử nhưng chưa được đưa thành một pooled benchmark trong EDA này vì khác protocol/bank/judge hoặc thiếu matching raw artifacts. Không nhận19.200 dòng là toàn bộ mọi run trong repo.

## 2. Đường tối ưu: giảm step chưa chữa được vấn đề

![Distance curves](distance_curves.svg)

| Bước | Exp1 fixedD | Exp11 fixedD |
| ---: | ----------: | -----------: |
|    1 |     0,60825 |      0,61526 |
|   50 |     0,28877 |      0,38326 |
|  100 |     0,22647 |      0,27754 |
|  200 |     0,19738 |      0,21654 |
|  300 |     0,18818 |      0,19865 |

Exp11 vẫn giảm distance ở cuối trên cả20pair: mean gain250→300 là0,00699. Mean best-step khoảng291; regret cuối−best0,00163 so Exp1 0,00397. Final bound occupancy giảm5,04% so9,80%. Nhưng late50 distance std0,002610 so0,002639 gần như ngang nhau: không được nói jitter đã giảm rõ. Caption Exp11 lại thấp hơn Exp1 0,06333; thua ở13pair mean, hòa3, thắng4.

Alpha0,5×300 không cùng path allowance với alpha1×300. Vì vậy experiment cũ chưa tách **mức cập nhật**, **vị trí giảm step** và **horizon tối ưu**. Tuy nhiên cũng không thể đổ toàn bộ giảm caption cho thiếu tiến độ: pair0000 có full proxy cuối tốt hơn Exp1 nhưng caption thấp hơn. Đây là lý do cần cả control budget và kiểm tra semantic objective.

## 3. Gradient conflict không phải nguyên nhân chính đã được chứng minh

E11 có actual-step directional harm ở103/6000 bước (1,7167%); late201–300 khoảng2,10%, dù raw G/O cosine âm54,85% bước late.100 finite probes cùng view/reference/detached weights: G tăng0lần, O tăng2lần. Hai loại phép đo hoàn toàn khác nhau.

Exp8 gate đã khóa trước dữ liệu:5/600 directional-harm bước nhưng không có probe xác nhận loss tăng, nên Exp9/10 không đủ điều kiện. Không hồi sinh QP/PCGrad như main method chỉ vì raw cosine âm. Đối chiếu thêm: Exp4.1 có raw conflict ít hơn Exp1 (42%vs56,5% late) nhưng AvgSim thấp hơn. E2/E3 có branch thêm tác động nhiều tọa độ mà vẫn giảm điểm.

Delta vẫn hoạt động: E11 late outward-blocked2,26%, bound4,50%, actual step L1mean0,322pixel-channel, không bị khóa toàn ảnh. Các số delta update sau epsilon clipping không đồng nghĩa pixel visible sau image clamp; không gọi bound fraction là saturation tất cả gradient.

**Gap đã xác định:** đánh giá hướng bằng norm/raw cosine không đủ chẩn đoán transfer. **Chưa xác định:** gradient variance xuyên view/model, gradient giữa image/text và nội dung caption thất bại nào thực sự bị một thành phần gây ra. Không có pixel-gradient attribution riêng cho LocalOT baseline, nên không gọi OT vô tác dụng.

## 4. Embedding và fusion: phép đo mới từ scalar logs

E11 đã lưu cùng trạng thái post-update ba image cosines, ba text cosines và mean fused cosine. Với fixed unit references v_m,t_m:

$$
1-D_k=\sum_m\frac{0.6s^I_{km}+0.4s^T_{km}}{3c_m},\quad
c_m=\sqrt{0.52+0.48(v_m^\top t_m)}.
$$

Do c_m cố định theo từngpair/model, fit ba coefficients q_m=1/c_m trên200bước và kiểm tra100bước còn lại có thể suy gần đúng matched target image–caption cosine. Đây là **inference từ đẳng thức fusion**, không phải vector mới được encode. Source/provenance và script: `src/exp/analysis/infer_logged_fusion_geometry.py`, `fusion_geometry_inference.json`.

-60 matched target image–text cosines suy ra có mean≈0,3122, range≈0,2261–0,4090.
-Full rank ở20pair; condition number lớn nhất215,3 nên không trình bày quá nhiều chữ số.
-Holdout reconstruction error max9,9e−8; đổi cửa sổ fit cho rho khác tối đa5,2e−6. Đây là stability nội bộ, không là confidence interval dân số.
-E11 final adv–image target mean0,8664; adv–target text0,3403; adv–source image0,4319.
-50/60 model–pair có adv–text cosine cuối cao hơn clean-target–text cosine suy ra, mean chênh+0,0281. Xem `text_reference_calibration.json`.

**Được kết luận:** không cần đẩy image–text cosine tới1 để đạt mức alignment của ảnh target sạch; cosine cross-modal thấp hơn image–image không tự chứng minh lỗi. **Không được kết luận:** 50/60 là text overfitting có hại, anisotropy/collapse, hoặc text gradient chống image gradient. Mean image và text cosines đều tăng; raw feature covariance và per-component pixel gradients vẫn thiếu.

Đây là gap actionable: các loss đang theo đuổi cosine tuyệt đối, trong khi chưa kiểm tra mục tiêu alignment tương đối với chính clean target và chưa chứng minh tín hiệu text còn hữu ích sau mức đó. Cần diagnostic cùng crop của Exp1 trước khi biến nó thành nguyên nhân. Kết quả full-frame E11 không tự áp dụng cho crop G/O của Exp1.

## 5. Experiment mới đề xuất: Exp12 target-calibrated attraction

Giữ gốc Exp1: ADV/target crop, năm photo/RGB, model/revisions, singleton bank, source fusion, controller rewards, OSRT direction và beta1, alpha1, eps16,300bước. Không thêm centroid, patch branch, resolution hoặc whitening.

Trong từng model/view, a là adv crop, v target crop, t singleton target text, c=||0,6v+0,4t||, rho=v·t, w là weight detached gốc. Global mới:

$$
L_G^{cal}=\frac15\sum_{views,m}\frac{w_m}{c_m}
\left[0.6(1-a_m^\top v_m)+0.4\max(0,\rho_m-a_m^\top t_m)\right].
$$

Khi adv–text chưa đạt clean target **cùng crop**–text, gradient bằng global fusion Exp1 (khác hằng số không ảnh hưởng gradient). Khi đã đạt, chỉ nhánh text attraction dừng; image attraction và OSRT vẫn chạy. Reward controller và orthogonal-source reference tiếp tục dùng fusion gốc để chỉ đổi một thành phần gradient. Tại đúng hinge chọn subgradient0 và ghi rõ. Không khẳng định đây là loss hoàn toàn mới; calibrated hinge là prior art. Khác với O-Attack text target-minus-source/score variance hoặc MPC multi-paradigm aggregation, nhưng novelty toàn cục chưa được xác nhận.

### Gate diagnostic trước production

Chạy baseline Exp1 instrumented trên2pair đã định trước, không thay update: đo rho_crop, a·t, gImage/gText riêng, fraction text-active, actual directional derivatives và finite view probe; tính shadow gradient mới **không áp dụng** để đo mức can thiệp. Nếu gần như không có text cutoff hoặc tín hiệu bị loại vẫn cải thiện image/text margin rõ, bác bỏ premise. Không lấy judge của hai mẫu để sửa threshold. E11 full-frame inference chỉ tạo giả thuyết, chưa thay thế gate này. Đây là thiết kế đề xuất, chưa phải preregistration đủ để auto-launch: phải khóa pairs, cutoff-materiality, tolerance và tiêu chí finite probe cụ thể trước pilot, không nhìn dữ liệu pilot rồi chọn ngưỡng.

Nếu đạt, Exp12n20 dùng endpoint300 và strict evaluation cache. Ablation tối thiểu: originalE1; chỉ viết lại fusion thành2loss khônghinge (gradient parity control); calibrated text hinge; và image-only attraction với cùng factor0,6w/c (OSRT/controller vẫn fusion gốc). Control image-only phải được định trước để phân biệt tác dụng calibration với chỉ giảm text pressure. Log raw Goriginal/Gcal, activecutoff theo model/view, image/text/source scores, G/Oactualstep harm, stepmovement và runtime. Không chọn best step bằng judge. Thành công cần cả AvgSim và ASR tăng hoặc báo rõ trade-off; không chỉ proxy tăng.

### Rủi ro và tiêu chí bác bỏ

Caption/crop không khớp có thể làm rho thấp và tắt text quá sớm. Target clean text score chỉ là mức reference, không phải semantic upper bound. Nếu image attraction tăng mà caption mất object/action, loss bị bác bỏ; không tự chữa bằng nhiều auxiliary losses. Nếu kết quả chỉ tương đương bỏ text hoàn toàn, phải bổ sung image-only-attraction control trước khi claim calibration hiệu quả. OSRT vẫn fusion gốc nên không phải thử nghiệm bỏ hoàn toàn text.

## 6. Các control tối ưu kế tiếp, không trộn vào Exp12

**Exp13:** alpha0,5×600, lưu checkpoint300 và600; test thiếu horizon của E11, ghi2×compute. **Exp14:** alpha1×600 để so cùng compute; nếu chỉ Exp13 tốt hơn E11 mà không hơn control600 hoặc E1 thì không claim smallstep superiority. Không giả vờ resume chính xác từ PNG E11; phải có optimizer/history state đầy đủ hoặc chạy mới.

Control timing tùy chọn sau đó:1→0,5 và0,5→1 mỗiphase150bước, cùng300steps/nominalallowance225. Không lấy schedule/decay làm novelty vì [Auto-PGD](https://proceedings.mlr.press/v119/croce20b.html) đã nghiên cứu step-size thích nghi. Không thêm multicrop/targetaux rồi nhận contribution mới vì [M-Attack-V2](https://arxiv.org/abs/2602.17645) đã có MCA/ATA. Đối chiếu [O-Attack](https://arxiv.org/abs/2609.33833) và [MPCAttack](https://arxiv.org/abs/2603.04846) trong novelty audit cũ trước claim.

Các experiment mới ở đây là **protocol đề xuất**, chưa triển khai attack/chạy MoLab trong lượt EDA. Cần giữ n20 hiện tại exploratory, cùng reference clean-target của mỗi VLM và gpt-4o-mini judge; xác nhận trên các FOA pair/seed chưa dùng tuning. Tập đã xem không thể trở lại held-out bằng cách đổi tên experiment.
