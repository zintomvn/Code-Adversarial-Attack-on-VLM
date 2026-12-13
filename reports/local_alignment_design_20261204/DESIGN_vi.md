# Thiết kế Exp21: CCEM — Crop-Conditioned Contrastive Evidence Matching

Ngày 04/12/2026. Trạng thái: **thiết kế nghiên cứu, chưa triển khai hoặc chạy**. Mục tiêu là tăng đồng thời AvgSim và ASR ≥0,5 so với OSRT + Local OT, rồi kiểm tra so với Exp1. Transferability và novelty là hai giả thuyết phải kiểm chứng, không phải thuộc tính đã được bảo đảm.

## 1. Quyết định thiết kế

Giữ global fusion và OSRT của Exp1. Thay việc khớp các cụm patch bằng OT bằng một local objective đo **phân bố bằng chứng phân biệt semantic trên tập patch**. Bằng chứng không chỉ hỏi “patch giống target bao nhiêu”, mà hỏi “patch hỗ trợ khái niệm đúng hơn mô tả dễ nhầm bao nhiêu”. Chỉ áp local supervision khi chính clean target chứng minh concept còn đáng tin trong crop/view hiện tại.

Tên làm việc là CCEM. Không tuyên bố mọi thành phần mới: contrastive directions, distribution matching, visibility masks và gradient normalization đều có prior art. Phần cần kiểm tra novelty là **teacher có điều kiện theo crop và được sàng lọc từ ảnh đích sạch + phân bố contrastive patch evidence + local guidance dưới global/OSRT cố định**, thay vì chỉ đổi tên cosine/OT.

Không dùng generator, VLM của benchmark, judge hoặc encoder held-out để điều khiển tối ưu. Không thêm layer mới, whitening, centroid nhiều caption, progressive resolution hay dropout ngay trong bản đầu.

## 2. Insight dẫn tới các heuristic

| Insight đã đo                                      | Heuristic suy ra                                                       | Điều không được suy ra                                            |
| -------------------------------------------------- | ---------------------------------------------------------------------- | ----------------------------------------------------------------- |
| Exp18 có proxy tốt hơn Exp16 nhưng caption kém hơn | Local loss cần đo tính phân biệt semantic, không chỉ cosine tuyệt đối  | Không chứng minh mọi cosine đều vô ích                            |
| Pair 0000/0007 tập trung lỗi object/action/context | Dùng concept và confuser đã kiểm tra từ bank độc lập                   | Không tune riêng hai pair hoặc dùng tham chiếu benchmark làm loss |
| Exp3 bank bất đồng reference; Exp12/C giảm điểm    | Giữ text attraction gốc; không thêm centroid hoặc tắt text như default | Không chứng minh text phải bị bỏ                                  |
| Exp15 tăng support nhưng điểm giảm                 | Giữ crop gốc trong ablation đầu; đừng ép phủ đều toàn ảnh              | Không chứng minh local alignment không có ích                     |
| Gradient conflict có nhiều phản ví dụ descent      | Đo actual projected step và finite probe; không đưa PCGrad mặc định    | Không bảo đảm mọi local gradient đều an toàn                      |
| Exp16 sửa miền pixel nhưng còn model regressions   | Tách projection thành control, không gộp mọi thay đổi                  | Không coi projection là fix semantic                              |

Nguồn: [audit 42.000 dòng](../final_log_problem_audit_20261204/REPORT_vi.md), [các report từng experiment](../per_experiment_diagnostics_20261204/README.md).

## 3. Đối chiếu toàn bộ paper trong thư mục

| Paper                                   | Đã làm gì                                                                                                      | CCEM không được nhận là mới                               | Khác biệt dự kiến cần ablation                                                                   |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| [IAU-FOA](../../papers/IAU-FOA_2026.md) | Global cosine, K-means local tokens, confidence-adaptive UOT, photo/RGB, dynamic ensemble                      | Adaptive confidence, augmentation, local feature matching | Match CDF của concept–confuser evidence; không transport hoặc ép marginal cluster                |
| [PRAF](../../papers/PRAF-Attack.md)     | Progressive target resolution; intermediate layers chọn theo gradient; top-ratio same-position patch alignment | Intermediate feature, patch filtering, coarse-to-fine     | Không khớp cùng index hoặc chọn patch đang dễ khớp; mask từ clean teacher, patch support phân bố |
| [SPARK](../../papers/SPARK.md)          | Generator khởi tạo có điều kiện source/target, unrolled refinement; dùng PRAF loss                             | Warm start, iterative generator, reuse PRAF loss          | Không train generator; sửa observable của local objective                                        |
| [O-Attack](../../papers/O-Attack.md)    | Semantic anchors, dropout state sampling, mean/variance consensus                                              | Multi-layer semantic guidance và gradient/model agreement | Phân biệt cụ thể concept đúng–dễ nhầm ở local distributions; không chỉ tối đa score đồng thuận   |
| [MPCAttack](../../papers/MPCAttack.md)  | Ghép representations nhiều paradigm, contrastive matching target/source                                        | Contrastive global loss hoặc thêm surrogate paradigm      | Local contrast directions đo trong từng model, không concat CLIP/DINO/InternVL features          |

Hai nguồn ngoài thư mục đặc biệt gần: [M-Attack-V2](https://arxiv.org/abs/2602.17645) đã có multi-crop source và auxiliary target anchors; [SGHA](https://arxiv.org/abs/2602.01574) đã có hierarchical/global/spatial/cross-modal alignment. Vì thế không gọi target views, semantic anchors hoặc hierarchical alignment là đóng góp mới. [FLAIR](https://github.com/ExplainableML/flair) đã có trained text-conditioned local pooling; CCEM không giả định arbitrary frozen CLIP patch pooling tương đương FLAIR.

Ma trận novelty chỉ là đối chiếu có giới hạn. Không tìm thấy cùng mô tả trong năm tài liệu đã đọc không chứng minh ưu tiên toàn cầu. Trước khi claim paper contribution, cần so thêm distribution distillation, local contrastive alignment và response-profile methods. Xem [PRIOR_ART_A](PRIOR_ART_A.md), [PRIOR_ART_B](PRIOR_ART_B.md).

## 4. Feature và query: không bắt đầu bằng một patch loss chưa grounded

Với surrogate m, giữ nguyên global feature và text fusion của Exp1. Local patch feature dùng output cuối của vision encoder, qua post-layernorm và visual projection giống wrapper hiện tại, rồi L2 normalize:

```text
p_mj(x) = normalize(W_visual,m LN_final,m h_mj(x))
t_m(c)  = normalize(text_projection_m pooled_text_m(c))
```

Mỗi concept k có một cụm đúng c_k+ và một cụm dễ nhầm c_k−. Lấy từ clean target và bank LLaVA độc lập; tối đa 3 concept trong prototype để hạn chế noise/compute. Ví dụ minh họa loại query: object subtype, object–action phrase và scene context. Đây không phải danh sách cố định được viết theo lỗi của 20 cặp đã xem.

Confuser phải thay đúng một yếu tố và được kiểm tra là không đúng trong target. Không dùng caption adversarial hoặc caption target của Qwen/InternVL/GPT-5 benchmark để chọn query. Nếu bank bất đồng về một khái niệm, đánh dấu không đáng tin và bỏ supervision local cho khái niệm đó; không ép majority caption thành ground truth.

**Grounding gate trước attack:** trên calibration độc lập ở MoLab, kiểm tra positive–confuser margin của clean target, độ bền qua photo/crop và occlusion vùng evidence. Nếu patch signal không phân biệt được nội dung, không đưa vào local loss dù global text cosine cao. Query về quan hệ không gian phải có test riêng; CLIP patch thường thiếu khả năng binding, nên không giả định câu dài sẽ grounded tốt hơn.

## 5. Local contrastive evidence distribution

Định nghĩa hướng contrast, không normalize lại độ dài hiệu giữa hai text:

$$
d_{mk}=t_m(c_k^+)-t_m(c_k^-),\qquad
r_{mjk}(x)=p_{mj}(x)^\top d_{mk}.
$$

r là chênh cosine positive–confuser. Không đưa image và text vector vào cùng một centroid mới. Không whiten features. Thành phần logit chung giữa hai prompt sẽ triệt tiêu trong phép trừ, nhưng đây **không phải** phép sửa mọi anisotropy hoặc modality gap.

Thay vì khớp từng patch index, xây một smooth survival profile:

$$
F_{mkb}(x)=\frac{1}{P_m}\sum_{j=1}^{P_m}
\sigma\!\left(\frac{r_{mjk}(x)-b}{\tau}\right),\quad b\in\mathcal B.
$$

F đo tỷ lệ mềm patch có evidence vượt ngưỡng b. Lưới B và tau cố định sau calibration, không đổi theo judge hoặc từng sample attack. Dùng tên survival profile thay vì CDF để đúng chiều: F giảm khi b tăng. Nhiều ngưỡng phân biệt “một patch rất mạnh” với “nhiều patch evidence vừa”; không chỉ lấy max, mean feature hoặc top-K cặp đang dễ khớp.

Ưu điểm có điều kiện: mô tả không phụ thuộc số patch giữa các CLIP, không cần ghép cùng vị trí hoặc Sinkhorn. Tuy nhiên signature vẫn có thể bị giả mạo, và permutation invariance **không giữ bố cục hoặc quan hệ trái/phải**. CCEM bản đầu không được claim giải quyết spatial relations hay shape. Nếu relation diagnostic thất bại, phải báo thất bại thay vì thêm graph phức tạp để che vấn đề.

## 6. Sàng lọc teacher theo ảnh đích sạch, crop và augmentation

Giữ ADV crop và target crop độc lập của Exp1; không làm chúng trùng vị trí. G/O giữ reference cũ. Cho local branch, target crop nhận cùng photo scale/RGB với ADV view để tách ảnh hưởng rendering khỏi evidence semantic:

```text
a_v = resize(C_adv,k(photo_v(x_source + delta)))
y_v = resize(C_target,k(photo_v(x_target)))
```

Không ép correspondence pixel hay index giữa hai ảnh. Đây là thêm target-local teacher transform; không âm thầm đổi reference của global G/O.

Một mask q_mkv chỉ phụ thuộc clean target: concept phải được bank xác nhận, có margin dương trên clean target full/base crop và còn evidence dưới photo hiện tại. Quy tắc so sánh bằng chứng, độ dung sai và tính hợp lệ của prompt được khóa trên tập calibration độc lập. Mask được detach và tuyệt đối không phụ thuộc ADV confidence, tránh việc optimizer tự tắt concept khó.

Mask này là **certificate vận hành**, không phải chứng minh semantic bằng toán học. Ngưỡng không được chỉnh sau khi thấy attack ASR. Nếu không có concept nào hợp lệ, đặt local loss và local gradient bằng 0; pipeline trở về đúng Exp1, không âm thầm fallback sang một loss khác.

Local loss:

$$
L_{\rm loc}=\frac{1}{Z}\sum_{m,v,k,b}q_{mkv}\,
\operatorname{Huber}_{\eta}\left(F_{mkb}(a_v)-
\operatorname{sg}[F_{mkb}(y_v)]\right),
\quad Z=|\mathcal B|\max(1,\sum_{m,v,k}q_{mkv}).
$$

Teacher target, text, thresholds và mask đều detach. Dùng matching hữu hạn theo clean teacher, không tối đa mọi concept score tới 1. Khác Exp12: local matching mới không tắt lực hút text toàn cục; G/O vẫn nguyên bản.

Không dùng co-occurrence graph trong prototype. Graph/Gram matching là prior art, tăng khả năng overfit và không tự bảo đảm relational reasoning. Chỉ nghiên cứu sau nếu profile một chiều có evidence hữu ích nhưng thiếu một failure mode được đo rõ.

## 7. Gradient, hướng hội tụ và update pixel

Tổng loss bản ablation đầu:

$$
L=L_G^{E1}+L_O^{E1}+\lambda L_{\rm loc},\quad \beta=1.
$$

Giữ projection của Exp1 cho control đầu. Tách control Exp16 ở một nhánh riêng. Delta toàn ảnh, nhưng gradient đi qua photo/crop; không paste gradient resize lên toàn ảnh và không xóa ADV crop.

Đạo hàm evidence profile theo patch:

$$
\frac{\partial F_{mkb}}{\partial p_{mj}}
=\frac{\sigma(z)(1-\sigma(z))}{P_m\tau}\,d_{mk},
\quad z=(p_{mj}^\top d_{mk}-b)/\tau.
$$

Lực cập nhật local vì thế đi theo hướng phân biệt concept–confuser, được cân bởi sai số profile và sensitivity quanh threshold. Qua L2 normalization, đạo hàm tiếp tục được chiếu lên tiếp tuyến feature sphere; sau đó encoder, resize và crop kéo nó về ROI pixel gốc. Đây chỉ là gradient của surrogate; không có định lý đảm bảo hướng đó tốt cho VLM chưa thấy.

Có thể xuất hiện saturation sigmoid hoặc local gradient bằng 0 nếu mọi response quá xa thresholds. Log histogram r, derivative mass, norm và actual update LOO để phát hiện; không chỉ log scalar Lloc. Nếu derivative mass thấp trong calibration, sửa lưới hoặc bác bỏ descriptor trước run attack; không điều chỉnh từng ảnh theo điểm judge.

**Không mặc định PCGrad, gradient projection hay momentum mới.** Bản đầu dùng lambda cố định đã khóa trên calibration để cô lập local objective. Nếu cần kiểm tra dynamic gradient budget ở ablation riêng:

$$
g_0=\nabla_\delta(G+O),\quad g_l=\nabla_\delta L_{loc},\quad
\gamma_k=\operatorname{sg}\left[
\min(\gamma_{max},\kappa\|g_0\|_2/(\|g_l\|_2+\epsilon_g))\right].
$$

Khi norm bằng 0 thì gamma=0. Cập nhật bằng g0+gamma gl. Công thức chỉ giới hạn norm local trước sign, **không giới hạn tỷ lệ pixel đổi dấu sau sign/clamp**, không bảo đảm giảm G/O, và không được claim là phần mới. Phải so fixed lambda với norm-budget controller, ghi rõ đó là gradient mixture có hệ số detach, không đạo hàm xuyên gamma.

Theo dõi convergence bằng hai panel khác nhau: G/O/fixedD gốc và local profile error trên một panel surrogate-only cố định. Không đổi crop cho panel đó giữa hai finite probes. Local loss giảm dưới mask thay đổi không đủ để kết luận hội tụ; luôn log số concept active và profile loss trên fixed panel.

## 8. Augment: thay ít, đo đúng

Prototype giữ 5 view tính gradient, brightness/RGB và ADV crop hiện tại. Không đưa 5 crop góc/tâm hoặc mild photo của Exp15/18 vào mặc định vì chưa có endpoint gain. Local teacher nhận cùng phép biến đổi quang học để kiểm tra sai khác về điều kiện hiển thị; mask khả kiến của teacher chỉ áp dụng cho nhánh local, không loại view khỏi G/O.

Hai ablation riêng mới được phép thay đổi: teacher clean so với teacher photo-matched; và local mask luôn bật so với mask sàng lọc. Không thay blur/resolution/rotation/dropout cùng lúc. Progressive target resolution đã có trong PRAF; semantic dropout đã có trong O-Attack; chúng không là novelty của CCEM.

## 9. Thiết kế thực nghiệm tiếp theo

Không chạy đầy đủ n20 trước khi có bằng chứng từ kiểm tra grounding và calibration. Exp19/20 trước đây mới là đề xuất; dùng **Exp21** cho nhóm thí nghiệm CCEM để tránh trùng tên.

| Arm                 | Nội dung                                                      | Câu hỏi                                                        |
| ------------------- | ------------------------------------------------------------- | -------------------------------------------------------------- |
| Control E1          | Giữ nguyên Exp1, 300 bước                                     | Mốc ASR, dùng cache có sẵn                                     |
| Control E16         | Giữ nguyên Exp16, 300 bước                                    | Mốc projection/AvgSim                                          |
| Exp21A              | Exp1 + mean contrastive patch evidence matching               | Chỉ hướng contrast có đủ không?                                |
| Exp21B              | Exp1 + multi-threshold profile, teacher clean, mask sàng lọc  | Phân bố có hơn mean không?                                     |
| Exp21C              | Exp21B + teacher photo-matched                                | Khớp điều kiện hiển thị có ích không?                          |
| Exp21D              | Exp21C trên valid-pixel projection                            | Local objective tương tác với projection ra sao?               |
| Diagnostic ablation | Không dùng mask sàng lọc; tráo concept/confuser; mask cố định | Cải thiện có thực sự phụ thuộc vào bằng chứng ngữ nghĩa không? |
| Optional 21E        | Dynamic norm budget thay lambda cố định                       | Controller có ích ngoài descriptor không?                      |

Lambda = 0 phải khớp Exp1 ở loss/gradient/PNG trong arithmetic test và MoLab smoke. Khi mask sàng lọc không giữ lại concept nào, kết quả phải trở về đúng nhánh đối chứng. Không chạy lại control production chỉ để có bảng mới; tái sử dụng artifact cùng protocol, và bổ sung compute-matched control nếu ngân sách mới khác.

Calibration: images/captions độc lập, loại mọi RGB trùng benchmark; prompts/negatives có provenance; tập fit và validation tách biệt. Dùng surrogate để chọn rule, held-out encoders chỉ đo kết quả sau khi khóa rule. Không dùng held-out measurement để chọn embedding/lambda. Số 32+32 chỉ là minimum vận hành của audit cũ, không đủ chứng minh geometry population hoặc local grounding.

Gate trước production: concept validity, clean positive–confuser separation, occlusion localization và cross-view teacher reliability phải đạt tiêu chí đã khóa trên calibration; numeric tolerances phải được ghi thành protocol trước khi xem attack pilot. Không đặt ngưỡng tùy ý từ 20 cặp đã phân tích. Nếu gate không đạt, dừng local method và báo premise bị bác bỏ.

MoLab smoke: 2 cặp × 3 bước, finite gradients, delta≤16, crop pullback, kiểm tra số concept được mask giữ lại, checkpoint disk reload, đối chiếu khi lambda = 0. Smoke test có GPU hoặc mô hình chỉ chạy ở MoLab; cache-first, không tải weights local.

Production exploratory: cùng 20 cặp FOA × 300 bước, bank độc lập, seed sampler 2023, epsilon 16, alpha 1, beta 1 không decay; endpoint định trước. Sinh caption Qwen3-VL, InternVL3, GPT-5 và judge gpt-4o-mini; reference là clean-target caption của chính VLM đó. Không đưa phản hồi từ victim hoặc encoder held-out vào optimizer.

Confirmation: các cặp ảnh và seed chưa dùng phát triển, preprocessing/prompt variations đã định trước. Report per-model AvgSim/ASR ≥0,5 và ≥0,3/0,7 như sensitivity; paired bootstrap theo image ID, regression counts và chi phí tính toán. Để hơn Exp1 trên n20 ở ASR ≥0,5 cần 60/60, nên không diễn giải gain mean nhỏ là đã đạt mục tiêu.

## 10. Transferability và novelty: bằng chứng cần có

Transferability rationale: local signature nằm trên các query semantic chung và không ép patch cùng tọa độ hoặc buộc đặc trưng thô khớp ở mọi chiều; global/OSRT giữ guidance đã đo; teacher gate chống ép concept đã mất trong crop; chỉ thêm một loại đại lượng quan sát. Những điều này có thể giảm surrogate-specific matching, nhưng không bảo đảm transfer.

Novelty candidate chỉ có thể được bảo vệ nếu: profile hơn mean/margin cosine; mask sàng lọc hơn confidence weight/UOT; teacher matching hơn tăng target view đơn thuần; descriptor không chỉ là Gram/knowledge distillation đổi tên; transfer gain tồn tại trên cặp ảnh và mô hình chưa dùng trong quá trình phát triển. Nếu các ablation không xác nhận thì bỏ claim, giữ kết quả negative như một finding.

## 11. Kết luận thiết kế

Tôi ưu tiên **Exp21B/C sau grounding gate**, chưa ưu tiên thêm nhiều layer, whitening hoặc gradient surgery. CCEM chuyển local objective từ “mọi patch nên giống target” sang “bằng chứng target–confuser có phân bố phù hợp với clean teacher đang nhìn thấy được”. Đây là một candidate đủ cụ thể để kiểm chứng, không phải cam kết ASR/AvgSim hoặc khẳng định novelty trước thực nghiệm.
