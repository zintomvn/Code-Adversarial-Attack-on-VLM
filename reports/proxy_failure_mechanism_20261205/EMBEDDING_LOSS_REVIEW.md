# Review cơ chế: geometry, loss và thất bại của proxy

Ngày 05-12-2026. Phạm vi: đọc EDA hiện có và nguồn nghiên cứu gốc; không chạy encoder, gọi victim/judge, đổi loss hoặc sửa attack.

**Mục tiêu nghiên cứu:** phân biệt thiếu tối ưu surrogate, sai đại lượng semantic và thiếu transfer; sau đó mới lựa chọn can thiệp nhằm tăng AvgSim và ASR. Base hiện tại theo cập nhật ngày 05-12 trong ledger là **OSRT_NOLOCAL**, global fusion + OSR, không local OT/K-means. Dữ liệu OSRT10/new500 vẫn hữu ích nhưng là **diagnostic lịch sử**, không thay được primary NOLOCAL endpoint/native data. Mọi model-backed test đề xuất bên dưới chỉ chạy ở MoLab, dùng cache trước; held-out encoders chỉ đo lường, không chọn update/hyperparameter.

## 1. Đọc gì, và độ tin cậy tới đâu?

Nguồn nội bộ chính là [clip_eda_hypotheses.md](../../outputs/analysis/clip_eda_hypotheses.md), đặc biệt ANISO, EDA2–5, CEN/LOCAL_NCE, GC-EDA, failure-mode và transfer-gap/fusion EDA ngày 04–05/12. Header của ledger còn ghi updated Nov29 nhưng có các cập nhật Dec5; cần đọc phần mới và không dùng mục tiêu/cohort cũ thay quy tắc mới. Review này đối chiếu **summary và logic**, không tuyên bố đã độc lập replay toàn bộ raw embedding của những study đó. Một số liên kết `DR/...` và archive index không nằm tại đường dẫn tương đối được in; không suy rằng raw evidence đã được kiểm tra chỉ vì summary có đường dẫn.

Những kết quả Exp1–22 trên n20, Qwen/InternVL/GPT-5 và benchmark new500 Qwen/Gemma là các panel khác nhau. Không cộng mẫu, chuyển score hoặc dùng cùng tên “baseline” để đồng nhất chúng. Protocol references prepared target224 so với original target cũng phải giữ tách biệt.

## 2. ANISO mới thực sự bổ sung bằng chứng trực tiếp

ANISO summary báo mean cosine giữa pool images không liên quan là 0,49/0,47/0,38 ở B16/B32/g14, gần zero sau centering; statistics lấy từ 512 unused release images và 200 dev100 captions. Top10 coordinate dimensions giữ 82–88% **image mean vector**. Đây là bằng chứng về common direction/cone của projected surrogate image embeddings; khác hẳn các scalar attack logs cũ không có embedding population.

Vì vậy phải sửa phạm vi câu “chưa có bằng chứng anisotropy”: nó đúng đối với riêng trajectory scalar Exp1–22 đã audit, nhưng không mô tả đầy đủ ANISO study mới. Đồng thời:

- Mean vector tập trung ở một số tọa độ không chứng minh centered covariance có rank thấp. Tỷ lệ top-coordinate phụ thuộc basis; covariance eigenspectrum/effective rank là phép đo khác.
- Với unit images x,y độc lập cùng phân phối, `E[xᵀy]=||E[x]||²`. Mean cosine dương lớn có thể đến từ mean chung; nó không tự chứng minh semantic directions khác vô dụng.
- Centering thay metric cosine và normalization. Việc cosine source–target trở về gần zero không có nghĩa ảnh “thật sự không gần” theo mọi semantic metric, chỉ cho thấy raw closeness chịu common-mode lớn.
- Gỡ một offset chung không phải inverse whitening, không đồng nghĩa chữa modality gap hoặc cải thiện adversarial gradient.

Quan trọng hơn, ANISO đã không đạt frozen criterion cho association gain của centered target/composite score; CEN-OSRT không có held-out support và native chưa chạy. Do đó không có chuỗi bằng chứng “anisotropy có thật ⇒ nó gây failure ⇒ centering sẽ tăng ASR”. Đây là ba mệnh đề khác nhau.

[Mind the Gap](https://arxiv.org/abs/2203.02053) nghiên cứu cone effect, initialization và separation giữa modalities. Paper giải thích vì sao geometry có thể không đồng nhất với trực giác cosine, nhưng không xác minh nguyên nhân thất bại của OSRT. [IsoCLIP](https://arxiv.org/html/2603.19862v2) sửa projector bằng spectral middle band cho intra-modal retrieval; Appendix H báo inter-modal degradation. Không tự áp image-only transform vào fused image/text target và giữ nguyên các kết luận cũ.

## 3. Partial correlation chỉ hỗ trợ quan hệ có điều kiện

EDA dùng partial Spearman qua rank-OLS residuals: xếp hạng biến, hồi quy mỗi biến lên controls, rồi tương quan hai residual. Đây là conditional association theo mô hình residualization đã chọn, **không phải causal effect của việc tăng một cosine**. Các nguy cơ cụ thể:

1. Pair difficulty chưa được đo hết bởi clean source–target cosine hoặc target–caption cosine. Hai attack trên cùng pair vẫn có thể chia sẻ nhiều yếu tố không có trong controls.
2. Các endpoint cosine liên quan nhau qua cùng vector adv, normalized fusion và image/text alignment; collinearity có thể làm residual nhỏ và bootstrap không ổn định.
3. Nhiều encoders, recipients, metric và conditioning sets tạo multiplicity. CI riêng lẻ loại zero không tự là discovery xác nhận.
4. Exposed cohort và lựa chọn giả thuyết sau khi đọc failure captions làm kết luận exploratory. Bootstrap phải resample pair, giữ mọi arm/recipient của pair cùng nhau.
5. Conditional level association không bảo đảm method delta association: ledger đã có những metric xếp hạng pairs tốt nhưng không theo được thay đổi judge khi thay method.

Caption cosine partial rho khoảng 0,13–0,15 sau controls không chứng minh nên tăng caption weight. Ngược lại, image cosine có association lớn hơn không chứng minh text gây hại hoặc image-only là tối ưu. Các intervention T60/CTPL/MC3 có kết quả riêng, không thể suy từ levels để đảo chúng.

Các câu như “source content đã bị xóa trên surrogate” cũng cần thu hẹp: signed residual âm cho biết adv nằm phía đối diện một **hướng residual được xây dựng**, không chứng minh mọi source object/attribute đã mất. Source semantics có thể nằm trong span target, trong feature dimensions khác hoặc chưa được proxy đo.

## 4. Lower endpoint cosine chưa phân biệt under-optimization với reachable limit

Transfer-gap EDA báo failure endpoint fused cosine 0,772/0,783, success 0,811/0,814, cùng 300 bước và epsilon. Đây là bằng chứng failure có **surrogate alignment thấp hơn**; gọi là “largely under-optimised” đã đi xa hơn dữ liệu. Các khả năng chưa tách được:

- Còn step budget hữu ích, cần chạy tiếp.
- Đang ở một basin kém, restart khác có thể tốt hơn.
- Bị ràng buộc budget/image bounds khiến target khó tới hơn, dù đã tối ưu tốt.
- Metric/target khó và khác nhau giữa pair, nên không có một mức 0,81 cần đạt cho mọi pair.
- Crop/objective nonstationary hoặc noisy proxy làm slope quan sát sai.

Slope nhỏ ở cuối không chứng minh local minimum. Ngay cả projected first-order stationarity cũng không phân biệt minimum, saddle, flat region hoặc objective không đo đúng semantic. Slope dương không chứng minh thêm bước sẽ tăng native score. Một threshold lấy từ nhóm success đã quan sát là rule phát triển hậu nghiệm, không một stopping criterion đã validation độc lập.

Transfer ratio `heldout_gain/surrogate_gain` cũng cần kiểm tra denominator gần zero, sign và khác scale giữa encoder. Ratio tăng có thể do denominator giảm, không do held-out gain tăng. Báo cả hai gain, phân phối ratio và sensitivity theo denominator cutoff đã khóa; không xem ratio là hiệu suất vật lý có cùng đơn vị giữa CLIP/SigLIP.

## 5. Vì sao global similarity có thể cao mà caption sai?

CLIP học từ image–text matching ở quy mô lớn; không tối ưu trực tiếp rubric caption judge, tính đầy đủ của object binding hoặc relation reconstruction. Vì thế pooled cosine là một observable có ích nhưng không phải sufficient statistic của đúng chủ thể/hành động/ngữ cảnh. [CLIP gốc](https://arxiv.org/abs/2103.00020).

[ARO](https://arxiv.org/abs/2210.01936) kiểm tra attribution, relation và order, chỉ ra VLM có thể đạt retrieval tốt bằng shortcuts mà không cần hiểu composition đầy đủ. [Winoground](https://openaccess.thecvf.com/content/CVPR2022/papers/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.pdf) dùng ảnh/caption có từ giống nhau nhưng tổ hợp nghĩa khác để làm rõ điểm mù này. Các kết quả đó làm semantic substitution/binding là **hypothesis hợp lý**, không chứng minh nó giải thích mọi failure trong new500.

[CLIP Surgery](https://arxiv.org/abs/2304.05653) còn báo background/noisy activation trong dense explanation của raw CLIP và nghiên cứu sửa attention/features. Không được dùng một patch similarity heatmap chưa kiểm tra để gọi vùng đó là object evidence hoặc gradient semantic chính xác.

[Adversarial Examples Are Not Bugs, They Are Features](https://arxiv.org/abs/1905.02175) cho thấy model có thể dùng predictive nhưng brittle non-robust features. Đây là một cơ chế tổng quát về feature mismatch, không một diagnostic label có thể gán cho PNG chỉ từ ảnh nhiễu hoặc cosine.

Semantic binding limitation là yếu tố **khác** common-mode cosine inflation. Một transform làm giảm common mean vẫn có thể giữ nguyên thứ hạng sai giữa hai caption khác binding. Cần kiểm tra discrimination, không chỉ làm cosine floor thấp hơn.

## 6. Image–text conflict: cần tách đúng gradient fusion

Với adv unit a, target image v và target text t unit, refs detach:

`c=||0,6v+0,4t||=sqrt(0,52+0,48 vᵀt)`; `q=(0,6v+0,4t)/c`.

Cho `GI=1−aᵀv`, `GT=1−aᵀt`; global loss G có gradient:

`∇G = Σ_model (w/c)[0,6∇GI+0,4∇GT]`, với reduction views giữ đúng source.

Không bỏ c, không trộn mean model của O với weighted sum model của G, và không để autograd đi xuyên detached reference/controller trong phép kiểm tra. Nếu đổi fusion coefficients thì OSR direction cũng đổi theo target q; muốn quy hiệu ứng cho G riêng phải giữ OSR reference cố định ở control phù hợp.

Theo feature trước normalize z, `∇z GI=−(I−aaᵀ)v/||z||`. Dot tangent hai nhánh tỷ lệ `vᵀt−(aᵀv)(aᵀt)`. Hai reference có cosine dương vẫn có thể tạo tangent gradients trái nhau tại một adv state. Gradient pixel là pullback qua Jacobian; nó còn phụ thuộc `J Jᵀ`, nên feature angle và pixel gradient angle không đồng nhất.

Endpoint GC-EDA cho thấy image/text cosine gradient khoảng −0,10, nhưng diagnostic associations không hỗ trợ harmful conflict; một số contrast còn theo chiều ngược giả thuyết. Kết luận an toàn là **conflict đo được nhưng chưa phải predictor hoặc cause failure**. Câu “image–text conflict không có hại” cũng quá mạnh: null association không chứng minh vô hại trên mọi state. Cần finite-step effects trên đúng applied step và intervention có đối chứng.

Với `d=clip(delta−alpha sign(g),−eps,eps)−delta`, first-order change của component j là `gjᵀd`, không phải `gjᵀg`. Positive dot chỉ là dự báo bậc nhất, không finite increase; finite loss change vẫn không phải native caption harm.

## 7. Held-out geometry: evidence transfer, không phải controller đã xác nhận

Held-out target alignment bổ sung association sau khi control surrogate fit hỗ trợ nhận định surrogate metric chưa mô tả hết outcome. Nó chưa đo được “transfer gap gây bao nhiêu phần trăm failure”. Same-pair method deltas, confidence intervals và repeated-study controls có sức phân biệt hơn level correlation.

Ledger ghi nhiều loss intervention thay surrogate metric nhưng held-out effect nhỏ; LOCAL_NCE có native harm trên một recipient và mechanism check không cho thấy LSD/LTC transfer. Đây là bằng chứng chống việc mặc định đổi loss là đủ. Cũng không chứng minh mọi loss trên ba CLIP không thể tốt hơn: các operator đã thử là một tập hữu hạn và có thay đổi grid/RNG/objective kèm theo.

Một encoder dùng cho gate để lặp đi lặp lại chọn method/hyperparameter không còn là test độc lập, dù không backprop qua nó. Có thể dùng validation gate đã công khai, nhưng phải gọi đúng vai trò và giữ measurement-only encoder/pairs mới cho confirmation. Không dùng held-out score chọn từng pixel step rồi vẫn gọi encoder đó là held-out đo transfer.

[CWA](https://arxiv.org/html/2303.09105v2) đã có ensemble flatness/gradient agreement; [Transferability Bound Theory](https://proceedings.nips.cc/paper_files/paper/2024/hash/49f80e4d2471ad4f2edf4f5f1ab62339-Abstract-Conference.html) chỉ rõ flatness tăng không đủ bảo đảm transfer tăng. Do đó gradient cosine đẹp, smooth landscape hoặc pooled similarity tốt hơn không thể thay native evaluation.

## 8. Semantic substitution audit cần controls nào?

Ledger v2 gán 163/243 failure items vào substitution, nhưng head extraction yếu. MiniLM sentence cosine cũng là một proxy có lỗi, không tự biến label thành ground truth. Cần audit mù một tập stratified theo victim/score/source–target distance, giữ exact captions và disagreement; phân biệt đúng-category sai-specific với third-object substitution, scene mismatch, omitted action, reference ambiguity.

CAP-EDA dự kiến embed victim caption để hỏi adv gần substituted description hơn target caption hay không. Phép này hữu ích **diagnostic sau outcome**, nhưng có các giới hạn:

- Caption victim là sản phẩm của chính failure được phân loại; preference không độc lập với outcome và không chứng minh causal optimum.
- Hai caption khác độ dài, mức specificity, scene/background và prompt template; score hơn không nhất thiết vì noun bị thay.
- Adv state chưa được chứng minh là local optimum; không gọi nó là “surrogate optimum cạnh tranh” nếu chưa có tối ưu/restart evidence.
- Cần so cùng candidate captions trên clean target, clean source và adv; thêm independent wrong-noun controls và matched template/noun-swap. Nếu clean target cũng thích caption sai hơn thì lỗi có thể nằm ở CLIP discrimination/description, không phải quá trình attack tạo mới.
- Victim captions chỉ được dùng readout; không tái dùng làm negatives/target trong optimizer. Hướng local text/confuser đã bị người dùng bỏ; audit không tự mở lại hướng construction đó.

## 9. Bộ test tối thiểu để phân biệt cơ chế

| Giả thuyết | Test có đối chứng | Điều xác nhận / điều chưa xác nhận |
|---|---|---|
| Common mode làm raw cosine thiếu phân biệt | Trên clean independent pool, so raw/centered ở matched vs mismatched và semantic-swapped pairs; statistic fit/validation tách; giữ nguyên encoder/preprocess | Mean/floor thay đổi là geometry; separation tăng mới là metric evidence; chưa là ASR gain |
| Thiếu step budget | Lưu/khôi phục đúng endpoint NOLOCAL và fixed-panel G/O/cosine; chạy continuation budget đã khóa cùng optimizer; so cùng-compute control | Có reachable surrogate gain từ endpoint phản bác plateau tuyệt đối; native gain vẫn cần chấm |
| Basin/local optimizer yếu | Từ cùng pair/budget, nhiều restart seeds và feasible neighborhood probes; endpoint selection chỉ theo surrogate, không judge; equal total compute | Có endpoint tốt hơn cho thấy original optimization không đạt tốt nhất trong tập thử; không có improvement hữu hạn không chứng minh local minimum toàn cục |
| Budget/representation giới hạn | Đo projected gradient mapping/blocked movement; diagnostic epsilon sensitivity riêng, không trộn benchmark epsilon | Improved solution khi nới budget chỉ cho thấy sensitivity, không thành kết quả attack cùng budget |
| Image/text trade-off gây mất gain | Split exact fusion gradients, finite candidates trên current frozen views/refs/weights; baseline-step referenced changes, O held fixed khi quy hiệu ứng G | Finite opportunity cost chứng minh trade-off ở các probe, chưa chứng minh caption harm hoặc nên bỏ text |
| Surrogate gain không transfer | Cùng PNG/target preprocessing, đo per-model surrogate và measurement-only held-out gains qua checkpoints/interventions; report numerator/denominator riêng | Dấu hoặc magnitude mismatch theo method rõ hơn level association; không tự chọn controller bằng held-out |
| Semantic substitution là metric failure | Blind caption audit; clean target/source/adv × same positive/substitution/matched-negative descriptions; noun-swap controls | Phân biệt encoder không phân biệt tốt từ trước với attack-induced rank reversal; chưa tự có loss hiệu quả |

Các test cần native NOLOCAL labels không thể lấy new500 OSRT10 labels thay thế. Nếu chỉ có n12 NOLOCAL endpoints mà native bị skip thì Q2/Q3 ghi **NOT_RUN**, không điền zero hoặc coi historical diagnostic là validation chính. Chọn test theo missing evidence, không chạy mọi remedy cùng lúc.

## 10. Các câu nên sửa khi trình bày kết luận

- “Source/target chỉ giả gần nhau” → “Raw similarity chịu common mean; centering đổi relative geometry, semantic closeness cần discrimination test.”
- “Centered residual âm nghĩa source bị xóa” → “Adv đi sang phía âm của signed proxy trên surrogate; source semantics toàn bộ chưa được đo.”
- “Failure chủ yếu under-optimized” → “Failure có surrogate endpoint alignment thấp hơn; chưa tách reachable limit, basin và step budget.”
- “Caption không quan trọng vì partial rho nhỏ” → “Caption level đóng góp association nhỏ hơn trong controls đã xét; causal contribution của branch cần intervention.”
- “Conflict không có hại” → “Conflict chưa dự báo failure trong các panel đã kiểm tra; chưa có cơ sở mở controller chỉ từ endpoint angle.”
- “Substituted caption gần hơn ⇒ có novel target loss” → “Có một readout cần controls và duplicate check; chưa chứng minh cause, optimum hoặc novelty.”

**Ưu tiên:** sửa diễn giải và bảo toàn population/protocol trước; đọc actual NOLOCAL convergence cùng finite steps để quyết định có cần continuation/restart; song song làm semantic readout có matched controls. Không áp whitening, tăng caption weight hoặc gradient surgery chỉ vì association. Chưa có cơ chế duy nhất hay performance guarantee được xác nhận.
