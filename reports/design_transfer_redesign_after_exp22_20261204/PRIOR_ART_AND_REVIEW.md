# Sau Exp22: review local teacher, representation và transfer gradient

Ngày 04-12-2026. Nghiên cứu trên source, kết quả đã lưu và nguồn gốc; không sửa optimizer, chạy encoder hoặc khởi chạy thí nghiệm.

**Mục tiêu:** tăng đồng thời AvgSim và ASR≥0,5 so với baseline OSRT + Local OT, rồi kiểm tra so với Exp1. Local intervention mới chỉ image–image; giữ G/O và text fusion gốc để cô lập thay đổi. Surrogate làm tối ưu; encoder held-out chỉ đo lường. Reference benchmark là caption clean target của chính VLM được đánh giá; LLaVA bank độc lập, judge gpt-4o-mini và FOA pairs giữ nguyên.

## 1. Kết quả đã có và giới hạn nguyên nhân

Exp22A2 đạt AvgSim 0,7167 và ASR 55/60, so baseline 0,7300 và 56/60. Qwen tăng 0,0100, InternVL3 và GPT-5 đều giảm 0,0250. Exp1 lịch sử đạt 0,7383 và 59/60. Cluster bootstrap baseline−A2 có CI95% [−0,0333;0,0633], nên không khẳng định giảm có ý nghĩa thống kê. [Kết quả đã kiểm tra](../exp22_slcg_20261204/RESULTS_vi.md).

Pilot A2 làm đổi 7,606% actual update; centered-profile đổi 0,0627% và không chạy production. Đây là materiality, không phải hiệu quả. Không có kết quả 300 bước của profile. Metric profile có `trace(EᵀE/K)≤1`; thất bại gate ở lambda=1 không bác bỏ mọi centered metric. [Actual pilot review](../exp22_slcg_20261204/ACTUAL_PILOT_REVIEW.md).

Kết quả phù hợp với vấn đề proxy–caption mismatch nhưng chưa xác định cause. Không thể từ điểm giảm kết luận teacher sai, background bị tối ưu quá nhiều, anisotropy, gradient conflict hoặc local minimum. Cần đọc riêng W/coverage, finite probes và per-model pixel gradients; không thay các phép đo này bằng global cosine.

Audit mới của agent chính bổ sung premise cụ thể hơn: 120 current-panel probes có local loss tốt hơn base ở 120/120, nhưng G kém base ở 84/120 và O kém base ở 115/120; G vẫn giảm so với trạng thái trước bước ở 120/120, còn O tăng tuyệt đối ở 3/120. Đây là **opportunity cost so với baseline candidate**, khác ascent tuyệt đối. Các con số được dẫn từ [audit Exp22](EXP22_AUDIT.md), không phải phép encode hoặc counterfactual mới trong review này. Chúng hỗ trợ thử gate A dưới đây, chưa chứng minh nguyên nhân caption regression.

## 2. Đại số chính xác của local Euclidean hiện tại

Trong [local_ops.py](../../src/exp/exp22_slcg_image_alignment/local_ops.py), p và mỗi prototype t_j là unit; `W=softmax(s_clean Tᵀ/0,1)`, `q=WT` và mask omega đều detach. Mỗi patch đóng góp:

`l_i=.5||p_i−q_i||²=.5(1+||q_i||²)−p_iᵀq_i`.

Với teacher giữ nguyên trong differentiation:

`gradient_delta l_i = gradient_delta[−Σj W_ij p_iᵀt_j]`.

Tức là nó **đúng bằng weighted cosine attraction về target prototypes**; không có lực riêng bảo toàn patch dispersion, topology hoặc object relation. Nếu p=z/||z||:

`∇delta l_i=−J_zᵀ(I−ppᵀ)q/||z||`.

q không unit: norm q điều chỉnh độ mạnh guidance theo patch. Thay bằng cosine tới normalize(q) nhân hướng đó bởi `1/||q||`; đây là thay patch weighting, không chỉ đổi tên loss. Metadata teacher-query variance hoặc prototype coverage không biến attraction này thành structural loss.

Profile bình phương có metric `M=EᵀE/K`, gradient feature `M(p−q)` trước tangent projection. Nó chọn subspace nhưng có nullspace rank≤K−1 và scale khác; không thể so scalar loss/norm của hai nhánh rồi kết luận cấu trúc nào tốt hơn nếu không kiểm soát scale. Center prototype không tự loại hướng mean hoặc sửa anisotropy.

## 3. Vì sao clean-source assignment là một giả thuyết đáng kiểm tra?

W được tính từ source sạch rồi dùng để hướng adv. Nó ngăn optimizer tự chọn teacher đang dễ khớp theo ADV, nhưng cũng khóa một ưu tiên khác: target prototype đã giống clean source nhận trọng số cao; top50%-margin mask ưu tiên clean correspondences dễ phân biệt. Nếu source-like background gần một số target prototype, các prototype đó có thể được lặp lại trong teacher. Đây là **cơ chế khả dĩ từ công thức**, chưa phải ground-truth phân vùng hay nguyên nhân đã chứng minh của regression.

Các phản ví dụ phải giữ: một assignment tập trung có thể là đúng chủ thể; assignment entropy cao có thể là ambiguity thay vì coverage tốt; ép uniform mass có thể bắt background hoặc prototype không đáng tin. Không có objectness/text ground truth trong nhánh này để tự phân loại những trường hợp đó.

Diagnostic có tính phân biệt:

- Tính tổng mass và top1 occupancy của từng target prototype, cả trước/sau mask; số prototype “được dùng” không cho biết mass có đều hay không.
- Đo q norm, query variance, W entropy, margin, target cluster size và view stability theo model/photo; so failure và success với n nhóm công khai, không coi correlation là cause.
- So cùng T/mask ba teacher shadows: clean W gốc, W tráo patch, và W cân mass có giới hạn. Nếu identity/tráo đều cho cùng local update hoặc proxy gain, chưa có bằng chứng correspondence có ích. Nếu cân mass chỉ làm local norm lớn hơn thì đó là strength confound.
- Lưu per-model local gradients và actual-step finite delta G/O, không chỉ aggregate G–local cosine. Aggregate có thể che việc một surrogate được lợi còn surrogate khác mất.

**Không dùng** target coverage như mục tiêu mặc định, không ép balanced matching từ kết quả này: IAU-FOA đã chỉ ra hard marginals có thể ép correspondences không đáng tin. Không có một luật “coverage càng cao càng tốt” cho caption transfer.

## 4. Phạm vi đọc tài liệu trong repo

Đã đọc toàn bộ các Markdown technical contexts hiện có. IAU-FOA (237 dòng), PRAF (394) và SPARK (343) được đọc theo các đoạn không bỏ phần cuối trong lượt này. O-Attack (913) và MPCAttack (420) đã đọc đầy đủ trong audit trước; source/missing-asset caveat nằm trong [novelty audit](../evidence_guided_method_20261202/NOVELTY_AUDIT.md). Ba context đầu là bản trích kỹ thuật có ghi rõ phần bỏ qua, không phải toàn văn PDF; không gọi việc đọc context là đã đọc mọi phụ lục gốc ngoài context.

| Nguồn | Cơ chế liên quan | Bài học và giới hạn |
|---|---|---|
| IAU-FOA | Global cosine; clustered local UOT; detached plan/confidence; photometric views; score-ratio ensemble weights | Target/source correspondence và mass relaxation đã có; paper ablation khác dataset/ensemble/judge, không thay thế kết quả OSRT |
| PRAF | Target resolution schedule; intermediate CLS/patch; layer rank theo input-gradient cosine; same-position top60% patches | Intermediate feature và gradient-aligned layer selection không mới; direct index vẫn có bố cục mismatch; printed sign update có mâu thuẫn với minimized distance |
| SPARK | Source/target-conditioned generator, tied unrolled refinement, PRAF feature loss | Warm start có prior art, cần training riêng; train loss tốt hơn nhưng transfer kém hơn ở untied ablation nhắc lại giới hạn surrogate proxy |
| O-Attack | Late-layer semantic anchors; stochastic encoder/image/text states; score mean/variance consensus | Consensus score không đồng nghĩa pixel gradient agreement; thêm variance/dropout/anchors không mới |
| MPCAttack | Image/text fusion, CLIP/InternVL/DINO paradigms, target/source contrast | Fusion/multiple paradigms không mới; concat không tự tạo cross-block interaction khi chỉ tính dot/cosine |

Source local SHA: IAU `c340ce21f1569ba52c342dd5b908f7534105668109fb158c26a369f73926f32a`; PRAF `4566fa109ef5fb6c7839f1bd8b014f90ce2569be59a9ef49a32105e3d480f034`; SPARK `8f9911c76a66fafe3f2b9ba2f7cdc4cf6241231f5337d3fd0cc668f11c37e501`. O/MPC pins và full-reading record giữ ở audit trước.

## 5. Nguồn gốc về transfer gradient: nên dùng làm control

### CWA: flatness và cross-surrogate agreement đã có

Common Weakness Attack kết hợp một bước reverse SAM và forward minimization trên ensemble; CSE thực hiện các cập nhật nhỏ lần lượt theo surrogate, normalize gradient L2 rồi dùng update tổng với momentum. Bài phân tích gradient cosine có điều kiện/approximation, không là định lý cho mọi sign/clamp step hoặc mọi VLM. Nó còn có ứng dụng black-box VLM trong paper. Vì vậy proposal “thêm SAM + làm gradient đồng thuận” va chạm prior art trực tiếp. [CWA, phương pháp và phụ lục](https://arxiv.org/html/2303.09105v2).

### Variance Tuning không phải statistical variance scalar

VT định nghĩa correction `v(x)=E_neighbor[∇J(x')]−∇J(x)`; VMI cộng correction của iteration trước vào gradient hiện tại rồi normalize L1, tích lũy momentum và sign update. Thêm sampled-neighborhood smoothing là một control literature-derived tốn thêm backward, không phải novelty. Đổi chiều optimization cho loss targeted phải làm nhất quán, không copy dấu classifier untargeted. [VT, CVPR2021](https://arxiv.org/html/2103.15571v1).

### Flat hơn không bảo đảm transfer tốt hơn

NeurIPS2024 *Transferability Bound Theory* trực tiếp phản biện suy luận “flatness tăng ⇒ transfer tăng”, và đưa một bound/surrogate objective riêng. Điều này không bác bỏ hiệu quả thực nghiệm CWA/VT; nó bác bỏ việc dùng một chỉ số flatness để bảo đảm caption transfer trong run mới. [Nguồn gốc](https://proceedings.nips.cc/paper_files/paper/2024/hash/49f80e4d2471ad4f2edf4f5f1ab62339-Abstract-Conference.html).

### Ensemble diversity khác raw agreement

ICML2025 *Understanding Model Ensemble* phân tích vulnerability, diversity và complexity, với các điều kiện của lý thuyết. Nó không nói maximize pairwise gradient cosine luôn tối ưu; làm mọi surrogate giống nhau có thể mất đa dạng. Không dùng raw cosine giữa embedding của hai model có không gian khác nhau để suy ensemble agreement. So gradient trong cùng pixel coordinates hoặc so thứ hạng/margin riêng từng model. [Nguồn gốc](https://arxiv.org/abs/2410.06851).

M-Attack-V2 còn đã có source multi-crop averaging, target auxiliary semantic anchors và patch momentum; thay target bank hoặc smoothing không tự mới. [Nguồn gốc](https://arxiv.org/html/2602.17645v1).

## 6. Hướng thử nghiệm ưu tiên: tối đa hai thay đổi, không gộp mọi remedy

### A. Baseline-referenced finite-step local budget

Giữ teacher và projected representation Exp22 để chỉ kiểm tra cơ chế phân bổ local gradient. Đặt `g0=∇(G+O)`, `gL=∇Llocal`, candidates `dλ=clip(delta−sign(g0+λgL),−16,16)−delta`, với grid **đã khóa trước run** `{0;0,25;0,5;1}`. `d0` là step Exp1 từ cùng trạng thái. Không áp một dấu sign khác sau projection.

Trên current panel đã freeze crop/photo/target/weights/W/mask, đo:

`Delta_G(λ)=G(delta+dλ)−G(delta+d0)` và tương tự O, local.

Chỉ nhận một λ>0 nếu nó giữ G/O trong tolerance đã khóa so với **baseline candidate**, đồng thời cải thiện local so với baseline candidate theo rule đã công bố. Không chỉ so với delta trước bước: một step có thể làm G giảm nhưng vẫn làm mất nhiều gain G so với Exp1. Baseline λ0 luôn là fallback; nếu mọi λ>0 không đạt thì trả baseline, không tăng grid hoặc nới tolerance sau khi biết judge.

Đây là discrete surrogate line search/acceptance có prior art tối ưu, không phải solver mới hoặc guarantee. Rule local tie-breaking, aggregate hay worst-model constraints, numeric tolerance và probe frequency phải preregister. Dùng finite-step trên cả ba surrogate có thể overfit validation objective; gate chỉ bảo vệ objective đã chọn. Nếu teacher vốn không hữu ích thì gate có thể chỉ làm local term inactive, không sửa teacher. Báo acceptance/fallback, selected lambda, actual update difference, per-model regret và chi phí extra forwards.

Review định lượng cho ngân sách đề xuất của agent chính: nếu `B_j=.05 max(0,j_before−j_base)`, base đang cải thiện P>0 thì candidate giữ ít nhất `0,95P−tolerance_j` tiến bộ trên panel đó. Nếu base không cải thiện, ràng buộc chỉ yêu cầu không kém base ngoài tolerance, không bảo đảm objective giảm tuyệt đối. Aggregate G/O vẫn có thể che regression của một model hoặc view; log riêng các delta này nhưng không âm thầm thay rule aggregate thành worst-model sau khi xem pilot.

Không cần giả định raw G/O conflict để thử A. Lý do thử là opportunity cost so với baseline step của local guidance, nhưng cần actual Exp22 probes chứng minh opportunity cost xuất hiện trước khi chạy thêm lâu.

### B. Pre-projection representation, assignment cố định

Giữ W, mask và **cluster labels từ projected bank** để không thay representation và correspondence cùng lúc. Từ cùng target token membership, xây prototype trong pre-projection post-LN visual space; normalize theo feature dimension, cùng nguyên tắc pooling. Teacher q được tính bằng đúng W; local term và G/O còn lại giữ nguyên. Đây là một representation ablation, không có whitening hay learned projector.

Thay representation vẫn làm đổi geometry, gradient norm và local loss scale. Nếu không có independent calibration để cân strength, báo rõ confound và ghi gL/g0, actual update difference; không fit scaling theo 20 pair/judge rồi gọi xác nhận. Không lấy intermediate arbitrary projection và gọi đã có cross-modal semantics.

Control tối thiểu cho B: projected A2 cùng rule gradient budget; pre-projection cùng rule, W/mask/cluster labels; lambda0 parity. Không thêm stable-view bank hoặc layer selection trong cùng test. Nếu cần khám phá intermediate layer, đó là factor tiếp theo với PRAF-style selection control và equal-compute budget.

## 7. Những hướng nên giữ diagnostic trước

**Cross-surrogate local benefit.** Tính gradient local từng model, kiểm tra candidate của model đó trên G/O của hai surrogate còn lại từ cùng frozen state. Đây là cross-validation nội bộ ba optimizer, không phải held-out evaluation encoder; không được dùng encoder đo lường để chọn candidate. Chỉ nếu một mẫu hình mất lợi ích xuyên surrogate rõ ràng và lặp lại mới có lý do nghiên cứu consensus allocator. Raw gradient cosine âm riêng lẻ không đủ.

**Stable teacher bank.** Exp22 chỉ dùng full-target bank; năm target views là diagnostic, không lọc prototype. Vì thế stable-bank SLCG chưa bị bác bỏ. Nhưng “stable” cần cùng vùng trong chính target và đo variance sau crop-context; canonical ROI không đảo ngược attention. Giữ fixed teacher algorithm và so full-only bank trước khi quy mọi failure cho target drift.

**Filtered augmentation.** Exp18 mild photo đã giảm điểm dù clipping/agreement tốt hơn. Không lặp lại kết luận bỏ scale4 từ norm hoặc clipping. Chỉ đo leave-view-out actual-step finite gain trên base G/O và target-feature drift; nếu có bad-view criterion ổn định, kiểm tra adaptive filter đối chứng fixed equal-count photo với cùng compute. Chọn view theo localloss dễ giảm có thể loại view khó nhưng hữu ích.

**Target coverage.** Cân mass prototype là một hypothesis về correspondence; không có object labels để biết target cluster quan trọng. Thử limited reweighting phải so uniform/shuffled/mass-preserving controls, tránh quay lại forced matching mà UOT đã xử lý. Không thêm coverage + pre-projection + allocator cùng lúc.

## 8. Kiểm tra trùng các thử nghiệm đã có

| Nhóm | Điều đã biết | Điều không nên lặp hoặc suy rộng |
|---|---|---|
| Exp8–10 | Gate gradient conflict trước đó không đủ bằng chứng mở controller | A không được đổi tên PCGrad/QP hoặc dùng conflict làm premise mặc định |
| Exp11 | Alpha0,5×300 thấp hơn mốc chính | Không chỉ giảm step rồi gọi transfer-aware |
| Exp12/C | Tắt text lực hút theo ngưỡng hoặc image-only G không hơn Exp1 | Giữ G/O và text fusion gốc, không trở lại local text |
| Exp13/14 | 600 bước nằm ngoài nhóm so sánh 300 theo yêu cầu | Không đưa endpoint600 vào ranking hoặc tính gain mới ở đây |
| Exp15 | Năm vị trí crop tăng coverage nhưng điểm giảm | Không ép đều spatial exposure mặc định |
| Exp16 | Valid pixel projection có AvgSim cao hơn nhưng ASR thấp hơn Exp1 | Projection là control riêng, không credit cho local metric |
| Exp17 | Geometry audit-only, chưa có validated attack metric | Không coi PCA/IsoCLIP đã chứng minh tốt cho run |
| Exp18 | Mild photo chưa cải thiện endpoint | Không repeat một schedule photo nhẹ đơn thuần |
| Exp19/20 | Proposal trong report cũ, chưa phải kết quả run | Không gán endpoint/ASR cho proposal |
| Exp21 | Concept/confuser CCEM bị bỏ theo yêu cầu | Không đưa text-grounding trở lại bằng tên khác |
| Exp22 | A2 weighted cosine attraction hoạt động nhưng chưa tăng transfer; profile inactive ở scale khóa | Không gọi A2 là structural alignment, không coi profile có kết quả300 |

## 9. Tiêu chí bác bỏ và cách báo kết quả

Nếu A chỉ fallback hầu hết thời gian hoặc không đổi update thì premise allocator chưa có tác dụng. Nếu B chỉ tăng local norm mà không hơn control strength tương ứng thì chưa có bằng chứng representation tốt hơn. Nếu uniform/shuffled W đạt ngang hoặc hơn clean W thì chưa có bằng chứng correspondence hiện tại hữu ích. Nếu proxy/cross-model probes đẹp nhưng caption vẫn giảm thì bác bỏ proxy selection rule, không tiếp tục thêm complexity để giữ câu chuyện.

Xác nhận cuối dùng cùng references/captioning/judge, per-model AvgSim/ASR≥0,3/0,5/0,7, paired per-pair deltas và regressions. Đếm forward/backward và walltime; finite candidate selection tốn compute và cần control budget tương ứng. Không dùng benchmark judge chọn λ/view/layer/checkpoint. Vì n20 đã được dùng phát triển nhiều lần, một gain trên n20 chỉ exploratory; cần pairs/seeds mới trước khi khẳng định tổng quát.

**Ưu tiên cuối:** dùng actual Exp22 finite probes để quyết định A có premise; tách B thành kiểm tra representation với fixed correspondence. Neighborhood SAM/VT, target coverage và stable-view bank là controls hoặc factor tiếp theo, không gộp thành một phương pháp mới chưa được kiểm chứng. Không có cam kết tăng ASR/AvgSim hoặc novelty toàn cục từ các công thức này.
