# Đối chiếu prior art và kiểm tra toán học cho local alignment

Ngày 04-12-2026. Đây là tài liệu nghiên cứu, không có thay đổi attack, tải model hoặc chạy model.

**Mục tiêu:** tăng cả ASR và AvgSim so với baseline và Exp1 trên cùng các cặp FOA, ngân sách nhiễu và giao thức đánh giá. Caption bank vẫn là LLaVA độc lập; mỗi VLM được đánh giá dùng caption của chính nó trên ảnh target sạch làm reference; judge vẫn là gpt-4o-mini. Surrogate tối ưu và encoder đo lường phải tách biệt.

**Kết luận:** một loss khớp phân bố phản hồi của patch đối với cặp khái niệm đúng–dễ nhầm đáng được kiểm tra, nhưng chưa có bằng chứng về hiệu quả hoặc tính mới toàn cục. Multi-crop, semantic anchors, căn chỉnh patch, contrastive loss và histogram matching đều có prior art. Điểm có thể phân biệt của đề xuất là kết hợp phản hồi tương phản theo khái niệm, target được điều kiện hóa theo crop và eligibility chỉ từ ảnh sạch, trong khi giữ nguyên G/O của Exp1.

## 1. Phạm vi đọc và nguồn gốc

Đã đọc đầy đủ hai bản Markdown trong lần audit trước, bao gồm phụ lục: [O-Attack.md](../../papers/O-Attack.md), 913 dòng, SHA256 `bdc9aba7f5b4ab8e9323abb044ce949cc8d6bf26539f75d79b8a01411dbb4a7d`; [MPCAttack.md](../../papers/MPCAttack.md), 420 dòng, SHA256 `bac05aa4722f63740412c639c2590eb64be78308f9436170f7c12c29eb62ec7f`. Đã kiểm tra lại số dòng và SHA trong lần này. Một số công thức là liên kết ảnh nhưng thư mục asset không có trong repo; không suy diễn nội dung ảnh bị thiếu. Đối chiếu công thức và code được ghi trong [audit trước](../evidence_guided_method_20261202/NOVELTY_AUDIT.md).

Lần này đọc trực tiếp phần phương pháp M-Attack-V2, SGHA và code loss chính thức của FLAIR. Không gọi một paper là đã đọc toàn văn nếu chỉ kiểm tra abstract hoặc phần phương pháp. Các nhánh GitHub `main` là nguồn có thể thay đổi; chưa ghim commit để tái lập.

## 2. Những phương pháp gần nhất

| Nguồn | Cơ chế đã có | Hệ quả đối với tuyên bố mới |
|---|---|---|
| O-Attack | Anchor nhiều lớp, image/text score, augmentation/dropout và consensus theo mean/variance | Thêm ngữ nghĩa, nhiều lớp hoặc consistency không đủ mới |
| MPCAttack | Fusion ảnh–caption và cộng tác nhiều loại encoder | Fusion hoặc nhiều feature space không đủ mới |
| M-Attack-V2 | MCA nhiều crop source; ATA nhiều ảnh target ngữ nghĩa gần; Patch Momentum | Bất đối xứng source/target và nhiều target anchors đã có |
| SGHA | Anchor ngữ nghĩa có trọng số; CLS và mean-patch nhiều lớp; đồng bộ CLS/EOS sau projection | “Hierarchical local semantic alignment” là mô tả quá rộng để tuyên bố mới |
| FLAIR | Pooling patch được điều kiện hóa bằng text, huấn luyện với nhiều sub-caption | Không thể gọi pooling từ frozen CLIP thông thường là đã có grounding tương đương FLAIR |
| DeepHist; Histogram Loss | Phân bố/histogram khả vi và mục tiêu phân biệt embedding | Histogram hoặc matching phản hồi phân bố tự nó không mới |

### O-Attack và MPCAttack

Viết gọn mục tiêu minimization của O-Attack là `−mean(rv)+λv var(rv)+α[−mean(rt)+λt var(rt)]`, với `rv=cos(a,v_target)` và `rt=cos(a,t_target)−cos(a,t_source)`, sau khi tổng hợp anchor. Đây là consensus score, không phải khớp phân bố patch theo từng khái niệm. [O-Attack](https://arxiv.org/abs/2609.33833).

Code MPCAttack tương đương tối thiểu hóa `softplus((s_source−ω s_target)/τ)` trên feature cộng tác. Với một mẫu, gradient là một hệ số dương nhân `∇s_source−ω∇s_target`; đổi sang binary InfoNCE không tự tạo một hướng ngữ nghĩa khác. Khác biệt paper/code về chuẩn hóa từng block đã có trong audit trước. [MPCAttack](https://arxiv.org/html/2603.04846v3), [code chính thức](https://github.com/LiYuanBoJNU/MPCAttack).

### M-Attack-V2

Eq. (3–6) tách `E_{T,y} L(f(T(x_adv)),y)`. MCA lấy `K⁻¹Σk ∇x L(f(Tk(x)),y)`. ATA thêm các target phụ: `K⁻¹Σk[L(f(Tk(x)),y0)+(λ/P)Σp L(f(Tk(x)),yp)]`. Vì vậy, giảm drift của target hoặc giữ target semantics khi crop đã là hướng nghiên cứu hiện hữu; không được gán nhận định gradient của paper thành phép đo trên log OSRT. [Phương pháp chính thức](https://arxiv.org/html/2602.17645v1#S3).

### SGHA

Eq. (2–8): `wk=softmax(cos(φ(anchor_k),ψ(text))/τ)`; `Lanc=1−Σk wk cos(φ(adv),φ(anchor_k))`. Với `D=1−cos`, `Lfeat=Σl[λcls D(cls_adv,cls_anchor)+λspa D(mean_patch_adv,mean_patch_anchor)]`; target trung gian là hỗn hợp anchor có trọng số. `Lmid=Σl D(cls_adv^l Wproj,eos_text^l Ptxt)`. Tổng loss cộng text, anchor, feature và mid terms. Mean-patch là descriptor tổng hợp, không giữ danh tính từng patch hoặc quan hệ không gian. Projection trung gian cho phép so sánh về kích thước; không phải chứng minh mọi layer đã căn chỉnh ngữ nghĩa. [SGHA, phần III](https://arxiv.org/html/2602.01574v1#S3).

### FLAIR

Code chính thức tính `u_ij=normalize(visual_proj(t_j,H_i,H_i))`, `z_ij=scale·u_ijᵀ normalize(t_j)+bias`, rồi `L_tcs=−Σij log σ(y_ij z_ij)/N_text` theo layout sampled text của implementation. Nhánh tùy chọn cộng multi-positive sigmoid global loss và lấy trung bình hai loss. Đây là huấn luyện pooling có tham số, không phải thay một công thức loss vào token CLIP rồi mặc định có cùng năng lực. [Code loss](https://github.com/ExplainableML/flair/blob/main/src/flair/loss.py#L230), [mô tả chính thức](https://github.com/ExplainableML/flair).

## 3. Đề xuất cần phân biệt rõ với prior art

Đây là công thức đề xuất nội bộ, không phải công thức được trích từ các paper trên. Tên làm việc nên là **crop-conditioned contrastive evidence matching**. Chưa nên dùng từ “certified” nếu eligibility chỉ là heuristic surrogate.

Giữ nguyên toàn bộ `G_original+O_original`, fusion, reward/controller, beta=1, augmentation và budget của Exp1 trong nhánh thử loss đầu tiên. Chỉ thêm `λ L_evidence`. Với model `m`, crop `c`, patch `p`, đặt `z_mcp` là feature sau pipeline patch extraction đã khai báo và `h_mcp=z_mcp/||z_mcp||`. Caption bank độc lập cung cấp mô tả đúng `t_k+` và mô tả dễ nhầm `t_k−`, được normalize riêng. Đặt:

`d_mk=t_mk+−t_mk−`, `r_mcpk=h_mcpᵀ d_mk`.

Không tự normalize `d` nếu chưa kiểm soát tác động: norm của nó mang thông tin độ gần giữa hai mô tả. Vì `||d||≤2`, miền `r` là một tập con của `[−2,2]`, không mặc định `[−1,1]`.

Tóm tắt phân bố phản hồi qua các patch bằng:

`S_mck(b)=P⁻¹ Σp σ((r_mcpk−b)/τ)`.

Đây là **survival function trơn**, xấp xỉ tỷ lệ patch có phản hồi vượt `b`; CDF theo quy ước thông thường là `1−S`. Dùng năm threshold chỉ là một embedding năm chiều của phân bố, không khôi phục đầy đủ phân bố.

Đối với clean target crop được xác định trước, cache `S_target_mck(b)`, refs và mask `ω_mck`. Một phiên bản tối giản là:

`L_evidence = [Σm,c,k,b ω_mck Huber(S_adv_mck(b)−S_target_mck(b))] / [|B| Σm,c,k ω_mck]`.

Nếu tất cả mask bằng zero, định nghĩa term và gradient bằng zero. Mọi target, mask và threshold đều detach. Không dùng trạng thái adv để chọn khái niệm đang dễ tối ưu hoặc target đang hợp với adv. Các target view phải tạo thành một reference/expectation đã khai báo; không giả định tọa độ crop source và target cùng chỉ một vật.

Histogram khả vi là cơ chế đã có: DeepHist dùng histogram màu/joint và distribution objectives; Histogram Loss học phân biệt embedding từ thống kê similarity. Chuyển đại lượng thống kê thành phản hồi patch–khái niệm là khác biệt ứng dụng cần thử, chưa chứng minh là thuật toán mới. Hue-Net cũng là prior về histogram loss khả vi cho image-to-image translation. [DeepHist](https://arxiv.org/abs/2005.03995), [Hue-Net](https://arxiv.org/abs/1912.06044), [Histogram Loss](https://proceedings.neurips.cc/paper_files/paper/2016/hash/325995af77a0e8b06d1204a171010b3a-Abstract.html).

Không cần Sinkhorn không có nghĩa là ý tưởng không liên quan tới OT: trong một chiều, `W1=∫|CDF_a(b)−CDF_t(b)| db`. Huber trên một lưới survival hữu hạn không bằng công thức đó, cũng không bằng `W2²`. Đã có nghiên cứu tính sliced-Wasserstein từ CDF mà không sorting; vì vậy chỉ nên nói đề xuất **không tối ưu transport plan hoặc giải Sinkhorn**. [Nguồn gốc CDF-only sliced-Wasserstein](https://arxiv.org/abs/2606.30310), [giải thích của Gabriel Peyré, gồm phân biệt W1/Cramér/W2](https://www.gpeyre.com/blog/2026/12/02/wasserstein-distance-without-quantiles/).

## 4. Gradient thực sự khác gì mean/centroid?

Với một threshold, đạo hàm theo feature patch trước normalize là:

`∂S/∂z_p = σ_p(1−σ_p)/(P τ ||z_p||) · (I−h_p h_pᵀ) d`.

Huber nhân biểu thức này với đạo hàm residual rồi cộng theo threshold/khái niệm. Do đó các patch được trọng số khác nhau tùy mức phản hồi hiện tại. Nó không tương đương một vector text centroid cố định hoặc gradient OT. Tuy nhiên, hiệu quả vẫn phụ thuộc Jacobian encoder và bước sign/clamp; một hướng mới trong feature space không bảo đảm pixel update mới hoặc tốt hơn.

Matching phân bố target không đòi mọi patch đạt cosine=1. Nếu target có nhiều patch phản hồi thấp thì profile giữ khối lượng thấp đó. Ngược lại, term có thể kéo phản hồi của một số patch xuống và xung đột với G; không được mặc định mọi gradient đều là target attraction. Cần log gradient từng term, gradient ratio và actual-update difference, cùng `g_termᵀ d_actual` và finite probes giữ nguyên view.

## 5. Target crop, ngữ cảnh và eligibility

Không gắn caption toàn ảnh cho mọi crop: crop có thể mất vật, thuộc tính hoặc quan hệ trong caption. Tạo concept/confuser từ caption bank độc lập; kiểm tra trên clean target và clean target crop. Chỉ các khái niệm có chứng cứ phân biệt ổn định trên crop mới được tham gia loss của crop đó. Khái niệm chỉ có ở toàn ảnh phải được đánh giá ở view có ngữ cảnh toàn ảnh hoặc tạm bỏ, không ép vào crop không chứa nó.

Occlusion sensitivity và score consistency là chứng cứ surrogate, chưa phải chứng nhận grounding. Occlusion còn có thể làm đổi ngữ cảnh hoặc gây out-of-distribution artifact. Thông số eligibility cần calibration độc lập với benchmark; giữ cả tỷ lệ concept bị loại và các trường hợp positive/confuser không phân biệt được. Không chọn hyperparameter theo caption/judge của các VLM được đánh giá.

Threshold `[-.2,−.1,0,.1,.2]` chỉ là ví dụ thiết kế, chưa được calibration. Nếu các phản hồi nằm ngoài vùng này, sigmoid bão hòa và gradient gần zero. Cần kiểm tra tỷ lệ phản hồi nằm trong dải có đạo hàm đáng kể theo model, concept và crop, trước khi chọn threshold/temperature bằng dữ liệu calibration độc lập.

## 6. Những điều profile không thể chứng minh

1. Hoán vị patch giữ nguyên toàn bộ `S`; loss không phân biệt hai bố cục có cùng multiset phản hồi. Nó là local-token evidence distribution, chưa phải spatial relation alignment.
2. Khớp từng marginal của khái niệm không xác định joint distribution. `J_kl=mean_p σ(r_pk/τ)σ(r_pl/τ)` chỉ thêm co-activation trên cùng token; không chứng minh quan hệ “đang cầm”, “ở trên” hoặc “bên cạnh”. Token cuối ViT còn trộn ngữ cảnh ngoài vùng patch gốc.
3. Frozen projected CLIP patch chưa mặc định có alignment với phrase. Năng lực text-conditioned pooling được huấn luyện của FLAIR không chuyển sang một frozen CLIP nhờ đổi loss. CLIP Surgery cũng nghiên cứu các vấn đề của dense explanation và cần sửa cấu trúc/feature. [CLIP Surgery](https://arxiv.org/abs/2304.05653).
4. Một phân bố có thể khớp tại năm threshold nhưng khác ở vị trí khác; nhiều phân bố khác nhau cho cùng profile. Không gọi loss này là khôi phục đầy đủ semantic distribution.
5. Các token đã trộn ngữ cảnh có thể tạo score đúng bằng tín hiệu nền. Eligibility từ cùng surrogate chỉ giảm một số lỗi, không giải quyết tự xác nhận hoàn toàn.

## 7. Các kiểm soát tối thiểu để kết quả có thể diễn giải

Trước attack dài, kiểm tra trên ảnh sạch calibration độc lập xem score phân biệt mô tả đúng với confuser có vượt đối chứng ngẫu nhiên, có ổn định theo crop và có định vị phản hồi hợp lý hay không. Nếu không đạt, không tiếp tục nhánh frozen patch; báo đây là điểm thất bại của giả định biểu diễn. Không tải weights hoặc chạy model local để thực hiện phép kiểm tra này.

Các nhánh cần phân biệt: Exp1 nguyên bản; profile từ global CLS để kiểm tra lợi ích chỉ do thêm semantic scores; mean-response thay survival profile; patch profile không confuser; profile không crop eligibility; và phiên bản đề xuất đầy đủ. Khống chế compute/views và λ; ghi rõ thử nghiệm nào đổi nhiều yếu tố. `λ=0` phải khôi phục chính xác Exp1. Chạy eligibility từ clean reference, không từ adv; dùng cùng seed và caption bank để so sánh.

Phải báo cả ASR, AvgSim, paired per-model delta và các mẫu bị giảm. Các caption lỗi hiện có gợi ý nhầm vật/thuộc tính/ngữ cảnh đáng kiểm tra; chúng không chứng minh profile matching sửa được lỗi đó. Surrogate loss giảm, feature score tăng hoặc gradient ít xung đột hơn đều không thay thế kết quả held-out.

**Đánh giá tính mới:** có một cấu hình cụ thể có thể kiểm nghiệm và phân biệt với các công thức đã đối chiếu; chưa đủ cơ sở để tuyên bố mới toàn cục. Tuyên bố mạnh hơn chỉ hợp lý sau kiểm tra prior art mở rộng và ablation cho thấy lợi ích không giải thích được bằng thêm text negatives, thêm crop hoặc histogram matching thông thường.
