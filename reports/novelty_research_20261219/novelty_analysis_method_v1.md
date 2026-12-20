# ERT-Attack — Novelty assessment, research insights and methodology (v1)

**Research objective.** Đánh giá đóng góp khoa học của Entity–Relation Transport (ERT) trong bài toán targeted transfer trên VLM, giải thích động cơ của phương pháp từ chuỗi EDA/thí nghiệm trước đây, và xác định bằng chứng cùng đối chứng còn cần trước khi phát biểu novelty trong paper. Phạm vi là benchmark caption ảnh đích của FOA, các artifact Exp27–32 và code ERT/ORERT hiện tại. Ngày 19/12/2026.

## 1. Quyết định nghiên cứu

**ERT hiện đủ cơ sở để viết một paper, với novelty chính là caption-grounded local transport có cấu trúc entity–relation.** Exp32 cung cấp bằng chứng cấp caption rằng toàn bộ module ERT có ích so với OT và không local trên 100 cặp. Kết luận này mạnh hơn đánh giá ngày 16/12, khi ERT−OT trên Exp27 chỉ đạt +0,00375 AvgSim và CI chứa 0.

Điểm khác biệt đáng bảo vệ là thay đơn vị căn chỉnh local từ các mẫu đặc trưng trực quan vô danh sang các node target có ngữ nghĩa được xác định từ caption độc lập, thêm node scene, và biểu diễn quan hệ qua vị trí tương đối và sai khác vector của các node sau transport. Việc cấp khối lượng cho từng entity là một prior có thể phân tích được. Quan hệ được sử dụng ở hai vị trí khác nhau: trong chi phí lập kế hoạch transport và trong local feature loss.

Tuy vậy, **chưa có bằng chứng cô lập phần graph/relation là nguyên nhân của +0,022 AvgSim**. Nhánh OT của Exp32 dùng spherical k-means, 10 node đồng khối lượng, balanced transport và một lần giải plan. ERT dùng entity + scene, prior khối lượng khác, relaxed patch marginal, hai vòng refinement chi phí quan hệ và relation loss. Do đó kết quả là so sánh hai module toàn phần. Sự khác biệt có thể đến từ grounding, mass prior, relaxation, relation hoặc tương tác giữa chúng.

Tôi đề xuất cách đặt trọng tâm cho bản thảo:

- **Một đóng góp phương pháp chính:** Entity–Relation Transport dựa trên target-caption graph và prior entity/scene mass, kết hợp local feature correspondence với cấu trúc target.
- **Một đóng góp phân tích:** chỉ ra vì sao global embedding alignment và local appearance alignment chưa đủ để suy ra transfer caption, với phản ví dụ và phân tích từ dữ liệu đã đo.
- **Một đóng góp thực nghiệm:** đánh giá ghép cặp trên 200 cặp FOA và bốn VLM, cùng ablation 100 cặp, CI và độ nhạy giữa VLM. Các kết quả trên tập dev có giới hạn về khái quát.

Giữ multi-view, fusion, source-aware target và projection trong phần methodology như các thành phần cần thiết của hệ thống, ghi rõ nguồn cảm hứng. Không nâng chúng lên thành bốn hoặc năm innovation độc lập. Hiện nên tránh claim first-ever graph attack, first relational alignment, first unbalanced OT, first source repulsion, first multi-view, superior on all VLMs và universal SOTA.

## 2. Analysis — Những vấn đề nghiên cứu thực sự đã quan sát

### 2.1. Global alignment có tính bất định về ngữ nghĩa

Trong các phương pháp encoder-based, việc đạt cosine cao với biểu diễn target là điều kiện hữu ích nhưng không xác định đầy đủ nội dung mà VLM sẽ giải mã. Với hai vector đơn vị $u$ và $v$, nếu $u^\top v=c$, ta có thể viết

$$u=cv+\sqrt{1-c^2}\,w,\qquad w\perp v,\quad \|w\|_2=1.$$

Nhiều hướng $w$ tạo ra cùng cosine. Đại lượng cosine đơn lẻ không xác định entity nào hiện diện, hành động nào đi với entity nào, hay cách các vùng liên hệ với nhau. Điều này là nhận xét về hình học của representation, chưa chứng minh các hướng đó đều khả đạt trong ngân sách perturbation.

EDA Exp16 và Exp22 minh họa mismatch này. Cặp 0000 của Exp16 có fused cosine 0,824 nhưng Qwen score 0,4, trong khi cặp 0018 cosine 0,759 và cả ba VLM đạt ngưỡng. Cặp 0000 Exp22 có fused cosine khoảng 0,835 nhưng mean judge 0,4. Trên population `new500` n=250, association giữa alignment và score ở cùng method vừa phải (Spearman thường 0,3–0,45), song association giữa **chênh alignment** và **chênh score** của OSRT10−MPC chỉ khoảng 0,05–0,15. Một held-out alignment còn cung cấp thông tin bổ sung sau khi control surrogate alignment (partial rho 0,14–0,29). Bằng chứng này ủng hộ việc đánh giá transfer trực tiếp thay vì lấy mức giảm surrogate loss làm kết quả chính.

Nguồn: [Proxy failure mechanism](../eda_proxy_failure_mechanism_20261205/REPORT_vi.md), [Source correlation EDA](../eda_source_correlation_review_20261204/REPORT_vi.md). Các số của study lịch sử được trích theo báo cáo gốc, với từng cohort và VLM tương ứng.

**Insight đưa vào Introduction/Analysis.** Global target similarity thiếu thông tin về cách phân bổ ngữ nghĩa cục bộ. Mục tiêu nghiên cứu của ERT là khảo sát xem việc bổ sung correspondence cho các entity và cấu trúc giữa chúng có liên quan đến mức khớp caption cao hơn trên những encoder/VLM khác hay không. Đây là một giả thuyết có thể kiểm tra bằng ablation.

### 2.2. Fusion ảnh–text hữu ích nhưng có khác biệt modality và hình học

Ký hiệu $i$ và $h$ là image/text embedding đơn vị của target, $r=i^\top h$ và $t=\operatorname{unit}(0.6i+0.4h)$. Ngay cả ảnh target sạch cũng có

$$i^\top t=\frac{0.6+0.4r}{\sqrt{0.52+0.48r}}.$$

Khi $i$ và $h$ không cùng hướng, giá trị này thường nhỏ hơn 1. Vì thế monitor $D=1-\cos(g(x_{adv}),t)$ không có mốc bằng 0 ở mọi clean target. EDA phân rã $D$ trong 18.000 dòng trajectory E11/E12/E12C cho thấy phần dư ngoài mặt phẳng image–caption chiếm 52,6–60,7% sai số cuối; các thành phần cộng lại tái tạo $D$ với sai lệch dưới $1,14\times10^{-7}$. Nhánh E12 có nhánh hút text trực tiếp làm AvgSim tăng 0,0233 so E12C trên 20 cặp × 3 VLM, nhưng CI95 [−0,0233; +0,0717]. Anisotropy được đo trên một independent pool, với cosine trung bình giữa ảnh không liên quan khoảng 0,49/0,47/0,38 trên ba surrogate. Đây là bằng chứng representation có common component. Centering chưa được xác nhận là cách tăng transfer.

Nguồn: [Fusion error geometry](../eda_fusion_error_geometry_20261205/REPORT_vi.md), [Source correlation](../eda_source_correlation_review_20261204/REPORT_vi.md).

**Insight.** Một caption toàn ảnh bổ sung ngữ cảnh cho image anchor nhưng không cung cấp correspondence một cách tường minh. Cần phân biệt text như nguồn ngữ nghĩa độc lập với độ tin cậy của patch matching. ERT dùng embedding ảnh–text cho global target và lấy text entity làm chỉ dẫn để xây prototype từ patch của target. Phần dư trong fusion có thể chứa nhiều loại feature, do đó không nên gán toàn bộ phần dư cho background hay source semantics.

### 2.3. Local appearance alignment thiếu định danh ngữ nghĩa và cấu trúc

FOA cluster patch rồi vận chuyển giữa các pattern. Những prototype có tương đồng thị giác không đương nhiên thể hiện từng entity có trong caption. Một pattern phổ biến của nền có thể chiếm các assignment và các vùng khác nhau có thể khớp về appearance nhưng khác về vai trò ngữ nghĩa. Đây là hạn chế về lựa chọn đơn vị biểu diễn, khác với việc lựa chọn thuật toán Sinkhorn.

EDA các nhánh E15/E16/E18/E22A2 cho thấy trong cặp 0009 có các candidate cải thiện proxy toàn ảnh song AvgSim lại giảm. Exp22A2 thực sự đổi projected update khoảng 7,606% trong pilot. Production n20 cho AvgSim 0,7167 so với baseline 0,7300, CI của baseline−A2 chứa 0. Một local loss hoạt động được không bảo đảm mục tiêu local phù hợp với câu caption. Các diagnostics còn cho thấy trên 120 current-panel probes local term cải thiện local 120/120, nhưng giảm mức cải thiện G và O so với bước base ở lần lượt 84/120 và 115/120. Điều đó chỉ ra trade-off của update dưới constraint, chưa đo causal contribution tới caption.

Nguồn: [Exp22A2](../exp22_slcg_20261204/RESULTS_vi.md), [Image embedding analysis](../eda_image_embedding_method_20261205/REPORT_vi.md), [Proxy failure mechanism](../eda_proxy_failure_mechanism_20261205/REPORT_vi.md).

**Insight.** Đưa target entity vào correspondence giúp diễn đạt mục tiêu local ở cấp độ có thể truy vết ý nghĩa. Một node có tên và mass riêng cho phép kiểm tra phân bố assignment. Node scene bổ sung thông tin ngoài các entity được liệt kê. Cần đo chất lượng caption-grounding vì một node có tên vẫn có thể được pooling từ vùng sai.

### 2.4. Quan hệ khác với sự có mặt của từng entity

Hai caption có thể cùng nêu một tập object nhưng khác hành động, thuộc tính hoặc ai tương tác với ai. Việc khớp từng vùng riêng lẻ không quy định được cấu trúc ấy. Tuy nhiên, các số liệu trước đây không đủ để phát biểu rằng mọi failure là lỗi binding. Phân tích Exp30 trên caption Exp27/28 phát hiện trường hợp còn danh từ nhưng mất màu hoặc bối cảnh, cùng trường hợp bank LLaVA và caption reference gọi tên object khác nhau. Đếm từ màu chưa xác định màu thuộc entity nào. [Exp30 analysis](../exp30_ert_tuning_20261213/ANALYSIS_vi.md).

Exp26 thử thêm chi phí gradient conflict (CERT). Output lưu ghi nhận CERT giảm conflict mass G 0,196→0,038, O 0,067→0,012 so với ERT, nhưng cosine gradient local–O thay đổi 0,0359→0,0332 và các proxy phục hồi entity/relation giảm. Raw artifact của Exp26 không còn tại thời điểm audit, nên các số này chỉ hỗ trợ lịch sử quyết định. [Exp26](../exp26_cert_20261212/RESULTS_vi.md).

Exp27 có bằng chứng trực tiếp hơn. Trên 40 cặp, proxy entity/relation của OT là 0,771/0,697, của ERT là 0,842/0,801. So với 10V, ERT tăng margin trên ba encoder held-out +0,00809, CI95 [+0,00237; +0,01377]. So với OT, chênh margin +0,00216, CI95 [−0,00368; +0,00827]. AvgSim ERT−OT ở hai VLM chỉ +0,00375 với CI chứa 0. Trong phân tích sau đó, E/R cùng tăng so OT trên 39/40 cặp, nhưng chỉ 14 trong 39 cặp tăng AvgSim. Đây là lý do không dùng E/R proxy như bằng chứng cho tác động caption của quan hệ. [Exp27](../exp27_ert_transfer_20261212/RESULTS_vi.md), [Exp30 analysis](../exp30_ert_tuning_20261213/ANALYSIS_vi.md).

**Insight.** Quan hệ có giá trị như một prior cấu trúc trong representation, nhưng phải đánh giá tách biệt ở cấp caption. ERT hiện dùng adjacency của các entity đã định danh và hình học giữa các prototype. Chuỗi nhãn quan hệ như `holding`, `behind` hoặc `in the mouth of` được lưu trong graph, nhưng phép tính hiện tại chỉ lấy hai endpoint của mỗi edge. Vì vậy thuật ngữ chính xác là *entity-conditioned relational alignment* hoặc *graph-structured local alignment*. Chưa thể claim phân loại predicate, hiểu hướng subject/object, đảm bảo scene graph đúng hay sửa lỗi binding một cách trực tiếp.

### 2.5. Vấn đề tối ưu, crop và source bias

Loss theo crop/photo thay đổi qua bước, nên đường cong không phải quỹ đạo của một hàm objective cố định. Exp16 vẫn giảm D trung bình 0,00373 trong 50 bước cuối; 16/20 cặp có gain dương và quan sát còn 64,14% phần tử pixel-channel thay đổi. Không có bằng chứng optimizer thường xuyên mắc local minimum hoặc pixel bị khóa hoàn toàn. Exp19 thử momentum và step size trên năm cặp khó: thêm momentum làm D xấu hơn, chưa có đánh giá caption. Multi-view nhằm giảm phụ thuộc vào một crop; tiền lệ trực tiếp là M-Attack-v2. Lợi ích riêng của số view trên native caption chưa được cô lập bởi Exp26, do đồng thời thay target crop aggregation và weighting. [Exp19](../exp19_step_momentum_20261211/RESULTS_vi.md), [Exp26](../exp26_cert_20261212/RESULTS_vi.md), [Proxy failure mechanism](../eda_proxy_failure_mechanism_20261205/REPORT_vi.md).

Một số caption giữ object hoặc context nguồn. Source-aware target của ERT giới hạn hướng repulsion trong không gian trực giao với target. Ở mức vector, thành phần OSR thực chất tương đương xoay hướng đích; phân tích ở §5.2. Lý do giữ nó trong methodology là định nghĩa chính xác global scaffold đã dùng trong ablation. Novelty tự thân của repulsion và lợi ích độc lập của OSR vẫn yếu vì các phương pháp trước cũng có source-negative terms và chưa có control tắt OSR ở cùng cấu hình đủ n.

Exp30/31 bổ sung quan sát về độ mạnh của local branch. Exp30 screen 8 cặp × 50 bước cho `lambda_low` giảm D trung bình 0,00210, nhưng chỉ thắng 4/8 cặp và proxy entity/relation thấp hơn baseline. Exp31 rho sweep trên dev100 có AvgSim 0,6678 / 0,6840 / 0,6922 tương ứng rho 0,15 / 0,30 / 0,45. Rho 0,45−0,15 có chênh +0,0245, CI95 [+0,009; +0,040] theo phân tích trước, còn chênh 0,45−0,30 là +0,0082 với CI chứa 0. Đây là tín hiệu local branch có hiệu ứng, song lựa chọn sau khi xem điểm dev chưa phải confirmation và không thay cấu hình gốc 0,30 trong các bảng Exp31/32. Cần trình bày đây là norm-ratio sensitivity, không phải bằng chứng rằng tăng rho luôn tăng chất lượng caption. [Exp30/31 plan](../exp31_ert200_tune100_20261214/PLAN_vi.md), [rho evaluation](../exp31_ert200_tune100_20261214/RHO_VLM_EVAL.md).

### 2.6. Tóm tắt insight theo cấu trúc problem → intervention → evidence

| Problem quan sát | Thành phần hiện tại | Mức bằng chứng có thể viết |
|---|---|---|
| Global cosine chưa mô tả đầy đủ local evidence | Caption-grounded local alignment | Có phản ví dụ và association; Exp27 C−A held-out dương, Exp32 C−A caption dương |
| Cụm patch không có định danh semantic | Entity/scene nodes với prior mass | Khác thiết kế FOA/IAU-FOA; Exp32 đo cả module, chưa cô lập node prior |
| Appearance matching thiếu cấu trúc của entity | Relation-aware transport và feature-difference alignment | Proxy E/R cải thiện; relation-specific caption effect chưa được xác lập |
| Local term có opportunity cost đối với global update | Relative gradient norm mixing | Có bằng chứng proxy trade-off và sweep rho hồi cứu; chưa có in-scope native ablation normalization |
| Crop variance và source evidence tồn tại | Multi-view và OSR trong global scaffold | Có động cơ từ EDA và prior art; hiệu ứng riêng chưa xác lập |

## 3. Related work và novelty audit

Phân tích sử dụng 16 paper khác nhau trong `papers/` và `papers/Baseline papers/` (MPC có bản PDF và Markdown trùng paper), matrix tài liệu lần trước và đối chiếu nguồn gốc bằng các truy vấn cụ thể về local/relational alignment, optimal transport, caption grounding và source-aware methods. Đây là literature review có phạm vi, chưa phải systematic review toàn bộ lĩnh vực. Một số file Markdown là synthesis, vì vậy số kết quả tự báo cáo của các bài được giữ riêng với benchmark nội bộ.

### 3.1. Baseline gần nhất và overlap thực chất

| Phương pháp | Cơ chế đã có trong prior work | Khác biệt của ERT và vai trò trong paper |
|---|---|---|
| [FOA-Attack (2025)](https://arxiv.org/abs/2505.21494) | Global/local feature alignment, cluster patch, entropic OT, dynamic ensemble weighting | Baseline nền tảng của local transport. ERT định nghĩa node theo entity/scene và thêm cấu trúc quan hệ. Exp32 B là một đối chứng nội bộ cùng scaffold, còn FOA là một phương pháp hoàn chỉnh. |
| [M-Attack (2025)](https://arxiv.org/abs/2503.10635) | Alignment các crop local nhằm khai thác semantic details | Tiền lệ local crop. ERT dùng target caption để biểu diễn các entity và có patch-to-node correspondence tường minh. |
| [M-Attack-v2 (2026)](https://arxiv.org/abs/2602.17645) | Multi-crop alignment, phân tích gradient không ổn định và các kỹ thuật ổn định crop/matching | Benchmark rất quan trọng về hiệu quả transfer và chi phí view. Ten-view averaging phải ghi nguồn, không claim là innovation của ERT. |
| [MPCAttack (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Multi-Paradigm_Collaborative_Adversarial_Attack_Against_Multi-Modal_Large_Language_Models_CVPR_2026_paper.pdf) | Fusion ảnh/text, nhiều training paradigms, contrastive target/source | Đối chứng global semantic fusion và đa encoder. ERT dùng ba CLIP, module local có cấu trúc; so sánh nguyên hệ không cô lập một loss và không cân bằng compute. |
| [IAU-FOA (2026)](https://arxiv.org/abs/2610.06977) | Visual-invariance augmentations, adaptive unbalanced OT trên clusters, soft marginal penalties, plan giữ cố định | **Đối thủ gần nhất về OT.** ERT có node mass target cố định và relax patch side, khác adaptive penalties của IAU; novelty thuộc thiết kế node/graph chứ không thuộc UOT hay photo augmentation. |
| [DFRA-Attack (NeurIPS 2026)](https://neurips.cc/media/neurips-2026/Slides/149920.pdf) | Shared saliency masking, semantic region matching, relation Gram matrices và attention interactions | **Đối thủ gần nhất về relation.** ERT dùng caption-grounded entity graph, phép vận chuyển tới prototype và quan hệ sau correspondence; DFRA dùng cấu trúc tương tác giữa vùng trực quan. Hai phương pháp có chung vấn đề nghiên cứu, cần so trực tiếp. [Bản paper trong repo](../../papers/DFRA-Attack.md). |
| [PRAF-Attack (2026)](https://arxiv.org/abs/2605.09902) | Progressive resolution và local features ở lớp intermediate | Baseline local multi-scale mạnh. ERT có structured nodes/relational objectives. Exp28 đã bỏ PRAF sau smoke thất bại, chưa có điểm hợp lệ trong bảng so sánh Exp32. |
| [O-Attack (2026)](https://arxiv.org/abs/2609.33833) | High-level semantic space ở nhiều layer, nhiều semantic conditions và consensus | Khác trọng tâm representation: ERT dùng target graph/local correspondence. O-Attack là đối chứng transfer gần đây, nhất là trên VLM thương mại. |
| [SPARK (2026)](https://arxiv.org/abs/2611.33414) | Generator học initialization/refinement trên nhiều cặp | Hữu ích nếu paper claim efficiency, nhưng phạm vi có training cost và data khác. ERT hiện là per-pair optimization. |

Nguồn đầy đủ cho đối chiếu nội bộ: [papers matrix ngày 16/12](../eda_novelty_ablation_20261216/evidence/papers_matrix.md), các bản gốc [IAU-FOA](../../papers/IAU-FOA_2026.md), [MPC](../../papers/MPCAttack.md), [PRAF](../../papers/PRAF-Attack.md), [O-Attack](../../papers/O-Attack.md), [SPARK](../../papers/SPARK.md) và [Baseline papers](../../papers/Baseline%20papers/).

### 3.2. Prior art ngoài các baseline cùng benchmark

- [Grounding-Driven Attack (GDA, 2026)](https://arxiv.org/abs/2602.09431) nghiên cứu text-conditioned grounding để cải thiện transfer của encoder-based disruption. Grounding ở cấp noun phrase đã có tiền lệ trong adversarial research. GDA đặt trọng tâm phá evidence của ảnh nguồn, ERT đặt trọng tâm target entity correspondence trong bài toán caption có đích.
- [Graph Optimal Transport (Chen et al., ICML 2020)](https://proceedings.mlr.press/v119/chen20e.html) sử dụng Wasserstein cho node matching và Gromov–Wasserstein cho cấu trúc edge giữa hai domain. Vì vậy graph OT, entity matching và structural matching đều đã có nền tảng lâu trước ERT. ERT vận dụng một dạng assignment có sparse target adjacency cho bài toán per-image perturbation; solver của ERT không phải lời giải chính xác cho Gromov–Wasserstein.
- [VoLTA (Pramanick et al., TMLR 2023)](https://arxiv.org/abs/2210.04135) đã dùng graph OT để weakly supervise alignment giữa patch và text tokens từ dữ liệu image-caption. Đây là prior art chính khi viết về caption-conditioned local matching; khác objective và setting (vision-language pretraining).
- Các kỹ thuật foundational gồm CLIP, MaskCLIP-style dense projection, entropic/Sinkhorn OT và KL-relaxed transport. Phải trích nguồn cho những phần này. Xem draft phương pháp và bibliography hiện có ở [papers/orert_v1](../../papers/orert_v1/). Không cần tạo BibTeX mới từ trí nhớ.

Trong nhóm paper lịch sử còn lại, AttackVLM là mốc encoder-based, SGA và C-PGC tập trung set-level guidance / cross-modal objectives, AdvDiffVLM và AnyAttack khai thác generative hoặc learned perturbation, Chain of Attack có image–text fusion và contrastive matching, X-Transfer có lựa chọn/ensemble encoder. Các bài này giải thích evolution của lĩnh vực, nhưng ưu tiên thêm đối chứng ở §6 dựa trên overlap với claim chính. Dùng bản PDF tương ứng trong `Baseline papers` và phạm vi mục tiêu của mỗi paper; mọi score phải được đo lại trên protocol chung nếu muốn đặt vào cùng bảng.

### 3.3. Ma trận novelty theo thành phần

| Component | Mức novelty trong các tài liệu đã rà soát | Trạng thái bằng chứng | Cách viết |
|---|---|---|---|
| Target nodes gồm entity có tên và scene quadrants, prior mass, correspondence trong local visual token space | Khác biệt rõ nhất so FOA/IAU, nhưng liên quan Graph OT/VoLTA/GDA | Có hiệu ứng toàn module Exp32, cần tách riêng node/mass | Đóng góp trung tâm |
| Relation cost dùng relative position giữa barycenter các node và target graph | Khác DFRA dense Gram/attention alignment; liên quan structural OT | Proxy E/R, chưa có causal caption ablation | Thành phần của đóng góp trung tâm, trình bày đúng mức |
| Relation loss trên difference vectors sau transport | Khác kỹ thuật DFRA, feature differences là phép toán quen thuộc | Chưa có ablation riêng relation loss ở native scores | Thành phần bổ trợ, cần xác minh |
| Relax patch marginal, exact target mass, entropic Sinkhorn | Thiết kế bất đối xứng là cụ thể của phương pháp; UOT/Sinkhorn đã có | Chưa tách relaxation khỏi node/graph | Mô tả cấu trúc bài toán và cite IAU-FOA, OT |
| Multi-view và global fusion | Prior art M-Attack-v2, IAU-FOA, MPC/CoA | Scaffold A/B/C giống nhau theo thiết kế | Trích dẫn và giữ trong implementation |
| OSR | Có source-aware geometry đáng phân tích, source repulsion đã có trước | Phép tương đương góc rõ, benefit riêng chưa đo đầy đủ | Phân tích ngắn, không claim loss độc lập mới |
| Norm-ratio mixing | Kỹ thuật cân bằng gradient quen thuộc, ứng dụng vào ERT | Có rho sweep, chưa cô lập fixed-weight vs norm-ratio | Implementation/detail ablation |

**Verdict:** có novelty ở cách kết hợp các node local có căn cứ ngữ nghĩa với một cấu trúc target graph và mass-controlled transport cho benchmark targeted caption. Bằng chứng hiện tại đủ cho claim ở cấp module ERT. Để phát biểu mạnh về quan hệ hoặc geometry, cần những phép kiểm tương ứng ở §6. Không dùng tên *Entity–Relation* để ngụ ý relation label được mô hình hóa khi code chỉ dùng edge endpoint.

## 4. Bằng chứng thực nghiệm hiện có và giới hạn

### 4.1. Main comparison — Exp31, 200 cặp

Tôi chạy lại script thống kê CPU `reports/eda_novelty_ablation_20261216/scripts/baselines_200.py` trên raw judge `outputs/exp31_eval_run/judge/`. Đủ 5.600 điểm, 800 điểm/method, 200 cặp ID 0–199, bốn VLM. Cùng protocol hash và reference theo (VLM, pair). Không sử dụng số self-reported ở những paper có target, judge hoặc threshold khác.

| Method | AvgSim | ASR ≥0,5 | All-4 ASR ≥0,5 | AvgSim 0–99 | AvgSim 100–199 |
|---|---:|---:|---:|---:|---:|
| **ERT** | **0,6671** | **88,0%** | **66,5%** | **0,6835** | **0,6508** |
| M-Attack-v2 | 0,5783 | 74,8% | 37,5% | 0,5973 | 0,5592 |
| MPC-Attack | 0,5701 | 73,6% | 35,0% | 0,5888 | 0,5515 |
| FOA-Attack | 0,4763 | 56,9% | 19,0% | 0,5047 | 0,4478 |
| M-Attack | 0,4306 | 51,7% | 16,0% | 0,4468 | 0,4145 |
| X-Transfer-Paired | 0,2184 | 19,3% | 2,0% | 0,2315 | 0,2052 |
| AttackVLM | 0,0289 | 0% | 0% | 0,0233 | 0,0345 |

ERT−M-Attack-v2 +0,0889, CI95 [+0,0720; +0,1065]; ERT−MPC +0,0970, CI95 [+0,0805; +0,1142]. Trên nhóm 100–199, các chênh tương ứng +0,0915 [+0,0670; +0,1170] và +0,0992 [+0,0755; +0,1238]. Nhóm 100–199 có ý nghĩa vì cấu hình gốc được khóa trước chạy theo báo cáo Exp31; tránh gọi cả 200 là independent blind test. X-Transfer ghép cặp và AttackVLM có score thấp, nên cần kiểm chế độ target và chi tiết artifact nếu đưa vào bảng chính; không diễn giải thành điểm chính thức của tác giả trên benchmark gốc. [Nguồn scores](../../outputs/exp31_eval_run/judge/) · [Novelty EDA trước](../eda_novelty_ablation_20261216/REPORT_vi.md).

### 4.2. Ablation Exp32, 100 cặp

Nguồn [raw export đã audit](../../outputs/exp32_ablation_ot_mpc_20261219/) và [EDA Exp32](../exp32_ablation_ot_mpc_20261219/exp_32_report.md). 400 adversarial images, 2.000 caption và 1.600 judge scores. ERT/MPC, caption target reference và các điểm tương ứng lấy từ Exp31; A/B được tạo, caption và chấm mới. Toàn bộ 400 ảnh được xác minh L∞≤16/255. Dữ liệu benchmark ERT100 là subset của Exp31, nên không tính vào số cặp độc lập lần thứ hai.

| Arm | AvgSim | ASR ≥0,5 | ASR >0,5 | ASR ≥0,7 | All-4 ≥0,5 |
|---|---:|---:|---:|---:|---:|
| A (10V, no local) | 0,64825 | 86,50% | 70,50% | 55,25% | 62/100 |
| B (10V + local OT) | 0,66150 | 86,50% | 74,25% | 61,75% | 64/100 |
| **C (ERT)** | **0,68350** | **90,25%** | **76,50%** | **63,50%** | **72/100** |
| MPC | 0,58875 | 77,25% | 61,25% | 50,00% | 41/100 |

| Contrast | Mean Δ AvgSim | 95% paired bootstrap CI | Win / tie / loss (pairs) |
|---|---:|---:|---:|
| C−A | +0,03525 | [+0,02000; +0,05075] | 59 / 15 / 26 |
| C−B | +0,02200 | [+0,00725; +0,03700] | 57 / 16 / 27 |
| C−MPC | +0,09475 | [+0,07200; +0,11875] | 78 / 5 / 17 |
| B−A | +0,01325 | [−0,00076; +0,02750] | 45 / 15 / 40 |

Bootstrap theo cặp sau khi lấy mean bốn VLM; 10.000 draws, seed 0. Các CI là marginal, chưa có correction đa kiểm định. Bảng trên hỗ trợ lợi ích của **ERT module so với local OT nội bộ**, trong khi chỉ thêm OT vào A cho CI chứa 0. ASR >0,5 được tính lại để minh họa mức nhạy khi paper khác dùng strict threshold. Giữ convention chính của repo là ≥0,5.

**Phân tích bổ sung từ 1.600 raw scores Exp32** (CPU, ghép cùng model/pair, bootstrap seed 0):

| VLM | 10V | OT | ERT | MPC | ERT−OT | CI95 của ERT−OT |
|---|---:|---:|---:|---:|---:|---:|
| GPT-5.4 | 0,557 | 0,561 | 0,606 | 0,425 | +0,045 | [+0,006; +0,085] |
| InternVL3 | 0,704 | 0,736 | 0,727 | 0,706 | −0,009 | [−0,033; +0,014] |
| Gemma4-E4B | 0,636 | 0,635 | 0,679 | 0,545 | +0,044 | [+0,015; +0,073] |
| Qwen3-VL | 0,696 | 0,714 | 0,722 | 0,679 | +0,008 | [−0,014; +0,030] |

Khi loại lần lượt GPT-5.4, InternVL, Gemma và Qwen khỏi mean, ERT−OT vẫn dương tương ứng +0,01433, +0,03233, +0,01467, +0,02667. Như vậy pooled gain không chỉ phụ thuộc một VLM. Tuy nhiên, ở threshold ≥0,7 đồng thời trên cả bốn VLM, ERT đạt 28/100 so OT 29/100; ưu thế không xuất hiện ở mọi tiêu chí. Mean của minimum score qua bốn VLM cho mỗi cặp là A 0,481, OT 0,497, ERT 0,533, MPC 0,355.

| Nhóm | ERT−OT | CI95 theo cặp (thăm dò) |
|---|---:|---:|
| 0–19 | +0,03250 | [+0,00625; +0,06125] |
| 20–59 | +0,00625 | [−0,01625; +0,02938] |
| 60–99 | +0,03250 | [+0,00750; +0,05812] |

Nhóm 20–59 có hiệu ứng nhỏ, phù hợp với bất định đã thấy ở Exp27 (hai VLM, protocol/run khác). Không lấy nhóm 60–99 ở Exp32 như fresh confirmatory test vì toàn bộ 0–99 đã có trong quá trình phát triển và các lượt đánh giá trước. Thêm nữa ERT/MPC là seed cũ, A/B là lượt mới; dù đã dùng chung reference và rubric, batch, phiên bản backend và nhiễu do tái chạy có thể đóng góp chênh lệch. Khoảng bootstrap chỉ lượng hóa biến thiên theo cặp, không bao gồm bất định giữa seed hoặc judge. Với 100 cặp, +0,022 là tín hiệu đáng chú ý, song không thay bằng chứng same-seed/same-environment replication.

### 4.3. Điều gì có thể tuyên bố ngay

1. ERT đạt pooled AvgSim cao hơn bốn baseline chính trong panel Exp31 n200.
2. Local ERT module cải thiện pooled AvgSim so với không local và k-means OT trong Exp32 n100.
3. C−B dương ở ba VLM và âm ở InternVL, nên claim cross-model transfer phải đi kèm dị biệt giữa model.
4. Component-level effect của topology, predicate, UOT, scene mass, relation loss và norm mixing vẫn chưa được cô lập. Proxy E/R của Exp27 chỉ là evidence về mechanism ở surrogate.

## 5. Methodology — bản tiếng Anh đề xuất để đưa vào paper

Phần dưới thống nhất notation với code frozen Exp27C/Exp31 baseline/Exp32 và refactor `src/ORERT_Attack`. Các biểu thức được kiểm theo implementation, không mô tả phương án chưa thực hiện. Có thể dùng để viết Section III của IEEE manuscript, rút ngắn phần background và đưa chi tiết setting vào Experimental Setup. Tham khảo bản LaTeX hiện có [methodology.tex](../../papers/orert_v1/methodology.tex).

### 5.1. Problem formulation and overview

Given a source image $x_s$ and a target image $x_t$, we study targeted caption transfer under a digital $\ell_\infty$ perturbation budget. The evaluated vision–language model receives an altered source image, and its description is compared with its description of the clean target. The construction stage uses frozen CLIP surrogates and a separate, precomputed caption bank. The evaluation stage uses the recipient VLM's own target reference independent of the construction inputs.

We organize ERT into a global semantic alignment branch and a structured local alignment branch. The global branch establishes an image-level target direction using image and caption embeddings across views. The local branch represents the target by caption-conditioned entity nodes and coarse scene nodes, and establishes soft correspondences from image patch features to this structure. Relational information enters the assignment cost and the local feature objective. This decomposition extends the global/local alignment framework of FOA-Attack, drawing on prior multi-view and multimodal alignment methods.

Let $g_m(x)$ and $h_m(c)$ denote normalized global image and text embeddings of surrogate $m$, $H_m(x)$ the pre-final-block patch tokens, and $\mathrm{u}(z)=z/\max(\|z\|_2,\epsilon_n)$ the unit normalization operator. Each surrogate has its own feature space. Captions $c_s,c_t$ are obtained offline from LLaVA, and a fixed graph $\mathcal G_t=(\mathcal V_t,\mathcal E_t)$ contains entity phrases and edges derived from $c_t$. The graph is an auxiliary input prepared before optimization. The graph is stored and frozen with the image/caption identities.

### 5.2. Global semantic scaffold and source-aware target direction

The global branch follows a multi-view construction and uses a normalized image–text target representation. Define

$$\phi_m(x,c)=\mathrm{u}\big(\lambda_f g_m(x)+(1-\lambda_f)h_m(c)\big),\qquad s_m=\phi_m(x_s,c_s).$$

At an iteration, the average fused target-crop direction is $\bar t_m=\mathrm{u}(V^{-1}\sum_v\phi_m(x_t^{(v)},c_t))$. The shared direction is used against the image-only representations of the corresponding adversarial views. The caption embedding is shared among clean target crops. Independent crop sampling and photometric input views follow the augmentation principles studied by M-Attack-v2 and IAU-FOA. Image–text target fusion is related to MPCAttack and Chain of Attack.

The orthogonal source component is $r_m=s_m-(s_m^\top\bar t_m)\bar t_m$. We denote its normalized direction by $o_m$ and set $o_m=0$ when the residual norm is below the implemented threshold. The current global terms use a sum over surrogates for target attraction and a mean for source residual alignment, with both averaging the views. In particular, the base term for surrogate $m$ and a view feature $u$ is proportional to

$$-u^\top\bar t_m+\frac{1}{M}u^\top o_m.$$

When $o_m$ is a unit vector orthogonal to $\bar t_m$, this expression is exactly a linear attraction toward $\mathrm{u}(\bar t_m-o_m/M)$, scaled by $\sqrt{1+1/M^2}$. The implied rotation is $\arctan(1/M)$ (18.43° for the three-surrogate configuration). The source-aware term therefore has a geometric interpretation as target reorientation. Source-negative optimization is a known technique, and the contribution of this study centers on the structured local branch.

*Paper note.* The coefficient 1/M follows the actual sum/mean reductions in `ERTAttack.py:attack_pair`; using mean for both terms would change the direction. Detach the clean reference directions conceptually when describing the method. The loss computed on cropped views differs from monitor $D$ against a fixed full-image anchor.

### 5.3. Caption-grounded entity and scene representation

We use text-conditioned dense features to construct the target nodes. Each entity is a phrase from the fixed clean target graph. A MaskCLIP-style dense feature extraction supplies patch descriptors in the image–text space, while the transport prototypes are pooled from the pre-final-block visual tokens. This distinction preserves the visual feature representation used during local alignment and uses text to determine soft grounding.

For each entity $e$, let $d_i$ be a normalized dense target feature, $h_e$ the text embedding of the corresponding phrase, and $h_{bg}$ the normalized aggregate of generic background text embeddings. The patch grounding score is $\gamma_{ie}=d_i^\top h_e-d_i^\top h_{bg}$. Patchwise normalization and a softmax produce a distribution $w_{ie}=\operatorname{softmax}_i(\operatorname{zscore}_i(\gamma_{ie})/\tau_h)$ over the target grid. The prototype and entity position are then

$$z_e=\mathrm{u}\left(\sum_i w_{ie}H_i(x_t)-\mu\right),\qquad q_e=\sum_i w_{ie}p_i^t,$$

where $p_i^t$ is the normalized full-target patch center and $\mu$ is the mean of the source and target mean patch-token vectors. Four additional quadrant-pooled descriptors form the scene nodes. These are coarse contextual prototypes. They do not require a separate segmentation model.

Let $E=|\mathcal V_t|$ and $K=E+4$. Each entity node receives target mass $\beta/E$, and each scene node receives $(1-\beta)/4$. This prior ensures that the correspondence has a specified amount of target assignment mass for every entity node. The fixed mass generalizes the anonymous equal-weight cluster representation toward a caption-grounded structure. Nonzero assignment mass alone does not establish correct semantic recovery, particularly if an entity is poorly grounded or absent in the observed crop.

*Paper note.* Entity labels may include attributes and multi-word phrases. The source implementation's graph records relation labels, but `prepare_context` keeps only `e[:2]`, with undirected neighborhoods constructed downstream. Accordingly, this is a graph topology and relative-layout prior, not a predicate classifier. The released graph files contain annotation prepared from the independent captions with AI assistance and manual curation/review as specified in the experiment records. The paper must describe the actual curation and hash locking; a fully automated parser is a possible future comparison. The current resource bank has 56 two-entity, 40 three-entity and 4 four-entity graphs among IDs 0–99, and all have edges. Among IDs 100–199, one graph has one entity and no edge. These counts were checked in the current resource bank; use the frozen run release when reporting exact experiment identity.

### 5.4. Entity–relation transport

The local branch estimates correspondence between normalized, centered adversarial patch tokens $a_i$ and the fixed prototype vectors $z_k$. Denote the raw feature distance by $D_{ik}=1-a_i^\top z_k$. The plan uses view-normalized cosine distances, while the feature loss uses the original distances.

For a feature cost $C$, ERT uses an entropy-regularized transport plan with a relaxed patch marginal and a prescribed target marginal $b$. With $T\in\mathbb R_+^{N\times K}$, the problem is

$$\min_{T\geq0,\ T^\top\mathbf1=b}\langle T,C\rangle+\varepsilon_{OT}\sum_{ik}T_{ik}(\log T_{ik}-1)+\kappa\operatorname{KL}(T\mathbf1\ \|\ \mathbf1/N).$$

The KL term relaxes the reference uniform allocation over patches. Target-side exactness reserves mass for each entity and scene node. The implementation uses generalized log-domain Sinkhorn and finishes on the node update, satisfying the designated node marginal up to numerical precision. This is semi-relaxed OT, related to unbalanced OT studied in IAU-FOA.

The initial transport plan $T^{(0)}$ is estimated according to feature cost. To characterize the layout of transported entities, the method computes their spatial barycenters using patch locations expressed in full-image coordinates:

$$\hat p_f(T)=\frac{\sum_i T_{if}p_i}{\sum_i T_{if}},\qquad R_{ie}(T)=\frac{1}{|\mathcal N(e)|}\sum_{f\in\mathcal N(e)}\|p_i-(\hat p_f(T)+q_e-q_f)\|_2^2.$$

The position of a patch within a resized crop is mapped back to the original image coordinate system. For an edge connecting entity $e$ to neighbor $f$, the expected displacement in the target is $q_e-q_f$. The relation-aware assignment cost compares a candidate patch location with the transported location of the neighbor plus that expected displacement. It is averaged over the entity's neighbors, while isolated entities and scene nodes have zero relational cost. Following a small fixed number of refinement rounds, a transport plan is recomputed with the original feature cost and a normalized relation cost. This mechanism makes the local correspondence sensitive to target structure rather than requiring shared source/target patch indices. The feature cost is normalized over all patch-node entries in each view, and the relation cost over patch-entity entries; the denominator floors in the implementation prevent divisions by zero.

The plan is held fixed during differentiation of the local objective. Define recovered descriptors $\hat z_k=\mathrm{u}(\sum_i T_{ik}a_i)$ and two components

$$\ell_E=\sum_{ik}T_{ik}D_{ik},\qquad
\ell_R=\frac{1}{|\mathcal E_t|}\sum_{(e,f)\in\mathcal E_t}[1-\cos(\hat z_e-\hat z_f,z_e-z_f)].$$

For an edgeless graph the relation term is zero. The per-view and per-surrogate local terms are averaged to form $\mathcal L_{loc}$, with the weighted combination $\ell_E+\lambda_R\ell_R$. Relation-aware assignments act on both components, and the feature-difference term measures consistency of the recovered node differences with the target node differences. Importantly, this criterion does not evaluate a linguistic predicate. The entropy, KL and relation costs participate in estimating the plan, whereas the differentiable local objective uses the detached plan and the feature-space terms above. It is hence an approximate alternating procedure with a fixed number of transport refinements, not an end-to-end differentiation through an optimal graph matching solver or a proof of convergence of the complete update.

### 5.5. Optimization and experimental setup

The global and local pixel-space gradients are computed through the view transformations. The implementation balances their relative contribution by normalizing the local-gradient norm against the global-gradient norm, with a fixed ratio $\rho$. This ratio characterizes the local component before the sign update; it does not equal the fraction of perturbed pixels or the effect on final scores. The optimization uses projected sign updates constrained by the source image domain and the specified perturbation radius, with zero initialization and no momentum. Report the settings of the frozen ERT baseline in the reproducibility section.

| Item | Frozen Exp27C/Exp31 ERT baseline |
|---|---|
| Surrogates | CLIP ViT-B/16, ViT-B/32, LAION ViT-g/14; frozen weights |
| Images | 224×224; canonical FOA source/target pairs |
| Budget and optimizer | 16/255 radius; 300 iterations; step size 1/255; seed 2023; zero initialization |
| Global scaffold | 10 independently cropped views, shared fused target-crop average, image weight 0.6, source-aware direction |
| Local structure | Independent LLaVA bank; pre-final-block tokens; entity and four scene nodes; frozen target graph |
| Reported ERT parameters | $\beta=0.6$, $\tau_h=0.5$, $\varepsilon_{OT}=0.1$, $\kappa=0.5$, 30 Sinkhorn iterations, 2 relation refinements, relation cost weight 0.5, $\lambda_R=0.5$, $\rho=0.3$ |

The benchmark reports AvgSim and ASR at the explicitly specified threshold using gpt-4o-mini and the caption of the clean target generated by the same evaluated VLM. Surrogates are exclusively used in the construction stage. Held-out encoders serve as independent measurement instruments; recipient VLMs and judge scores are reserved for assessment. The experimental unit is the source–target pair, with all VLM observations for that pair retained together in the paired analysis. Report the complete model identifiers and resolved revisions from the executed caption protocol in the Experimental Setup or appendix. Results use the gpt-4o-mini rubric and the threshold ≥0.5; additionally report strict threshold sensitivity when comparing with paper conventions.

**Code anchors for methods verification**

- [ERTAttack.py](../../src/ORERT_Attack/ERTAttack.py) (`prepare_context`, `target_directions`, `attack_pair`, `local_mix`).
- [structure.py](../../src/ORERT_Attack/ert_transport/structure.py) (centering, grounding, mass, graph adjacency, full-image coordinates).
- [solver.py](../../src/ORERT_Attack/ert_transport/solver.py) (feature/relative cost, semi-relaxed Sinkhorn and refinement), [losses.py](../../src/ORERT_Attack/ert_transport/losses.py) (detached-plan local losses).
- [Base.py](../../src/ORERT_Attack/surrogates/FeatureExtractors/Base.py) (frozen visual representation and dense value-path projection), [ERT README](../../src/ORERT_Attack/README.md) (current defaults).
- [Executed Exp32 frozen attack code](../../outputs/exp32_ablation_ot_mpc_20261219/attack_code/) and [refactor report](../orert_refactor_20261217/IMPLEMENTATION_REPORT.md). Exp31/32 data come from the frozen experimental implementation; report refactor parity separately before describing new CLI execution as identical.

## 6. Có cần thêm baseline và ablation không?

### 6.1. Baseline priority

Các baseline bắt buộc của user (MPC, M-Attack-v2, M-Attack, FOA) đã có kết quả trên 200 cặp. Dùng lại ảnh, caption và judge records phù hợp với protocol. Chỉ thêm baseline khi nó giải quyết một câu hỏi còn thiếu. Các hàng dưới là đề xuất nghiên cứu, chưa phải run mới.

| Ưu tiên | Baseline | Lý do | Tình trạng và scope đề xuất |
|---|---|---|---|
| P0 | IAU-FOA | Direct UOT + photo augmentation overlap. Hỏi liệu target structure của ERT có thêm giá trị so adaptive UOT cluster hay không. | Chưa có kết quả verified trên panel Exp31/32. Official repository được liệt kê tại [arXiv](https://arxiv.org/abs/2610.06977). Kiểm tra artifact sẵn có trước khi đo trên cùng 200 FOA pairs. |
| P0 | DFRA-Attack | Direct relational alignment competitor, overlap gần nhất với câu chuyện entity/relation. | Chưa có score so sánh verified. Paper local §3.2–3.4; tác giả cung cấp [code link](https://github.com/xiaorong-ui/DFRA-Attack) trong paper. Kiểm tra release, phiên bản và protocol trước khi đưa vào bảng. |
| P1 | O-Attack | Mốc mạnh về transfer trên frontier VLM và multi-layer semantic representation. | `src/O-Attack/` đã có. Kiểm tra các artifact G3/O-Attack hiện có có cùng FOA ID, target, prompt, judge hay không trước khi reuse. Dữ liệu GLM-5 judge của repo gốc cần đồng nhất đánh giá với mini để đi chung bảng. |
| P1 | PRAF-Attack | Local intermediate alignment và multi-resolution là phương án cạnh tranh khác với ERT. | `src/PRAF-Attack/` đã có. Exp28 smoke fail rồi bị loại theo quyết định của user. Nếu mở rộng so sánh, phục hồi smoke/protocol trước khi đo. |
| P2 | SPARK | Benchmark cost/speed nếu paper có claim hiệu quả tính toán; phương pháp amortized có training cost. | Chỉ cần nếu muốn trục accuracy–time, báo cả pretraining data và inference budget. |
| P2 | AttackVLM, X-Transfer, AnyAttack, AdvDiffVLM, CoA, SGA, C-PGC | Bối cảnh lịch sử, kiểm generality nếu đủ thời gian và chế độ đánh giá tương thích. | AttackVLM/X-Transfer-Paired đã có trong Exp31; ưu tiên kiểm provenance và dùng lại. Các method khác thường đặt bài toán hoặc training regime khác. |

Nếu quỹ thời gian chỉ đủ hai baseline, chọn **IAU-FOA và DFRA**. Chúng trực tiếp kiểm tra tính khác biệt về local transport và relation alignment. Nếu mục tiêu reviewer là claim mạnh về current best transfer, cần O-Attack/PRAF và so sánh công bằng trước khi dùng từ SOTA. Không lấy số author-reported từ các bài này ghép vào bảng Exp31 vì threshold, VLM, dataset và judge khác nhau.

### 6.2. Các ablation có giá trị xác định novelty

Đối chiếu thiết kế [Exp29](../exp29_ert_scale_ablation_20261213/DESIGN_vi.md), [study plan](../exp29_ert_scale_ablation_20261213/STUDY_PLAN.json), [cổng ablation đã đề xuất ngày 16/12](../eda_novelty_ablation_20261216/REPORT_vi.md). Những nhánh đã có kết quả Exp32 không cần chạy lại trên cùng 0–99 trừ khi cần replication định danh seed/environment. Tập 100–199 chưa có bảng ablation A/B/ERT tương đương Exp32 trong các artifact đã kiểm ở lượt này. Kiểm kê ledger và Drive trước khi chạy bất kỳ experiment nào mới.

| Câu hỏi cần trả lời | Đối chứng / phân tích | Mức ưu tiên |
|---|---|---|
| Kết quả ERT−OT có tái lập ngoài panel phát triển? | Dùng tập 100–199, cùng seed/pin/graph release. So A/B/ERT với các endpoint hợp lệ đã lưu; nếu có sự khác biệt môi trường, báo thêm replication cùng stack. | Rất cao |
| Node semantic có lợi thế riêng so cluster? | Cần control OT có mức mass/relaxation và compute phù hợp, kiểm ước lượng chênh ghép cặp. Exp32 OT hiện khác nhiều thành phần. | Rất cao |
| Graph topology/relative layout có góp phần vào kết quả? | Các control đã đề xuất NO_REL_COST, NO_REL_LOSS, NO_RELATION, SHUFFLED_GRAPH. Báo cả AvgSim và metric cấu trúc độc lập, lưu ý comparison không đánh đồng proxy với caption. | Rất cao nếu claim relation |
| Prior khối lượng và marginal có tác dụng độc lập? | Uniform node mass và balanced transport controls đã có trong plan Exp29. | Cao |
| Lợi ích global scaffold so với FOA/M-Attack-v2 đến đâu? | NO_OSR, NO_LOCAL, thay số view hoặc same-compute comparison khi được phép; giữ các biến khác đúng như design. | Trung bình–cao |
| Có đủ tính tái lập ở cấp caption? | Kiểm seed repeats, API model/version, reference identity, annotation quality; report CI qua cặp và giữa seed. | Cao |

Mục tiêu của các kiểm định này là **định danh thành phần nào có hiệu ứng trong benchmark**. Khóa trước primary metric AvgSim, source/target IDs, graph, bank, model pins, số seeds và các contrast. Dùng pair-cluster bootstrap (10.000 draws) và correction Holm cho nhóm các kiểm định confirmatory đã khóa. Bổ sung interval của tỷ lệ đạt đồng thời trên bốn VLM. Không loại từng nhánh dựa trên điểm dev hậu nghiệm rồi coi kết quả còn lại là confirmatory. Các test/runs phải ở MoLab, giữ role của surrogate và held-out tách biệt.

### 6.3. Fair comparison và kiểm tra bổ sung bằng dữ liệu đã có

1. **Budget:** L∞=16/255 và 300 steps là ngân sách ảnh/iteration, nhưng không là ngân sách compute bằng nhau. ERT dùng V=10 và ba surrogate; mỗi view có transport refinement. So sánh elapsed time, GPU, số encoder forwards/backwards và chi phí xây caption bank/graphs. Báo quality–cost curve nếu muốn đưa efficiency vào claim. MPC có 5 encoders gồm InternVL3-1B cùng họ với recipient InternVL3-8B. Vì thế không gọi mọi baseline là black-box cùng mức độ khác biệt architecture.
2. **References:** cùng một VLM caption target sạch, cùng prompt/decoding, cùng judge rubric, mọi method xác minh hash ảnh và target mapping. Lưu thêm resolved model/version ở API. Không dùng điểm khác threshold hoặc judge thay thế vì giá trị có thể đổi đáng kể.
3. **Evidence cấu trúc:** phân tích caption đã lưu theo entity coverage, attribute/action recovery, rõ ràng sai vai và phần không đủ thông tin, với annotation mù và reviewer agreement. So giữa các method và với independent graph bank. Tập kết quả caption similarity hiện có chưa đo relation accuracy trực tiếp. Có thể thực hiện read-only human annotation trên archive Exp32 mà không chạy lại attack.
4. **Graph reliability:** audit graph với caption và ảnh, báo tỷ lệ missing/false/multiple entities, edgeless graph, sai grounding và annotation effort. So parser tự động với release curated khi muốn claim mở rộng quy mô. Node mass đảm bảo lượng mass toán học, không đảm bảo có visual evidence đúng.
5. **Robustness research:** đặt evaluation trong threat model caption số, báo metric và hạn chế của LLM-as-a-judge. Tránh diễn giải các kết quả về caption thành hiệu quả trong các nhiệm vụ safety-critical hoặc khả năng vượt guardrail nói chung.

## 7. Cấu trúc bài paper đề xuất (IJCNN/IEEE)

**Tên làm việc:** *Entity–Relation Transport for Targeted Caption Transfer in Vision–Language Models*. Có thể đặt tên ngắn ERT-Attack thống nhất với code. Từ OR-ERT chỉ nên dùng nếu tác giả muốn nhấn mạnh source reorientation, nhưng novelty chính vẫn là ERT.

| Section | Nội dung cần viết | Hình/bảng đề xuất |
|---|---|---|
| Abstract | VLM targeted caption benchmark, hạn chế global/local anonymous alignment, compact target structure ERT, kết quả 200 cặp và ablation 100 | Nêu chính xác 0,6671 vs 0,5783/0,5701; +0,022 module delta và cohort |
| Introduction | Problem-first: local semantic coverage và cấu trúc trong transferred captions; motivating evidence từ EDA, gap với FOA/IAU/DFRA; 3 đóng góp có phạm vi | Một qualitative example được chọn có quy tắc, kèm trường hợp thất bại |
| Related Work | Global/crop/fusion; local OT/UOT; relational alignment, grounding và Graph OT | Bảng overlap ngắn, ưu tiên prior trực tiếp |
| Analysis / Motivation | Global cosine non-identifiability, fusion monitor, local-loss trade-off và Exp27 E/R proxy gap | Plot dữ liệu EDA thật, không gộp cohort; một failure case vs success |
| Method | 5.1–5.5, trọng tâm target nodes, semi-relaxed transport, relation-aware plan/loss, sau đó global scaffold và gradient mixing | Pipeline diagram, sơ đồ entity/scene nodes/assignment, công thức; detail config vào appendix |
| Experiments | Data, surrogate/held-out/victim, bank provenance, judge, epsilon, compute, baselines, per-VLM và paired aggregate | Main n200 table; ablation n100, subset 100–199; CI, ASR sensitivity |
| Ablation/Analysis | Full module (Exp32), matched controls, relation-specific measurements khi có, noise, runtime/compute | Δ plot theo cặp, mean+CI, per-model breakdown; không che InternVL âm |
| Limitations and conclusion | Graph preparation, model variance, mixed session reuse, incomplete isolation of relation, digital benchmark scope | Kết luận phạm vi vừa đủ, availability/reproducibility |

**Proposed contribution wording (English draft):**

> We investigate the limitations of global similarity and anonymous local feature alignment in targeted caption transfer. We introduce entity–relation transport, in which caption-conditioned target entities and coarse scene prototypes define a structured target representation with explicit assignment masses. The local correspondence incorporates relative entity layout and aligns recovered feature differences. On a fixed FOA benchmark with four evaluated VLMs, the complete module improves pooled caption similarity over matched global-scaffold controls using no local alignment or k-means optimal transport. Our analysis also identifies model-specific variation and separates surrogate structural measurements from recipient caption outcomes.

Chỉ sử dụng từ *matched* với nghĩa global scaffold matched như thiết kế A/B/C; không ngụ ý solver, node count, compute, seed và môi trường đều đã cân bằng. Nếu chưa có ablation topology/relative loss, Contribution 1 có thể dùng *structured entity–relation transport module* với giới hạn trong Section Ablation, trong khi claim causal relation-specific improvement cần chờ kết quả tương ứng.

## 8. Nguồn, kiểm tra và trạng thái bản thảo

- Skill nghiên cứu đã áp dụng: [ml-paper-writing](../../skills/AI-Research-SKILLs-main/AI-Research-SKILLs-main/20-ml-paper-writing/ml-paper-writing/SKILL.md) để xác định claim và cấu trúc, [brainstorming-research-ideas](../../skills/AI-Research-SKILLs-main/AI-Research-SKILLs-main/21-research-ideation/brainstorming-research-ideas/SKILL.md) theo lăng kính problem-first và related-method gap. Đối chiếu thêm các quy tắc benchmark trong [AGENTS.md](../../AGENTS.md) và [VLM attack research](../../skills/vlm-attack-research/vlm-attack-research/SKILL.md).
- Literature nguồn chính được liên kết trực tiếp trong §3, gồm FOA, M-Attack, M-Attack-v2, MPC, IAU-FOA, DFRA (official slide + local full-text transcription), PRAF, O-Attack, SPARK, GDA, GOT và VoLTA. Không suy paper tự báo cáo đã bị ERT vượt qua nếu chưa đo cùng protocol. Kiểm BibTeX chính thức khi đưa các citation vào `main.tex`.
- Số liệu Exp31/32 được tính lại từ raw judge JSONL trong `outputs/` bằng CPU; không có model-backed run, caption request hoặc judge request mới. Số EDA lịch sử được gắn với báo cáo nguồn và phạm vi tương ứng; Exp26 ghi rõ hạn chế không còn raw artifact. Báo cáo này là synthesis dựa trên kết quả đã có cùng các đề xuất kiểm chứng, không phải release của một phương pháp khác.
- Phiên bản v1 tập trung trên evidence đã có đến Exp32. Các run lớn đang diễn ra hoặc chưa audit cần cập nhật vào phiên bản sau khi có artifact hoàn chỉnh; không suy kết quả từ kế hoạch Exp29/31.
