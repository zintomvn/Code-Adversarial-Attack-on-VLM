# Nghiên cứu coarse-grained để cải tiến transfer của OSR

Ngày 05/12/2026. Trạng thái: tổng hợp nguồn và thiết kế giả thuyết; **chưa triển khai, chưa chạy attack, chưa có AvgSim/ASR mới**. Phần nghiên cứu đối chiếu dùng GPT‑6.2 Astra high. Tài liệu này không cấp lệnh chạy notebook.

## 1. Mục tiêu và quyết định nghiên cứu

**Mục tiêu:** tăng đồng thời caption AvgSim và ASR tại ngưỡng ≥0,5 của phương pháp OSR trên cùng cặp ảnh FOA, thông qua biểu diễn ảnh toàn cục và cách chuyển gradient về pixel. Giữ nguyên caption bank LLaVA độc lập, text encoder, fusion 0,6 image + 0,4 text và nguồn caption tham chiếu. “OSR” là thành phần/phương pháp đang cải tiến; chỉ số thành công đầu ra trong repo được gọi là **ASR**, không phải OSR.

Đề xuất hai giả thuyết tách biệt:

1. **H‑CG1 — OSR với bước nhìn trước giữa các surrogate.** Giữ nguyên loss G+O, mô phỏng một bước từ hai surrogate rồi đọc gradient của surrogate thứ ba tại trạng thái đó. Mục tiêu là nghiên cứu cách tạo bước pixel có khả năng chuyển giữa encoder, thay vì chỉ thay công thức cosine. Đây là hướng ưu tiên vì có tiền lệ thực nghiệm về meta-transfer, dù chưa có bằng chứng trực tiếp trên OSR của repo.
2. **H‑CG2 — khớp phản ứng của vector ảnh qua các view.** Giữ G+O và thêm một thành phần image-only đo sai khác giữa phản ứng của ADV và clean target qua đúng năm photometric views đang có. Đây là hướng exploratory về embedding/loss; chỉ đáng tiếp tục nếu vượt các control EOT và invariance mô tả bên dưới.

Không gộp hai giả thuyết thành một arm đầu tiên. **Độ mới của primitive chưa được xác lập:** H‑CG1 phát triển từ meta-gradient đã có; H‑CG2 là một cách phân bổ mean/residual của paired feature matching. Đóng góp có thể nghiên cứu là tác động của chúng trong OSR dưới sign/projection và hiệu quả caption độc lập, không phải đặt tên mới cho ensemble hoặc khoảng cách Euclid.

## 2. Nguồn đọc và mức độ xác minh

Đã đọc năm tài liệu trong `papers/` qua tổng hợp nghiên cứu song song, đối chiếu phần phương pháp bằng nguồn gốc trực tuyến. Các file PRAF, SPARK, IAU-FOA là bản trích xuất/tóm lược, không coi chúng là bản tái lập thực nghiệm. Số liệu repo dưới đây lấy từ report đã lưu, không tính lại từ raw trong lượt nghiên cứu này.

| Paper và vị trí nguồn                                                                                              | Cơ chế liên quan                                                                                            | Điều rút ra cho thiết kế này                                                                                                                                                                                                                                                                         |
| ------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [O-Attack trong repo](../../papers/O-Attack.md); [bản gốc §IV-B–D, Eq.6–10](https://arxiv.org/html/2609.33833v1)   | Anchor ở nhiều tầng; dropout/progressive sampling; mean và variance của alignment theo model–view           | Tập điều kiện tối ưu có vai trò. Tuy nhiên SCO giảm độ phân tán **scalar scores**; không đồng nhất nó với khớp vector phản ứng qua view. Multi-layer đã có EDA-ML/MLA trong ledger, không đặt lại như hướng mới.                                                                                     |
| [MPCAttack trong repo](../../papers/MPCAttack.md); [bản gốc §3.2](https://arxiv.org/html/2603.04846v3)             | Gộp biểu diễn đa paradigm, fusion ảnh/text và contrastive source–target                                     | Đổi tập biểu diễn là một trục nghiên cứu. Kết quả của toàn bộ MPC không chứng minh thay riêng surrogate sẽ giúp OSR; VA1 trong repo đã có screen âm.                                                                                                                                                 |
| [IAU-FOA trong repo](../../papers/IAU-FOA_2026.md); [bản gốc §III-C–G, §IV-E](https://arxiv.org/html/2610.06977v1) | VIA, global cosine, clustered local UOT, dynamic ensemble weights                                           | Giữ augment có cơ sở tốt hơn tự giảm cường độ. Ablation trong paper không thay thế ablation trên pipeline OSR hiện tại; paper dùng cấu hình local/ensemble khác.                                                                                                                                     |
| [PRAF trong repo](../../papers/PRAF-Attack.md); [bản gốc §3.2–3.4](https://arxiv.org/html/2605.09902v1)            | Target resolution theo giai đoạn, chọn intermediate layer bằng gradient consistency, CLS và patch alignment | Coarse-to-fine, multi-layer và patch filtering là những trục riêng. Exp4.1 âm không bác bỏ cả PRAF; thêm nguyên PRAF cũng không cô lập nguyên nhân cải thiện.                                                                                                                                        |
| [SPARK trong repo](../../papers/SPARK.md); [bản gốc §3, Appendix11.2/Fig.9](https://arxiv.org/html/2611.33414v1)   | Generator khởi tạo có điều kiện source/target và refinement dùng chung trọng số                             | Trong ablation tác giả, mạng không chia sẻ trọng số có training/validation loss thấp hơn nhưng ID black-box ASR 50,8%, so với 53,4% của mạng chia sẻ. Đây là phản ví dụ độc lập cho việc dùng surrogate loss thấp hơn làm chứng nhận transfer. Không suy nó chứng minh nguyên nhân failure của repo. |

O-Attack và MPCAttack có dùng text supervision; tensor bị perturb vẫn là ảnh. Trong kế hoạch hiện tại, text được giữ cố định để nghiên cứu riêng phía ảnh.

Tìm kiếm mở rộng dùng nguồn chính thức:

- [MGAA, ICCV2021](https://arxiv.org/abs/2108.04204): mô phỏng meta-train/meta-test giữa các model. Đây là prior art trực tiếp cho H‑CG1.
- [LLTA, AAAI2022, phần Meta-Learning Optimization](https://arxiv.org/html/2112.06658): support/query tasks, gradient tại temporary perturbation và cập nhật first-order. Không lấy ASR classification của paper làm dự báo cho caption.
- [CWA](https://arxiv.org/abs/2303.09105): nghiên cứu flatness và common weakness của ensemble. Report hiện tại chưa đo flatness, nên không dùng “flat minima” làm giải thích đã biết.
- [FTM, CVPR2025](https://arxiv.org/abs/2411.15553): kết hợp random và optimized feature perturbations. Khác với H‑CG1: ở đây không thêm feature noise/hook vào forward.
- [FRA-Attack](https://arxiv.org/abs/2605.21541): phân biệt high-pass patch-feature alignment với low-pass pixel-gradient regularization. “Coarse-grained” không tự có nghĩa là low-pass perturbation.
- [VCP-Attack, repo tác giả](https://github.com/CharmingKillr/VCP-Attack): adaptive cross-model PCA/subspace và contrastive guidance. Vì đã có hướng này, không tuyên bố PCA hoặc “shared semantic subspace” nói chung là mới. Ở lượt này mới đối chiếu mô tả repo, chưa audit toàn bộ PDF/code VCP.

Không lập bảng xếp hạng SOTA bằng điểm của các paper: khác cặp ảnh, recipient, judge và cách tính equality tại ngưỡng. O-Attack Appendix C Eq.28 dùng `>`, IAU-FOA dùng `≥`; benchmark repo giữ `gpt-4o-mini`, `≥0,5`. Việc score đúng 0,5 phải được báo khi so protocol.

## 3. Insight từ thí nghiệm đã có

### 3.1 Phần đáng giữ

| Quan sát có nguồn                                                                                                                      | Diễn giải được phép                                                                                  | Quyết định thiết kế                                                                                          |
| -------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Historical n20: Exp1 0,7383 và 59/60; E16 0,7433 và 56/60 tại ≥0,5                                                                     | E1 mạnh về ASR; E16 hơn 0,005 mean nhưng mất ba lượt success. Chưa có winner đồng thời               | Giữ E1/E16 làm bằng chứng lịch sử. Không tự ghép projection E16 vào mọi candidate rồi quy gain cho loss mới. |
| Fusion EDA n250 OSRT10: image-side partial rho Qwen 0,41 [0,31;0,51], Gemma 0,33 [0,21;0,44]; caption-side 0,11/0,12 với CI chạm/chứa0 | Image alignment có thông tin về native score trong cohort đó; chưa là causal effect của image weight | Giữ bank/fusion, nghiên cứu tín hiệu ảnh. Không tái mở GLOBAL75/T60.                                         |
| Held-out alignment còn partial rho 0,14–0,29 với score sau control surrogate alignment                                                 | Surrogate fit chưa tóm tắt hết thông tin liên quan transfer                                          | Đòi hỏi endpoint held-out và native evaluation, thay vì chọn winner bằng loss surrogate.                     |
| E18 giảm photo intensity đạt 0,7050, thấp hơn E1 0,7383                                                                                | Cấu hình photo nhẹ đã thử không giải quyết gap                                                       | Giữ năm photo views ban đầu; nghiên cứu cách khai thác các view, không mặc định bỏ view mạnh.                |

Nguồn: [embedding/loss synthesis §2–5](../embedding_loss_synthesis_20261203/REPORT_vi.md), [correlation review §3–4](../clip_eda_source_correlation_review_20261204/REPORT_vi.md), [ledger](../../outputs/analysis/clip_eda_hypotheses.md).

### 3.2 Phần yếu và bài học về cơ chế

**Thêm loss có tác động không đồng nghĩa thêm thông tin transfer.** E22A2 đạt 0,7167 và 55/60. Local tốt hơn bước base ở120/120 same-state probes; G kém bước base ở84/120, O kém ở115/120. G vẫn giảm tuyệt đối ở120/120. Đây là opportunity cost, chưa phải bằng chứng local làm caption giảm qua cơ chế ấy. H‑CG1 vì thế không thêm local term; H‑CG2 phải có control tăng attraction và đo finite opportunity cost. [Audit Exp22 §1–2](../transfer_redesign_after_exp22_20261204/DESIGN_vi.md)

**Một scalar cosine không quyết định được nội dung caption.** Trên pair0009, E15/E16/E18/E22A2 đều cải thiện full-image proxy so với E1 nhưng mean caption score giảm. Đây là phản ví dụ ghép theo pair, không phải kết luận mọi cosine vô ích. Các delta metric–delta score của OSRT10−MPC trên n250 phần lớn chỉ rho0,05–0,15; level correlations cao hơn không thay thế được kiểm tra intervention. [Paired synthesis](../image_embedding_method_synthesis_20261205/REPORT_vi.md), [correlation review §4](../clip_eda_source_correlation_review_20261204/REPORT_vi.md)

**MDIAG01 phân biệt được observable, chưa cô lập nguyên nhân transfer.** Trên hai endpoint E16 khó0000/0010, bước feasible0,25pixel theo −sign(gD) giảm D khoảng0,0216/0,0207 nhưng tăng frozen G+O khoảng0,0010/0,0012. Hai phép tính khác view, support, terms và weights. Không suy “thêm full-frame loss chắc chắn thắng”, cũng không suy “gradient conflict là nguyên nhân”. Ca0006 thành công lại có image–text conflict mạnh nhất trong ba ca. [MDIAG01 §3–5](../proxy_failure_mechanism_20261205/MDIAG01_RESULTS.md)

**Sửa hình học cùng tầng đã nhiều lần thiếu external support.** CEN-OSRT, SPAN, CTPL, MC3 có screen held-out âm hoặc không hỗ trợ; native nhiều nhánh chưa đo. LOCAL_NCE300 trên hash12 có Gemma ΔAvgSim−0,092 [−0,175;−0,017], và mechanism study không xác nhận term local chuyển sang held-out. Vì vậy hai candidate phải kiểm tra một premise mới; không trình bày chúng như kết luận tất yếu từ correlation. [Ledger, các mục CEN/LOCAL_NCE/Cross-study lesson](../../outputs/analysis/clip_eda_hypotheses.md)

### 3.3 Giải quyết chênh lệch phiên bản report

Các report n20 trước đây dùng E1 làm control. **Ledger mới nhất đã chọn OSRT_NOLOCAL làm base cho nghiên cứu mới.** Hash12 hiện có construction/held-out; native đã skip theo quyết định ghi trong nguồn. Held-out Δ image-target so OSRT10 là−0,005/+0,005/−0,005, các CI chứa0. Điều này chưa chứng minh tương đương native và không cho phép điền AvgSim0,7383 của E1 vào ô NOLOCAL hash12.

Một số report trước MDIAG01 nói E1 thiếu full raw local. README mới đã ghi khôi phục6.000 dòng; nhận xét “chỉ còn compact” của report cũ không còn đại diện trạng thái mới nhất. Các nhận xét “chưa có population anisotropy” trong n20 vẫn đúng cho chính dữ liệu ấy; ledger ANISO dùng một cohort/calibration pool khác. [Reports index](../README.md), [ledger BASE CHANGE](../../outputs/analysis/clip_eda_hypotheses.md)

## 4. H‑CG1: bước nhìn trước giữa các surrogate trên G+O gốc

### 4.1 Giả thuyết và phạm vi suy luận

**Giả thuyết:** với cùng global target, OSR và pixel budget, đọc gradient của một surrogate tại trạng thái được hai surrogate khác đề xuất có thể tạo update chuyển tốt hơn sang encoder độc lập, so với cộng gradient tất cả ở cùng một trạng thái.

Đây là phép chuyển ý tưởng MGAA/LLTA sang bài toán OSR coarse-global. Prior art hỗ trợ việc đặt câu hỏi, **chưa có phép đo nào trong report chứng minh premise này trên NOLOCAL**. MDIAG01 chỉ hỗ trợ sự cần thiết phải đo finite update và tách training/monitor. Không gọi surrogate thứ ba là held-out: cả ba vẫn là **training surrogates**, đều tham gia mọi vòng/fold. SO400M, SigLIP2-base, CLIP-L14 giữ vai trò đo độc lập.

### 4.2 Định nghĩa để không vô tình đổi tỷ lệ G/O

Khóa một panel P tại trạng thái δ: source/target crop, năm photo parameters, reference, ensemble weights và mọi controller state. Đặt M=3, V=5. Với feature unit a_mv của ADV, fused target q_mv và hướng OSR o_mv của base:

$$
\ell_m(\delta;P)=\frac1V\sum_v\left[-w_{mv}\,a_{mv}^{\top}q_{mv}+\frac{\beta}{M}a_{mv}^{\top}o_{mv}\right],\quad L_B=\sum_m\ell_m,\quad\beta=1.
$$

Biểu thức này giữ G là weighted sum và O là model mean như [report thực thi §3](../embedding_loss_synthesis_20261203/REPORT_vi.md). Không thay cả hai thành mean riêng rồi giữ beta1. Nếu manifest NOLOCAL thực tế khác biểu thức lịch sử, phải dùng đúng decomposition của manifest và kiểm lại đẳng thức; không lấy công thức tài liệu thay cho source pin.

Gọi g_m=∇δℓ_m(δ;P). Với mỗi query index r trong ba surrogate:

$$
g_{S,r}=\frac{3}{2}\sum_{m\ne r}g_m,\qquad
\delta'_r=\mathcal P_{base}\big(\delta-\eta\,\operatorname{sign}(g_{S,r})\big),
$$

$$
g_{Q,r}=3\,\nabla_{\delta'}\ell_r(\delta'_r;P),\qquad
g_{look}=\frac16\sum_{r=1}^3(g_{S,r}+g_{Q,r}).
$$

Đề xuất bước ngoài: δ_next= P_base(δ−α sign(g_look)), với α=1/255 và η=α trong candidate đầu tiên. η=α là default nghiên cứu dựa trên độ dài bước hiện có, không phải giá trị đã tối ưu. P_base là chính thao tác state/render/projection được pin của NOLOCAL. Không âm thầm sửa miền pixel sang E16 riêng cho candidate.

Query gradient được tính tại một state tách đồ thị; không vi phân qua sign/projection của support step. Đây là first-order lookahead, không phải exact MAML hay nghiệm của một meta-objective có chứng minh hội tụ. Các shadow states không cộng dồn thành trajectory mới và không được chọn theo judge. Panel/controller chỉ cập nhật theo lịch base, không cập nhật bởi các shadow evaluations.

**Control toán học quan trọng.** Với η=0, định nghĩa shadow state trực tiếp là δ′\_r=δ, bỏ qua lần gọi projection của support step. Với η>0 dùng công thức projection bên trên. Quy tắc này tránh giả định P_base(δ)=δ trong mọi hệ tọa độ hidden/render state. Khi η=0, cùng P và deterministic encoder:

$$
\sum_r g_{S,r}=3\sum_mg_m,\qquad \sum_r g_{Q,r}=3\sum_mg_m
\quad\Rightarrow\quad g_{look}=\nabla L_B.
$$

Đây là đẳng thức của thiết kế, chưa là kết quả parity implementation. Phải kiểm actual floating-point gradient, projected step và PNG; dropout, RNG, mutable weights hoặc crop khác nhau sẽ phá điều kiện của đẳng thức.

### 4.3 Đối chứng và câu hỏi cơ chế

| Arm       | Nội dung                                                                  | Điều tách được                                                                          |
| --------- | ------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| B         | NOLOCAL, 300 bước                                                         | Mốc chính cùng cặp/cùng session                                                         |
| Z         | H‑CG1 với η=0                                                             | Parity G/O/weights/views và plumbing                                                    |
| A         | NOLOCAL all-model lookahead: h=P_base(δ−ηsign(gB)), dùng (gB(δ)+gB(h))/2  | Cùng loại second gradient evaluation; kiểm lợi ích có chỉ đến từ neighborhood lookahead |
| M         | H‑CG1 ba fold                                                             | Kiểm riêng việc chia support/query giữa surrogate                                       |
| B_compute | Base theo ngân sách encoder calls/GPU time của M, báo cả số bước đạt được | Kiểm gain do thêm compute                                                               |

Z là contract check ngắn, không cần chạy đủ benchmark khi đã đạt parity. A và M có thể cần khoảng gấp đôi gradient-bearing encoder passes nếu reuse được g_m tại cùng state; đây là tính toán cấu trúc, chưa có runtime đo. Không hứa 300 bước M bằng compute300 bước B. Nếu vượt ngân sách nghiên cứu hiện hành, phải giảm số **bước ngoài** theo cùng ngân sách và ghi rõ endpoint; không tự cấp thêm runtime.

Tại các checkpoint định trước, đo trên cùng frozen panel: query loss trước/sau support state, G và O trước/sau bước M/A/B, pixel update thực tế và mức khác biệt giữa M với A. Query improvement là cơ chế nội bộ; chỉ encoder độc lập/native caption mới đánh giá transfer.

**Bác bỏ/thu hẹp:** nếu M không khác A về actual projected updates, thiếu tác động cơ chế; nếu M chỉ tăng surrogate fit nhưng không cải thiện external endpoint, không có transfer support; nếu M không hơn A/B_compute trong độ bất định đo được, không có cơ sở quy gain cho cross-surrogate split. Không chữa tiếp bằng PCGrad, đổi fusion hay thêm layer trong cùng giả thuyết.

## 5. H‑CG2: khớp phản ứng image embedding qua photometric views

### 5.1 Giả thuyết mới cần kiểm tra

**Giả thuyết:** ngoài kéo mean representation về target, việc ADV có kiểu phản ứng qua photo giống clean target có thể bổ sung tín hiệu coarse-global cho transfer. Điều này được gợi ý từ vai trò augment của IAU-FOA/O-Attack và thất bại E18 khi làm nhẹ photo. **Chưa có EDA trong repo xác nhận response mismatch là nguyên nhân caption failure.**

Tín hiệu dùng final global **image** vectors; không patch assignment, local OT, text-negative, caption mới, PCA hoặc whitening. Giữ nguyên toàn bộ G/O và năm ADV views. Target được encode dưới cùng photometric parameters, trên một target crop cố định trong panel; ADV crop và target crop vẫn là hai ảnh/hai spatial supports khác nhau. Không tuyên bố chúng có correspondence pixel. Đo full-image response riêng để phát hiện confound crop.

### 5.2 Định nghĩa và giới hạn đại số

Trong từng model, đặt a_v=unit(f(T_v(x_adv,crop))) và b_v=unit(f(T_v(x_target,crop))). b_v detach. Đặt ā=mean_v a_v, b̄=mean_v b_v; không normalize lại hai mean trong công thức sau:

$$
R_m=\frac1V\sum_v\big\|(a_v-\bar a)-(b_v-\bar b)\big\|_2^2,\qquad
L_{CG2}=G+O+\lambda\frac1M\sum_m R_m.
$$

**R là dispersion của paired residual vectors.** Nó không trực tiếp đo semantic binding. R=0 nếu a_v−b_v là một vector hằng qua view, dù sai khác ấy rất lớn. Vì vậy G/O tiếp tục làm nhiệm vụ attraction/source suppression; R không thể dùng một mình làm success metric.

Đặt E_m=mean_v||a_v−b_v||² và A_m=||ā−b̄||², có đẳng thức:

$$
E_m=A_m+R_m.
$$

Do đó H‑CG2 là cách đổi trọng số mean/residual trong paired image EOT, không phải khoảng cách mới. Squared Euclidean trên từng unit pair cũng bằng2−2cos. Lợi ích nếu có phải đến từ **phân bổ phần response có target calibration**, không được quy cho “Euclidean tốt hơn cosine”.

Teacher phản ứng theo view có điểm khác invariance: không ép a_v bất biến khi chính clean target b_v còn thay đổi. Đồng thời, nếu target responses rất nhỏ, R gần trở về ADV invariance; khi ấy không có cơ sở gọi đây là tín hiệu target đặc thù. LayerNorm/unit normalization và biến đổi nonlinear có thể làm target/ADV thay đổi khác nhau chỉ do độ sáng hoặc saturation, chưa chắc do nội dung semantic.

### 5.3 Đối chứng tối thiểu và calibration

| Arm  | Term thêm vào cùng G+O                                                                    | Câu hỏi                                                                  |
| ---- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ----- | --- | --- | ------------------------------------------------ |
| R    | R_m                                                                                       | Response supervision có ích không?                                       |
| Mean | A_m                                                                                       | Chỉ thêm attraction mean image có đủ không?                              |
| EOT  | E_m=A_m+R_m                                                                               | Candidate có hơn paired image matching thông thường không?               |
| Inv  | mean_v                                                                                    |                                                                          | a_v−ā |     | ²   | Target response có bổ sung gì so với invariance? |
| Perm | Ghép centered ADV responses với target responses theo hoán vị view cố định, khác identity | Đúng cặp photometric response có quan trọng hay chỉ thêm regularization? |

Các arm dùng cùng target encodes và cùng ADV views để không gán chi phí teacher/data augmentation cho loss. Không thêm full-frame gradient riêng ở R. Extra target forwards theo crop/gain hiện tại có chi phí thật, không được coi là cache miễn phí.

Chưa chọn λ từ caption outcome. Một rule calibration **đề xuất trước kết quả**: trên panel calibration FOA tách khỏi tập so sánh, dùng chung tập state và G/O gradients; scale mỗi auxiliary gradient để median tỷ lệ norm auxiliary/base bằng0,1; freeze scale theo từng arm trước native evaluation. 0,1 là engineering default cần đăng ký, không phải mức được source chứng minh tối ưu. Báo cả zero-gradient states, quantiles và realized update changes: norm matching chưa làm các arm tương đương dưới sign/projection. Nếu chưa có calibration riêng, H‑CG2 chưa đủ điều kiện so effect giữa loss.

**Bác bỏ/thu hẹp:** nếu target responses không có signal vượt numerical repeatability, R gần0 dù feature còn sai, hoặc shuffled response hoạt động tương tự, không có bằng chứng cho target-conditioned mechanism. Nếu R không hơn Mean/EOT/Inv ở external measurement thì không tuyên bố một cơ chế response mới có lợi. Nếu surrogate R giảm nhưng external R không đổi, ghi term không transfer; nếu external R giảm nhưng native không tăng, ghi metric không đủ cho caption. Không thêm H‑CG1 để cứu một H‑CG2 đã thất bại.

## 6. Kiểm tra trùng giả thuyết

| Hướng đã có trong nguồn                                   | Ranh giới với đề xuất                                                                                                                                                  |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| EDA-ML/MLA theo O-Attack                                  | H‑CG1/2 dùng đúng layer/readout của base. Không tái đặt multi-layer thành discovery. MLA vẫn là tuyến có sẵn, không bị report này tuyên bố đã bị thay thế.             |
| Exp23/Exp24                                               | Các giả thuyết đó xử lý local opportunity cost và local pre-projection; cả hai candidate ở đây không có local branch.                                                  |
| FULLMIX50/FULL_GLOBAL/VIEW_HISTORY/independent crops      | Không tăng số spatial views, không chọn crop mới, không đổi history controller. H‑CG2 thêm target-photo encodes phải có đối chứng teacher/compute.                     |
| H04, FRA-style smoothing, low-frequency argument          | Không low-pass gradient/delta. Ledger đã ghi H04 không hỗ trợ; frequency association của Gemma chưa được xác nhận.                                                     |
| SPAN/CEN/LOCAL_NCE/SCB                                    | Không đổi nguồn OSR, centering, local negative hoặc transport correspondence.                                                                                          |
| PATH1/diffusion, ADAPT1, horizon600                       | Không đổi target theo đường source→target, không generator, không tăng bước theo cosine threshold. B_compute chỉ là control ngân sách, không đổi tên ADAPT1.           |
| E2 visual anchor, E19 text margin, E20 metric calibration | Không pooling/query anchor mới, không sửa text và không học image metric từ covariance bank.                                                                           |
| MGAA/LLTA/CWA/FTM/VCP ngoài repo                          | H‑CG1 có prior art trực tiếp; H‑CG2 cần literature review rộng hơn về response/consistency objectives. Không có chứng nhận novelty từ việc chưa thấy tên trong ledger. |

Audit giới hạn ở canonical ledger, report/design liên quan và các paper đã dẫn. Artifact `DR/...` của nhiều hypothesis trong ledger không có local raw đầy đủ theo correlation review; vì vậy không tuyên bố đã audit mọi notebook hoặc mọi biến thể lịch sử.

## 7. Thiết kế thí nghiệm để quyết định, chưa phát lệnh chạy

### 7.1 Dữ liệu và endpoint chung

- **FOA development:** giữ chính mapping source–target0000–0019 của panel lịch sử nếu manifest ảnh xác nhận đúng hash. Tạo control OSRT_NOLOCAL cùng session trên mapping đó. Dữ liệu20pair đã xem nhiều lần, chỉ là exploratory. Không gọi hash12 của cohort khác là cùng panel; không ghép điểm hai population.
- **Confirmation:** một tập cặp FOA chưa dùng phát triển, chọn bằng manifest/hash trước đọc outcome. Xác nhận available IDs và mapping trước khi khóa admission; không tự phát minh ID hoặc coi image chưa xem là pair chưa từng dùng.
- Giữ M=3 CLIP surrogate hiện tại, V=5 photo views, caption bank, seed và crop/photo schedule được pin; 300 bước ngoài cho equal-step comparison, ε16/255, α1/255. B_compute có ngân sách riêng như mô tả ở H‑CG1.
- Render/projection/PNG quantization giống nhau giữa candidate/control. Bảo đảm valid pixels và L∞ trên PNG; phân biệt hidden state với visible perturbation. Nếu muốn dùng E16 projection, làm một block riêng cùng projection cho tất cả arms.
- Final endpoint theo số bước/ngân sách khai báo; không chọn best-proxy hay best-judge checkpoint.

### 7.2 Thứ tự có điều kiện

1. **Admission nguồn:** đối chiếu control manifest hiện hành, pair mapping, loss scale và projection. Chốt ngân sách trước chạy. Không lấy report cũ để giả định dynamic weights có temporal memory: historical audit ghi current crop/full ratio.
2. **H‑CG1 trước:** parity Z; so B/A/M/B_compute. Không cần chạy Z đủ300bước. Nếu internal mechanism không có hoặc M không hơn all-model lookahead, dừng claim cross-surrogate.
3. **H‑CG2 riêng:** kiểm signal teacher response, calibration λ và các control đại số; sau đó mới đủ cơ sở lên benchmark. Không chạy cả bảng loss nếu premise target response không đạt.
4. **External screen:** áp đúng standing held-out gate đã ghi trong ledger, đủ ít nhất12pair. Các external encoders chỉ đo checkpoint đã khóa; không backprop, không chọn pixel/view/λ/layer theo chúng. Dùng repeated screens để tune vẫn làm bộ đo bị dev-exposed, nên confirmation phải độc lập.
5. **Native nếu đủ điều kiện:** B và candidate cùng session, reference reuse có identity. Mỗi VLM sinh caption clean target của chính nó; `gpt-4o-mini` so caption ấy với caption ADV cùng VLM. Không dùng bank LLaVA làm scoring reference.
6. **Xác nhận:** cấu hình freeze rồi chạy trên cặp chưa phát triển. Không suy confirmed gain từ20pair exposed hoặc từ internal query surrogate.

Standing gate hiện hành lấy paired candidate−control: harm stop nếu SO400M image-target mean≤−0,05 với≥70%pair âm, hoặc cả SO400M và CLIP-L14 caption mean<0 với≥70%pair âm mỗi encoder. Advance khi caption mean≥0 và95%lower bound>0 trên≥2/3encoder; CLIP-L14 caption mean≥0; SO400M image-target lower bound≥−0,02. Dùng percentile paired bootstrap10.000draws, seed0, ít nhất12pair. Đây là screen tài nguyên đã có, không phải chứng minh native gain hoặc theorem áp cho mọi method. [Ledger: STANDING HELD-OUT GATE](../../outputs/analysis/clip_eda_hypotheses.md)

### 7.3 Tiêu chí kết luận và bảng phải báo

**Primary:** ΔAvgSim và ΔASR≥0,5 so matched NOLOCAL cùng dương. Báo từng recipient và pooled mean, paired95%CI theo **pair**, không coi3VLM×20 là60ảnh độc lập. Gain điểm ước lượng nhưng CI rộng chỉ là exploratory signal. Muốn gọi vượt control đã xác nhận cần hiệu ứng bền trên confirmation với uncertainty được báo; nếu CI chưa phân biệt0 thì ghi inconclusive.

**Secondary:** ASR≥0,3/0,7, histogram/ties tại0,5; wins/ties/losses; subgroup clean source–target similarity đã khóa trước kết quả; lỗi giữ source, đổi object, mất action/context dựa caption đã lưu. Không chọn subgroup hard bằng score candidate rồi suy gain trên hard cases.

**Mechanism/compute:** surrogate vs external gain riêng; finite G/O deltas; actual sign/projected update changes; teacher-response magnitude; target-image/caption cosine riêng; encoder forward/backward counts, memory và GPU seconds. Không chia held-out gain cho surrogate gain rất nhỏ thành “transfer ratio” ổn định; báo denominator và chỉ dùng ratio theo rule được khóa.

Điểm dừng khoa học là câu hỏi của từng hypothesis, không phải mọi kết quả âm đều dẫn đến thêm loss. Không có căn cứ từ nguồn để hứa một mức tăng AvgSim cụ thể.

## 8. Tóm tắt giả thuyết sau nghiên cứu

| ID         | Ưu tiên          | Thay đổi duy nhất cần cô lập                                                          | Trạng thái                                                         |
| ---------- | ---------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| H‑CG1      | Trước            | Vị trí đánh giá gradient qua support/query lookahead giữa3trainingsurrogates, G/O gốc | Thiết kế; prior art có; native OSR chưa đo                         |
| H‑CG2      | Sau, conditional | Target-calibrated dispersion của image response qua5photo views                       | Thiết kế exploratory; EOT/invariance equivalence controls bắt buộc |
| EDA-ML/MLA | Tuyến có sẵn     | Thêm thông tin global qua layer                                                       | Giữ trạng thái theo ledger; không mở bản sao                       |

Chỉ có tài liệu nghiên cứu và mục lục report được bổ sung trong lượt này. Không có model weights, attack images, caption hoặc scores mới.

Kiểm tra tài liệu độc lập bằng GPT‑6.1 Sol low:18liên kết Markdown local tồn tại; số liệu repo đã dẫn khớp nguồn; tỷ lệ G/O và E=A+R đúng đại số. Đã bổ sung zero-step projection bypass cho control Z sau review. Đây là kiểm tra tài liệu, không thay thế CPU/GPU implementation parity hoặc kiểm chứng hiệu quả attack.
