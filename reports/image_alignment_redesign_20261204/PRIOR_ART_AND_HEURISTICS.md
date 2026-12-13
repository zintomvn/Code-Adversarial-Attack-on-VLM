# Căn chỉnh ảnh–ảnh: prior art và giả thuyết local alignment

Ngày 04/12/2026. Mục tiêu: nghiên cứu local loss từ đặc trưng ảnh để cải thiện AvgSim và ASR, giữ một đối chứng global/OSRT rõ ràng. Không dùng text grounding, concept/confuser, caption của victim hoặc judge để xây local objective. Đây là thiết kế và phản biện; chưa triển khai, encode hoặc chạy attack.

## 1. Điều phải giữ tách biệt

Nhánh local mới chỉ dùng image encoder. Nếu giữ Exp1 làm đối chứng, global fusion và OSRT vốn có vẫn giữ nguyên; việc đó không biến pipeline thành hoàn toàn image-only. Bỏ text khỏi global fusion là một thay đổi khác, không được ghép vào ablation local rồi quy kết kết quả cho local loss.

Mục tiêu không phải làm mọi patch ADV giống patch target cùng tọa độ, cũng không phải đẩy một global cosine khác lên cao. Cần kiểm tra liệu **tiến độ chuyển đặc trưng local ra khỏi trạng thái ảnh nguồn, theo các mẫu thị giác target ổn định qua view**, có đem lại tín hiệu bổ sung cho G/O hay không. Từ “tiến độ” ở đây chỉ là đại lượng surrogate được định nghĩa bên dưới, không phải tiến độ ngữ nghĩa đã được chứng minh.

## 2. Prior art: những ý tưởng không được nhận là mới

Đã đọc lại phần phương pháp và thuật toán của [PRAF](../../papers/PRAF-Attack.md), [IAU-FOA](../../papers/IAU-FOA_2026.md), [SPARK](../../papers/SPARK.md), cùng phần liên quan của [MPCAttack](../../papers/MPCAttack.md) và [O-Attack](../../papers/O-Attack.md). Bản đối chiếu đầy đủ trước đó và SHA ba tài liệu đầu nằm ở [PRIOR_ART_A](../local_alignment_design_20261204/PRIOR_ART_A.md).

| Phương pháp | Đối tượng local/global thực tế | Hệ quả cho thiết kế này |
|---|---|---|
| PRAF | Chọn intermediate layer bằng input-gradient cosine tại nguồn sạch; khớp cosine patch **cùng chỉ số**, chỉ giữ top 60%; cộng CLS/patch intermediate với global | Chọn layer, top-k patch và local alignment không OT đều đã có. Target curriculum 56→112→224 không phải blur ADV cố định theo photo index |
| IAU-FOA | K-means hai ảnh; confidence-adaptive UOT; plan chuẩn hóa và detach; gradient outer đi qua cosine centroid; VIA và model weighting | Confidence, source/target local matching, bỏ correspondence không chắc chắn và dynamic ensemble là prior art. Đổi tên plan thành attention không tạo khác biệt căn bản |
| SPARK | Generator lặp, source/target conditioning, tanh perturbation, loss PRAF tại mọi output refinement | Đây là learned initialization, không phải local loss mới; không phù hợp đưa thêm generator vào một ablation loss đơn giản |
| MPCAttack | Contrastive global target/source sau tổng hợp đặc trưng nhiều paradigm | “Gần target, xa source” hoặc trừ source feature không tự là novelty |
| O-Attack | Late-layer anchors, dropout sampling và mean–variance alignment/contrast score | Consensus, giảm dispersion giữa model/view và chọn layer ổn định đều đã có; không cần thêm dropout hoặc gradient consensus để đặt tên mới |

Nguồn phương pháp chính thức đã xác minh: [PRAF](https://arxiv.org/html/2605.09902v1), [IAU-FOA](https://arxiv.org/html/2610.06977v1), [SPARK](https://arxiv.org/abs/2611.33414). Các kết quả của họ dùng ensemble, dữ liệu và judge khác; không thay thế bằng chứng trong benchmark hiện tại.

### Hai phép viết lại phải bác bỏ trước khi đặt tên method

Với ba vector đơn vị a, s, t:

\[
-a^\top(t-s)=-a^\top t+a^\top s.
\]

Đây là attraction–repulsion quen thuộc. Nó không phải một đối tượng alignment mới chỉ vì gọi t−s là “displacement”. Directional CLIP loss đã xuất hiện trong [StyleGAN-NADA](https://arxiv.org/abs/2108.00946); thay text direction bằng image direction cũng chưa đủ để nhận tính mới.

Tương tự:

\[
\|(a-s)-\beta(t-s)\|^2
=-2\beta a^\top t+2(\beta-1)a^\top s+\mathrm{const}(s,t,\beta).
\]

Khi beta=1, loss này đúng bằng squared target distance, không còn vai trò source-relative trong gradient. Khi beta khác 1, nó là tổ hợp cosine target/source và một hằng số. Source-centered Gram hoặc affinity-profile matching cũng phải được phân tích tương tự: source có thể triệt tiêu hoặc chỉ thay metric. Không gọi phép đổi cơ sở hay centering là sửa anisotropy nếu không có population geometry độc lập.

Cross-view prototypes cũng không mới nói chung: [SwAV](https://arxiv.org/abs/2006.09882) đã dùng consistency của prototype assignments và multi-crop trong học biểu diễn. Khác biệt tiềm năng phải nằm ở mục tiêu attack và phép đối chứng cụ thể, không ở từ “prototype”.

## 3. Bằng chứng từ 42.000 dòng dẫn tới thiết kế tối thiểu

Nguồn: [audit tổng](../final_log_problem_audit_20261204/REPORT_vi.md), [nhóm cũ](../final_log_problem_audit_20261204/group_early.json), các báo cáo từng nhánh. Không dùng các dòng compact đã mất raw như dữ liệu mới.

1. Exp18 có D cuối tốt hơn Exp16 nhưng AvgSim thấp hơn. Vì vậy **D giảm không đủ để chọn loss local**. Phải đo mức bổ sung cho caption, không chỉ giảm scalar surrogate.
2. Exp15 phủ crop rộng hơn nhưng điểm giảm. Vì vậy **giữ ADV crop và năm photo gốc** trong thử nghiệm đầu, tránh ghép thay support vào thay objective.
3. Exp4.1 ghép cố định brightness với resolution và chỉ blur ADV. Vì vậy **không đổi resolution và không dùng photo–resolution coupling** để chuẩn bị prototype; clean target views phải có identity/hình học được ghi rõ.
4. G/O cosine âm thường xuyên nhưng actual-step harm ít hơn nhiều. Vì vậy **không lấy raw conflict làm lý do mặc định dùng PCGrad/QP**. Đo conflict local–G/O ở bước thực tế và finite same-view probe.
5. Exp3 thêm full-image branch trong khi G/O chỉ có gradient qua crop. Vì vậy **local branch mới dùng đúng ADV crop**, để không nhầm hiệu quả của objective với mở rộng vùng pixel có gradient.
6. Pixel chạm biên vẫn có thể cập nhật hướng inward; projection Exp16 có gain không đồng đều theo VLM. Vì vậy **projection là control riêng**, không gộp vào một local method chưa kiểm chứng.

## 4. Candidate có thể kiểm chứng: stable-prototype local progress

Đây là **một giả thuyết kết hợp các cơ chế đã biết**, chưa phải tuyên bố novelty. Phần cần thử là cách chuẩn bị target anchors ổn định, đo tiến độ local tương đối với nguồn tại cùng crop/photo, và dừng lực local khi đã đủ tiến độ; không ép target layout lên source.

### 4.1 Target anchors ổn định qua view, chuẩn bị trước tối ưu

Với từng surrogate m, dùng patch feature của cùng một layer cố định đã nêu trong protocol. Bản đầu dùng đúng projected patch features hiện có, không thêm intermediate layer hoặc DINO. Tất cả target features và lựa chọn anchor đều detach.

Tạo một tập clean target views xác định. Với các view có crop/resize, chuyển support của token về tọa độ ảnh target gốc bằng ánh xạ hình học đã biết. Chỉ tổng hợp các quan sát thật sự có vùng target tương ứng; không so patch cùng chỉ số sau hai crop khác nhau. Độ ổn định của target patch j có thể đo bằng dispersion của các vector đơn vị cùng vùng qua view:

\[
\mu_{mj}=\operatorname{unit}\!\left(\sum_{v\in V_j}p^t_{mvj}\right),\qquad
q_{mj}=|V_j|^{-1}\sum_{v\in V_j}\cos(p^t_{mvj},\mu_{mj}).
\]

Không dùng mọi patch làm một centroid global. Chọn một tập nhỏ anchor **khác nhau về đặc trưng** từ các vùng target có đủ quan sát và q đạt ngưỡng calibration. Có thể dùng farthest-point selection xác định để tránh lấy nhiều bản sao background; đây không phải bảo đảm chọn được foreground. Số anchor, cutoff và view schedule phải khóa trên calibration độc lập. Không dùng ADV confidence để bật/tắt anchor, không lấy target caption để chọn vùng.

Cross-view consistency có thể ưu tiên texture hoặc background dễ ổn định. Vì vậy đây là gate cần kiểm chứng, không được gọi là semantic certificate. Mỗi model có anchor bank riêng; không concatenate hoặc căn chỉnh tọa độ feature giữa các CLIP khác nhau.

### 4.2 Source reference ở đúng cùng view và patch support

Tại view v của bước k:

\[
s_{mvi}=\operatorname{sg}\,p_{mi}(C_{s,k}(T_v(x_s))),\qquad
a_{mvi}=p_{mi}(C_{s,k}(T_v(x_s+\delta))).
\]

Nguồn sạch và ADV nhận **cùng** photo, crop, resize và encoder preprocessing. Gradient chỉ đi qua a. Source reference khác theo crop/photo nhưng không thay theo delta. Source không bị so cùng index với target: target anchors có thể được tìm thấy ở bất kỳ vị trí ADV nào.

Chi phí cần khai báo: thêm năm clean-source forwards mỗi bước, tức 15 vision forwards với ba surrogate. Nếu counting của base hiện tại là 36 forwards/bước, candidate là 51, chưa kể chuẩn bị target bank một lần. Cần compute-matched control; không gọi gain là hiệu quả hơn khi che chi phí này.

### 4.3 Đo progress tương đối với nguồn, có mốc hữu hạn

Với target anchor mu_j và source patch s_i, định nghĩa:

\[
H_{ij}(a_i)=
\frac{(a_i-s_i)^\top(\mu_j-s_i)}{\|\mu_j-s_i\|^2+\epsilon}.
\]

Khi a_i=s_i thì H=0; khi a_i=mu_j thì H gần 1 nếu epsilon nhỏ. H có thể lớn hơn 1 hoặc âm; không gọi nó là xác suất hay khoảng cách bị chặn. Bỏ cặp gần trùng source/anchor khi mẫu số quá nhỏ theo ngưỡng khóa trước.

H là source–target contrastive score có chuẩn hóa, **không phải nguyên lý mới**. Gradient khi active vẫn nằm trong tổ hợp hướng mu_j và s_i. Giá trị nghiên cứu có thể đến từ **local multiple-instance coverage của nhiều target anchors ổn định và mốc dừng hữu hạn**, không từ phép trừ source.

Một lựa chọn pooling không ép target layout:

\[
E_j=\tau\log\left[\frac1{P_v}\sum_i\exp(H_{ij}/\tau)\right],\qquad
L_{local}=\sum_j\pi_j\operatorname{Huber}\!\left([\rho_j-E_j]_+\right).
\]

pi_j là trọng số target-only đã chuẩn hóa; rho_j là mốc tiến độ hữu hạn khóa trên calibration. Không ép E_j tiến tới vô hạn hoặc cosine tới 1. Dùng logsumexp ổn định số học; nếu một số source/anchor pair bị loại thì mẫu số pooling phải đếm đúng số pair hợp lệ của từng anchor. Công thức trên viết cho trường hợp mọi i hợp lệ; anchor không còn i hợp lệ phải bị loại, không tạo một giá trị giả.

Tại delta=0, H=0 và E=0 khi các pair đều hợp lệ. Nếu rho dương và encoder Jacobian có tín hiệu thì local branch có gradient khởi đầu, khác directional cosine của a−s bị suy biến tại zero perturbation. Điều này chỉ là kiểm tra toán học, chưa nói hướng gradient tốt cho transfer.

**Nhược điểm không được giấu:** softmax có thể dồn vào một patch; cùng patch có thể giải thích nhiều anchors; không có quota hoặc one-to-one matching. Vì vậy không bảo đảm số lượng object, hình dạng hay quan hệ không gian. Thêm column capacity để chữa lỗi sẽ tiến gần assignment/OT và là thay đổi khác. Phải đo effective patch count, anchor utilization và overlap trước khi tăng độ phức tạp.

### 4.4 Global và OSRT giữ nguyên trong thử nghiệm đầu

\[
L=L_G^{E1}+L_O^{E1}+\lambda L_{local},\qquad
\delta^+=\Pi_{[-16,16]}\big(\delta-\operatorname{sign}(\nabla_\delta L)\big).
\]

Loss local lấy trung bình qua số view/model/anchor hợp lệ được ghi rõ. Không dùng model weighting mới cho local trong bản đầu. Nếu không có anchor hợp lệ, local loss và gradient bằng 0, trở về control; lambda=0 phải khớp loss, gradient, update và PNG của Exp1. Projection hợp lệ kiểu Exp16 là ablation riêng.

Local G/O conflict là điều cần đo, không điều kiện để tự động bật bộ sửa gradient. Giữ lambda cố định, khóa trước. Norm cap trước sign không chặn được tỷ lệ pixel đổi dấu và không sửa tác động ở vùng chỉ có local gradient; cùng-crop design giảm một confound nhưng không loại hết khác biệt support sau photo clipping.

## 5. Novelty audit của candidate

| So với | Khác biệt có thể có | Điều vẫn là prior art hoặc chưa được chứng minh |
|---|---|---|
| PRAF | Target anchor bank ổn định qua view; không khớp patch cùng index; progress tính với clean source cùng crop | Top-k, layer selection, patch cosine và multiscale đã có; candidate vẫn có thể chỉ là soft local contrastive loss |
| IAU-FOA | Không có transport plan, K-means hay marginal; tìm evidence cho từng anchor ở bất kỳ patch nào | Local soft matching, confidence và detached weights không mới; thêm capacity sẽ gần OT |
| MPCAttack | Contrast được đo ở local source support và finite progress với nhiều target prototypes | Source repulsion/target attraction bản thân đã có; chưa chứng minh local variant là contribution đủ mạnh |
| O-Attack | Không dropout, variance objective hoặc multi-layer semantic consensus; bank dựa trên target observations cố định | Stability/consistency không phải novelty; chưa có bằng chứng patch consistency đo đúng transfer |
| SPARK | Không train initializer, không amortize qua dữ liệu | Không hưởng claim tốc độ của generator; phải tính thêm encoder forwards |

Nếu một local cosine control với đúng cùng target bank, source forwards và compute đạt tương đương, phải bỏ claim “source-relative progress có ích”. Nếu bỏ source baseline mà endpoint không giảm, phần relative chỉ là dư thừa. Nếu ổn định target bank không hơn single target view thì cũng không có cơ sở giữ complexity đó.

## 6. Ablation và gate tối thiểu trước khi nghĩ tới full run

Không triển khai hoặc chạy các nhánh này trong tài liệu hiện tại.

1. **Arithmetic/source parity:** lambda=0; empty bank; zero denominators; clean-source/ADV cùng crop; patch-to-pixel gradient ngoài ROI bằng 0; all finite. Không chuẩn hóa a−s tại delta=0.
2. **Image-only calibration độc lập:** target anchors phải ổn định hơn các anchor ngẫu nhiên về cùng-region cross-view, phân biệt ảnh target với ảnh khác chưa thấy, không chỉ giảm dispersion. Kiểm tra clean target có số anchor hữu ích và không chỉ background. Held-out encoders chỉ đo sau khi khóa rule, không dùng để fit bank/lambda hoặc chọn cutoff.
3. **Control local đơn giản:** giữ target bank và compute, thay progress bằng patch-target cosine/soft pooling. Nhánh khác thay bank cross-view bằng một clean target view. Đây là hai controls tối thiểu để tách loss khỏi reference engineering.
4. **Counterfactual tại cùng trạng thái:** actual-step dot với G/O/local; finite change của từng loss trên cùng crop/photo/target/weights; visible và quantized update; local leave-out; effective patch count và anchor overlap. Không lấy cosine gradient thô làm nhãn “có hại”.
5. **Transfer endpoint:** cùng 20 cặp và 300 bước cho exploration, reference/cache/judge cố định, báo từng VLM và mọi regression. So cả matched-step và matched-compute controls. Các mẫu đã xem nhiều lần không chứng minh generalization; confirmation cần cặp/seed chưa dùng phát triển.

Các tiêu chí số của gate phải được ghi trước khi xem điểm attack, dựa trên calibration độc lập và mục đích đo. Không lấy 42.000 dòng của n20 đã xem để đặt ngưỡng sau đó báo như xác nhận độc lập. Không dùng global D tốt hơn làm gate hiệu quả.

## 7. Đề xuất ưu tiên và điều kiện bác bỏ

Ưu tiên đầu tiên là kiểm tra **target anchor ổn định và local source-relative score có cung cấp thông tin vượt patch-target cosine đơn giản không**, trước khi viết một attack phức tạp. Giữ cùng crop, photo, projection và G/O giúp thí nghiệm đọc được. Không ghép layer selection, whitened metric, gradient consensus, full-frame local support hoặc learned warm start vào cùng nhánh.

Candidate bị bác bỏ nếu chỉ làm proxy giảm, làm local gradient mạnh hơn hoặc đổi nhiều pixel hơn nhưng AvgSim/ASR không tốt hơn; nếu gain biến mất với compute-matched control; hoặc nếu local bank chỉ phản ánh texture/background. Đây là hướng nghiên cứu ảnh–ảnh cụ thể để kiểm tra, không phải cam kết novelty hay sẽ vượt baseline.
