# Đối chiếu prior art A: PRAF-Attack, SPARK và IAU-FOA

Mục tiêu nghiên cứu: xác định những cơ chế local alignment đã có, để thiết kế một giả thuyết thay Local OT có thể kiểm chứng bằng AvgSim và ASR. Đây là phân tích tài liệu, không phải kết quả attack mới. Đã đọc toàn bộ ba bản trích xuất kỹ thuật trong repository, gồm phần phương pháp, thuật toán, ablation và giới hạn; không tải weights, sửa code hoặc chạy model.

Nguồn chính thức đã đối chiếu metadata: [PRAF-Attack, arXiv:2605.09902v1](https://arxiv.org/abs/2605.09902v1), [SPARK, arXiv:2611.33414v1](https://arxiv.org/abs/2611.33414v1), [IAU-FOA, arXiv:2610.06977v1](https://arxiv.org/abs/2610.06977v1). Công thức và các chi tiết dưới đây được chép lại hoặc diễn giải từ các bản trích xuất do người dùng cung cấp: [PRAF-Attack.md](../../papers/PRAF-Attack.md), [SPARK.md](../../papers/SPARK.md), [IAU-FOA_2026.md](../../papers/IAU-FOA_2026.md). Đây là bản tổng hợp phương pháp, không phải PDF nguyên bản và chưa được tái lập thực nghiệm.

## Kết luận về phạm vi trùng lặp

Không được coi các thành phần sau là đóng góp mới: chọn layer theo cosine gradient, top-k patch tương đồng, đưa loss intermediate CLS/patch vào attack, lịch target coarse-to-fine, confidence-weighted local matching, UOT, nhiều view exposure/RGB, trọng số surrogate theo tỷ lệ score, hoặc generator warm start. Cả ba tài liệu đều đã có những thành phần liên quan. Việc bỏ OT không tự tạo ra tính mới, vì PRAF đã thực hiện local patch alignment không dùng OT.

Một hướng **có thể khác ba công thức này** là so khớp **profile quan hệ giữa các khái niệm trên không gian patch**, được điều kiện hóa theo crop và neo vào bằng chứng của ảnh target. Khác biệt chỉ có ý nghĩa khi đối tượng so khớp thực sự là cấu trúc quan hệ, không phải đổi tên một tổng cosine patch–text hoặc KL attention. Chưa thể khẳng định mới: cần tiếp tục đối chiếu FineLIP/FLAIR, relational distillation, matching affinity/Gram, grounding và local contrastive learning.

## 1. PRAF-Attack: local alignment không OT đã tồn tại

Nguồn đọc: [bản trích xuất, mục 3–6](../../papers/PRAF-Attack.md#3-progressive-resolution-processing-prp); đối chiếu tên phương pháp và vị trí công thức tại [phần phương pháp chính thức](https://arxiv.org/html/2605.09902v1#S3).

### Đặc trưng và global loss

Với encoder n, layer cuối L, target theo stage m là \(\tilde{x}_t^{(m)}\), global loss là:

\[
L_g=1-\frac1N\sum_n\cos\big(z_{cls}^{n,L}(x_a),z_{cls}^{n,L}(\tilde{x}_t^{(m)})\big).
\]

Target được lấy từ **ảnh target gốc**, downsample rồi upsample bằng nearest-neighbor. Lịch mặc định là 56 → 112 → 224 trong 300 bước. Đây là curriculum của **target**, không phải gắn cố định một mức blur ADV với một photo view như Exp4.1 đã chạy.

### Chọn layer bằng gradient consistency

Tại ảnh nguồn sạch, delta=0, dùng target gốc để tính gradient global tham chiếu \(g_g^{(0)}\). Với từng layer l của encoder n, lấy trung bình **chỉ các spatial patch token**, rồi tính:

\[
\bar z_p^{n,l}(x)=P^{-1}\sum_{p=1}^{P}z_p^{n,l}(x),\qquad
g_n^l=\left.\nabla_\delta[1-\cos(\bar z_p^{n,l}(x_a),\bar z_p^{n,l}(x_t))]\right|_{\delta=0}.
\]

\[
S_{grad}(n,l)=\frac{\langle g_g^{(0)},g_n^l\rangle}{\|g_g^{(0)}\|\,\|g_n^l\|}.
\]

Xếp hạng các cặp encoder–layer và chọn các **vị trí hạng 1, 3, 5**. Không đồng nhất việc này với chọn physical layer 1, 3, 5 hoặc bảo đảm các layer không kề nhau. Chọn lại tại ranh giới stage nhưng vẫn dùng ảnh gốc và delta=0; nếu preprocessing xác định thì ranking không có lý do thay đổi. Tài liệu không giải thích yếu tố stage-dependent khác.

### Local loss thực tế

PRAF so patch ở **cùng chỉ số không gian**, không tìm correspondence all-to-all:

\[
s_p=\cos\big(z_p^{n,l}(x_a),z_p^{n,l}(\tilde x_t^{(m)})\big),\quad
K=\lfloor\gamma P\rfloor,\quad
M_p=\mathbf1[p\in\operatorname{TopK}(s)].
\]

\[
L_{patch}^{n,l}=1-K^{-1}\sum_pM_ps_p,
\qquad
L_{cls}^{n,l}=1-\cos\big(z_{cls}^{n,l}(x_a),z_{cls}^{n,l}(\tilde x_t^{(m)})\big).
\]

\[
L_{total}=L_g+\sum_{(n,l)\in\Omega_{sel}}
\left(\lambda_{cls}L_{cls}^{n,l}+\lambda_{patch}L_{patch}^{n,l}\right).
\]

Mặc định \(\gamma=0.6\), \(\lambda_{cls}=0.5\), \(\lambda_{patch}=1.5\). Intermediate loss **cộng qua layer**, global loss **lấy trung bình qua encoder**. Thay số layer mà không điều chỉnh reduction sẽ thay tương quan lực gradient. Top-k dựa vào tương đồng hiện tại có thể bỏ phần khó và ưu tiên các vùng đã dễ khớp; tác giả có ablation, không có bảo đảm loại được background hoặc xác nhận correspondence ngữ nghĩa.

### Bằng chứng và giới hạn

Trong ablation 100 cặp của bản trích xuất, bỏ APLO làm AvgSim giảm 0,019; bỏ AILS giảm 0,106. Đây là kết quả được tác giả báo cáo trong ensemble và benchmark riêng, không phải ước lượng tác động lên pipeline ba CLIP hiện tại. Không suy ra hiệu quả của patch loss chỉ từ norm hoặc dấu của scalar loss.

Thuật toán in dấu **cộng** \(\eta\,\mathrm{sign}(\nabla L)\) trong khi định nghĩa \(1-\cos\) là loss cần tối thiểu hóa. Cần giữ đây là bất nhất của nguồn, không sao chép mù dấu ascent hoặc tự coi đó là quy ước đã được giải thích. Crop distribution, hook/projection từng encoder, xử lý zero gradient và top-k bằng nhau chưa đủ chi tiết để tái lập chính xác.

**Ranh giới prior art:** đề xuất “local loss ở nhiều layer, chọn layer theo gradient rồi lấy top patch đáng tin cậy” gần như trùng PRAF. Đề xuất profile quan hệ phải chỉ rõ nó so khớp cấu trúc nào mà các cosine cùng chỉ số của PRAF không biểu diễn.

## 2. SPARK: đổi khởi tạo và học qua nhiều cặp, không đưa ra local loss mới

Nguồn đọc: [bản trích xuất, mục 3–5](../../papers/SPARK.md#3-generator-and-learned-refinement-sec-31-eqs-23). Nguồn công khai: [bài báo](https://arxiv.org/html/2611.33414v1), [repository của tác giả](https://github.com/Patchwork53/SPARK). Chỉ đọc trang repository; không tải checkpoints.

### Tham số hóa perturbation và generator

Target conditioning ghép global features của các surrogate:

\[
z_t=[E_1(x_t),\ldots,E_M(x_t)].
\]

Từ \(\delta^{(0)}\sim U(-\epsilon,\epsilon)\), đặt \(h^{(0)}=\operatorname{arctanh}(\delta^{(0)}/\epsilon)\), rồi dùng chung generator qua K lần:

\[
h^{(k+1)}=h^{(k)}+G_\theta(x_s,z_t,\tanh h^{(k)},k),\qquad
\delta^{(k+1)}=\epsilon\tanh h^{(k+1)}.
\]

Generator dùng attention U-Net, Transformer bottleneck và step embedding; mặc định K=4, 9,8 triệu tham số. Tanh bảo đảm biên perturbation, không tự bảo đảm miền hợp lệ của \(x_s+\delta\). Đây là mô hình được huấn luyện trên nhiều cặp, khác với thay đổi một loss trong tối ưu delta độc lập.

### Loss huấn luyện

SPARK kế thừa PRAF:

\[
L_{PRAF}=-S_{global}+0.5L_{CLS}+1.5L_{patch},\qquad
L_{SPARK}(\theta)=K^{-1}\sum_{k=1}^{K}
L_{PRAF}\big(A_k(x_s+\delta^{(k)}),x_t\big).
\]

Patch loss vẫn dùng 60% patch cùng vị trí có tương đồng cao và layer được chọn theo gradient alignment. Mỗi \(A_k\) là crop ngẫu nhiên. Loss giám sát mọi output refinement, qua encoder frozen và generator unroll; không backprop xuyên downstream attack. Khi inference standalone, không có encoder backward. Khi warm start, chỉ thay delta khởi tạo, giữ objective của attack phía sau.

### Bằng chứng và giới hạn

Bản trích xuất báo cáo PRAF với SPARK initialization ở ID tăng từ ASR 61,6% lên 69,0% tại 300 bước. Thiết lập dùng bộ dữ liệu và judge khác repository hiện tại. Lợi ích warm start không chứng minh một local loss mới; chi phí train generator không thể bỏ qua. Ví dụ tách trọng số qua các refinement cho surrogate loss thấp hơn nhưng transfer kém hơn cho thấy loss surrogate tốt không bảo đảm tốt về caption.

**Ranh giới prior art:** nếu đề xuất học delta initializer theo source/target bằng network lặp có chia sẻ trọng số, đó là vùng trùng SPARK. Nếu chỉ thay đổi local objective và không train generator, SPARK là bằng chứng về hạn chế proxy và phương án control, không phải một đối chứng cùng chi phí có thể dùng ngay.

## 3. IAU-FOA: confidence-adaptive local transport, augmentation và model weighting đã có

Nguồn đọc: [bản trích xuất, mục 5–8](../../papers/IAU-FOA_2026.md#5-clustered-local-feature-alignment-sec-iii-e-eqs-12–16). Nguồn công khai: [phương pháp chính thức](https://arxiv.org/html/2610.06977v1#S3), [repository của tác giả](https://github.com/jiaxiaojunQAQ/IAU-FOA).

### Local features và confidence

K-means độc lập patch token của ADV/target thành K centroid; khối lượng mỗi centroid bằng \(1/K\), không theo số patch trong cluster. Chi phí:

\[
S_{ij}=\cos(x_i^{clu},y_j^{clu}),\quad C_{ij}=1-S_{ij},\quad
\mathcal K_{ij}=\exp(-C_{ij}/\epsilon_{ot}).
\]

\[
r_i=\max(0,\max_j S_{ij}),\qquad
\hat r_i=\frac{r_i}{K^{-1}\sum_k r_k+\eta},\qquad
\rho_i^a=\rho[(1-\gamma)+\gamma\hat r_i].
\]

Confidence quyết định độ chặt marginal ADV; phía target dùng \(\rho\) cố định. Không phải score concept hoặc xác suất semantic đã hiệu chuẩn. Một cluster giống background cũng có thể đạt tương đồng cao.

### Inner transport và outer alignment loss

\[
P^*=\arg\min_{P\ge0}\langle P,C\rangle+epsilon_{ot}\sum_{ij}P_{ij}(\log P_{ij}-1)
+\sum_i\rho_i^a d((P\mathbf1)_i\mid1/K)
+\rho\sum_jd((P^\top\mathbf1)_j\mid1/K),
\]

với \(d(x\mid y)=x\log(x/y)-x+y\). Outer loss **không chứa** entropy và KL:

\[
\tilde P=P^*/(\sum_{ij}P_{ij}^*+\eta),\qquad
L_l=\sum_{ij}\operatorname{stopgrad}(\tilde P_{ij})(1-S_{ij}),\qquad
J_m=L_g^m+\lambda_lL_l^m.
\]

Transport plan, confidence và target features được detach. Gradient outer đi qua similarity với plan giữ cố định. Đổi uncertainty hay confidence nhưng vẫn tối ưu tổng cosine theo một plan có marginal sẽ vẫn thuộc họ OT/UOT, dù đặt tên khác.

### VIA và dynamic weighting

Photo transform có global scale \(s\in\{0.25,0.5,1,2,4\}\) và gain từng kênh \(\beta_c\sim U(0.5,1.5)\). Với alignment score:

\[
A_m^{(k)}=\cos(z_m^g(x^c),z_m^g(x_t^c))+lambda_l\sum_{ij}\tilde P_{ij}S_{ij},
\quad q_m^{(k)}=A_m^{(k)}/(A_m^{(k-1)}+\eta),
\]

\[
\omega_m^{(k)}=M\,\operatorname{softmax}_m(q^{(k)}/\tau_w),\qquad
J^c=\sum_m\operatorname{stopgrad}(\omega_m^{(k)})J_m.
\]

History cập nhật mỗi objective evaluation, kể cả các view trong một outer step. Không nhầm chỉ số k với số bước outer. Trọng số cộng thành M. Mặc định local weight 2, K=10, \(\rho=0.2\), \(\epsilon_{ot}=0.1\). Lợi ích confidence adaptation không phải bảo đảm giảm loss caption; nguyên lý “tỷ lệ lớn là tiến bộ lớn” cũng cần previous score dương, không sát 0.

### Bằng chứng và giới hạn

Bản trích xuất báo cáo ablation bỏ local alignment giảm AvgSim 0,659 → 0,543 trên 100 cặp và sáu commercial targets; bỏ VIA giảm ASR 0,855 → 0,675. Judge là GPT-4o, không phải gpt-4o-mini hiện tại, ensemble có năm encoder và không chứa OSRT của pipeline hiện tại. Không mang hệ số local weight 2 sang đây như giá trị tối ưu phổ quát. Chứng minh có điều kiện về balanced OT không phải bảo đảm của adaptive UOT, update sign hoặc transfer caption.

**Ranh giới prior art:** confidence theo best patch match, relax background, detached adaptive correspondence, photo invariance và dynamic surrogate weighting đều đã có. Muốn khác UOT, profile mới không được chỉ là một transport plan đổi cách chuẩn hóa.

## 4. Ma trận va chạm với hướng thiết kế local profile

| Thành phần dự định | Prior art đã có | Điều kiện để có khác biệt có thể kiểm tra |
|---|---|---|
| Bỏ OT để nhẹ hơn | PRAF APLO | Không coi “không OT” là tính mới; cần đối tượng alignment khác |
| Chọn patch đáng tin cậy | PRAF top-k; IAU confidence | Reliability phải neo target/concept hoặc uncertainty cụ thể, và được đối chứng với top-k cùng ngân sách |
| Chọn layer theo hướng gradient | PRAF AILS | Đây là prior art trực tiếp; tránh đặt lại tên thành gradient consensus mới |
| Match crop ở nhiều scale | PRAF target curriculum; SPARK training crop | Phải quy định target/ADV geometry, pullback và khái niệm relation được bảo toàn; multi-scale đơn thuần không đủ |
| Local text attention | Không phải trung tâm của ba phương pháp này | Cần đối chiếu FineLIP/FLAIR và grounding; không tự suy ra là mới |
| Profile quan hệ concept–concept trên các vùng patch | Ba công thức trên không định nghĩa trực tiếp | Phải phân biệt với Gram/affinity matching, relational knowledge distillation và attention KL |
| Học một khởi tạo tốt | SPARK | Nếu không train generator, không nhận novelty từ learned initialization |

## 5. Điều kiện phản biện tối thiểu cho đề xuất mới

1. **Định nghĩa đối tượng cần khớp.** Patch vector, attention map, concept score profile và quan hệ giữa concept là bốn đối tượng khác nhau. Một tổng cosine có query text vẫn có thể chỉ là attraction trung bình. Relation “người cưỡi ngựa” cần khác “người” cùng xuất hiện với “ngựa”; không hứa rằng CLIP tự cung cấp quan hệ chính xác nếu chưa đo.
2. **Giữ bằng chứng target.** Concept hoặc relation từ caption bank có thể sai. Trường hợp toothbrush/toy trong log hiện tại đòi hỏi xác định cách kiểm chứng trên target sạch mà không sử dụng caption của victim/judge làm feedback tối ưu.
3. **Phân biệt hiệu ứng hỗ trợ gradient.** Dùng full-image local/text branch trong khi global chỉ cập nhật crop thay đổi cả vùng pixel có gradient. Một cải thiện khi thêm nhánh không tự chứng minh relation matching có ích; cần control cùng crop và cùng encoder forward budget.
4. **Chỉ rõ hiệu ứng phụ của normalization.** Gram/profile có thể bất biến với permutation, mất spatial correspondence hoặc bị nền chi phối. Nếu spatial relation là đóng góp, cần counterexample gồm cùng object nhưng đổi vị trí, đổi quan hệ hoặc tráo concept query.
5. **Không claim novelty hoặc hiệu quả trước ablation.** Ít nhất cần so với local cosine cùng vị trí/top-k kiểu PRAF, patch–text attention profile đơn, relation-shuffled và query-shuffled controls, cùng matched target/crop và compute. Bằng chứng cuối là caption AvgSim/ASR theo reference cố định; gradient materiality chỉ xác nhận cơ chế có hoạt động.

Kết luận giới hạn: hướng concept-relational crop-conditioned profile có khoảng cách về biểu diễn so với ba phương pháp trên, nhưng đây mới là **giả thuyết phân biệt**, chưa phải tuyên bố tính mới hoặc cải thiện đã chứng minh. Đối chiếu rộng hơn với học biểu diễn và fine-grained vision–language alignment vẫn là yêu cầu bắt buộc trước khi đặt tên method.
