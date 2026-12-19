# Thiết kế lại: local alignment hoàn toàn trong không gian ảnh

Ngày 04/12/2026. Trạng thái: phương án nghiên cứu, chưa sửa code hoặc chạy. **Bỏ CCEM, concept/confuser và text grounding khỏi hướng phát triển tiếp theo.** Không tạo caption mới để làm local loss. Text fusion đang có trong Exp1 chỉ được giữ ở control để không đổi nhiều yếu tố cùng lúc; mọi thành phần mới dưới đây đều image–image.

Mục tiêu: tăng đồng thời ASR và AvgSim bằng cách sửa metric của local image alignment và độ ổn định reference, thay vì tiếp tục đẩy cosine tổng thể hoặc thêm text attraction. Không bảo đảm transferability/novelty trước ablation và xác nhận độc lập.

## 1. Nhận định cần giữ đúng bản chất

Quan sát source và target có cosine cao là một vấn đề đáng xử lý: metric có thể không đủ phân biệt thông tin cần chuyển. Tuy nhiên, hai vector image gần nhau không gọi trực tiếp là modality gap. Anisotropy là cấu trúc phân phối image embeddings; modality gap thường nói về hai encoder image/text. Bằng chứng pair similarity, covariance spectrum và cross-modal gap cần ghi riêng.

Audit artifact hiện tìm được suy luận target-image/text cosine và cosine ADV–target cuối chạy; chưa tìm thấy vector hoặc covariance chứng minh clean source–target anisotropy trên chính bộ n20. Điều này không phủ nhận quan sát người dùng đã kiểm chứng ở nguồn khác; không dùng scalar khác loại thay thế bằng chứng đó. Xem [empirical basis](EMPIRICAL_BASIS.md). Thiết kế dưới đây vẫn có thể kiểm tra tác dụng khi clean source–target cosine cao, không cần giả định trước nguyên nhân duy nhất là anisotropy.

Thiết kế này không tiếp tục hướng bổ sung quy trình grounding để cải thiện patch–text. Trong hướng này, local token, prototype, correspondence và metric đều lấy từ vision encoder. Cũng không coi mọi paper đều không dùng text: O-Attack/MPCAttack có thành phần cross-modal; phần đáng học ở đây là cơ chế image alignment và tối ưu của họ.

## 2. Những phần mạnh giữ lại, phần yếu chuyển thành bài học

| Phần | Bằng chứng hiện có | Quyết định |
|---|---|---|
| Exp1 G/O, crop/photo gốc | ASR 59/60, cao nhất nhóm 300 bước đã lọc | Giữ làm control chính |
| OSRT | Bỏ O làm khoảng 12–16% bước pixel thay đổi trong shadow | Giữ beta 1, không decay; chưa thêm gradient surgery mặc định |
| Exp16 valid-pixel projection | Loại hidden out-of-range; AvgSim 0,7433 nhưng ASR 56/60 | Giữ làm control projection riêng, không gộp ngay vào base |
| Exp15 phủ biên | Gradient thực sự lan ra biên nhưng điểm giảm | Không ép coverage đồng đều như mục tiêu chính |
| Exp18 photo nhẹ | Ít clipping/agreement tốt hơn nhưng AvgSim giảm | Không tự bỏ scale mạnh trong cấu hình đầu |
| Exp3/12/12C | Text-loss interventions không hơn Exp1 | Không tạo thêm local text supervision |
| Exp4.1 | Resolution thấp + brightness bị ghép; target không blur tương ứng | Không tái dùng lịch đó; tách transform và reference mismatch |

Pixel nhìn giống target không phải tiêu chí bắt buộc trong epsilon 16/255: source vẫn phải gần source ở pixel space. Điều cần chuyển là representation đủ để caption target. Local alignment có thể khai thác chi tiết nhưng cũng có thể overfit một vùng hoặc một metric. Không lấy hình dạng nhiễu giống target làm bằng chứng semantic thành công.

## 3. Học gì từ các paper?

- **PRAF:** intermediate visual features và local filtering có thể cung cấp thông tin bị final global cosine bỏ qua. Nhưng top-K cùng vị trí vẫn có spatial mismatch; layer selection theo gradient không bảo đảm transfer và đã là prior art.
- **IAU-FOA:** local correspondences không đáng tin thì không nên ép mọi cluster theo balanced marginals. Confidence/UOT đã có; thay rho hoặc thêm weight không đủ tạo novelty.
- **SPARK:** khởi tạo có thể thay quỹ đạo và tiết kiệm bước, nhưng cần huấn luyện generator và dữ liệu riêng. Không phải bằng chứng một local loss mới hiệu quả.
- **O-Attack:** xem xét một semantic state cuối duy nhất là hạn chế; nhiều state và sự nhất quán là hướng kiểm tra. Không sao chép dropout/consensus rồi gọi mới.
- **MPCAttack:** metric/repr nhiều paradigm có thể bổ sung nhau. Thêm DINO hoặc ghép vector là prior art, không giải thích riêng failure của loss hiện tại.

Đối chiếu chi tiết: [prior art và heuristic](PRIOR_ART_AND_HEURISTICS.md), [geometry review](GEOMETRY_REVIEW.md). Nguồn chính thức: [PRAF](https://arxiv.org/abs/2605.09902), [IAU-FOA](https://arxiv.org/abs/2610.06977), [MPCAttack](https://arxiv.org/abs/2603.04846), [IsoCLIP](https://arxiv.org/abs/2603.19862). IsoCLIP hỗ trợ đặt câu hỏi về metric intra-modal, không chứng minh whitening sẽ giúp attack.

## 4. Phương án ưu tiên: image-only stable local geometry

Tên làm việc: **SLCG — Stable Local Contrast Geometry**. Đây là candidate phối hợp ba cơ chế; từng phép toán có prior art và phải có control tương đương để chứng minh giá trị thêm.

### 4.1 Dùng visual feature trước joint projection cho local branch

Giữ global feature/fusion của Exp1. Với local branch, lấy patch feature từ vision encoder sau final visual LayerNorm, **trước visual projection vào CLIP joint space**, rồi L2 normalize. Không lấy projected text feature, không ép dimension của các model giống nhau. Tính local loss trong từng model rồi trung bình scalar.

Đây là hypothesis: visual-space local structure có thể giữ thông tin mà joint projection không tối ưu cho image–image matching. Không gọi pre-projection là isotropic hoặc tốt hơn trước khi đo. Ablation bắt buộc: cùng descriptor/correspondence, chỉ thay pre-projection so với projected patches.

### 4.2 Xây target prototypes ổn định trên clean views

Trên clean target, tạo các crop hình học lớn đã khóa seed, giữ bản target full làm tham chiếu. Encode patch một lần ở giai đoạn chuẩn bị. Tạo K visual prototypes; giữ cụm/prototype có correspondence ổn định qua các clean target views. Nếu sử dụng crop-coordinate pullback, tọa độ chỉ dùng để kiểm tra cùng vùng **trong chính target**, không ép source có cùng bố cục với target.

Lưu mean prototype và độ phân tán qua views. K, số clean views và tolerance phải được khóa trên calibration ảnh độc lập; chưa có con số tối ưu được xác nhận. Prototype không ổn định bị bỏ khỏi local teacher. Không dùng ADV confidence để tự tắt vùng khó.

Bản đầu chỉ dùng một layer cuối, không thêm nhiều layer hoặc học layer selection. Như vậy có thể tách tác dụng của local metric khỏi depth ensemble. Teacher ổn định chỉ là representation ổn định, không phải nhãn semantic đúng.

### 4.3 Đo sự khác nhau giữa các prototype thay vì cộng common direction

Gọi T là ma trận K target prototypes đã chuẩn hóa, mỗi hàng là t_j. Đặt:

\[
\mu_T=K^{-1}\sum_jt_j,\quad E_j=t_j-\mu_T,\quad r(p)=pE^\top.
\]

r là profile quan hệ image–image giữa patch và các prototype đã center theo tập target. Phép trừ này center các hàng prototype; **không có nghĩa đã triệt tiêu hướng vector mean**, vì E nhân mean target nói chung không bằng 0. Không chia cho eigenvalue nhỏ, không whitening covariance từ 20 ảnh và không khẳng định đã sửa anisotropy.

Với clean source patch s_i được encode dưới **đúng photo/crop đang dùng cho ADV**, xác định assignment W_ij từ clean source tới target prototypes. Correspondence phải có margin/độ ổn định qua clean views; không liên tục tái chọn top-K theo ADV để local loss chỉ đuổi theo những patch đã dễ khớp.

Teacher profile:

\[
q_i=\sum_jW_{ij}t_j,\qquad r_i^*=q_iE^\top,\qquad
L_{loc}=\frac{\sum_i\omega_i\,\operatorname{Huber}(p_i^{adv}E^\top-r_i^*)}{\max(1,\sum_i\omega_i)K}.
\]

W, omega, E và teacher đều detach. W/omega lấy từ clean image geometry, không có câu text hoặc concept. Omega biểu thị correspondence reliability đo được, không phải objectness hoặc semantic label. Empty reliability mask cho local gradient bằng 0 và trở về control.

**Rủi ro quan trọng:** W gần uniform làm q gần mean target, khiến các teacher query trở nên giống nhau. Profile không mặc định bằng 0, nhưng local supervision có thể mất khả năng phân biệt. Assignment chỉ chọn phần source đã giống target có thể bỏ mất chi tiết khó. Vì vậy phải log entropy, margin, số prototype được bao phủ và độ phân tán profile; thêm uniform-W và shuffled-W controls. Nếu teacher bị collapse, bác bỏ cấu hình, không coi local loss thấp là thành công.

### 4.4 Bản chất metric, không đổi tên thành phép toán mới

Trong trường hợp dùng bình phương thay Huber:

\[
\tfrac12\|r(p)-r(q)\|^2
=\tfrac12(p-q)E^\top E(p-q)^\top.
\]

Nó là image alignment trong một positive-semidefinite metric phụ thuộc local target geometry. Với Huber, gradient theo p là E^T nhân vector residual đã clip theo Huber, theo convention vector cột. Sau normalization và encoder Jacobian, gradient được pullback về ROI gốc.

Metric có rank tối đa K−1, nên sai khác trong nullspace không bị local term phạt. Đây là đánh đổi chọn subspace, không phải metric đầy đủ hoặc phép chữa anisotropy đã chứng minh. Cần control dùng cùng W, q và omega với Euclidean squared/Huber distance trong feature space; cosine tới q còn thay đổi normalization của barycenter, nên không thể là control duy nhất.

Điểm khác cosine scalar là không coi mọi hướng feature như nhau. Điểm chưa chứng minh là metric này chọn đúng semantic directions cho VLM chưa thấy. Centering/Gram/relational distillation không mới; candidate contribution phải nằm ở clean-view stable teacher, source-conditioned reliable correspondence và lợi ích transfer được xác nhận.

Không thêm loss “source-relative squared displacement” rồi gọi là mới: ||(a−s)−(t−s)||² bằng ||a−t||². Cũng không normalize(a−s) ở initialization a=s; phép đó không xác định và dễ khuếch đại noise. Direction t−s là source-target contrastive direction quen thuộc, không tự sửa anisotropy.

## 5. Global, local và OSRT tác động pixel như thế nào?

\[
L=G_{E1}+O_{E1}+\lambda L_{loc},\quad \beta=1.
\]

G/O giữ nguyên reference/reduction/controller để chỉ kiểm tra local branch. Delta vẫn toàn ảnh; mỗi view đi qua photo, crop và resize. Autograd tự đưa gradient local về ROI gốc. Không phóng một crop gradient lên toàn ảnh; không bỏ ADV crop.

Conflict có thể xảy ra giữa cả ba nhánh. Log gG·gL, gO·gL, component norm, sign-change và actual projected movement. Raw dot âm không đủ để cắt gradient. Với các bước probe, freeze crop/photo/reference/weights rồi đánh giá finite change của từng loss tại candidate step.

Bản đầu dùng lambda cố định sau calibration hoặc chạy một grid nhỏ đã định trước như exploratory ablation. Không thêm PCGrad/momentum/Adam ngay. Một controller dynamic nếu thử sau phải được báo riêng; norm ratio trước sign không giới hạn được số pixel đổi hướng sau sign/clamp.

Projection E16 chạy thành một arm riêng. Mục tiêu projection là loại latent image không hợp lệ, không buộc tất cả pixel đạt epsilon. Không tối ưu saturation hoặc độ phủ biên như surrogate cho semantic.

## 6. Crop và augment: ưu tiên reference consistency

Giữ 5 photo gradient views và crop gốc ở nhánh đầu. Local clean-source reference nhận đúng transform của ADV để residual/local correspondence không bị nhiễu bởi khác geometry. Target prototype bank lấy từ nhiều clean target views để giảm dependence vào một target crop bất thường; global target crop vẫn giữ nguyên control.

Hai thay đổi đó làm tăng compute. Phải đếm clean-source forwards, target preparation, extra backward và peak memory; không gọi cùng 5 view là cùng chi phí. Báo equal-step lẫn equal-walltime/forward-backward budget.

Không dùng small crop hoặc resolution 56/112 trong prototype đầu. Không ghép crop vị trí Exp15 và mild photo Exp18 khi chưa có gain. Nếu teacher-bank ổn định không tốt hơn single target teacher trong đối chứng tương ứng thì bỏ thành phần đó.

## 7. Ablation tối thiểu: mỗi run trả lời một câu hỏi

| Arm | Thay đổi | Ý nghĩa |
|---|---|---|
| E1, E16 | Artifact control hiện có | Mốc ASR và projection/AvgSim |
| A | Local cosine với cùng T/W/omega | Control teacher/correspondence, chưa đổi metric |
| A2 | Local Euclidean squared/Huber với cùng W/q/omega | Đối chứng metric chính xác hơn, giữ nguyên normalization/reduction |
| B | A nhưng local pre-projection thay projected patches | Kiểm tra joint-projector bottleneck |
| C | B nhưng centered local metric r(p) | Kiểm tra metric, không lẫn teacher/layer |
| D | C với teacher single-view thay stable bank | Kiểm tra target-view stability |
| E | C với current-ADV assignment thay clean assignment | Kiểm tra chasing/assignment drift |
| F | C với E16 projection | Kiểm tra tương tác pixel-domain |
| Negative controls | Uniform/shuffled W; lambda = 0 | Phát hiện collapse hoặc gain không phụ thuộc correspondence |

Tên experiment tiếp theo nên khóa sau khi duyệt protocol; không tái dùng Exp21 cho CCEM đã bị bỏ. Không chạy tất cả các nhánh trên 20 cặp rồi coi nhánh có kết quả tốt nhất là kết quả kiểm thử độc lập. Tách development/calibration và confirmation pairs/seeds chưa dùng.

## 8. Diagnostic bắt buộc trước production

1. Clean source–target image cosine cùng matched/mismatched images; raw và unit spectrum/effective rank trên calibration độc lập; không dùng chỉ 20 cặp để fit inverse covariance.
2. So projected/pre-projection visual features về phân biệt các ảnh khác nội dung, không chỉ làm mean cosine giảm.
3. Prototype view variance, assignment stability/entropy/coverage, profile rank và gradient mass. Loại teacher bị collapse hoặc không có reliable correspondence.
4. Lambda = 0 parity và empty-mask fallback chính xác với control.
5. MoLab-only GPU smoke, finite G/O/local gradients, pixel bounds, ROI pullback, disk checkpoint readback. Không có model-backed run local.

Mọi tiêu chí số phải ghi thành protocol trước pilot. Những log cũ có ích để chọn vấn đề, không đủ để tự đặt tolerance tối ưu cho descriptor chưa tồn tại.

## 9. Tiêu chí thành công và giới hạn novelty

Tiêu chí chính: đồng thời tăng AvgSim và ASR ≥0,5 so với baseline; báo cáo riêng phần so sánh với Exp1. Tại n20, muốn hơn Exp1 ở mức ASR 59/60 cần đạt 60/60, vì vậy phải có tập xác nhận độc lập. Báo cáo các trường hợp giảm điểm theo từng mô hình, bootstrap theo image ID, ASR≥0,3/0,7 và chi phí tính toán. Mỗi VLM sinh caption của ảnh đích sạch để làm tham chiếu riêng; bộ chấm điểm là gpt-4o-mini. Caption bank không lấy từ mô hình đánh giá; surrogate dùng để tối ưu phải tách biệt với encoder dùng để đo held-out.

Đây là candidate nâng cấp local image geometry, không phải bảo đảm cao hơn baseline. Nếu C không hơn A/B hoặc giống uniform/shuffled controls, không có bằng chứng đóng góp centered metric/correspondence. Nếu cải thiện chỉ xuất hiện trên mô hình đã dùng để tối ưu hoặc một seed, không tuyên bố khả năng chuyển giao. Nếu metric tương đương với local barycenter matching đã có, phải mô tả đúng và bỏ tuyên bố tính mới tương ứng.
