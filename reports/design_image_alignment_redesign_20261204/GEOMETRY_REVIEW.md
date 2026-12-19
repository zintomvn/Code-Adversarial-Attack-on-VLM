# Kiểm tra hình học cho local alignment chỉ dùng ảnh

Ngày 04-12-2026. Nghiên cứu trên tài liệu và artifact đã lưu; không triển khai optimizer, chạy encoder hoặc tải weights.

**Mục tiêu:** tăng đồng thời ASR và AvgSim so với baseline OSRT + Local OT và Exp1. Nhánh local mới không dùng concept/confuser/text grounding. G/O, fusion và controller đã có của Exp1 được giữ nguyên trong phép đối chứng đầu tiên. Điều này nghĩa là **local loss chỉ dùng ảnh**, không phải toàn pipeline đã bỏ text. Protocol benchmark vẫn dùng caption clean target của chính VLM được đánh giá; caption bank độc lập và held-out encoder không tham gia tối ưu.

## 1. Bằng chứng hiện có nói gì về anisotropy?

Các báo cáo run E11/E12/E12C ghi nhận endpoint image-target cosine lần lượt 0.86641/0.88548/0.88153, còn cosine adv với source là 0.43186/0.42317/0.41754. Đây là scalar của ảnh đã tối ưu, không phải random-pair image similarity trên một quần thể. Chúng không xác định eigen-spectrum hoặc vài chiều chi phối. [E11](../per_experiment_diagnostics_20261204/E11.md), [E12](../per_experiment_diagnostics_20261204/E12.md), [E12C](../per_experiment_diagnostics_20261204/E12C.md).

Đã kiểm tra thêm EDA cũ tại `outputs/analysis/embedding-text/GT_EDA_Report_Lite/REPORT.md` và các CSV của `gt_eda_embedding/gt_eda_embedding/tables`. EDA đó có 100 ảnh, 1.000 caption và 0 cặp source–target được xác minh; `verified_pair_geometry.csv` chỉ có header. Effective rank 6.59–6.74 có trần 9 là thống kê **biến thiên 10 caption cùng ảnh**, không phải rank của vision embedding. Không được chuyển số này thành bằng chứng “image embedding chỉ có vài chiều”. EDA cũng ghi raw embedding NPZ không có trong ZIP. Đây là phạm vi đã kiểm tra, không phải khẳng định mọi artifact trong toàn bộ workspace đều không chứa geometry khác.

Ba câu hỏi khác nhau phải tách biệt: mean image vector có norm lớn/random cosine dương; centered image covariance có phổ tập trung; image/text có centroid khác nhau. Chúng lần lượt liên quan common direction, anisotropy và modality gap, không đồng nghĩa. Nếu người dùng đang nói tới một phép đo vision khác đã có, cần ghim đúng artifact đó trước khi tuyên bố đã xác minh trên các run OSRT.

## 2. Hướng target–source: đại số chính xác

Với feature ảnh unit `a`, `s`, `t`, đặt `rho=sᵀt` và `d=(t−s)/sqrt(2−2rho)`. Các reference được detach, cùng model, cùng preprocessing được khai báo.

`L_direction=−aᵀd=(aᵀs−aᵀt)/sqrt(2−2rho)`.

Đây chính xác là attraction target trừ attraction source có hệ số chuẩn hóa theo cặp. Nó không tự tạo một semantic metric mới và không chứng minh đã loại anisotropy. Với `a=z/||z||`:

`∇delta L_direction=−J_zᵀ(I−aaᵀ)(t−s)/[||z|| sqrt(2−2rho)]`.

Nếu `rho` gần 1, mẫu số nhỏ, sai số reference và sai số số học được khuếch đại. Nếu `t=s`, hướng không được định nghĩa. Cần log norm reference difference, dùng phép tính FP32 tối thiểu và fallback đã định trước; không normalize một residual cực nhỏ rồi gọi nó là semantic direction đáng tin.

Nếu feature thô thật sự có dạng `z=mu+u`, hiệu **feature thô** `z_t−z_s` triệt tiêu đúng common offset `mu` khi offset giống nhau. Hiệu của hai unit feature không có tính triệt tiêu chính xác đó vì hai hệ số norm khác nhau. Một source ảnh cụ thể cũng không phải ước lượng nhất quán của population mean. Vì vậy “source-relative” là một phép tương phản theo cặp, không phải whitening hoặc chứng minh sửa common-mode toàn quần thể.

Directional CLIP objectives có prior art trong image editing/domain adaptation; khác nhiệm vụ không đủ để tuyên bố phép trừ và cosine direction là mới. [StyleGAN-NADA](https://arxiv.org/abs/2108.00946).

## 3. Cẩn thận với displacement embedding

Đặt `u=a−s`, `v=t−s`. Loss `1−cos(u,v)` không xác định khi khởi tạo `a=s`. Epsilon normalization có thể tạo gradient tỷ lệ nghịch epsilon; gate bằng zero có thể làm term đứng yên. G/O có thể đẩy khỏi điểm đó nhưng đây là tương tác cần đo, không phải nghiệm cho singularity.

Loss bình phương với displacement đầy đủ không khác attraction cũ:

`0.5 ||(a−s)−(t−s)||² = 0.5 ||a−t||² = 1−aᵀt`.

Nếu dùng hệ số `kappa`, nó trở thành `0.5||a−[(1−kappa)s+kappa t]||²`; đó là một target affine đã thay đổi. Cosine displacement chỉ ràng buộc góc, không ràng buộc độ dài hoặc việc tới đúng target. Không mô tả những biến thể này thành “sửa geometry” nếu chưa có một metric và counterexample cụ thể.

Clean-source reference phải qua **đúng crop/photo** dùng cho adv nếu muốn diễn giải `a−s` là tác động perturbation. Lấy adv crop trừ clean full-image embedding trộn tác động crop với tác động nhiễu.

## 4. Centered Gram/CKA: loại bỏ mean nhưng có điểm mù lớn

Với patch matrix `P` có N hàng, `H=I−11ᵀ/N`, `X=HP`, `K=XXᵀ`. Một mục tiêu là:

`L_CKA=1−<K_adv,K_target>F/(||K_adv||F ||K_target||F)`.

Centering loại đúng thành phần feature giống nhau ở mọi patch **trong crop đó**; không đồng nghĩa loại eigen-directions của population covariance. Định nghĩa CKA và đo similarity biểu diễn đã có trong [Kornblith et al., ICML 2019](https://proceedings.mlr.press/v97/kornblith19a.html). Matching relational distances/angles đã có trong [RKD, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html).

Các phản ví dụ quan trọng:

- So sánh trực tiếp hai Gram matrix vẫn cần correspondence của các **hàng patch**. Nó không so raw patch cùng index, nhưng vẫn áp một cấu trúc tương đối theo index. Source/target crop độc lập không có bảo đảm cùng bố cục.
- Với ma trận trực giao Q, `XQ(XQ)ᵀ=XXᵀ`. Gram có thể giống hoàn toàn dù semantic directions khác. Global G/O giúp neo feature nhưng không khiến local Gram tự đủ.
- Hoán vị patch chỉ đổi `K` thành `Pi K Piᵀ`; matching spectrum sẽ bỏ nhạy cảm hoán vị nhưng mất danh tính vị trí. Cùng spectrum không xác định cùng object/scene.
- Khi patch gần bằng nhau, centered K gần zero. Chuẩn hóa có thể bất ổn; epsilon có thể làm mất gradient hoặc tạo nghiệm bất thường.
- Patch cuối ViT đã trộn toàn ảnh. Quan hệ giữa các token không mặc định là quan hệ object hay pixel.

Do đó CKA/Gram nên là diagnostic hoặc ablation có bố cục được kiểm soát, chưa có lý do để chọn làm local semantic core mặc định.

## 5. Phân bố patch không correspondence: lựa chọn rõ ràng hơn nhưng đã có prior art

Nếu không muốn OT hoặc patch index, có thể kiểm tra MMD trên tập patch trong cùng vision feature space:

`D_k(A,T)=N⁻²Σij k(a_i,a_j)+M⁻²Σij k(t_i,t_j)−2(NM)⁻¹Σij k(a_i,t_j)`.

Dùng RBF kernel PSD với bandwidth được khóa trên calibration độc lập. Đây là biased empirical squared MMD; không gọi nó là một loss mới. [Gretton et al., JMLR 2012](https://jmlr.org/papers/v13/gretton12a.html). Với linear kernel, biểu thức chỉ còn bình phương khoảng cách hai mean feature; khi đó không còn lợi ích phân bố cao hơn centroid.

RBF giữ nhạy cảm với phân bố trong feature coordinates chung và bất biến hoán vị patch, nhưng vẫn mất bố cục. Trong feature chiều cao, bandwidth quá nhỏ làm kernel cross-patch và gradient gần zero; quá lớn đưa loss về hành vi gần mean matching. Matching background và sao chép phân bố token chưa bảo đảm đúng semantic. Đây là các kiểm tra bắt buộc, không phải lý do mặc định thêm kernel phức tạp.

Loss tương đối `D_k(A,T)−D_k(A,S)` còn có một collapse đại số: các term self-similarity của A triệt tiêu, chỉ còn tuyến tính theo kernel mean embedding của A và một hằng số. Nó tăng target/source contrast, nhưng không còn giữ đầy đủ lực khớp target dispersion như một MMD đơn. Cần phân biệt hai mục tiêu này khi thiết kế.

## 6. IsoCLIP không phải whitening mặc định

IsoCLIP phân rã inter-modal operator `Psi=WiᵀWt=U Sigma Vᵀ`, rồi giữ một middle band qua `Wi_hat=Wi U_mid U_midᵀ` và tương tự cho text bằng V. Đây không phải inverse covariance whitening. Band được validation theo model/nhiệm vụ; không có quy tắc cắt 50 chiều áp chung. Paper kiểm tra intra-modal retrieval và báo inter-modal degradation ở Appendix H. Không thay projection của G/O fusion bằng một image-only metric rồi mặc định text alignment được giữ. [IsoCLIP](https://arxiv.org/html/2603.19862v2).

Nếu làm nhánh phụ image-only, phải giữ projection G/O nguyên bản và xem metric mới như một ablation riêng. Chứng cứ retrieval trong paper không bảo đảm gradient tối ưu ảnh dưới budget nhỏ sẽ transfer tốt hơn.

## 7. Va chạm prior art trong repo và khuyến nghị

| Phương pháp | Điều đã có | Giới hạn tuyên bố của nhánh mới |
|---|---|---|
| PRAF | Local same-position top-ratio patch loss, intermediate layers và target resolution | Direct/relational grid matching vẫn cần giải thích correspondence; không gọi patch alignment nhiều lớp là mới |
| IAU-FOA | Clustered patch features, confidence-adaptive UOT | Đổi OT thành một distance trên tập feature chưa tự tạo đóng góp mới |
| O-Attack | Anchors nhiều lớp, target/source semantic scores, consensus | Source contrast và consistency có prior art |
| MPCAttack | Image/text fusion và cộng tác nhiều paradigm | Feature fusion hoặc contrastive target/source không đủ mới |
| RKD/CKA/MMD | Relations, centered kernels và distribution discrepancy | Các primitive toán học không mới; đóng góp phải là cơ chế và bằng chứng riêng của attack |

**Ưu tiên nghiên cứu:** trước hết xác nhận đúng metric vision đang mất khả năng phân biệt clean target/source/negative, thay vì chọn normalization từ cosine cao của adv. So pre-projection, original projected, source-relative và metric image-only đã calibration trên cùng ảnh sạch độc lập; đo separation, rank limits và crop stability. Chỉ sau đó chọn một local term và giữ mọi thành phần khác cố định. Không chọn metric hoặc hyperparameter bằng encoder held-out/judge.

Một loss cần có cả điểm khác biệt toán học lẫn failure mode mà nó thực sự sửa. Target-minus-source có thể làm control dễ hiểu; Gram/CKA có thể làm diagnostic cấu trúc; MMD phi tuyến có thể làm control phân bố không OT. Hiện chưa có bằng chứng để coi phương án nào là fix anisotropy, phương pháp mới toàn cục, hoặc chắc chắn tăng ASR/AvgSim.

## 8. Review candidate: metric từ prototype target đã center

Đề xuất mới từ agent chính dùng K prototype ảnh target, hàng của `T`; `E=T−1 mean(T)`. Với patch adv `p`, signature là `p Eᵀ`. Ma trận W chọn target prototype từ **clean source** theo độ ổn định qua view, được detach; `q=W T` và teacher signature `q Eᵀ`. Local term dùng Huber từng tọa độ signature, không dùng text hay transport plan. Đây là candidate nghiên cứu chưa chạy.

Với Huber, gradient theo p là `Eᵀ psi(E(p−q))` theo quy ước vector cột. Với loss bình phương, nó chính xác là `0.5(p−q)ᵀ EᵀE (p−q)`. Như vậy đây là metric bán xác định dương có rank tối đa `K−1`; không phải inverse whitening. Các sai khác nằm trong nullspace của E không bị phạt. G/O có thể cung cấp ràng buộc khác, nhưng không xóa điểm mù của local term về mặt toán học.

**Sửa một diễn giải quan trọng:** prototype centering triệt tiêu một offset giống hệt được cộng vào tất cả prototype. Nó không nói chung loại **hướng** `mean(T)` khỏi metric: `E mean(T)` có thể khác zero. Chiếu trực giao hướng mean là một phép khác, phải được tách thành một factor nếu muốn thử. Không được gọi centering này là đã sửa anisotropy.

Các rủi ro cần đưa vào protocol:

- W đồng đều cho `q=mean(T)` và `q Eᵀ` có thể tạo một target signature yếu; không mặc định bằng zero vì `mean(T) Eᵀ` chưa chắc zero. Chỉ bằng zero dưới điều kiện bổ sung. Nếu center cả p/q trước signature thì đó là một định nghĩa khác.
- Clean-source nearest assignment có thể chọn background ổn định và khóa hẳn việc học target object mới. Stability không chứng minh correspondence đúng ngữ nghĩa; target prototype coverage và negative controls phải được ghi trước.
- Barycenter q thường không unit. So cosine tới `normalize(q)` không phải control có cùng target số học với matching signature của q. Cần control Euclidean/Huber có cùng W, q, mask và reduction; sau đó mới thêm cosine control như một biến thể khác.
- Lặp prototype hoặc đổi K làm đổi `EᵀE` và scale loss. Phải cố định K hoặc chuẩn hóa reduction, đo eigen-spectrum của metric cục bộ và tỷ trọng gradient; không gọi tăng norm là thêm semantic direction.
- Đưa patch về tọa độ canonical bằng inverse crop/ROI không đảo ngược ViT attention hoặc crop context. Patch feature encode từ crop khác có thể khác dù cùng vùng pixel; ổn định này phải được đo chứ không suy từ tọa độ.
- Clean source cần cùng photo/crop với adv để W có đúng diễn giải. Encode một lần full source rồi ROI-pool là một xấp xỉ khác, không đảm bảo tương đương encode source crop; cần báo extra forward cost nếu encode đúng từng view.

Candidate này khác direct same-index matching về cách gán correspondence, nhưng vẫn thuộc nhóm metric learning/relational distillation. Đóng góp khả dĩ nằm ở assignment chỉ từ clean views, kiểm tra ổn định và cách nó tương tác với OSRT; không nằm ở phép center hoặc quadratic Gram metric. Không có bằng chứng hiện tại rằng nó sẽ hơn local barycenter matching đơn giản.
