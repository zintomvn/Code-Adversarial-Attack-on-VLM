# Cải tiến transfer sau Exp22: bảo toàn tiến bộ của global/OSRT

Ngày 04/12/2026. Đây là thiết kế nghiên cứu, chưa sửa attack và chưa chạy model mới. Mục tiêu là tăng đồng thời AvgSim và ASR ≥ 0,5 so với Local OT baseline, đồng thời so với Exp1 trên cùng endpoint 300 bước. Thành công cần xác nhận tiếp trên cặp ảnh chưa dùng để phát triển phương pháp.

## 1. Bằng chứng mới làm thay đổi quyết định

[Audit toàn bộ Exp22](EXP22_AUDIT.md), [CSV từng mẫu](per_pair_metrics.csv) và [script tái tạo](analyze_exp22.py) bổ sung dữ liệu mà thiết kế trước chưa có. Đã đọc đủ 6.000 bước, không ngoại suy một mẫu thành cả experiment.

- Exp22A2: AvgSim 0,7167 và ASR ≥ 0,5 bằng 55/60. Baseline: 0,7300 và 56/60. Exp1: 0,7383 và 59/60. Qwen tăng, InternVL/GPT giảm; không có cải thiện transfer đồng đều.
- Local hoạt động rõ: tỷ lệ norm local/base ở 50 bước cuối khoảng 0,716; loại local làm khoảng 8,26% thành phần actual update thay đổi. Đây không phải một loss không có tác dụng.
- Trên 120 current-panel probes, dùng cùng trạng thái/crop/photo/reference/weights: thêm local giảm local loss hơn bước base ở cả 120 probe, nhưng G kém bước base ở 84 probe và O kém ở 115 probe. Mean chênh lệch lần lượt là +0,001505 và +0,003314, trong khi local được thêm −0,005346.
- G vẫn giảm so với trạng thái trước bước ở cả 120 probe; O thực sự tăng so với trước bước chỉ 3/120. Vì vậy vấn đề mới là **tiến bộ G/O bị giảm so với bước Exp1**, không phải toàn bộ optimizer thường xuyên đi lên loss.

Các probe lấy mẫu tại sáu bước mỗi pair, không phải finite counterfactual ở mọi bước. Chênh lệch caption chưa chứng minh trade-off này là nguyên nhân của transfer kém. Tuy nhiên, đây là premise có dữ liệu để kiểm tra tốt hơn việc chỉ nhìn cosine gradient âm.

## 2. Local Euclidean hiện tại thực sự tối ưu gì?

Với patch ADV p đã normalize, teacher q = W T detach:

`L = 0.5 ||p − q||² = 0.5 (1 + ||q||²) − pᵀq`.

Do q cố định trong backward và ||p|| = 1, gradient qua encoder đúng bằng gradient của `−pᵀq = −Σ_j W_j pᵀt_j`. Vậy nhánh Euclidean này là weighted cosine attraction tới barycenter, chưa bổ sung ràng buộc cấu trúc/quan hệ patch. Norm q điều chỉnh độ mạnh hướng dẫn giữa các patch. Không normalize lại q là một lựa chọn có ý nghĩa về scale.

Entropy W trung bình khoảng 2,131, so với log(10) = 2,303; q có norm khoảng 0,848. Teacher khá mềm, nhưng những số này không chứng minh collapse hoặc anisotropy population. Cũng chưa đủ kết luận correspondence chỉ bắt background. Cần đo target coverage và kiểm tra thay correspondence riêng trước khi kết luận.

Exp22 còn có phép đo clean image source–target cosine tại delta = 0: mean 0,45127, range 0,22094–0,66277 trên 20 pair × 3 surrogate. Không có random-gallery distribution hay population covariance để kết luận mức này cao bất thường hoặc do anisotropy. Đây là dữ liệu mới, không nhầm với fused D sau bước đầu.

## 3. Exp23: giới hạn phần local lấy mất tiến bộ của G/O

**Giả thuyết:** local có thể hữu ích ở một số bước, nhưng coefficient cố định cho phép nó lấy quá nhiều tiến bộ từ G/O. Điều chỉnh local theo finite-step budget có thể giữ lợi ích local với ít regression hơn. Đây là giả thuyết, chưa phải method đã tăng ASR.

Giữ nguyên Exp1: G, O, beta 1 không decay, source/target crop, năm photometric gradient views, surrogate controller, alpha 1, epsilon 16, projection và caption bank. Không thêm text grounding. Giữ representation, teacher, W/mask và local objective của A2 để chỉ đổi cách sử dụng gradient.

Cho `gB = gG + gO`, `gL = grad L`; lập các candidate:

`delta_lambda = clip(delta − sign(gB + lambda gL), −16, 16)`, với `lambda ∈ {0, 0.25, 0.5, 1}`.

`delta_0` là bước Exp1 tại chính trạng thái hiện tại, không phải perturbation của một trajectory Exp1 chạy riêng. Dùng cùng current panel và weights detach để tính G/O/L cho từng candidate; không cập nhật lịch sử controller trong probes.

Đặt ngân sách mất tiến bộ cho `j ∈ {G,O}`:

`B_j = 0.05 max(0, j(delta) − j(delta_0))`.

Candidate hợp lệ khi:

`j(delta_lambda) − j(delta_0) ≤ B_j + tolerance_j` cho cả G và O,

và `L(delta_lambda) < L(delta_0) − tolerance_L`.

Chọn candidate hợp lệ giảm L nhiều nhất; tie chọn lambda nhỏ hơn. Nếu không có candidate hợp lệ, dùng bước base. Tolerance số học phải khóa sau kiểm tra độ lặp lại float32, không chọn theo judge. Hệ số ngân sách 5% là engineering default được đề xuất, chưa được calibration. Phải khóa nó trước pilot, báo sensitivity ở nghiên cứu sau; không gọi là hằng số tối ưu.

Ý nghĩa: khi base đang giảm G, local chỉ được lấy tối đa 5% mức giảm đó. Khi base không giảm O, local không được làm O kém hơn base ngoài tolerance. Đây không bảo đảm O giảm tuyệt đối. Không có bảo đảm transfer hoặc convergence toàn cục.

Gate này kiểm tra aggregate G/O nên có thể che regression ở một surrogate. Phải ghi finite deltas riêng từng model để chẩn đoán, nhưng không tự thêm per-model gate trong cùng arm đầu tiên: đó là một biến thể khác cần khai báo. Encoder held-out và VLM đánh giá chỉ đo endpoint, không điều khiển acceptance.

**Điểm kiểm tra quan trọng:** ngưỡng quá chặt có thể khiến lambda = 0 gần như mọi bước. Khi đó cơ chế chỉ trở về Exp1, không được tuyên bố là local alignment mới hiệu quả. Pilot phải báo acceptance theo lambda, actual update khác base, local gain và G/O opportunity cost, thay vì chỉ norm gradient.

Không khởi động lại PCGrad/QP từ Exp8. Exp8 kiểm tra raw G/O conflict và không đạt premise; Exp23 kiểm tra incremental opportunity cost của một local branch mới đã đo finite. Finite acceptance/backtracking là kỹ thuật quen thuộc, chưa có căn cứ tuyên bố novelty cho riêng cơ chế này.

## 4. Exp24: tách representation khỏi correspondence

**Giả thuyết riêng:** final visual projection có thể không phải representation local phù hợp nhất cho transfer. Đây là vấn đề chưa được kiểm chứng trong Exp22, không được lấy modality gap làm bằng chứng thay thế.

So projected final patch với final patch trước visual projection, sau cùng post-LayerNorm và L2 normalize. Không thêm nhiều layer cùng lúc. Giữ projected-space K-means labels, W và mask của control; tạo prototype trước projection bằng mean các patch target thuộc đúng cluster labels đó, rồi normalize. Vì vậy correspondence và coverage không được tái chọn bằng feature mới.

Local mới vẫn là attraction, không gọi nó thành structural loss. Trước chạy dài cần đo local/base gradient strength để diễn giải scale. Nếu dùng cân bằng norm, phải dùng cùng rule cho cả projected control và pre-projection arm, hệ số khóa trên calibration pairs độc lập; không cân bằng duy nhất arm mới hoặc chọn theo điểm n20. Nếu chưa có calibration, ghi rõ strength confound và chỉ coi là diagnostic.

Exp24 không đổi G/O, không bỏ ADV crop, không whitening bằng 20 target, không dùng held-out encoder để chọn update. Pre-projection có thể tốt hơn hoặc kém hơn; PRAF đã dùng intermediate features, nên đây là ablation cần thiết chứ chưa phải novelty.

## 5. Những hướng chưa nên đưa vào main method

| Hướng | Quyết định và lý do |
|---|---|
| Tăng lambda profile cho đủ mạnh | Chỉ thành arm scale-matched riêng; profile chưa có production score, không coi đã thất bại về geometry |
| Xóa crop hoặc tăng số augment | Không có bằng chứng giải quyết đúng trade-off mới; E15 phủ rộng hơn vẫn không thắng tổng thể |
| Whitening/chọn vài embedding dimensions | Chưa có population covariance trên calibration bank độc lập |
| Tự đổi sang all-image-only fusion | Thêm một can thiệp khác; không dùng nó để giải thích riêng local loss |
| Momentum/flatness/neighborhood jitter | Có prior art, thêm compute; cần đo instability thực tế trước khi ưu tiên |
| Local text/concept/confuser | Ngoài hướng người dùng đã chọn |

## 6. Kế hoạch kiểm chứng và tiêu chí quyết định

1. CPU synthetic: parity lambda 0; finite gate lấy base làm reference; đúng dấu minimization; detach teacher; mask rỗng; tie/fallback; giữ bounds; probe không đổi controller. Không chạy pretrained local.
2. MoLab pilot: giữ pairs 0 và 1 cho kiểm tra triển khai; dùng 30 bước để có gate hoạt động qua nhiều trạng thái. Không chọn hyperparameter theo caption hai mẫu. Lưu candidate losses, acceptance, step movement và chi phí thực tế. Dùng probe candidate nguyên panel để xác nhận trước khi áp dụng; không mô tả một first-order shortlist là bảo đảm finite.
3. Chỉ chạy Exp23 n20 nếu finite/numeric/identity/checkpoint đúng và method không thoái hóa thành base ở gần như mọi bước. Khóa cụ thể materiality threshold trước pilot; 1% actual update change như Exp22 có thể dùng cho gate triển khai, không phải gate lợi ích.
4. Chấm final-step 300 trên ba VLM cũ; mỗi VLM dùng caption clean target của chính nó, judge gpt-4o-mini. Reuse đúng reference/baseline. Báo cả regression theo pair/model, AvgSim, ASR ≥ 0,3/0,5/0,7 và paired cluster bootstrap.
5. Exp24 chỉ chạy sau khi chốt representation/scale control và kiểm tra không trùng experiment cũ. Không gộp cả representation, gate, crop, projection và augmentation trong một arm đầu tiên.
6. Nếu có gain, xác nhận trên pairs chưa tham gia phát triển. Việc thử nhiều method trên cùng n20 không tạo tập test độc lập.

Exp23 có cùng năm gradient views nhưng cần thêm forward probes cho base và các candidate, nên không cùng compute với Exp1. Có thể thêm tối đa 60 surrogate-image encodes/bước nếu đánh giá bốn candidate trên năm views và ba models; reuse trước/before forward chỉ khi graph/reference hoàn toàn giống. Phải đo GPU-hours và so cả ngân sách compute, không hứa runtime như Exp22.

## 7. Đối chiếu literature

Xem [prior-art review](PRIOR_ART_AND_REVIEW.md). [CWA](https://arxiv.org/abs/2303.09105) nghiên cứu common weakness qua ensemble/flatness; [variance tuning](https://arxiv.org/abs/2103.15571) dùng gradient lân cận; [FTM](https://openaccess.thecvf.com/content/CVPR2025/papers/Liang_Improving_Transferable_Targeted_Attacks_with_Feature_Tuning_Mixup_CVPR_2025_paper.pdf) can thiệp feature-level perturbations. Chúng hỗ trợ việc nghiên cứu transfer ngoài scalar cosine, nhưng kết quả ở nhiệm vụ khác không chứng minh hiệu quả cho benchmark caption hiện tại.

Phần có thể phát triển thành đóng góp là xác định và kiểm chứng **local alignment opportunity cost dưới bước sign/projected thực tế**, rồi phân bổ local theo nó. Không khẳng định novelty chỉ bằng ghép gate với patch loss; cần so đầy đủ prior art và ablation. Hướng được ưu tiên hiện tại là Exp23; Exp24 là kiểm tra embedding tách biệt, chưa phải một winner đã biết.
