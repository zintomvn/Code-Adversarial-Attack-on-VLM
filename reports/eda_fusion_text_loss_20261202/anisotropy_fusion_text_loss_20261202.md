# Anisotropy, fusion và loss kéo ảnh adversarial về target text

Ngày: 02/12/2026. Trạng thái: nghiên cứu và protocol đề xuất; chưa đổi attack hoặc chạy model mới.

Mục tiêu: tăng Average Similarity của caption và ASR ≥ 0,5 so với Exp1 và baseline OSRT + Local OT trên cùng cặp FOA, đồng thời xác định text loss làm thay đổi gradient nào. Cosine CLIP chỉ là proxy. Mỗi VLM dùng caption clean target của chính nó làm reference; judge gpt-4o-mini. Caption bank tối ưu là LLaVA độc lập.

Skill tham khảo: Orchestra Research CLIP (`.agents/skills/clip/SKILL.md`). Đối chiếu code đã migrate trong `src/exp/`. Phân biệt suy luận toán học, bằng chứng literature và kết quả đo; không coi thiết kế bên dưới là phương pháp đã chứng minh hiệu quả.

## 1. Kết luận và bằng chứng hiện có

- Anisotropy là thuộc tính của một tập/phân phối vector, không thể kết luận từ một cặp image–text cosine thấp.
- Fusion hiện đã chứa text attraction. Thêm text loss với cùng caption/model/view chủ yếu đổi cân bằng image/text và cân bằng với OSRT, không cung cấp caption mới.
- Text gradient có thể đồng thuận hoặc xung đột với global/OSRT. Feature cosine không quyết định pixel-gradient cosine; pixel-gradient cosine cũng không đủ kết luận một bước sign + projection làm loss nào tăng.
- Thêm loss cho một ảnh không làm toàn bộ không gian frozen CLIP trở nên isotropic. Nó chỉ thay quỹ đạo ảnh trong không gian đã học.
- Exp3 đã chạy E1 + `mean_model(1-cos(full_adv, centroid_5_target_captions))`, hệ số 1. Không chạy lại cấu hình này dưới tên mới.

Kết quả lịch sử n20 trong `C:/Users/Mario/Documents/ResearchReports/osrt_exp3_6_20261201/exp3_6_results_check.json`: Exp3 mean Qwen 0,650, InternVL 0,665, GPT-5 0,730; pooled 0,6817. Exp1 trước đó pooled 0,7383; fixed baseline dùng trong nhóm Exp3–6 pooled 0,7300. Đây là bằng chứng loss bổ sung theo thiết kế Exp3 chưa cải thiện trung bình; chưa xác định được riêng nguyên nhân do 5 caption, full view, magnitude hoặc conflict. Các baseline/evaluation phải đối chiếu exact cache trước diễn giải chênh lệch lịch sử.

## 2. Literature và giới hạn chuyển giao

| Nguồn primary                                                                                       | Kết quả liên quan                                                                                                        | Điều không thể suy ra                                                                                    |
| --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| [Mind the Gap, NeurIPS 2022](https://arxiv.org/abs/2203.02053)                                      | CLIP image/text có vùng phân bố khác nhau; phân tích initialization và contrastive optimization                          | Cosine image–text phải đạt 1 hoặc đóng gap luôn cải thiện attack                                         |
| [It's Not a Modality Gap, 2024](https://arxiv.org/abs/2405.18570)                                   | Gap có thể phát sinh từ two-encoder contrastive loss ngay cả cùng modality; nghiên cứu alignment/uniformity khi training | Thêm uniformity vào optimizer của một ảnh sẽ sửa frozen encoder                                          |
| [The Double-Ellipsoid Geometry of CLIP, ICML 2025](https://proceedings.mlr.press/v267/levi25b.html) | Phân tích raw embeddings trên hai ellipsoid lệch gốc; conformity liên hệ hướng mean                                      | Hình học raw embedding giống hệt covariance sau unit-normalization, hoặc mọi common direction đều vô ích |
| [Alignment and Uniformity, ICML 2020](https://proceedings.mlr.press/v119/wang20k.html)              | Phân biệt positive-pair alignment và phân bố trên hypersphere                                                            | Chỉ tăng một matched cosine là đủ cải thiện downstream                                                   |
| [On Isotropy of Multimodal Embeddings, 2023](https://www.mdpi.com/2078-2489/14/7/392)               | Nghiên cứu anisotropy của multimodal embeddings và postprocessing whitening                                              | Whitening sẽ cải thiện transfer của attack này                                                           |
| [Gradient Surgery, NeurIPS 2020](https://arxiv.org/abs/2001.06782)                                  | Xử lý gradient interference bằng projection trong multi-task learning                                                    | Dot không âm bảo đảm đồng thuận sau sign, box projection và bước hữu hạn                                 |

Hai hiện tượng cần đo riêng:

1. **Anisotropy:** một số hướng/common mean chiếm ưu thế bên trong phân phối image hoặc text; unit normalization chỉ chuẩn hóa norm, không xóa hiện tượng này.
2. **Gap:** phân phối hai encoder lệch nhau. Low paired cosine có thể do gap, caption thiếu/sai, crop loại mất chủ thể, hoặc representation yếu; không tự phân biệt được các nguyên nhân.

Fusion `normalize(0.6 v + 0.4 t)` không căn chỉnh covariance hoặc xóa common direction. Nếu `v=mu_I+r_I`, `t=mu_T+r_T`, fusion chứa cả `0.6 mu_I+0.4 mu_T` và phần nội dung; normalization tiếp tục đổi tỷ lệ. Một cosine cao có thể phản ánh phần common lẫn nội dung, cần so matched với mismatched và retrieval margin.

## 3. Fusion hiện tại đã kéo về text như thế nào?

Xét một model và một view, tất cả vector sau đây là unit: `a` ảnh adv, `v` target image view, `t` caption target, `s` source fusion. Target detach:

$$
\rho=v^\top t,\quad c=\|0.6v+0.4t\|=\sqrt{0.52+0.48\rho},\quad y=(0.6v+0.4t)/c.
$$

$$
L_F=-a^\top y=\frac{0.6L_I+0.4L_T^-}{c},\quad L_I=-a^\top v,\quad L_T^-=-a^\top t.
$$

Vì reference không phụ thuộc delta, đẳng thức đúng cả gradient pixel. Thêm `lambda(1-a·t)` cho cùng reference/view:

$$
g_{F+T}=\frac{0.6}{c}g_I+\left(\frac{0.4}{c}+\lambda\right)g_T.
$$

Nếu thêm cùng detached model weights như global, đẳng thức áp dụng từng model/view rồi cộng. Nếu T dùng model mean không weight (như Exp3), nó còn thay cân bằng giữa các model. Nếu T dùng centroid khác hoặc full image trong khi G dùng crop, không còn là chỉ reweight cùng hai gradient.

Ví dụ toán học: rho=0, c≈0,7211. Hệ số attraction image/text ban đầu ≈0,832/0,555. Lambda=1 làm hệ số text ≈1,555 trong trường hợp cùng reduction. Vì vậy “hệ số 1” có thể là can thiệp lớn. Đây không phải dự báo magnitude pixel vì Jacobian khác nhau.

OSRT hiện dùng:

$$
o=\operatorname{normalize}(s-(s^\top y)y),\quad L_O=a^\top o,
$$

với zero fallback khi residual quá nhỏ. Nếu thay fusion reference y, cả attraction lẫn OSRT direction thay đổi. Thiết kế thêm T bên dưới giữ nguyên y/o và controller rewards để chỉ kiểm tra nhánh bổ sung.

## 4. Gradient mới có thể xung đột không?

Gọi `z(delta)` là projected image feature trước unit-normalization, `a=z/||z||`, `J=dz/d(delta)` đã bao gồm photo/crop/resize/clamp. Với `P_a=I-aa^T`:

$$
g_T=\nabla_\delta(1-a^\top t)=-\frac{1}{\|z\|}J^\top P_a t.
$$

Tương tự `g_I=-J^T P_a v/||z||`. Do đó:

$$
g_I^\top g_T=\frac{v^\top P_a JJ^\top P_a t}{\|z\|^2}.
$$

Metric do encoder/view Jacobian gây ra khác identity. Vì vậy `v·t>0` không bảo đảm `g_I·g_T>0`. Ngược lại `v·t` thấp không chứng minh pixel conflict. Ngay trong tangent feature space, dot là `v·t-(a·v)(a·t)`, có thể âm dù v·t dương.

Ví dụ 2D: a=(1,0), v=(cos30°,sin30°), t=(cos30°,-sin30°). v·t=0,5 nhưng hai tangent attraction đối nhau; tại a, attraction vào fusion và text có thể ngược hướng. Đây là phản ví dụ hình học, không phải số đo CLIP.

Đặt `g_B=g_G+g_O`, tổng mới `g=g_B+lambda g_T`. Với plain gradient descent, xấp xỉ thay đổi baseline:

$$
\Delta L_B\simeq-\alpha(\|g_B\|^2+\lambda g_B^\top g_T).
$$

Nếu dot âm đủ lớn, lambda có thể khiến baseline loss tăng; dot âm nhỏ chưa chắc gây hại tổng baseline. Với optimizer thực tế phải thay bằng:

$$
d=\operatorname{clip}(\delta-\alpha\operatorname{sign}(g),-16,16)-\delta,
\quad \Delta L_k\simeq g_k^\top d.
$$

`g_k·d>0` dự báo component k bị làm xấu trong bước đó; cần fixed-view finite difference để kiểm tra curvature/bước hữu hạn. Không lấy dot với raw total gradient thay phép đo này. Scale dương toàn bộ gradient không đổi sign; scale tương đối T so với G/O có thể đổi sign nhiều pixel nhỏ dù cosine tổng vẫn cao.

Các trường hợp cần phân biệt:

- T cùng chiều G/O: reinforcement, ít đổi sign nhưng có thể thay độ bền hướng qua các bước.
- T ngược G nhưng cùng O hoặc ngược lại: trade-off; phải log từng cặp và tổng B.
- T áp lên full image: cập nhật cả ngoài crop G/O, vừa thêm nội dung text vừa thêm coverage; cần control view để quy nguyên nhân.
- Photo saturation, image clamp hoặc delta ở bound: gradient/actual update có thể bằng 0. Bound fraction không đồng nghĩa blocked-outward fraction.
- Adv đi về text mean/generic concepts: raw text cosine tăng nhưng margin với caption không liên quan không tăng; chưa phải semantic success.

## 5. Đo anisotropy trước khi chọn cách sửa

Tất cả encode ở MoLab, frozen weights/checkpoints hiện có. Dùng clean calibration bank độc lập với FOA evaluation và không chọn theo judge. Mục tiêu ít nhất 2.048 cặp image–caption đa dạng nếu có, báo N và dimension d thực tế. Với chỉ 40 ảnh n20, covariance có rank ≤39: không ước lượng full inverse covariance đáng tin cậy. Không coi augment hoặc 5 caption cùng ảnh là mẫu độc lập.

Mỗi surrogate đo riêng, lưu raw projected features và unit features theo hai bảng riêng:

- Mean norm `||mu_I||`, `||mu_T||`; off-diagonal cosine trong từng modality; các nhóm nội dung để phân biệt concentration do dataset hẹp.
- Covariance spectrum, top-1/top-10 variance, effective rank `exp(-sum p_i log p_i)` với `p_i=eigen_i/sum eigen`. Báo ceiling rank theo N.
- Gap `||mu_I-mu_T||`; paired cosine so permutation/mismatch distribution; retrieval Recall@1 và margin paired minus hard-mismatch, với negative bank cố định.
- Conformity `cos(z,mu_modality)`; hubness kNN trên gallery độc lập. Ghi phép đo trên raw/unit rõ ràng.
- Trên đúng cặp FOA: target full và target crop riêng; `rho`, c; cosine adv–target image, adv–target text, adv–source và matched-vs-negative margin.

Centroid 5 caption: đo intra-bank cosine/dispersion, cosine từng caption với target và cosine centroid với text mean. Nếu câu đều chung chung, centroid có thể giữ generic semantics; đây là giả thuyết cần đo, không là kết luận.

## 6. Protocol tối thiểu, tránh lặp Exp3

Đóng băng Exp1 `src/exp/exp1_osrt_no_ot/attack.py`: cùng inputs, singleton caption bank, surrogate revisions, crop seeds, 5 photometric views, alpha=1, epsilon=16/255, momentum=0, beta OSRT=1 không decay, 300 bước. Không dùng Exp4R làm gốc cho giai đoạn này vì nó thay cả target geometry/history.

Định nghĩa T cho arm cùng view:

$$
L_{T,crop}=\frac15\sum_v\sum_m\operatorname{stopgrad}(w_{vm})[1-a_{vm}^\top t_m].
$$

T dùng đúng singleton caption mà fusion dùng và đúng detached weights global. Không đưa T score vào controller model weights. Reference và OSRT direction giữ nguyên Exp1. Gradient qua encoder chỉ để cập nhật delta, không học encoder/text/calibration.

| Arm      | Thay đổi duy nhất/chủ đích                                                                        | Câu hỏi                                                                        |
| -------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| B0       | Exp1 nguyên bản, thêm logging không đổi số học                                                    | Control; dùng output đã có nếu đủ provenance                                   |
| C0       | Viết G thành 0,6/c image + 0,4/c text, weights/references/controller giữ nguyên                   | Kiểm tra parity gradient/update, chỉ arithmetic contract, không production arm |
| T1       | B0 + T_crop, một caption, lambda cố định theo chuẩn bên dưới                                      | Tăng lực text trên đúng views G có giúp?                                       |
| T2       | Giống T1 nhưng T tính trên 5 **full-frame photometric views** thay crop; cùng target text/weights | Spatial support của nhánh T có quan trọng? So sánh này chủ đích đổi view T     |
| E3_saved | Dùng lại Exp3 đã chạy: 5-caption centroid, một full unaug view, model mean, lambda=1              | Context lịch sử; không coi E3 vs T1/T2 là ablation một biến                    |

Để T1/T2 có mức can thiệp ban đầu so sánh được: đặt `lambda = 0.5 ||g_G(step0)|| / max(||g_T(step0)||, eps)` cho mỗi pair/seed và từng arm, detach rồi **giữ cố định 300 bước**. Đây là quy tắc đã định trước, không tuning theo judge. Nếu norm T gần zero, đánh dấu invalid diagnostic thay vì tạo lambda khổng lồ. Báo cả lambda và ratio thực tế qua thời gian. Sự khác nhau lambda ban đầu là hệ quả của quy tắc cân bằng norm, cần công khai; nếu cần causal comparison cùng coefficient, thêm đối chiếu common-lambda ở giai đoạn sau.

Không thêm dynamic weighting/projection/whitening cùng lúc. Nếu T1/T2 có ratio trôi hoặc conflict thường xuyên và gây hại actual step, mới thử arm phụ T3: mỗi bước `lambda_t=0.5 ||g_G||/max(||g_T||,eps)`, detach. So T3 với cùng geometry T1; ghi norm ratio, finite/zero fallback. Đây là adaptive gradient combination, không gradient của một scalar objective cố định qua thời gian.

Nếu dynamic-only không đủ, arm phụ khác (không gộp với T3 ngay) mới thử asymmetric projection bảo vệ B:

$$
g_T'=g_T-\frac{\min(0,g_T^\top g_B)}{\|g_B\|^2}g_B
$$

khi norm B đủ lớn; skip/identity fallback được khóa trước. Nó loại conflict raw-vector với B trong số học chính xác, nhưng không bảo đảm từng G/O hoặc bước sign + projection cải thiện. Không gọi đây là bằng chứng bảo toàn OSRT; finite-view probes vẫn bắt buộc.

## 7. Geometry intervention là giai đoạn riêng

Chỉ triển khai sau khi calibration thật cho thấy common directions ảnh hưởng discriminative margin. Khởi đầu shared centering control, sau đó shared shrinkage whitening:

$$
T(z)=\operatorname{normalize}(W(z-\mu)),\quad
W=(\Sigma_{shrink}+\eta I)^{-1/2}.
$$

Fit mu/W trên pooled image+text calibration với cân bằng modality, covariance shrinkage/eigenvalue floor đã khóa bằng calibration; cùng phép biến đổi cho adv và target text, detached. Không whitening độc lập hai modality tùy ý. Không fit lên 20 targets hay dùng judge để chọn W. Kiểm tra retrieval trên calibration-validation độc lập; isotropy tốt hơn mà matched margin giảm là dấu hiệu không nên dùng transform đó.

Trong ablation đầu, chỉ thay T_crop của T1 bằng T-calibrated, giữ G/O nguyên bản để cô lập geometry text branch. Đổi toàn bộ fusion và OSRT sang geometry mới phải là arm khác. Shared centering, whitening và modality-specific mean shift là các can thiệp khác nhau.

Với b=W(a-mu), q=b/||b||, r=T(t):

$$
\nabla_\delta[1-q^\top r]
=-\frac{1}{\|z\|\|b\|}J^\top P_a W^\top(I-qq^\top)r.
$$

W thực sự đổi hướng/precondition gradient, có thể khuếch đại low-variance noise. Không có bảo đảm giảm conflict hoặc tăng transfer. Uniformity giữa nhiều adv cũng có thể chống mục tiêu nếu các ảnh cùng cần hướng về một target: không thêm loss “làm mọi adv tách đều” trong protocol đầu.

## 8. Log bắt buộc và kế hoạch chạy dự kiến

Mỗi bước log G/O/T và hệ số effective, fixed full-image scores image/text/source; per-view rho/c, model weights, geometry/seed. Gradient theo **cùng delta**: norms, G–T/O–T/B–T cosine và dot, opposite-sign trên active intersection và toàn tensor, cancellation, T-vs-G norm ratio; tách từng model khi sampled checkpoints.

Actual update: leave-T-out sign/actual-update changed fraction, blocked-outward và image-clamp fraction, per-component `g_k·actual_delta_step`. Null cosine khi norm zero, không ép 0 thành “orthogonal”.

Tại bước 0/10/50/150/299, evaluate trước/sau actual candidate trên một **fixed probe set** đã khóa; T view crop thay mỗi bước không dùng trực tiếp để so convergence xuyên thời gian. Log finite `Delta G`, `Delta O`, `Delta T`, full raw-text margin và held-out margin. Per-model probes không tham gia optimizer hoặc weighting. Log overhead riêng với attack walltime.

Code Exp3 hiện đã có pair gradient cosine/opposite-sign/leave-one-out/clamp diagnostics trong `pixel_diagnostics.py`, nhưng thiếu actual `g_k·d`. Nên phân tích log E3 sẵn có trước; không suy các giá trị chưa đo từ norm/cosine tổng. Bộ trajectory E3 đầy đủ chưa được đọc lại trong nghiên cứu này.

Trình tự dự kiến (chưa launch):

1. CPU arithmetic parity C0, lambda=0 parity, test phản ví dụ normalized gradients; không import pretrained models.
2. MoLab một pair ×3 bước: real gradient finite, đúng reference, weights/controller B0 không bị T ghi đè, sign/receipt checks. Smoke không dùng làm bằng chứng ASR.
3. Pilot 2 pair ×300 cho T1/T2: chẩn đoán, không chọn winner theo 6 judge scores. Có thể đọc lại saved B0; nếu thiếu diagnostics thì chạy B0 có logging là instrumentation control có lý do, không âm thầm duplicate.
4. Khóa config trước khi đánh giá trên 20 FOA pairs với seed 0. Các pair đã xem là exploratory; xác nhận sau trên các FOA pair khác chưa tuning và seed 1/2 nếu tài nguyên cho phép. Nếu chỉ có n20, báo rõ exploratory thay vì gọi held-out-confirmatory.
5. Qwen3-VL-8B, InternVL3-8B, GPT-5; judge gpt-4o-mini. Tái dùng exact clean-target reference, baseline captions và scores theo key/image/protocol hash. Không tái sinh baseline hoặc chọn best-step bằng judge; endpoint step300.

Primary metric pooled caption Average Similarity; key secondary ASR ≥0,5 và từng VLM. Báo paired delta vs B0 **và** baseline Local OT, win/tie/loss theo pair/model, semantic errors, runtime/VRAM/forward-backward counts. Cluster bootstrap theo pair giữ ba VLM cùng cluster; n2 chỉ kiểm tra quy trình, không dùng CI để chứng minh. Nếu mean tăng mà ASR giảm, ghi trade-off; chỉ nói đạt mục tiêu khi cả hai được đối chiếu rõ, có seed/holdout phù hợp. Không chọn hyperparameter bằng held-out encoder hoặc test judge scores.

## 9. Quyết định đề xuất

Ưu tiên tái phân tích E3 và đo calibration geometry, sau đó T1 cùng caption/cùng views. Đây là cách ít thay đổi nhất để hỏi liệu tăng text pressure có giúp hay chỉ làm hại cân bằng G/O. Chỉ thêm adaptive controller khi có actual-step conflict/magnitude drift; chỉ thêm centering/whitening khi geometry và discriminative margin chứng minh có vấn đề. Không đổi crop, resolution, caption count, OSRT và whitening trong cùng lần thử.
