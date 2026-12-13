# Cải tiến dựa trên lỗi đã đo: embedding, loss và cập nhật pixel

Ngày 02/12/2026. Skill domain: Orchestra Research CLIP. Trạng thái: audit, thiết kế có thể bác bỏ và prototype arithmetic nếu hoàn tất; chưa có kết quả model của phương pháp mới. Không cam kết trước ASR hoặc AvgSim cao hơn baseline. Không coi sai cấu hình Exp7 là control cho yêu cầu giữ crop.

## 1. Mục tiêu và điều kiện thành công

Vượt đồng thời baseline OSRT+Local OT và Exp1 trên caption AvgSim và ASR≥0,5, giữ cặp FOA, epsilon16/255, endpoint300, 3 surrogate và reference/judge cố định. Mỗi VLM tự caption clean target làm reference; judge gpt-4o-mini. LLaVA bank độc lập, không dùng caption/judge test làm feedback optimizer. Surrogate tối ưu; held-out chỉ đo, không dùng chọn controller, calibration hoặc checkpoint.

Mức hiện tại trên n20: LocalOT AvgSim0,7300 / ASR56/60; Exp1 0,7383 / 59/60. Exp1 chỉ còn một failure theo threshold này: tăng lên60/60 không đủ chứng minh ưu thế tổng quát. Tập20 đã xem nhiều lần là exploratory; cần thêm cặp FOA chưa dùng để chọn phương pháp và nhiều seed cho kết luận confirmatory.

## 2. Những yếu điểm có bằng chứng và giới hạn

| Quan sát | Bằng chứng | Được kết luận | Chưa được kết luận |
|---|---|---|---|
| Thêm nhánh embedding không bảo đảm transfer | Exp2 cải thiện fixedD ở16/20 so Exp1 nhưng AvgSim0,7117<0,7383; FG đổi33,41% delta-coordinate updates | Nhánh có tác động và proxy/endpoint khác nhau | FG vô tác dụng, sai riêng attention/embedding nào |
| Text centroid cải thiện proxy khác full fusion | Exp3 text cosine pre-update0,1106→0,6433; full fused cosine post-update0,6574 tại50→0,6466 tại300; AvgSim0,6817 | Các objective/view/reference không tương đương | Text loss gây collapse hoặc anisotropy |
| Multi-resolution đã thử chưa giúp | Exp4.1 AvgSim0,6283/ASR51/60, giữ photo+crop nhưng ghép R cố định với brightness | Cấu hình đó kém Exp1 trên20cặp | Mọi multi-resolution đều kém; riêngR56 là nguyên nhân |
| G/O có trade-off nhưng cosine âm không đủ chẩn đoán | Exp1 late cosine âm56,5%; Exp4.1 late42%; raw sum dotO âm3,9% bước late Exp4.1 | Conflict tồn tại trong raw gradient | Actual sign/projected step làm O xấu ở42% bước |
| OSRT có ảnh hưởng vào update | Exp4.1 late bỏO làm9,70% phần tử delta-update đổi; normO không bằng0 | Giữ O là quyết định hợp lý, không bỏ vì scalar nhỏ | OSRT là nguyên nhân của mọi thành công hoặc failure |
| Không bị khóa toàn ảnh | Exp4.1 late actual changed59,51%, outward-blocked6,31%; Exp1 cuối bound9,80% | Vẫn có cập nhật; bound không đồng nghĩa blocked | Đã đạt local minimum hoặc cần phá constraint |
| Embedding distribution chưa đo | Không có raw feature vectors/covariance/calibration | Không được kết luận collapse/anisotropy | Whitening là fix đã được chứng minh |

Số liệu Exp1/2 từ compact audit đã kiểm tra12.000 dòng trước đây (`convergence_analysis/quantitative_insights.md`, `convergence_metrics.json` ở C:/Users/Mario/Documents/ResearchReports/osrt_ablation_20261201/). Exp3 chỉ còn sáu checkpoint mean và hai full snapshots, không dựng lại6.000 dòng. Exp7/4.1 có đủ12.000 dòng trong [log_evidence.json](log_evidence.json). Không có trajectory gradient của baseline LocalOT: không thể định lượng OT chọn hướng pixel hay ảnh hưởng gần0.

Exp7 sai yêu cầu có thể dùng để mô tả log của cấu hình đã chạy, không dùng để kết luận hiệu quả cập nhật toàn ảnh từ crop. Exp1 đã có weight gần đều (late normalized entropy0,99974; max weight mean1,0229): E7 uniform weights không đủ giải thích failure.

## 3. Novelty: những ý tưởng không được nhận là mới

Hai file local `papers/O-Attack.md` và `papers/MPCAttack.md` có nhiều equation/table bằng đường dẫn ảnh; ảnh không có trong inventory papers hiện tại. Đối chiếu primary HTML/PDF/repository khi cần công thức, không tự khôi phục ký hiệu từ ảnh bị thiếu.

- [O-Attack](https://arxiv.org/html/2609.33833v1): CSA chọn late visual/text anchors; PSS progressive dropout; SCO mean–variance score consensus; image attraction và target-minus-source text score, Adam+delta projection. Không được gọi multilayer feature, thêm text contrast hoặc score consensus là novelty mới.
- [MPCAttack](https://arxiv.org/html/2603.04846v3): normalized feature aggregation của nhiều learning paradigms, image/text fusion và collaborative contrastive target/source matching. Concatenate thêm DINO/InternVL + contrastive loss là trực tiếp trùng hướng này; không đưa evaluated InternVL vào surrogate của benchmark hiện tại.
- [PCGrad](https://arxiv.org/abs/2001.06782), [CAGrad](https://arxiv.org/abs/2110.14048), [TA-MOO](https://arxiv.org/abs/2304.13229): gradient projection/balancing/common descent và ưu tiên task chưa đạt đã có. Không gọi adaptive lambda hoặc giảm conflict nói chung là contribution.

Khác biệt có thể nghiên cứu ở đây là kiểm soát **bước pixel khả thi sau sign/projection và crop support**, gắn với failure của objective trong cùng trạng thái. Đây chỉ là candidate contribution của hệ thống nếu có ablation và novelty review rộng hơn; phép chiếu convex/QP/Dykstra tự nó không mới. Không thể bảo đảm novelty đối với mọi paper gần đây từ hai paper trong folder.

## 4. Đề xuất chính: giữ Exp1, chỉ sửa bước update khi có tác hại đo được

Giai đoạn đầu không đổi embedding, crop, photo, caption, source/target fusion, model controller hoặc loss. Giữ betaOSRT1 không decay. Điều này tránh lặp lại can thiệp nhiều biến ở E2/E3 và lỗi bỏcrop của E7.

Baseline actual step (pixel units):

\[
d_0=\operatorname{clip}(\delta-\alpha\,\operatorname{sign}(g_G+g_O),-\epsilon,\epsilon)-\delta.
\]

Log bắt buộc mới: `gG·d0`, `gO·d0`, không thay chúng bằng `gG·(gG+gO)`; log theo model/view ở checkpoint mẫu, cùng support và trạng thái delta. Current logs không có đủ vector để tính các dot actual-step này offline. Đây là lỗ hổng đo lường, không phải bằng chứng đã xác minh một bug sign.

Phản ví dụ toán học: gG=(1,-0,6,-0,6), gO=(100,1,1), delta=0. Raw total có dot dương với G, nhưng d0=(-1,-1,-1) cho gG·d0=+0,2. Sau sign, G có thể tăng ở first order dù raw vector là descent. Đây là fixture toán học, không phải dữ liệu CLIP.

Nếu actual-step dot xấu thật sự xuất hiện ở Exp1 và liên quan giảm fixed-probe margin, thử candidate:

\[
d^*=\arg\min_d\tfrac12\|d-d_0\|_2^2\quad\text{s.t.}\quad
g_G^\top d\le0,\quad g_O^\top d\le0,\quad l\le d\le u,
\]

\[
l_i=\max(-\alpha,-\epsilon-\delta_i),\quad u_i=\min(\alpha,\epsilon-\delta_i).
\]

- Nếu d0 đã thỏa: trả đúng d0, không đổi bước Exp1.
- Nếu vi phạm: sửa ít nhất bước pixel d0 để thỏa hai first-order constraints và budget. **Không sign lại d\*** vì sẽ phá constraints vừa giải.
- Nghiệm0 luôn khả thi; khi hai mục tiêu không có common improvement, có thể stall. Ghi zero-step/correction frequency, residual, norm; không che thất bại bằng assertion “conflict-free”.
- Có thể dùng hai dual multipliers hoặc Dykstra; phương pháp giải không là novelty. Numerical convergence và tolerance cần kiểm tra, fallback0 phải được ghi rõ.
- Không đổi image-range projection cùng lúc: baseline chỉ project delta, image clamp ở photo/normalizer/save. Thêm image-feasibility bounds là arm khác vì đổi contract của baseline.
- Chỉ bảo đảm first-order tại view hiện tại trong tolerance. Bước hữu hạn, crop khác, model khác và VLM caption không được bảo đảm.

Fixed-view forward probe tại checkpoint lấy cùng views/reference trước và sau candidate; log finite DeltaG/DeltaO, image/text scores, retrieval margin. Probe của surrogate chỉ đo, không tự chọn best PNG bằng judge. Không dùng held-out gradient hoặc held-out scores để chọn bước.

## 5. Embedding và loss: điều chỉnh theo dữ liệu, không thêm ngay

**Embedding:** giữ unit final projected embedding của Exp1 làm control. Đo rho target-image/text, caption dispersion, adv–image/adv–text/source riêng. Full feature checkpoint ở step0/50/150/300 của một pilot, cùng clean calibration bank độc lập. Đo spectrum/effective-rank/matched-vs-mismatched margin trên từng surrogate; raw và unit phải tách. Chỉ thử shared centering/shrinkage khi có vấn đề được đo; không dùng anisotropy như lý do mặc định.

**Loss:** không thêm lại full-image text-centroidlambda1 của Exp3. Không thay bằng target-minus-source text contrast rồi nhận novelty vì O-Attack đã có. Nếu caption bank không nhất quán với clean target, diagnostic đó là lý do kiểm tra bank reliability; chưa đủ để lọc caption bằng evaluated VLM hoặc judge. First new optimization arm giữ nguyên G/O để xác định bước pixel có phải điểm nghẽn.

Sau khi pixel-only arm có kết quả, nếu clean/probe measurements cho thấy text alignment quá mức mà margin không tăng, mới thiết kế calibration-based saturation/hinge như loss ablation riêng. Không đặt threshold từ test judge. Đây là loss family đã có, không phải novelty tự thân.

## 6. Protocol và điều kiện loại bỏ đề xuất

1. CPU arithmetic: feasible baseline exact parity, counterexample sign harm, bound/zero gradients/opposed tasks, solver residual/fallback, maxstepalpha và eps. Không tải weights local.
2. MoLab diagnostic pilot giữ Exp1 trên2pair×300, chỉ thêm log actual-step dots và fixed probes. Nhữngặp đã xem là exploratory. Nếu actual harmful-step frequency rất thấp, hoặc không có finite loss damage tương ứng, **không đẩy QP thành phương pháp chính**; quay lại representation/transfer mismatch đã đo.
3. Khi có bằng chứng mới, chạy matched baselines: unchangedE1; PCGrad+sign; CAGrad hoặc TA-MOO phù hợp; continuous-gradient step-size control; box-projected candidate; candidate bỏ một constraint. Baseline control gradient-step magnitude/compute cần cùng budget để không quy gain do giảm step thành novelty.
4. N20FOA với endpoint300, seed0; các arm mới dùng cùng input/reference/baseline cache. Theo dõi ASR≥0,5 và AvgSim cùng lúc, từng VLM và pair-cluster intervals. Không dùng testscore chọn cấu hình.
5. Xác nhận trên FOA pairs chưa dùng tuning và seed1/2. So sánh O-Attack/MPCAttack chính thức chỉ khi cùng dữ liệu, budget, victim/judge/reference và không đánh tráo encoder held-out thành surrogate. Bảng paper khác benchmark không so số tuyệt đối trực tiếp.
6. Báo cả compute/forward/backward và actual perturbation/update distribution. Loại candidate nếu zero-step cao, thời gian tăng mà caption không tăng, hoặc chỉ cosine proxy tăng. Không kết luận cải tiến từ chỉ giảm gradient-cosine conflict.

## 7. Kết quả cần có trước khi nói “vượt baseline”

Hiện chưa có kết quả phương pháp mới. Cần đủ raw receipts, trajectories, captions/scores và paired comparison. Novelty và hiệu quả là hai tiêu chí riêng: một fix tốt cho code chưa tự thành contribution mới; một ý tưởng khác paper chưa tự nâng ASR. Các suy luận chưa kiểm tra được ghi thành điều kiện thí nghiệm, không trình bày như nguyên nhân đã chứng minh.
