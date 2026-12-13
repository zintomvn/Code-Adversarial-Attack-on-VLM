# Exp22 — protocol cho local image alignment

Ngày 04-12-2026. Trạng thái: protocol thử nghiệm được khóa trước khi xem kết quả mới; implementation và GPU smoke phải được đối chiếu riêng. Không có model-backed execution local.

## Mục tiêu và phạm vi

Mục tiêu là tăng đồng thời AvgSim và ASR ≥0,5 so với baseline OSRT + Local OT; so riêng với Exp1. Exp22 kiểm tra **centered local metric có tác dụng hơn local Euclidean matching hay không**, khi teacher, assignment, feature extraction và optimizer được giữ giống nhau. Local branch chỉ dùng ảnh. Global G/O và fusion cũ vẫn có text; không gọi Exp22 là pipeline hoàn toàn không có text.

Chạy exploratory trên cùng 20 cặp FOA đã dùng trước, 300 bước, epsilon 16 pixel, alpha 1 pixel, beta 1 không decay, seed sampler 2023. Không thay projection sang Exp16, không đổi ADV crop hoặc 5 photo views của Exp1, không thêm whitening, layer selection, semantic concept hoặc negative text. Chỉ dùng frozen surrogate B/16, B/32 và g/14 đã ghim. Không dùng victim captions, judge scores hoặc held-out encoders để điều khiển attack.

## Các arm tối thiểu

| Arm khoa học | Nội dung | Yếu tố được kiểm tra |
|---|---|---|
| E22A2_OSRT_projected_euclidean | G/O nguyên bản + lambda local Euclidean | Teacher/correspondence control |
| E22C_OSRT_projected_profile | Cùng G/O, T, W, omega và p; đổi local metric thành centered profile | Tác dụng metric |
| Parity smoke | lambda=0; mask rỗng; so control Exp1 | Tính đúng của implementation |

Hai arm phụ chỉ dùng diagnostic/smoke: `E22D_OSRT_slcg_audit` áp dụng baseline update và ghi shadow local; `E22Z_OSRT_lambda_zero` kiểm tra parity lambda zero. Không chạy thêm pre-projection, cosine-normalized barycenter, valid-pixel projection hoặc dynamic gradient mixture trong hai arm chính.

## Teacher và feature contract

Local feature là output patch cuối của vision encoder qua đúng final post-LayerNorm và **visual projection hiện có**, rồi L2-normalize từng patch. Không normalize theo chiều patch. Mỗi model giữ dimension và token grid riêng; chỉ tổng hợp scalar loss. G/O không đổi feature extraction hoặc reduction.

Teacher T gồm K=10 prototype tạo bằng deterministic cosine K-means **chỉ trên full clean target**, seed 2023, tối đa 30 vòng; empty cluster giữ center cũ. Năm large clean preparation views chỉ đo stability, không tham gia tạo hoặc lọc bank trong hai arm đầu. Không gọi đây là stable multi-view teacher. Tất cả teacher feature và metadata detach/cache. K=10 là mặc định kỹ thuật để gần số cluster baseline, không phải con số được chứng minh tối ưu.

Clean-source feature dùng đúng crop/photo với ADV; nguồn clean đi qua no_grad. Các canonical/ROI descriptors dùng để gán correspondence qua clean views là xấp xỉ phụ thuộc context, không đảo ngược ViT attention. W không được chọn lại từ ADV. Cùng clean input, seed và teacher phải tạo đúng cùng W/mask cho hai arm. Nếu cache theo view thì cache key phải có crop, photo, model, teacher/config hash và pair identity; không dùng nhầm feature giữa các view.

Temperature assignment tau=0,1 là mặc định kỹ thuật: `W=softmax(s_photo_crop T^T/tau)`. Mask giữ các patch có top1–top2 similarity margin ≥ median của chính clean crop/photo hiện tại. Với ties, tỷ lệ giữ có thể lớn hơn 50%; phải ghi tỷ lệ thực tế, không gọi đây là threshold được calibration độc lập. Ghi entropy, top1–top2 margin và tỷ lệ prototype được dùng. W/mask chỉ từ clean geometry, detach; không có agreement/stability gate bổ sung ở hai arm đầu. Mask không phải semantic label, objectness hoặc chứng nhận grounding.

## Loss và scale

Cho p_i là unit ADV patch, q_i=(W T)_i, mu là mean hàng T, E=T−mu. q không tự normalize lại. Hai arm dùng cùng patch weights omega và cùng effective reduction:

`L_E = sum_i omega_i ||p_i−q_i||² / [2 max(1,sum_i omega_i)]`.

`L_C = sum_i omega_i ||(p_i−q_i) E^T||² / [2 K max(1,sum_i omega_i)]`.

Đây là cặp squared-loss đã khóa. Không đổi sang Huber trong lượt này. Chiều feature không được giảm thêm một mean ngầm ở Euclidean arm.

`L_total = G_E1 + O_E1 + lambda L_local`, lambda=1 cố định cho hai arm. G giữ weighted sum ba model; O giữ mean ba model như Exp1. Local loss lấy mean qua model và 5 ADV photo views. Hệ số không được học hoặc sửa theo gradient norm trong run chính. Đây là so sánh với coefficient cố định; **không phải gradient-magnitude-matched comparison**: centered metric có thể yếu hơn đáng kể. Log norm ratio và actual-update difference để diễn giải negative/null result, không chọn lại lambda sau khi nhìn điểm.

Metric centered tương đương `M=E^T E/K`, rank≤K−1. Với prototype unit, `trace(M)=1−||mu||²≤1` và `lambda_max(M)≤trace(M)`, suy ra `L_C≤trace(M) L_E` trên cùng residual/mask. Nhánh profile có thể yếu hơn đáng kể theo mặc định, nhất là khi prototype tập trung. Gate không thấy ảnh hưởng ở lambda=1 không đủ bác bỏ cấu trúc metric độc lập với scale. Center hàng T không tự loại hướng mean(T), không whitening. W đồng đều làm q gần mean nhưng teacher signature không mặc định zero. Không dùng các diễn giải sai này làm tiêu chí thành công.

Nếu omega bằng zero toàn bộ, local loss và gradient bằng zero; fallback chính xác về Exp1. Nếu prototype/feature không finite hoặc reference input sai thì dừng với lỗi rõ ràng, không tự thay teacher. Các trường hợp kém ổn định nhưng finite được ghi là thất bại của giả định và xử lý theo rule đã ghim.

## Mặc định chưa validation và gate thực dụng

Hiện chưa có independent calibration bank đã được xác nhận cho SLCG. Vì thế lần chạy này được gọi là **exploratory diagnostic với engineering defaults**, không gọi là calibrated method. Diagnostic clean source/target trên chính n20 được phép dùng để mô tả assignment và geometry; không được gọi là independent validation hoặc dùng judge để chọn rule.

Gate trước production chỉ kiểm tra thực thi: tất cả feature/loss/gradient finite, teacher shape hợp lệ, W stochastic/nonnegative, mask có accounting, cả hai arm dùng cùng teacher/W/mask, parity lambda0 và empty mask, checkpoint và PNG có thể đọc lại. GPU pilot dùng 2 cặp × 3 bước mỗi arm, không caption/judge. Mỗi arm cần local gradient khác zero và mean actual projected update changed fraction ≥0,01 so với cùng baseline state/gradient trên 6 bước; đây là gate materiality duy nhất, không phải lợi ích. Arm không đạt được ghi inactive và không chạy production với một lambda tự tăng; arm còn lại nếu đạt có thể tiếp tục theo queue đã duyệt. Nếu cả hai không đạt thì dừng production hai arm và báo kết quả diagnostic.

Nếu teacher hoặc gradient không finite thì gate fail về số học. Nếu mask rỗng hoàn toàn, parity phải đúng nhưng gate materiality không đạt. Không thay config để cứu nhánh sau khi biết evaluation. Ngưỡng materiality 0,01 được khóa trước dữ liệu pilot, không dùng caption/judge. Lưu source/config SHA và trace SHA cho mọi quyết định.

## CPU review và MoLab smoke

CPU chỉ dùng synthetic arrays/tensors, không tải encoder/weights. Kiểm tra công thức PSD equivalence; rank/translation behavior; W/mask detach; uniform W không mặc định zero; lambda0 và empty-mask control; projection/crop contract và output verifier bằng mocks khi phù hợp.

Mọi encode và GPU smoke chỉ ở MoLab, cache-first. Hai cặp × 3 bước mỗi arm; kiểm tra loss/gradient finite, actual gradient đi về đúng crop, delta≤16, same teacher/W/mask hash giữa arm, checkpoint disk reload và PNG/evaluation identity. Chưa có smoke hoặc review độc lập thì chưa gọi production là sẵn sàng. Không chọn arm bằng smoke caption/judge.

## Log tối thiểu để giải thích kết quả

Lưu mỗi bước: G, O, local scalar và fixed full distance; norm gG/gO/gLocal; cosine G–local/O–local; actual-step dots và movement; local-removed shadow actual-update difference ở probe steps 1,10,50,150,299; finite before/after probes cùng frozen crop/photo/refs/weights ở các bước đó. Probe diagnostic không đổi update chính.

Lưu teacher/config/source SHA; K, feature dimension, centered metric eigenvalues/rank, teacher view variance; W entropy/margin/coverage và mask active fraction. Tách số clean-source forwards, target-preparation forwards, ADV forwards/backwards và walltime. Năm gradient views không nghĩa là compute bằng Exp1 vì có clean-source/local teacher preparation.

Chỉ diễn giải cosine và spectrum đúng loại feature: prototype spectrum trong một ảnh không phải population image anisotropy; mean cosine trên n20 không tự chứng minh vài chiều chi phối. Không trộn crop pre-update với full-image post-update khi phân tích convergence.

## Đánh giá, artifact và giới hạn kết luận

Sinh caption trên Qwen3-VL, InternVL3 và GPT-5 như protocol cũ; chấm bằng gpt-4o-mini. Reference là caption clean target của chính model đó. Dùng cache có identity đầy đủ; không dùng caption benchmark làm local bank. Báo theo model và pooled AvgSim, ASR≥0,3/0,5/0,7, matched per-pair delta, regressions, runtime và failure cases.

Mọi arm endpoint đúng 300; không chọn checkpoint bằng judge hoặc đánh tráo artifact. Báo cáo cả kết quả thấp/null; không gọi một arm thắng trên n20 là xác nhận độc lập sau nhiều thử nghiệm. Xác nhận tiếp cần pairs/seeds chưa dùng phát triển.

Tiêu chí nghiên cứu cuối cùng là ASR và AvgSim; loss giảm hoặc local gradient mạnh không thay thế tiêu chí này. Centered metric/correspondence là application của metric learning và relational alignment đã có; chưa có guarantee novelty hoặc hiệu quả. Baseline và Exp1 dùng artifact đã lưu, không chạy lại production chỉ để tạo bảng mới.
