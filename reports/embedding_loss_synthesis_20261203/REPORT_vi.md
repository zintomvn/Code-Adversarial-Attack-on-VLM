# Tổng hợp log và thiết kế embedding/loss sau Exp18

Ngày 03/12/2026. Mục tiêu nghiên cứu: tăng đồng thời caption AvgSim và ASR của targeted image attack so với baseline OSRT + Local OT; so thêm với Exp1, nhánh có ASR cao nhất. Báo cáo chỉ đọc artifact/source đã lưu, không chạy model, không tạo điểm judge mới.

## 1. Phạm vi và kết luận chính

“Successful experiments” được hiểu là các run hợp lệ đã hoàn tất, không đồng nghĩa mọi phương pháp đều cải thiện attack. Giữ baseline, Exp1/2/3/4.1/11/12/12C/15/16/18. Theo yêu cầu trước đó, không xếp Exp13/14; bỏ Exp4/5/6 gặp vấn đề, Exp7 sai geometry và pilot n2 khỏi bảng chính. Không coi điểm thấp là bằng chứng lỗi code.

**Chưa có embedding/loss mới nào chứng minh vượt Exp1 đồng thời AvgSim và ASR.** Exp16 tốt nhất về AvgSim trong nhóm này, nhưng ASR thấp hơn Exp1. Vì thế cần giữ Exp1 làm control, dùng Exp16 làm control miền pixel; không ghép các thành phần chưa hiệu quả thành một phương pháp được gọi là “optimized”.

Đề xuất nghiên cứu tiếp theo là giữ lực hút fusion và OSRT, kiểm tra thêm khả năng phân biệt target với những mô tả gần nhưng sai chi tiết. Đây là hypothesis có thể bác bỏ, chưa phải phương pháp đã được xác nhận.

## 2. Kết quả benchmark và log hỗ trợ

| Run | Can thiệp chính | AvgSim | ASR≥0,5 | ASR≥0,7 | Kết luận được phép |
|---|---|---:|---:|---:|---|
| Baseline | OSRT + Local OT |0,7300|56/60|48/60|Mốc cache cố định|
| Exp1 | Bỏ OT |0,7383|59/60|47/60|Control ASR mạnh nhất|
| Exp2 | Visual anchor |0,7117|57/60|45/60|Không hỗ trợ thêm anchor như default; cache lịch sử khác|
| Exp3 | Text centroid loss |0,6817|54/60|41/60|Không hỗ trợ kéo centroid text mạnh hơn|
| Exp4.1 | Multi-resolution + crop/photo |0,6283|51/60|30/60|Không giữ resolution thấp làm default|
| Exp11 | Alpha0,5×300 |0,6750|53/60|40/60|Giảm bước toàn run không cải thiện|
| Exp12 | Text attraction cutoff |0,7200|57/60|44/60|Có can thiệp gradient nhưng caption không tốt hơn|
| Exp12C | Image attraction control |0,6967|56/60|40/60|Bỏ attraction text khỏi G không giải quyết gap|
| Exp15 | Năm crop lớn khác vị trí |0,7217|55/60|44/60|Độ phủ tăng không tự dẫn tới transfer tăng|
| Exp16 | Miền pixel khả thi |0,7433|56/60|49/60|Ứng viên đáng giữ về AvgSim; không phải ASR winner|
| Exp18 | Photo nhẹ hơn |0,7050|57/60|42/60|Không hỗ trợ giảm brightness đại trà|

Mỗi run có20cặp FOA×3VLM, tức60điểm phụ thuộc theo cặp ảnh. ASR dùng score judge≥threshold; AvgSim là caption similarity do gpt-4o-mini chấm, không phải CLIP cosine. Ngưỡng0,3 gần bão hòa. Exp16 hơn baseline một lượt tại0,7 nhưng không hơn tại0,5; không chọn threshold sau khi xem kết quả để gọi phương pháp tốt hơn.

Nguồn: [bảng model](../all_experiment_comparison_20261203/COMPARISON_FILTERED.md), [threshold](../all_experiment_comparison_20261203/THRESHOLDS_FILTERED.md), [kết quả Exp12](../exp12_14_20261203/RESULTS.md), [kết quả Exp15–18](../exp15_18_20261203/RESULTS.md). Raw ảnh/log/caption/score mới đã lưu local với CRC/SHA; xem liên kết artifact ở báo cáo kết quả.

## 3. Pipeline và loss thực thi

Mỗi surrogate m encode global image feature rồi L2-normalize. Target reference ở bước k là q_m=unit(0,6 v_m+0,4 t_m), trong đó v_m là feature của target crop độc lập, t_m là singleton caption LLaVA target. Source reference s_m dùng clean full-source image và singleton source caption theo cùng fusion. Không dùng caption của VLM đánh giá làm bank attack.

Với a_m là feature của ADV crop/photo và o_m=unit(s_m−(s_m·q_m)q_m), loss gốc là:

```text
G = -(1/5) sum_view sum_model w_m (a_m · q_m)
O =  (1/5) sum_view mean_model (a_m · o_m)
L = G + O                          beta = 1, no decay
w = 3 softmax(r_crop / (r_full + 1e-8)), detached
```

G là tổng có trọng số trên3model, O là trung bình trên3model; cùng beta1 không có nghĩa hai nhánh có hệ số hiệu dụng hay norm bằng nhau. Controller lấy current full reward làm mẫu số ngay trước current crop reward; không có temporal memory trong trọng số được áp dụng, dù tên biến là history.

Delta có kích thước toàn ảnh. Với Exp1 và các nhánh giữ geometry, cả5photo dùng chung một ADV crop mỗi bước; full forward ở no_grad chỉ cung cấp controller reward. Gradient được autograd kéo ngược từ crop-resize về đúng ROI; ngoài ROI không nhận gradient bước đó. Exp15 thay5vị trí; Exp16 chỉ thay phép chiếu; Exp18 chỉ thay photo scales. Không có local patch loss hoạt động trong các nhánh này.

Loss âm là bình thường do negative cosine reward. Không so trực tiếp raw G của Exp12 với G gốc: hai biểu thức khác hằng số và nhánh hinge. Gradient/norm và same-state update mới cho biết mức can thiệp; caption score mới cho biết hiệu quả benchmark.

## 4. Tổng hợp insight về embedding, loss và gradient

### Embedding: chưa đủ bằng chứng cho anisotropy của các run này

Các log scalar không chứa vector từng chiều/covariance của toàn bộ feature population. Không thể suy effective rank, collapse, hubness hoặc vài dimension “sai” từ cosine thấp. Image–image cosine và image–text cosine không có cùng mốc tự nhiên.

Với a=z/||z|| và L=−aᵀq: ∇zL=−[q−(aᵀq)a]/||z||, sau đó ∇δL=J_encoder/inputᵀ∇zL. Dimension đóng góp nhiều vào aᵀq chưa chắc tạo nhiều gradient pixel. Đóng góp theo native coordinates còn thay đổi khi quay trực giao cả hai feature, dù cosine giữ nguyên.

Fusion có thể viết chính xác thành hai lực hút: G_m=−w_m[0,6(a·v)+0,4(a·t)]/c_m, với c_m=||0,6v+0,4t|| detached. Chỉ tách biểu thức thành hai loss mà giữ hệ số không tạo thuật toán mới và không đổi gradient. Nếu bỏ c_m hoặc normalize lại coefficients sẽ đổi tương quan trọng số giữa model/view.

Exp3,12,12C không hỗ trợ việc ép thêm text centroid, tắt text khi đạt clean-target text cosine hoặc bỏ text attraction. Chúng chưa bác bỏ mọi cách dùng text; chúng bác bỏ việc coi những thay đổi cụ thể đó là fix đã được chứng minh. OSRT/controller của Exp12C vẫn chứa fusion text, nên không gọi nó là toàn pipeline image-only.

### Gradient: OSRT không vô tác dụng, conflict không đồng nghĩa bước có hại

Audit cũ Exp11 ghi103/6000 bước có actual directional harm, khoảng1,72%, mặc dù raw G/O cosine âm thường xuyên. Finite probes cùng crop/photo/reference/weights: G tăng0/100, O tăng2/100. Negative raw cosine không đủ để chọn PCGrad/QP.

Các audit cùng trạng thái trước đây cho thấy bỏ O thay đổi khoảng12% cập nhật, dù G có norm lớn hơn. Đây là ảnh hưởng lên hướng update, không chứng minh mọi thay đổi có lợi cho caption. Local OT baseline thiếu per-component pixel attribution tương ứng; không kết luận OT không tác dụng từ Exp1 bỏ OT có điểm tốt hơn.

Độ phủ geometry, gradient support, raw delta và PNG visible perturbation là bốn đại lượng khác nhau. Chia gradient tổng theo coverage rồi dùng sign không đổi hướng khi mẫu số dương; không dùng thao tác này như một “coverage optimizer”. Exp15 có union crop rộng hơn nhưng caption giảm, nên không tiếp tục ưu tiên phủ đều mọi pixel bằng mọi giá.

### Proxy–caption gap là vấn đề còn tồn tại

Model có thể đạt đúng chủ thể thô nhưng sai vật thể, hành động hoặc quan hệ. Ví dụ các caption đã lưu của pair0000 vẫn nói dog nhưng nhầm chew toy thành toothbrush hoặc bỏ tương tác với người; pair0007 mô tả facade/mural thay vì street/balconies/clock tower. Đây là lỗi semantic cụ thể, chưa tự chứng minh crop hoặc anisotropy gây ra.

Không dùng mean surrogate cosine cao như bằng chứng một loss tốt hơn. Phải kiểm tra cả per-pair loss trajectory, surrogate target-versus-alternative separation và held-out caption. Bộ development20pair đã xem nhiều lần, nên correlation hay gain nhỏ cần confirmation độc lập.

## 5. Error audit và provenance

### EDA mới:18.000dòng của60run Exp15/16/18

[Metrics và provenance](new_run_metrics.json) đọc toàn bộ trajectory mới; [phân tích caption ghép cặp](caption_comparison.json) dùng score/caption đã lưu và reference kiểm tra khớp. Không có model-backed đo mới.

| Đại lượng | Exp15 | Exp16 | Exp18 |
|---|---:|---:|---:|
| Fixed distance cuối, thấp hơn tốt hơn |0,186251|0,187345|0,183621|
| AvgSim caption, cao hơn tốt hơn |0,721667|0,743333|0,705000|
| Late gradient nonzero fraction |92,59%|68,54%|66,23%|
| Bỏ O làm actual update đổi, late |16,07%|11,97%|12,03%|
| First-order actual-step harm, cả6000bước |1,40%|1,52%|2,20%|
| Late hidden source+delta ngoài range |5,34%|0%|4,56%|

First-order harm ở đây đếm normalized cosine(∇L_component,actual_step)>1e−6 cho G hoặcO:84/91/132 trên6000bước. Đây không phải finite loss increase; không đồng nhất với raw G/O conflict. Late outward-blocked tương ứng5,92%/4,40%/3,70%. Exp16 blocked tính theo intersection valid image+epsilon, không so nó như pure epsilon blockage với hai nhánh còn lại. Delta epsilon bound fraction cuối khoảng11,30%/9,66%/8,89% là đại lượng khác.

Exp18 có proxy tốt nhất nhưng caption thấp nhất. Exp15 có gradient support rộng nhất nhưng không hơn Exp1. Cả hai là phản chứng cho cách chọn method chỉ bằng proxy hoặc độ phủ; không chứng minh proxy hoàn toàn vô ích. Exp16 loại bỏ hidden-state ngoài miền như dự định, nhưng không chứng minh projection là nguyên nhân tăng semantic hay mọi image-domain mismatch được giải quyết.

Exp16 so baseline: Qwen gain+0,015, InternVL+0,055, GPT−0,030; pooled+0,01333. So Exp1: Qwen+0,035, InternVL+0,015, GPT−0,035; pooled chỉ+0,005. InternVL thắng/hòa/thua9/8/3 so baseline nhưng4/9/7 so Exp1. Exp16 mất ASR so Exp1 ở InternVL pairs0007/0016 và GPT pair0010. Các khoảng bootstrap ghép theo cặp của sáu so sánh3arm×2control đều chứa0. Không gọi cải thiện mean nhỏ là ưu thế thống kê.

Đo ảnh hiển thị cho thấy intervention coverage củaExp15 có tác động thực: late visible update center/border/corners89,03%/80,00%/69,01%, soExp16 91,87%/25,08%/8,82%. Không được nói Exp15 không thay đổi gradient. View×4 củaExp16 có norm lớn nhất trong các photo nhưng bỏ nó chỉ đổi4,04%actual update; bỏview×0,25 đổi8,29%. Norm gradient không đủ để chọn view cần giữ/bỏ. Từng định nghĩa và denominator nằm trong [EDA_FINDINGS.md](EDA_FINDINGS.md).

Các mẫu tốt lên cũng cần giữ trong phân tích: InternVL pair0011 khôi phục rocky-pass vàpair0019 nhận ra holding-scissors. Ngược lại Exp18/InternVL pair0009 chuyển two-dogs/snow thành single-dog/foam/floor; Exp18/GPT pair0013 nhầm bundt/glass với plastic-loaf/scissors. Đây là đọc caption thực, không phải nhãn ground-truth pixel hoặc chứng minh nguyên nhân loss. Xem [CAPTION_FINDINGS.md](CAPTION_FINDINGS.md) để đọc nguyên văn reference/candidate và điểm.

Exp15–18 attack hoàn thành60mẫu/18.000bước. Runtime bị reclaim khiến khôi phục cần checkpoint; caption từng dừng vì thiếu accelerate, sau đó đã bổ sung accelerate/bitsandbytes trên MoLab và chỉ chạy lại evaluation. Đây là lỗi vận hành, không phải bằng chứng loss diverge. Đã có180điểm adversarial mới, fixed reference/baseline khớp object identity; không sinh lại baseline.

Các warning legacy processor kwargs, bnb slow kernel và untied weights không được tự quy thành nguyên nhân similarity thấp. Giữ adapter benchmark gốc để tái dùng cache, ghi runtime versions riêng. Historical metadata ghi seed0 trong khi sampler dùng2023; source audit xác minh crop đã log khớp2023. Các nhánh mới ghi đúng seed, không thay seed run cũ.

Nguồn: [source audit](../gradient_embedding_research_20261203/SOURCE_AUDIT.md), [verification và phục hồi](../exp15_18_20261203/MOLAB_STATUS.md). Phân biệt verified historical observations với current runtime status; báo cáo này không yêu cầu notebook còn chạy.

## 6. Phương pháp đề xuất: giữ alignment gốc, thêm kiểm tra phân biệt semantic

### 6.1 Hai control bắt buộc

- Exp1: lựa chọn đã đo tốt nhất nếu ưu tiên ASR≥0,5.
- Exp16: lựa chọn đã đo tốt nhất về AvgSim và ASR≥0,7 trong nhóm đã lọc. Có thể dùng như candidate base, nhưng phải so lại với Exp1 vì ASR thấp hơn.

Giữ ADV/target crop, original five photo views,3surrogates, epsilon16, alpha1×300, singleton bank và OSRT beta1. Không gộp Exp15/18 vào base; không thêm centroid, whitening hoặc local OT mới chỉ để tăng độ phức tạp.

### 6.2 Exp19 đề xuất: target-versus-confusable-text margin

Premise: các lỗi caption cụ thể còn sai object/action/relation dù coarse similarity tốt. Cần kiểm tra surrogate có phân biệt target caption t+ với alternative n− chỉ sai một thuộc tính hay quan hệ hay không. Không dùng VLM benchmark/judge để tạo hoặc chọn negatives. Tạo alternatives từ caption bank độc lập và kiểm tra tính đúng/sai với ảnh clean trên calibration độc lập; negative có thể vô tình đúng, nên không tự sinh hàng loạt rồi coi là ground truth.

Diagnostic trước: cùng encoder, đo cos(v_target,t+)−cos(v_target,n−) trên clean full image và crops. Nếu surrogate không phân biệt positive/negative, không đưa negative đó vào loss. Không đặt threshold theo20pair đã xem điểm. Khóa danh sách/rule lọc, tau, margin và lambda trên calibration, báo tỷ lệ loại và failure cases.

Một loss candidate để thử, không phải default đã xác nhận:

```text
L19 = G_original + O_original + lambda * L_relative
L_relative = mean_view,model tau * log(1 + sum_neg
                  exp((cos(a,n_neg)-cos(a,t_pos)+margin)/tau))
```

Giữ nguyên positive attraction gốc; term mới yêu cầu target text được ưu tiên so với các mô tả gần nhưng sai. Gradient riêng của term này là tổng có trọng số của hướng negative trừ hướng positive, qua normalization Jacobian rồi encoder/crop Jacobian. Nó có thể conflict với G/O; không mặc định projection sẽ tốt hơn. Log same-state dot với applied projected step và finite probe cùng view/weights trước khi cho rằng conflict có hại. Term phải có lambda=0 parity control chính xác.

Rủi ro: phụ thuộc chất lượng negative, tăng compute, CLIP kém attribute/relation binding, surrogate score gaming. Nếu clean target không thắng negative hoặc image-target cosine tăng nhưng caption regression nhiều hơn, bác bỏ. Đây là contrastive/ranking loss có prior art; không claim novelty chỉ từ công thức. Không thay reference judge bằng text bank.

### 6.3 Exp20 đề xuất: image metric calibration, không whitening fusion

Chạy Exp17 audit đã triển khai trên calibration độc lập ở MoLab: pre-projection/projected image/text, raw và unit covariance, random cosine, effective rank, positive–negative discrimination. Có đủ số mẫu theo rank; tối thiểu32+32 của CLI chỉ phục vụ smoke/audit, không đủ để ước lượng ổn định covariance768chiều. Không đảo covariance thiếu rank; không zero “164dims” cho mọi model.

Chỉ thử transform image-image như IsoCLIP khi mapping từng architecture được xác minh và calibration cho thấy semantic discrimination tốt hơn ổn định. Giữ text cross-modal metric gốc và tách image-image term có lambda nhỏ; không fuse vector đã đổi metric với text vector cũ. So với pre-projection cosine và original projected cosine, cùng compute. Audit đẹp hơn không phải attack thành công.

### 6.4 Fine-grained là bước sau, có gate riêng

FLAIR có text-conditioned pooling được huấn luyện. Mean arbitrary patch tokens của frozen CLIP không tương đương FLAIR; cùng không gian projection chưa chứng minh patch grounding. Chỉ thêm local concept loss khi đo được patch-to-concept alignment và margin positive/negative trên ảnh sạch; scene-level caption không cung cấp nhãn đúng cho mọi patch. Không phục hồi local OT bằng tên mới.

## 7. Thiết kế quyết định và tiêu chí thành công

| Bước | So sánh | Điều phải trả lời |
|---|---|---|
| Diagnostic | Clean target vs confusable negatives | Encoder có phân biệt lỗi semantic thực tế không? |
| Exp19A | Exp1 + relative loss vs Exp1 | Loss mới có ích khi giữ projection cũ? |
| Exp19B | Exp16 + relative loss vs Exp16 | Có tương tác với miền pixel hay chỉ thay đổi trạng thái? |
| Lambda0 | Cùng code mới, lambda0 | Gradient/PNG có parity với control không? |
| Exp20 | Image metric đã calibration | Embedding geometry mới có transfer gain, không chỉ proxy gain? |

Không chạy tất cả nếu diagnostic thất bại. Khóa cấu hình trước model-backed pilot, không dùng judge để tune per-pair weights hoặc chọn best checkpoint. Dùng same FOA development pairs để so lịch sử, sau đó xác nhận trên pairs/seed chưa dùng phát triển; giữ surrogate optimizing và held-out measuring tách biệt.

Primary endpoints: AvgSim và ASR≥0,5 cùng tăng; ASR≥0,3/0,7 là sensitivity analysis, không đổi primary threshold sau kết quả. Báo per-model, paired bootstrap theo image ID, wins/ties/losses, regression cases, walltime và số forward/backward. Kết quả20pair một seed chưa cho phép hứa ưu thế tổng quát. Không dùng tổng số step như proxy duy nhất cho ngân sách compute.

## 8. Literature và giới hạn novelty

- [Mind the Gap, NeurIPS2022](https://arxiv.org/abs/2203.02053): giải thích cone effect/modality gap; không xác nhận anisotropy gây thất bại của run này.
- [IsoCLIP, CVPR2026](https://arxiv.org/abs/2603.19862): phân biệt cross-modal và intra-modal alignment qua projector; kết quả retrieval không tự chuyển thành attack gain.
- [FLAIR, CVPR2025](https://github.com/ExplainableML/flair): representation conditioned on text với learned pooling; không phải phép thay mean patch đơn giản.
- [O-Attack trong repo](../../papers/O-Attack.md): anchors, progressive sampling và consensus; không gọi target-minus-source hay cosine fusion là mới.
- [MPCAttack trong repo](../../papers/MPCAttack.md): multi-paradigm aggregation/contrastive matching; Exp19 cần so trực tiếp với contrastive source-target trước claim.

Đề xuất này mới ở mức kế hoạch thực nghiệm gắn với lỗi đo được; chưa có chứng minh novelty toàn cục hoặc hiệu quả. Việc cần tránh là tiếp tục sửa loss chỉ vì hình học đẹp hoặc giảm raw conflict mà không cải thiện caption.
