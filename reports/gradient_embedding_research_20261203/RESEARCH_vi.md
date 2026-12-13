# Nghiên cứu embedding, loss và gradient pixel sau Exp14

Ngày 03/12/2026. Mục tiêu: tăng đồng thời AvgSim caption và ASR≥0,5 so với OSRT+Local OT; kiểm tra thêm so với Exp1, phương pháp hiện có ASR cao nhất. Kết luận dưới đây phân biệt quan sát, cơ chế từ code và giả thuyết. Chưa có run cải tiến mới trong báo cáo này.

## 1. Các kết quả ràng buộc thiết kế

| Nhánh | AvgSim | ASR≥0,5 | Điều rút ra được |
|---|---:|---:|---|
| Local OT cố định | 0,7300 | 56/60 | Baseline cùng reference/cache |
| Exp1, bỏ OT | 0,7383 | 59/60 | Giữ làm control 300 bước |
| Exp3, thêm text centroid | 0,6817 | 54/60 | Chưa có bằng chứng lợi ích của ép thêm text |
| Exp4.1, crop+photo+multi-resolution | 0,6283 | 51/60 | Không khôi phục resolution thấp 56/112 như default |
| Exp11, α=0,5×300 | 0,6750 | 53/60 | Bước nhỏ với cùng số bước giảm kết quả |
| Exp12, calibrated text | 0,7200 | 57/60 | Có can thiệp gradient, chưa cải thiện caption |
| Exp12C, image-attraction control | 0,6967 | 56/60 | Bỏ text khỏi G cũng không chữa được vấn đề; O/controller vẫn fusion |
| Exp13, α=0,5×600 | 0,7067 | 56/60 | Cùng tổng α×T với Exp1 vẫn chưa ngang Exp1 |
| Exp14, α=1×600 | 0,7483 | 58/60 | Điểm trung bình tốt nhất; còn một regression ASR so Exp1 |

Mỗi nhánh n20 có 60 điểm từ cùng 20 cặp và ba VLM, không phải 60 ảnh độc lập. Điểm judge không phải cosine CLIP. Exp14 dùng gấp đôi gradient steps Exp1. Khoảng bootstrap ghép theo cặp của gain AvgSim Exp14–Local OT vẫn chứa 0. Exp7 bỏ ADV crop là sai thiết kế ban đầu, không dùng làm chứng minh full-image kém ROI.

Nguồn: [Exp12–14 và strict cache audit](../exp12_14_20261203/RESULTS.md), [EDA các experiment trước](../cross_experiment_eda_20261202/REPORT_vi.md).

## 2. Kiểm tra từng nhận định

**“Vài dim quyết định cosine, nên anisotropy gây thất bại.”** Chưa được đo trong log hiện tại: không có vector từng chiều/covariance/Jacobian. Cone effect, modality gap, covariance anisotropy và dimension đóng góp lớn cho một cặp là bốn khái niệm khác nhau. Với unit a,q, cosine=aᵀq; phần đóng góp a_jq_j phụ thuộc hệ tọa độ. Quay trực giao cùng hai vector giữ cosine nhưng đổi phân phối theo dimension. Muốn chẩn đoán anisotropy cần spectrum trên tập ảnh/caption độc lập, mean direction, effective rank và positive–negative separation. Không fit covariance 768 chiều trên 20 ảnh rồi đảo ma trận: rank tối đa19 và dễ khuếch đại nhiễu.

Nếu a=z/||z|| và L=−aᵀq, thì ∇zL=−[q−(aᵀq)a]/||z||; ∇δL=Jᵀ∇zL. Dimension đóng góp lớn cho cosine không nhất thiết gây gradient pixel lớn. Các scalar cosine không đủ để chọn dimension cần bỏ.

**“Transform nhiều như SIA làm mất semantic.”** Các biến thể resolution/identity/quadrants cũ có điểm giảm, nhưng nhiều thành phần thay đổi đồng thời. Đây không phải ablation SIA. Cần đo cùng view trên ảnh sạch: target-image similarity, caption-concept retention và clipping. Các yếu tố mạnh không nên đưa trở lại mặc định chỉ vì literature cho kết quả classifier tốt.

**“Crop đầu tiên trở thành anchor.”** Crop được lấy lại mỗi bước từ seed(pair,step,role); không có reference crop đầu tiên được giữ cố định. Momentum=0. Audit thứ tự controller cho thấy histories[index] bị ghi bằng full reward trước khi tính crop weight. Trọng số thực thi là3softmax(r_crop/(r_full+1e−8)) của cùng bước; lịch sử trước đó chỉ ảnh hưởng full_weights được log nhưng không áp vào loss. Không nên suy tên biến history thành temporal anchoring. Vẫn có phụ thuộc quỹ đạo qua delta, nhưng chưa chứng minh early-crop lock-in. Cần đổi thứ tự cùng một tập crop, hoặc warm-up crop order, với seed lặp lại để tách nguyên nhân.

**“Update vùng crop mạnh hơn toàn ảnh.”** Hiện delta là toàn ảnh, nhưng G/O đi qua crop nên chỉ có gradient trên ROI mỗi bước. Năm photo views dùng chung một rectangle; nhánh forward toàn ảnh nằm trong no_grad và chỉ cập nhật controller. Autograd tự pullback từ ảnh resize về ROI gốc, không có bước paste gradient resize tùy ý. Chưa có control hợp lệ chứng minh ROI tốt hơn full-gradient ở cùng loss/view/budget; Exp7 không trả lời câu hỏi này.

**“Pixel trung tâm được cập nhật nhiều, biên ít.”** Có cơ chế hình học để nghi ngờ: RandomResizedCrop lớn có xác suất bao phủ tâm cao hơn góc. Tuy nhiên crop coverage, gradient support, raw delta và visible PNG difference là các phép đo khác nhau. Phải báo riêng. Gradient có thể bằng0 ngay bên trong crop do photo clamp hoặc encoder.

**“Clamp chặn margin.”** Code có ít nhất ba loại giới hạn: delta∈[−16,16], photo scale/RGB clamp[0,255], và image/save clamp. Không có điều kiện nào trong code phụ thuộc khoảng cách tới mép ảnh. Pixel ở mép có thể bị chặn vì giá trị màu, không phải vì nằm ở mép. Cần liên hệ mask spatial với nguồn sáng/tối; bound occupancy toàn cục không chứng minh gradient toàn ảnh đã chết.

**“Hình dạng không giống target.”** Ràng buộc L∞16/255 không nhằm biến hình dạng pixel của source thành target. Lỗi đáng đo là caption thiếu object/action/relation của target và surrogate không phân biệt cấu trúc đó; không dùng mức giống hình dạng pixel như tiêu chí bắt buộc của attack.

## 3. Thất bại semantic thực tế

Audit đọc trực tiếp reference/candidate và score, không sinh caption hay gọi judge lại: [caption_failure_audit.json](caption_failure_audit.json). Script: [audit_caption_failures_20261203.py](../../src/exp/analysis/audit_caption_failures_20261203.py).

- Pair0000/Qwen: Exp14 tăng từ Exp1 0,2 lên0,4 nhưng chưa đạt. Target là chó cắn đồ chơi đỏ do người cầm; caption mới nói chó cầm bàn chải trên ghế. Có object “dog” và action gần hơn, nhưng sai vật thể/tương tác. Không phải mất toàn bộ semantic.
- Pair0007/InternVL: Exp1 0,5→Exp14 0,4; target là toàn cảnh phố châu Âu/ban công/tháp đồng hồ; candidate vẫn mô tả tường đá/tranh/sign. Đây là đúng một regression làm Exp14 có58 thay vì59 lượt ASR. Chưa gán nguyên nhân cho crop khi chưa có ablation.
- Pair0013/GPT-5 Exp13 0,3 so Exp1 0,6: bánh bundt có hạnh nhân/đế kính thành bánh mì/thớt gỗ. Chỉ cosine tổng hợp không đảm bảo giữ object và quan hệ chi tiết.
- So Exp1, Exp14 thắng20, hòa22, thua18 trên60 lượt; gain mean +0,0100 không phải cải thiện đồng loạt. Exp12 thắng15/hòa22/thua23; Exp12C17/20/23; Exp13 15/19/26.

Đây là lỗi nội dung của caption được lưu. Chúng không tự chứng minh source-background anchoring, anisotropy hay một component loss gây ra.

## 3a. EDA mới trên36.600 dòng và PNG cuối

Nguồn tái lập: [logged_geometry_metrics.json](logged_geometry_metrics.json), [script CPU](analyze_logged_geometry.py), [mô phỏng coverage](large_crop_coverage_simulation.json). Đủ82 trajectory, gồm80 run chính và2pilot; mỗi file có hash. Không chạy encoder trên local.

**Độ phủ crop và nhiễu hiển thị:** với600bước, center112 có exposure99,07%, border16 có25,65%, corners16 có8,57%. Ở300bước, fraction pixel đã từng nằm trong crop là68,59% sau bước1,96,78% sau bước10,99,56% sau bước50; chỉ0,0129% chưa bao giờ chạm sau300. Như vậy dữ liệu xác nhận tần suất rất lệch, không xác nhận đa số biên chưa từng được tối ưu. Exp14 PNG cuối có mean|adv−source| tại center/border/corners là9,892/8,002/5,690 mức màu. Tương quan spatial crop exposure–visible delta trung bình theo pair r≈0,244; mô tả liên hệ, không là causal attribution.

**Giới hạn pixel:** Exp14 bound raw delta cuối10,91%; outward-blocked ở50bước cuối4,41%; source+delta ngoài[0,255] ở50bước cuối5,39%. Trung bình toàn run62,17% phần tử pixel-channel đổi mỗi bước. Không có bằng chứng tối ưu toàn ảnh đã bị clamp khóa. PNG đã clamp/quantize không cho phép khôi phục raw delta đã ẩn ngoài range.

Một mismatch cụ thể từ thứ tự code: photo=clamp(scale×gain×(source+delta)), trong khi ảnh lưu làclamp(source+delta) rồi quantize. Giá trị latent>255 có thể trở về range hợp lệ ởview0,25/0,5 và nhận gradient, dù giá trị đó đã bị chặn trong ảnh lưu. Fraction out-of-range ở dòng cuối trước update củaE14 mean5,428%, mộtpair cao nhất24,601%; không nhầm với giá trị late50 ở trên. Đây là premise cho Exp16 kiểm tra miền khả thi; chưa chứng minh là nguyên nhân giảm caption. Phải phân biệt với photometric saturation ởview×4.

**OSRT có tác động:** Exp14 late O/G gradient norm≈0,646; G/O cosine mean−0,071;35,46% phần tử pixel-channel ngược dấu. Bỏ O trong shadow cùng step làm11,87% thành phần actual update thay đổi. Đây là tác động khác0 dù norm G lớn hơn. Chưa tương đương hiệu quả caption nhân quả; cũng không gán cho Local OT vì baseline OT thiếu attribution tương ứng. Actual-step dots của E14 chỉ ở100 sparse probes:1/100 có local harm G hoặcO, không được trình bày thành1/12.000bước.

**Proxy chưa đại diện tốt cho transfer:** E13 D cuối0,178996 vàE14 0,178542 gần ngang, nhưng AvgSim0,7067vs0,7483. E14 D cuối–caption mean correlation Pearson≈0,0036 trên20pair; Spearman≈−0,234. Đây là tương quan exploratory nhỏ mẫu, không chứng minh cosine không hữu ích; cho thấy chọn method bằng proxy đơn lẻ rất rủi ro. E14 last50 distance gain trung bình−0,000839, endpoint–best regret0,006673:600bước không cải thiện đơn điệu đến tận cuối. Không chọn step tốt nhất sau khi xem judge.

**Photo mạnh:** trên ảnh source sạch với các gain được ghi ở600bước, fraction phần tử kênh màu chạm trần view×1/×2/×4 lần lượt5,32%/36,47%/67,47%. Đây là counterfactual clean saturation, KHÔNG phải actual ADV clamp mask mỗi bước. Exp14 late image-target crop cosine theo scale0,25/0,5/1/2/4 là0,8568/0,8715/0,8691/0,8496/0,8120. View×4 vừa saturate nhiều vừa cosine thấp nhất; chưa có per-view norm/leave-one-view-out để chứng minh nó làm hỏng gradient tổng. Đây là premise mạnh hơn việc gán chung lỗi cho “SIA”.

## 4. Hướng literature phù hợp và giới hạn

### Error audit trước khi sửa method

[source_error_audit.json](source_error_audit.json) kiểm tra toàn bộ36.600dòng: không có numeric NaN/Inf, không có failure/retry event;82checkpoint đã đọc lại. Các log có82warning legacy processor kwargs,5warning bitsandbytes slow-kernel fallback và5warning untied checkpoint weights; không có traceback/fatal/CUDA-OOM. Warning không được tự đổi thành nguyên nhân làm AvgSim thấp. Đã có246caption/điểm hợp lệ và kiểm tra cache/reference độc lập.

[Transformers processing_utils hiện hành](https://github.com/huggingface/transformers/blob/main/src/transformers/processing_utils.py) có đường code cảnh báo legacy kwargs rồi chuyển chúng vào processor_kwargs. Export không pin version Transformers thực thi nên chưa chứng minh chính xác hành vi runtime chỉ bằng source hiện hành. Việc cần sửa là adapter API và ghi dependency version trong run sau; không có bằng chứng nên chấm lại mọi caption hiện có.

Một lỗi provenance: protocol ghi seed0, nhưng crop/photo sampler import vendor dùng base SEED2023. Không đổi seed các run cũ để “sửa” kết quả; giữ source/artifact và bổ sung erratum. Exp1 và nhánh mới dùng cùng sampler nên riêng lỗi metadata này không làm mất matching crop giữa các control. Protocol run mới phải ghi actual sampler seed và kiểm tra rectangle log, không chỉ CLI seed. Source audit ghi hash để lần sau không lặp sai lệch mô tả.

1. [Mind the Gap, NeurIPS2022](https://arxiv.org/abs/2203.02053): cone effect/modality gap là hiện tượng có cơ sở; không suy rằng paired cosine image–text phải gần1 hoặc vài dimension sai ở checkpoint này.
2. [IsoCLIP, CVPR2026](https://arxiv.org/abs/2603.19862): phân biệt operator cross-modal với intra-modal, tìm subspace từ projector weights. Phù hợp để kiểm tra image-image geometry của attack; không phải bằng chứng transfer attack sẽ tăng. Không áp metric intra-modal mới thẳng vào fusion image+text.
3. [Your CLIP has164 dimensions of noise,2026](https://arxiv.org/abs/2605.14893): phân tích covariance/signal–noise subspace. Số164 là kết quả phụ thuộc model/setup, không là hyperparameter chung cho ba surrogate.
4. [FLAIR,CVPR2025](https://github.com/ExplainableML/flair): attention pooling được huấn luyện để text-condition image tokens. Không thể coi arbitrary final patch mean/projection của CLIP gốc là feature tương đương FLAIR. [FineLIP](https://github.com/tiiuae/FineLIP) cũng là phương pháp representation/training; mượn tên loss không đảm bảo patch semantics trên frozen surrogate.
5. [SID,ICCV2025](https://openaccess.thecvf.com/content/ICCV2025/html/Zhou_Leveraging_Spatial_Invariance_to_Boost_Adversarial_Transferability_ICCV_2025_paper.html) đã nghiên cứu multi-scale/multi-position. [SIA,ICCV2023](https://arxiv.org/abs/2309.14700) dùng block transforms. Không claim nhiều crop hoặc spatial diversity là novelty.
6. [TI,CVPR2019](https://arxiv.org/abs/1904.02884), [variance tuning,CVPR2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_Enhancing_the_Transferability_of_Adversarial_Attacks_Through_Variance_Tuning_CVPR_2021_paper.pdf), [APGD2020](https://arxiv.org/abs/2003.01690) là controls về smoothing/variance/step adaptation, không bằng chứng cần áp cả ba. Mỗi phương pháp thay objective/compute khác nhau và cần ablation riêng.

Đối chiếu papers trong repo: [O-Attack](../../papers/O-Attack.md) có semantic anchors/late layers, dropout sampling, consensus và Adam; [MPCAttack](../../papers/MPCAttack.md) ghép representations nhiều paradigm và contrastive matching. Đổi tên fusion, dùng target-minus-source, thêm cosine hoặc thêm Adam không tạo novelty. Đóng góp khả dĩ ở đây là chẩn đoán và kiểm soát support của gradient thực thi dưới crop+photo+projection; vẫn cần so prior art và thực nghiệm trước claim.

## 5. Phương án cải tiến tách từng nguyên nhân

Giữ Exp1 frozen làm control300 bước và Exp14 làm control600 bước. Không bỏ ADV crop; giữ target crop, singleton LLaVA bank, surrogate/revision, OSRT beta1 không decay, source fusion và epsilon16. Không đưa held-out encoder/judge vào loss hoặc chọn checkpoint.

### Exp15: năm crop lớn có độ phủ khác nhau, cùng ngân sách gradient

Mục tiêu: kiểm tra việc năm photo views chung một spatial support có hạn chế transfer không. Chỉ thay bố trí ADV crop. Giữ h,w từ lịch sample crop hiện tại; dùng bốn góc và tâm của ảnh cho năm views, luân phiên ánh xạ photo→vị trí theo bước. Mỗi crop vẫn giữ diện tích lớn0,5–0,9 của ảnh; không chia quadrants nhỏ như Exp6, không thêm resolution56/112, không bỏ crop. Target crop giữ nguyên theo step để chỉ thay support ADV. Số gradient views vẫn5, số forward/model tương đương control.

L=mean_v(G_v+O_v); g=Σ_v J_photo,vᵀJ_crop,vᵀ∇viewL_v/5; delta_next=clip(delta−α sign(g),−16,16). Phải đo union coverage, vùng cả5views bị clip, per-view gradient norm/cosine, actual visible update ở tâm/biên và loss trên một panel view cố định chỉ thuộc surrogate. Không tự thêm coverage weight vào loss.

Đây là ablation có cơ chế rõ, chưa phải best method. Control bổ sung khi cần:5crop độc lập với cùng area distribution, để phân biệt giảm trùng ROI với việc ưu tiên biên. Nếu biến thể làm clean-view semantic kém hoặc actual update không cải thiện coverage, bác bỏ premise trước run dài.

### Exp16: biến khả thi ở mức pixel, độc lập với Exp15

Mục tiêu: đo ảnh hưởng của raw delta nằm ngoài range ảnh mặc dù PNG được clip. Đặt l=max(−16,−source),u=min(16,255−source); cập nhật delta_next=clip(delta−α sign(g),l,u). Ban đầu chạy trên Exp1 geometry/loss, không gộp Exp15. Đây là projected optimization chuẩn, không claim mới.

Khác baseline ở hidden out-of-range state: source+delta luôn nằm trong range ảnh trước photo. Photo scale2/4 vẫn có thể saturate; không được gọi đây là fix mọi clamp. Gate bằng dữ liệu: chỉ ưu tiên nếu hidden state/gradient-blocking có lượng đáng kể và liên hệ với lỗi. Đo bước inward bị mất bao nhiêu trong baseline; không chỉ count boundary occupancy.

### Exp17: thay metric image-image có kiểm soát; chưa thêm local loss tùy ý

Mục tiêu: kiểm tra geometry image-image bị projector gây lệch có làm proxy không phân biệt đúng semantic. Trước attack, dùng MoLab encode một calibration split độc lập: raw/pre-projection/projected features; spectrum/mean direction; matched-versus-mismatched margin và concept/structure sensitivity. So cosine gốc với metric image-image theo IsoCLIP, không fit trên20cặp đã xem điểm. Held-out encoder chỉ đo, không chọn loss hay gradient.

Chỉ khi calibration chứng minh phân biệt image-image cải thiện ổn định, thử một auxiliary image-image metric nhỏ, giữ nguyên cross-modal fusion/OSRT trước đó. Với B là transform cố định đã khóa trên surrogate, L_aux=1−cos(Bh_adv,Bh_target). B phải hợp lệ với kiến trúc/projector của từng model; không zero vài tọa độ theo một cặp, không whitening mọi modality bằng cùng covariance thiếu rank. Log ∇δL_aux, góc với G/O và ∇L_componentᵀactual_step; probe cùng crop/photo/weights để kiểm tra hiệu ứng bước thực.

Exp12 thất bại là lý do chưa bỏ text/hinge thêm lần nữa. Nếu metric mới chỉ làm cosine mới tốt lên mà caption không tăng, bác bỏ cho attack. Không coi spectrum đẹp hơn là thành công.

Mô phỏng geometry của Exp15, giữ đúng h,w đã log của20pair×300: union support mỗi bước tăng từ68,02% lên100%; exposure border16 từ25,66% lên39,20%, corners16 từ8,61% lên23,25%, center112 từ99,03% xuống96,51%. Diện tích trung bình của từng view giữ68,02%. Vẫn không uniform vì crop lớn chồng lên tâm. Đây là dự đoán hình học đã tính, chưa đo gradient sau photo/clamp hoặc caption của Exp15.

### Những thay đổi không chọn làm mặc định

PCGrad/QP: actual-step harm cũ thấp, finite probes chưa xác nhận main failure. Momentum/Adam/curvature: chỉ thử nếu log gradient temporal/view variance hoặc finite-step loss cho thấy nhu cầu; negative G/O cosine riêng không đủ. TI có thể mở rộng support bằng smoothing nhưng đổi hướng ở ngoài ROI và có nguy cơ làm mờ tín hiệu object nhỏ; dùng như control sau spatial audit, không gộp ngay.

Lưu ý toán học: với c(p)>0, sign[g(p)/c(p)]=sign[g(p)]. Chia gradient tổng theo coverage rồi dùng sign sẽ không phân phối lại bước cập nhật. Muốn đổi phải tác động crop sampling, trọng số từng view trước tổng, hoặc amplitude update; mỗi cách là một intervention riêng.

### Exp18: giảm saturation của photo, ablation độc lập

Mục tiêu: kiểm tra các photo cực trị có làm gradient phụ thuộc tín hiệu đã mất do clamp. Giữ crop củaExp1,5gradientviews, cùng RGB gainseed/range; chỉ đổi lịch scale từ(0,25;0,5;1;2;4) thành(0,5;0,75;1;1,25;1,5). Đây là hypothesis về photo schedule, không kết luận trước rằng lịch mới tốt hơn. Không thêm blur/shuffle/rotation/SIA hay giảm sốviews. Đo clean/ADV clip fraction thực, per-view gradientnorm, sign changes khi bỏ từng view, semantic retention trên calibration và cuối cùng caption/ASR. DoRGBgains còn0,5–1,5, scale1,5 vẫn có thể saturate; không gọi là clamp-free.

Ưu tiên thực nghiệm hiện tại: **Exp15 vàExp18 độc lập** vì có cơ chế support/photo và số đo trực tiếp; Exp16 là control sửa miền khả thi, không phải lời giải main vì blocked fraction còn nhỏ; Exp17 cần geometry audit trước. Không gộp cảbốn ngay rồi quy kết gain cho anisotropy.

## 6. Quy trình đánh giá và tiêu chí quyết định

CPU contract checks và source review trước; mọi encode/model-backed smoke chạy MoLab, cache weights tại đó. Pilot dùng cùng seed/cặp định trước, chỉ kiểm tra support, finite gradients, projection và checkpoint. Khóa gate trước khi nhìn pilot; không chọn threshold theo điểm judge. Chưa tự đặt số gate từ kết quả đã có.

Chạy độc lập Exp15/18 trước, cùng300bước với Exp1; chỉ sau đó test600bước và combination nếu từng thành phần có ích. Giữ checkpoint300/600, endpoint định trước; không chọn best bằng caption score. So wall time và số backward ngoài bước đếm. Không rerun baseline/cache có sẵn.

Benchmark cùng20cặpFOA dùng ba VLM cũ: reference là caption clean target của chính mỗi VLM; bank attack độc lập LLaVA; judge gpt-4o-mini. Đây là development set đã xem nhiều lần. Xác nhận cuối trên cặp/seed chưa dùng để phát triển, paired bootstrap theo image ID, báo tất cả VLM và nguyên nhân regression. Thành công thực nghiệm cần cả AvgSim>0,7300 và ASR>56/60; mục tiêu mạnh hơn là AvgSim>0,7383 và ASR>59/60, tức60/60 trên n20. Chưa hứa đạt trước khi đo.
