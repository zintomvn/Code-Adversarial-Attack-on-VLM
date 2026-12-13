# Cosine, AvgSim, ASR, noise và hard cases trong clip_eda_hypotheses.md

Nguồn đúng của báo cáo này là [outputs/analysis/clip_eda_hypotheses.md](../../outputs/analysis/clip_eda_hypotheses.md), không phải ledger cũ trong `outputs/analysis/experiment-reports/reports/` và không phải tập Exp16 n20. Báo cáo đọc và đối chiếu số liệu đã ghi trong nguồn; không chạy model hoặc tính lại correlation từ raw vectors. Các thư mục `DR/dec04_*`, `DR/dec05_*` được dẫn trong nguồn chưa được tìm thấy trong các thư mục artifact đã kiểm tra, nên không tuyên bố đã replay notebook hoặc xác minh raw của các EDA này. Các nhãn ngày Dec 4/Dec 5 dưới đây giữ theo tài liệu, không dùng để xác nhận thời điểm execution.

## 1. Kết luận chính

Cosine có tín hiệu dự báo score trên population lớn hơn, nhưng không phải một thước đo đủ cho transfer hoặc một quan hệ nhân quả. Ba kết quả phải phân biệt:

1. **Levels:** trong cùng method, pair có alignment cao thường có judge score cao hơn. Trên new500 subset n250, tương quan thường khoảng 0,3–0,45, không phải gần zero như Exp16 n20.
2. **Paired changes:** candidate tăng cosine nhiều hơn control trên một pair không bảo đảm tăng score tương ứng. OSRT10−MPC có rho của metric delta với score delta chủ yếu 0,05–0,15.
3. **Mean method effects:** dù tương quan delta từng pair yếu, mean shifts trên một cohort vẫn có thể cùng dấu và có CI rõ. Không suy “delta correlation thấp” thành “metric không có ích cho so sánh cohort”.

## 2. Cosine nào đang được đo?

- `a·t_f`: ADV với fused target của surrogate, `t_f = normalize(0,6 image + 0,4 caption)`.
- `a·i`: ADV với clean target image; `a·c`: ADV với caption target độc lập.
- `R`: signed target-orthogonal source alignment; `C = target cosine − R`.
- Surrogate B16/B32/g14 tối ưu ảnh. Held-out SO400M/SigLIP2-base/CLIP-L14 đo transfer, không tối ưu ảnh.
- Score là gpt-4o-mini chấm caption ADV với caption clean target do chính recipient tạo. AvgSim là mean score; ASR là tỷ lệ score ≥ 0,5.

Không đồng nhất raw cosine với centered cosine, image cosine với fused cosine, Spearman với Pearson, hoặc partial correlation với correlation chưa điều chỉnh. Không ghép các cohort có reference protocol khác nhau.

## 3. Bằng chứng correlation với AvgSim/score

| Phân tích trong nguồn | Population / điều kiện | Kết quả | Diễn giải đúng |
|---|---|---|---|
| ANISO-EDA | OSRT10, 250 new500 pairs; B16/B32/g14 | Raw fused-target rho Qwen 0,35/0,37/0,40; Gemma 0,29/0,36/0,32 | Alignment có association vừa phải với score |
| ANISO-EDA, centering | Cùng cohort và encoders | Qwen 0,40/0,39/0,41; Gemma 0,32/0,39/0,33 | Tăng nhỏ; chưa đạt tiêu chí tăng rõ trên ≥2 surrogate cho cả hai recipient |
| EDA2 | Ensemble centered target alignment, n250 | Qwen rho 0,45; Gemma 0,37 | Có tín hiệu ranking, chưa là bằng chứng tăng objective sẽ tăng native score |
| Transfer-gap EDA | n250; partial Spearman, control clean source–target similarity | Surrogate fused endpoint: Qwen 0,42 [0,30;0,52]; Gemma 0,34 [0,21;0,45] | Không chỉ do clean pair similarity trong mô hình control này |
| EDA3 | Held-out target alignment, control surrogate alignment | Partial rho 0,14–0,29, CI >0 trên 3 encoders ×2 recipients | Held-out mang thông tin ngoài surrogate fit: transfer thực sự quan trọng |
| Fusion EDA | n250; riêng image/caption, control thành phần còn lại và clean similarity tương ứng | Image side: Qwen 0,41 [0,31;0,51]; Gemma 0,33 [0,21;0,44]. Caption side: 0,11 [−0,01;0,24] /0,12 [0,00;0,25] | Image association mạnh và rõ hơn trong phép đo này; chưa cho phép bỏ text hoặc tự đổi fusion weight |

Đây là association giữa metric một ảnh và score của ảnh đó. Một score của từng recipient là quan sát đầu vào; AvgSim toàn method là scalar tổng hợp, không tự cung cấp correlation. Source không báo R², calibration error hoặc cross-validated accuracy cho các correlation trên; không đổi rho thành phần trăm explained variance.

## 4. Tại sao cosine tăng mà AvgSim vẫn không tăng?

Nguồn có hai cấp bằng chứng:

**Small-panel gate validity, 35 paired contrasts:** delta caption cosine với delta judge đạt rho 0,50 SigLIP2-base và 0,56 CLIP-L14; SO400M chỉ 0,11. Nhưng panel chỉ gồm hai kiểu OSR contrast, có cả dev-exposed cases.

**New500 n250, OSRT10−MPC:** delta caption cosine chỉ 0,05/0,08/0,11; delta image alignment 0,14/0,12/0,15; delta composite 0,11/0,08/0,15. Caption-delta CI chứa 0. Association mạnh trên small panel không được tái lập nguyên vẹn khi đổi method contrast.

Một phần level association là pair difficulty: R/image/C giữa hai method trên cùng pair tương quan 0,52–0,80; judge score tương quan 0,52. Các pair dễ cho method này thường cũng dễ cho method kia. Tuy vậy R/C vẫn có association sau control s·t và t·c, nên không nói toàn bộ tín hiệu chỉ là difficulty.

Mean effects vẫn có thể rõ: trên n250, judge ưu tiên OSRT10 hơn MPC khoảng +0,035 [0,017;0,054]; held-out caption means tăng +0,017/+0,019/+0,020 với lower bounds >0. Điều này không mâu thuẫn với correlation delta từng pair thấp.

Gate re-check báo direction-recovery AUC khoảng 0,75/0,81/0,90/0,97 với panel 6/12/24/48 pair ở SigLIP2-base/CLIP-L14. Đây là AUC phục hồi dấu method contrast trong simulation, **không phải AUC dự báo ảnh nào fail ASR**. Simulation chỉ có một contrast và chiều đảo, trên exposed cohort; không gọi là gate đã xác nhận cho mọi method tương lai.

## 5. ASR: có thể kết luận đến đâu?

Nguồn cho new500 toàn bộ 500 pair:

| Recipient / giao hai recipient | Failure score <0,5 | Success / ASR |
|---|---:|---:|
| Qwen | 83/500 | 417/500 = 83,4% |
| Gemma | 160/500 | 340/500 = 68,0% |
| Cả hai fail | 50/500 | — |
| Ít nhất một fail | 193/500 | Cả hai success: 307/500 = 61,4% |

Hai dòng giao tính trực tiếp từ 83+160−50; không phải một VLM mới. Binary disagreement là 143/500, gồm 110 Gemma-only failure và 33 Qwen-only failure. Điều này cho thấy model dependence mạnh; không gọi sự khác nhau ấy tự động là random noise.

Transfer-gap EDA báo failed pairs có surrogate fused cosine thấp hơn success: khoảng 0,772 so với 0,811 cho Qwen; 0,783 so với 0,814 cho Gemma. Đây là chênh lệch mean theo nhóm, hỗ trợ cosine có thông tin về failure, **không phải point-biserial correlation, ROC-AUC hoặc threshold classifier đã validation**.

File chưa cung cấp đủ bảng raw pairwise để tính lại correlation cosine với binary ASR, độ nhạy/độ đặc hiệu hoặc threshold tối ưu ở đây. Không dùng 0,81 làm cutoff chung: nó xuất hiện như success-group level trong hypothesis ADAPT1, chưa được kiểm chứng ngoài mẫu.

ASR còn che sự thay đổi chất lượng: source ghi sửa mọi hard pair chỉ tới score 0,5 vẫn để Qwen/Gemma dưới mục tiêu AvgSim. Vì vậy cần báo cả distribution score/AvgSim và ASR, không tối ưu duy nhất việc vượt ngưỡng.

## 6. Anisotropy đã được đo, nhưng không đủ giải thích thất bại

ANISO-EDA dùng pool 512 unused images và 200 LLaVA captions để ước lượng statistics. Raw mean cosine giữa ảnh không liên quan khoảng 0,49/0,47/0,38 trên B16/B32/g14; centering đưa về gần 0. Đây là bằng chứng common-mode anisotropy trong các instruments đó.

Top10 dimensions mang 82–88% **image mean vector**, không có nghĩa chúng mang 82–88% cosine của mọi cặp hoặc 82–88% thông tin semantic. Phải đo per-dimension pairwise contribution/covariance riêng nếu muốn phát biểu đó.

Centering thay đổi geometry và spread, nhưng association target cosine với native score chỉ tăng nhỏ, chưa qua tiêu chí đã khóa. CEN-OSRT cũng không có held-out support và native chưa đo. Không suy “anisotropy tồn tại ⇒ whitening/centering sẽ tăng ASR”. Kết quả Exp16 n20 trước đây không có population geometry, còn nguồn này có thêm bank-based EDA: hai phạm vi bằng chứng khác nhau.

## 7. Có noise không?

Có nhiều nguồn bất định cần tách:

1. **Attack/runtime variability:** source dùng khoảng ±0,01–0,02 như mức tham chiếu run-to-run trong một số held-out mechanism readouts. Không phải SD phổ quát của mọi cosine/judge; T60/CTPL còn ghi không có reboot-noise estimate cho contrast khác boot.
2. **Recipient/judge variability:** score rời rạc, caption và clean-reference có thể gây thay đổi outcome gần ngưỡng. Nguồn nhắc questionable references ở selected audits. Không có variance decomposition từ repeated judge ở mọi pair nên không định lượng chính xác bao nhiêu phần score delta là noise.
3. **Sampling và selection:** dev15 được chọn theo failure, nên re-run dễ tăng do regression to mean. Một gain ở nhóm đó không chứng minh cơ chế đặc biệt giúp hard pairs.
4. **Proxy bias:** một số caption cosine dùng chính bank đã nằm trong objective; held-out encoder không làm text bank tự trở thành độc lập. T60 tăng caption cosine mà native không tăng là counterexample cụ thể.
5. **Small samples/multiple testing:** n12/n20 có CI rộng; post-hoc caption-centering signal có 48 rows/cohort chưa adjustment. Không promote một phát hiện đơn lẻ chỉ vì CI sát loại 0.

Nguồn quy pair-delta correlation yếu phần lớn cho noise. Cách diễn giải thận trọng hơn là: có tín hiệu nhiễu và sampling rõ, nhưng thiếu repeated measurements để xác định tỷ lệ noise hoặc loại trừ heterogeneous true effects. Low correlation cũng có thể do proxy mismatch, range/ties hoặc method contrast, không chỉ noise.

## 8. Hard cases là loại gì?

**Under-optimization:** partial association giữa surrogate alignment và score vẫn dương sau control s·t; failures có endpoint alignment thấp hơn. Điều này phù hợp với under-optimization, nhưng không chứng minh thêm steps sẽ cứu được. Cần curve ở gần bước300: còn tăng hay plateau? ADAPT1 mới là hypothesis có điều kiện.

**Transfer gap:** held-out alignment bổ sung thông tin ngoài surrogate fit. EDA2d còn cho held-out R dương ở 95–100% E60, trong khi centered surrogate R đã âm ở 67–87%. Source suppression đạt trên surrogate không đồng nghĩa đạt trên encoder khác. Không trộn centered/raw numeric levels để coi đó là một khoảng cách cùng calibration.

**Far pairs:** failure-mode EDA n250 báo clean s·t với score có rho khoảng +0,18 Qwen/+0,23 Gemma; Gemma theo tercile low/mid/high đạt 0,49/0,53/0,60. Đây là xu hướng yếu-vừa, không phải mọi far pair đều fail. OSRT10 gain so MPC không phụ thuộc rõ s·t, nên chưa có method trong contrast này đặc biệt giải quyết far pairs.

**Wrong-object substitution:** v2 toàn500 có 243 failure recipient-items (83 Qwen+160 Gemma). Rule-based audit phân loại 163 substitution, 37 wrong-specifics, 27 source-leak, 16 other: tương ứng khoảng 67,1%/15,2%/11,1%/6,6% của failure items. Các categories provisional vì head-noun extraction yếu; không phải independent human labels. Không dùng phân tích v1 selected/250 để phủ định census v2. Số liệu gợi ý không chỉ giữ nhầm source: nhiều caption gọi một đối tượng thứ ba.

**Not every difficulty predictor is a lever:** DTA hard-pair lead không tái lập trên fresh80–99; confidence intervals rộng và hard-group gains không dương. Gradient conflict, perturbation magnitude và low-frequency share cũng chưa chứng minh là nguyên nhân độc lập. LOCAL_NCE có association local-residue làm premise nhưng mechanism không transfer, native Gemma giảm: biến một correlating metric thành loss không tự tạo hiệu quả.

## 9. Kết luận hành động từ đúng nguồn này

- Giữ surrogate cosine để theo dõi fit và chẩn đoán low-alignment failures, không dùng nó như chứng nhận semantic success.
- Đo riêng surrogate gain và held-out gain. Không tối ưu trực tiếp trên held-out encoders hoặc chọn pixel bằng held-out gradient; giữ vai trò đo lường.
- Muốn tăng budget cho low-cosine pairs, kiểm tra plateau trước và khóa stopping/budget rule trên calibration riêng. Không chọn 0,81 từ success group rồi gọi là threshold validated.
- Đánh giá image alignment cùng caption failure modes; không tăng text weight chỉ vì caption cosine nhìn hợp lý. Fusion EDA/T60 không ủng hộ bước nhảy đó.
- Báo method-level mean effect với paired CI bên cạnh per-pair correlations; dùng same-session matched controls khi có thể. Trên cohort mới cần giữ nguyên scoring-reference protocol.
- Không khẳng định anisotropy, raw gradient conflict hoặc noise là một nguyên nhân duy nhất. Đích nghiên cứu có dữ liệu mạnh nhất ở đây là làm **alignment thực sự transfer** và phân biệt underfit/plateau/substitution trước khi đổi loss.

## Liên kết nguồn theo mục

- [Benchmark và new500 hard-pair counts](../../outputs/analysis/clip_eda_hypotheses.md:9).
- [ANISO-EDA và EDA2](../../outputs/analysis/clip_eda_hypotheses.md:212).
- [Gate validity / EDA3](../../outputs/analysis/clip_eda_hypotheses.md:235).
- [Gate direction re-check](../../outputs/analysis/clip_eda_hypotheses.md:275).
- [Failure modes, diffusion hard-pair replication](../../outputs/analysis/clip_eda_hypotheses.md:350).
- [Transfer gap và fusion decomposition](../../outputs/analysis/clip_eda_hypotheses.md:373).
- [Failure-mode census v2](../../outputs/analysis/clip_eda_hypotheses.md:393).
