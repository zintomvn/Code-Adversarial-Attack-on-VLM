# Tóm tắt kết quả giả thuyết

## Bằng chứng cho Section III "Problem Analysis" (22/12/2026)

[Báo cáo](eda_problem_analysis_20261222/REPORT_vi.md) · [Kết quả](eda_problem_analysis_20261222/data/results.json). Tính lại từ caption và log có trước Exp26, không chạy model. Trên FOA 0–19 × 3 VLM, attack global giữ vật thể chính **97%** nhưng các concept còn lại giảm **86% → 55%** (−30,7 điểm, CI95 [−40,5; −20,1]; mốc sạch từ hai VLM độc lập là 71%). Prototype loss của Exp22 có cos(repulsion, local) **−0,156**, âm 20/20 cặp; Exp26 không lặp lại xung đột này nên không khẳng định cho mọi local loss.

## Exp29 N500 — ERT so với 6 baseline trên FOA 200–499 (20/12/2026)

[Báo cáo ngắn](exp29_ert_scale_ablation_20261213/BASELINE_COMPARISON_200_499_vi.md) · [Phân tích chi tiết từng VLM, 300 cặp](exp29_n500_per_model_analysis_20261220/REPORT_200-499.md) · [Phân tích gộp 500 cặp (0–499)](exp29_n500_per_model_analysis_20261220/REPORT_500.md) (kết quả tải về `outputs/exp29_n500_20261219/`). Giả thuyết: lợi thế của ERT trên FOA 0–199 vẫn giữ trên 300 cặp mới. ERT sinh trên MoLab (2 lane), baseline lấy từ `VLM-Adversarial-Attack-Benchmark` (1.800 ảnh khớp sha256, cặp nguồn/đích khớp 300/300), 4 VLM, reference là caption của chính VLM trên ảnh đích sạch, judge gpt-4o-mini. AvgSim: ERT **0,6383**, M-Attack-v2 0,5504, MPC 0,5480, FOA 0,4498, M-Attack 0,4270, X-Transfer-Paired 0,2172, AttackVLM 0,0234. ERT−M-Attack-v2 **+0,0878**, CI95 ghép cặp [+0,0722; +0,1037]; ERT−MPC +0,0903 [+0,0764; +0,1042]; ERT dẫn đầu ở cả 4 VLM. Khoảng cách với M-Attack-v2 gần như bằng nhóm 0–199 (+0,0889); bốn phương pháp đầu bảng đều thấp hơn 0,022–0,029 so với nhóm 0–199, nên nhóm 200–499 khó hơn nói chung (M-Attack gần như không đổi). Theo từng VLM, ERT hơn M-Attack-v2 / MPC: Gemma-4 +0,104 / +0,112, Qwen3-VL +0,074 / +0,056, InternVL3 +0,046 / +0,023 (cận dưới CI95 so với MPC chỉ +0,004), GPT-5.4 +0,127 / +0,169; ERT giữ 84% điểm khi sang GPT-5.4 (v2 73%, MPC 65%). Lợi thế lớn hơn ở cặp khó (proxy độc lập FOA+M-Attack: +0,118 so với v2 ở nhóm khó, +0,053 ở nhóm dễ). ERT thấp hơn v2 ở 24% cặp, thấp hơn MPC ở 20%. Gộp 500 cặp (Exp31 + Exp29): AvgSim ERT **0,6498**, M-Attack-v2 0,5615, MPC 0,5569; ERT−v2 +0,0882 [+0,0765; +0,0998], ERT−MPC +0,0929 [+0,0824; +0,1036]. 62,0% số cặp ERT đạt ≥0,5 trên cả bốn VLM, so với 36,2% (v2) và 31,2% (MPC). Lợi thế đồng nhất giữa khối phát triển 0–99 (+0,086), 100–199 (+0,091) và held-out 200–499 (+0,088 so với v2), hiệu giữa hai cohort −0,001 [−0,024; +0,022]; không thấy dấu hiệu tuning làm phồng kết quả, nhưng phép kiểm chỉ loại trừ được chênh lệch trên ~0,025. Mô tả, một judge, chưa hiệu chỉnh đa kiểm định; ảnh baseline do chủ benchmark sinh.

## Exp32 — ablation 10V, OT, ERT và MPC (19/12/2026)

[Báo cáo EDA](exp32_ablation_ot_mpc_20261219/exp_32_report.md) · [Dữ liệu và ảnh](../outputs/exp32_ablation_ot_mpc_20261219/). FOA 0–99 × 4 VLM, judge gpt-4o-mini: AvgSim 10V **0,64825**, OT **0,66150**, ERT **0,68350**, MPC **0,58875**. ERT−OT **+0,02200**, CI95 ghép cặp [+0,00725; +0,03700]; riêng InternVL OT cao hơn ERT. OT−10V +0,01325, CI95 chứa 0. A/B được sinh và chấm mới; ERT/MPC và reference dùng lại từ Exp31. Đã kiểm 400 ảnh và 1.600 điểm; phân tích mô tả, chưa điều chỉnh đa kiểm định.

## Novelty, so sánh 200 cặp và kế hoạch ablation (16/12/2026)

[Báo cáo](novelty_ablation_20261216/REPORT_vi.md) · [Bản nháp Methodology](novelty_ablation_20261216/METHODOLOGY_DRAFT_en.md). Tính lại từ điểm đã lưu, không chạy attack. FOA 0–199 × 4 VLM, AvgSim ERT **0,667**, M-Attack-v2 0,578, MPCAttack 0,570, FOA 0,476. Trên cặp 100–199, ERT hơn M-Attack-v2 +0,092, CI95 [+0,067; +0,117]. ρ 0,45 so với 0,15: +0,0245 [+0,009; +0,040] trên cặp 0–99, thăm dò. OSR tương đương việc xoay đích ra xa nguồn 18,43°, không phải loss mới. ERT chưa hơn OT (+0,004, CI chứa 0). Đề xuất bốn nhánh quyết định trên cặp 100–199: NO_LOCAL, OT_MATCHED, NO_OSR, SHUFFLED_GRAPH. **Chưa chạy.**

## Exp31 — ERT 200 cặp và tuning 100 cặp (14/12/2026)

[Kế hoạch thí nghiệm và phân tích Exp30](exp31_ert200_tune100_20261214/PLAN_vi.md) · [Trạng thái MoLab](exp31_ert200_tune100_20261214/EXECUTION_STATUS_vi.md). Exp30 hoàn tất 88 lượt, 4.400 bước ở 50 bước/lượt và đã qua kiểm ZIP/hash. `lambda_low` cho D trung bình thấp hơn baseline 0,00210 nhưng chỉ thắng 4/8 cặp; proxy E/R cũng thấp hơn. Tín hiệu chưa ổn định, nên giữ đủ 11 cấu hình OFAT cho tuning 300 bước trên 100 cặp. Kế hoạch tái lập ERT gốc trên 200 cặp. Cần tạo và khóa bank LLaVA cùng graph cho 100–199 trước khi mở shard mới.

## Phân tích chuyển giao Exp27–28 và thiết kế Exp30 (13/12/2026)

[Phân tích 1.040 điểm đã lưu](exp30_ert_tuning_20261213/ANALYSIS_vi.md) · [Thiết kế Exp30 hiện hành](exp30_ert_tuning_20261213/README.md). Exp27, ERT−OT ΔAvgSim +0,00375, CI95 [−0,02250 đến +0,02875]. Cả hai proxy E/R tăng trên 39/40 cặp nhưng chỉ 14 trong 39 cặp tăng AvgSim. Exp28, số cặp cùng đạt ≥0,5 trên cả bốn VLM là 68/100 với ERT và 38/100 với MPC, chênh +30 điểm phần trăm [19 đến 42]. Phân tích hồi cứu, giữ nguyên H4–H9. Exp30 chuyển sang thay từng tham số gradient, hàm mất mát và đặc trưng cục bộ. Giữ nguyên quang học, crop và các thành phần khác của Exp28.

## Exp28 — ERT so với MPC, bỏ PRAF theo yêu cầu người dùng (13/12/2026)

[Kết quả](exp28_head2head_20261212/RESULTS_vi.md) · [Trạng thái phạm vi mới](exp28_head2head_20261212/MOLAB_EXECUTION_STATUS.json). Tái sử dụng dữ liệu đã hoàn tất: ERT 100 ảnh, MPC 100 ảnh đã lưu, 1.200 caption và 800 điểm gpt-4o-mini trên bốn VLM; không chạy lại attack hoặc gọi API mới. AvgSim ERT/MPC **0,68125 / 0,59000**; ASR ≥0,5 **356/400 / 307/400**. **H8 PASS**: ΔAvgSim +0,09125, CI95 cụm theo cặp [+0,06599; +0,11700]; nhóm mới 60–99 +0,099375. ERT cao hơn MPC trên AvgSim của cả bốn VLM. **H9 không áp dụng** vì PRAF bị loại khỏi phạm vi theo user. Audit trực tiếp 200 receipt/PNG hash, RGB224, L∞≤16 và 30.000 dòng ERT PASS; ZIP raw caption/score và audit đã tải local, SHA/CRC đúng. Giữ nguyên lịch sử lượt gốc global error do PRAF smoke fail; không coi PRAF đã hoàn tất.

## MPC v? Exp27 tr?n FOA 20?59 ? ph?n t?ch h?i c?u 12/12/2026

[B?o c?o](mpc_exp27_comparison_20261212/RESULTS_vi.md) ? [Mapping v? ?i?m](mpc_exp27_comparison_20261212/mapping_scores.csv) ? [Audit](mpc_exp27_comparison_20261212/VERIFIER.json). Bundle `mpc_attack_full_bundle_v1` kh?ng ch?a 40 c?p t??ng ?ng; kh?i ph?c ?? t? `h57_mpc200_pack`, kh?p 40/40 hash RGB ngu?n???ch v? 40/40 PNG MPC v?i b?n ghi judge. Qwen chung: MPC/A/B/C AvgSim **0,6825 / 0,7325 / 0,7525 / 0,7675**; ASR ?0,5 **38/40 / 39/40 / 39/40 / 40/40**. C?MPC +0,0850, bootstrap CI95 [+0,0325; +0,1400]. **0/40 reference tr?ng nguy?n v?n**: ch? so s?nh l?ch s? c?ng ?nh, ch?a ph?i ki?m ??nh ph??ng ph?p ki?m so?t chung caption/reference. Kh?ng ch?y l?i model, attack ho?c judge; kh?ng c? gi? thuy?t t?i ?u m?i.


## Exp27 ERT transfer — hoàn tất attack và 240 điểm judge (12/12/2026)

[Kết quả](exp27_ert_transfer_20261212/RESULTS_vi.md) · [Audit raw](exp27_ert_transfer_20261212/FINAL_AUDIT.json) · [Trạng thái judge](exp27_ert_transfer_20261212/ASR_AVGSIM_STATUS.json). Hoàn tất 40 cặp FOA 20–59 × 3 nhánh × 300 bước, ba held-out, 320 caption và **240/240 điểm gpt-4o-mini**. Audit trực tiếp 120 receipt/36.000 dòng/360 PNG PASS; ZIP summary và ZIP judge đã tải local, SHA/CRC khớp. **H4 PASS**: ERT−10V ΔM=+0,00809, CI95 [+0,00237; +0,01377], thắng 31/40; **H5 UNCLEAR**: ERT−OT +0,00216, CI95 [−0,00368; +0,00827], thắng 18/40; **H6 PASS**, 33/40. AvgSim A/B/C gộp hai VLM = **0,73250 / 0,75000 / 0,75375**; ASR ≥0,5 = **79/80 / 79/80 / 80/80**. **H7 UNCLEAR**: C−A +0,02125, CI95 cụm theo cặp [−0,00375; +0,04625], nên chưa đạt gate H4&H7 để mở rộng. Qwen3-VL cải thiện rõ hơn; trên InternVL3, ERT kém OT về AvgSim. Không suy AvgSim từ held-out margin và không coi ASR gần trần là bằng chứng đủ.

## Exp26 CERT — output ghi hoàn tất 80/80, artifact chưa khôi phục (12/12/2026)

[Kết quả giữ từ notebook](exp26_cert_20261212/RESULTS_vi.md) · [Giới hạn audit](exp26_cert_20261212/FINAL_AUDIT.json). Output hoàn tất ghi 20 cặp × 4 nhánh × 300 bước, H1 PASS (ΔD 10V−Exp16=−0,0132), H2 UNCLEAR (Δcos CERT−OT=+0,0293; CERT>ERT ở 9/20 cặp), H3 PASS (entity +0,097, relation +0,140; 17/20 cặp đạt mỗi metric). **Chưa đạt gate H2&H3 để đi tiếp.** ERT có D/entity/relation trung bình tốt hơn CERT trên surrogate. **Số liệu làm tròn từ output lưu; sandbox hiện tại thiếu raw/ZIP nên chưa audit lại 80 receipt/24.000 dòng/PNG/CI.** Held-out: not_cached; chưa có caption/AvgSim/ASR. Không rerun attack khi kiểm tra. **Quyết định (12/12):** bỏ chi phí conflict (CERT giảm conflict mass ~5 lần nhưng cos(O,local) ở pixel không tăng; entity/relation/D kém ERT). Conflict local–OSR của Exp22 đã gần 0 ở mọi nhánh có nút lấy từ ảnh đích. ERT là ứng viên duy nhất, kiểm chứng ở Exp27 trên FOA 20–59 bằng encoder held-out. [Phân tích](exp26_cert_20261212/ANALYSIS_DECISION_vi.md) · [Thiết kế Exp27](exp27_ert_transfer_20261212/DESIGN_vi.md).

## Exp19 — bước cập nhật và momentum, hoàn tất 11/12/2026

[Kết quả và provenance](exp19_step_momentum_20261211/RESULTS_vi.md) · [Audit 20 lượt](exp19_step_momentum_20261211/FINAL_AUDIT.json). Hoàn tất 5 cặp FOA × 4 nhánh × 300 bước trên MoLab, parity đối chứng Exp16 đạt. D trung bình: a1/m0 **0,192870**; a2/m0 **0,198768** (**UNCLEAR**); a1/m0,9 **0,208451** và a2/m0,9 **0,217484** (**REJECT**). Momentum tăng RMS và hiệu suất đường đi nhưng làm D xấu hơn; không nhánh đạt gate đi tiếp. Giữ đối chứng hiện tại; điều kiện cả ba nhánh bị loại chưa đạt nên chưa bác bỏ phổ quát giả thuyết bộ tối ưu. Chỉ có proxy surrogate trên 5 cặp thiên về ca khó; **chưa đo held-out/caption/AvgSim/ASR**, chưa chạy 20 cặp. Report gắn bundle đã thực thi `84cd704f…`, phân biệt revision local sửa sau; ZIP gốc còn trên MoLab, audit và summary đã xuất local.

## MPC200 — phạm vi còn năm phương pháp, 06/12/2026

[Protocol](mpc200_comparison_20261206/PROTOCOL_vi.md) · [Trạng thái](mpc200_comparison_20261206/STATUS_vi.md) · [Audit cohort](mpc200_comparison_20261206/COHORT_AUDIT.json). Theo yêu cầu mới, bỏ Exp15; còn MPC, baseline Local OT, Exp1, Exp16 và H-CG1 A trên cùng 200 cặp MPC, caption Qwen3-VL/InternVL3/GPT-5 và judge gpt-4o-mini. Mục tiêu là 3.000 điểm judge. [MPC200 đã xác minh](mpc200_comparison_20261206/MPC_RESULTS_vi.md): đủ 600 điểm, AvgSim 0,672 và ASR >=0,5 bằng 536/600. Sandbox cũ đã bị thu hồi; đang khôi phục artifact và hàng đợi năm phương pháp, giữ bank LLaVA độc lập và các fingerprint cũ. **Chưa có bảng so sánh hoàn tất trên 200 mẫu.**

## Exp23 — thiết kế đo fusion và giả thuyết hình nón

[Thiết kế](exp23_fusion_geometry/DESIGN_vi.md) · [Kết quả hồi cứu](exp23_fusion_geometry/RESULTS_vi.md). Trên 12.000 dòng Exp1/Exp16, cả 40 quỹ đạo đều đổi góc cực trong 50 bước cuối. Với cặp 0011, log vẫn tương thích với đường kính góc từ 0,57° đến 72,03° ở Exp1. Bốn cách biểu diễn hòa 15/15 trong truy hồi ảnh sạch GT-EDA. Đã đo trên CPU từ dữ liệu lưu, chưa có lượt chạy Exp23 trên MoLab.

## Phép chiếu pixel của Exp16 và hội tụ so với Exp1 — 05/12/2026

[Phân tích ghép cặp, độ dốc và đóng góp gradient](fusion_error_geometry_20261205/EXP1_EXP16_CONVERGENCE_vi.md). Trên 12.000 dòng quỹ đạo, cosine cuối của Exp16 cao hơn Exp1 trung bình 0,00084, khoảng bootstrap 95% từ −0,00292 đến +0,00468. Trong 50 bước cuối, độ dốc cosine dương ở 17/20 cặp Exp1 và 19/20 cặp Exp16. Gradient ảnh đóng góp 58,4–85,5% theo hướng gradient global ở ba endpoint Exp16 có đủ dữ liệu tách nhánh. Báo cáo nêu điều kiện hình học cần để cosine đạt 1.

## Thành phần sai số của fusion ảnh–caption — 05/12/2026

[Phép phân rã và kiểm tra trên log](fusion_error_geometry_20261205/REPORT_vi.md). Trên 18.000 dòng E11/E12/E12C, ba thành phần tái tạo D với sai số dưới 1,14 × 10⁻⁷. Ở bước 300, phần ngoài mặt phẳng ảnh–caption chiếm 52,6–60,7% D trung bình tùy nhánh. Trục caption giải thích 68,6% mức giảm D của E12 so với E12C. Chênh AvgSim là +0,0233, khoảng bootstrap ghép cặp 95% từ −0,0233 đến +0,0717. Cosine đối xứng có mốc tự so bằng 1 và tương quan hạng với AvgSim thấp hơn fusion gốc ở cả ba nhánh. Phân tích hồi cứu trên kết quả đã lưu.

## AvgSim và số cặp đạt ngưỡng trên cả ba VLM — 05/12/2026

[Thí nghiệm hồi cứu trên điểm đã lưu của E1 và E16](foa_joint_caption_agreement_20261205/REPORT_vi.md). AvgSim tăng từ 0,7383 lên 0,7433, trong khi số cặp FOA đạt trên cả ba VLM giảm từ 19/20 xuống 16/20 theo ngưỡng ≥ 0,5 của repo. Khi áp dụng > 0,5 lên cùng điểm, mỗi nhánh đạt 14/20 cặp, trong đó 12 cặp trùng nhau. Kết quả mô tả độ nhạy của benchmark trên panel lịch sử.

## Đường biên của nhiễu và độ đặc hiệu với cảnh đích — 05/12/2026

[Nghiên cứu trên 20 cặp Exp16 và đối chiếu năm paper](target_shape_specificity_20261205/REPORT_vi.md). Trên PNG đã lưu, tương quan không gian giữa độ lớn gradient của nhiễu và biên đúng đích trung bình là 0,0101, so với 0,0187 ở 19 đích khác và 0,2212 ở đúng nguồn. Chưa thấy ưu thế của đúng đích tại cùng tọa độ. Hai ảnh có thể đặt vật ở vị trí hoặc tỷ lệ khác nhau. Báo cáo đề xuất phép chấm mù để kiểm tra caption có phân biệt được hai cảnh cùng loại vật. Phần chấm mù chưa thực hiện.

## Thiết kế coarse-grained cho transfer của OSR — 05/12/2026

[Tổng hợp paper, insight và hai giả thuyết](coarse_grained_transfer_design_20261205/REPORT_vi.md). Đối chiếu năm paper trong repo và nguồn gốc; giữ OSRT_NOLOCAL làm control mới, tách khỏi panel E1/E16 lịch sử. Đề xuất H‑CG1 về lookahead giữa training surrogates và H‑CG2 về target-calibrated image response qua photo views; có control equal-compute, EOT/invariance, ranh giới prior art và tiêu chí bác bỏ. **Chỉ nghiên cứu/thiết kế, chưa triển khai hoặc chạy; chưa có gain AvgSim/ASR mới.**

## Embedding, pixel và loss trên cùng cặp FOA — 05/12/2026

[Báo cáo và phép đo tái lập](image_embedding_method_synthesis_20261205/REPORT_vi.md). So E15/E16/E18/E22A2 với Exp1 trên 20 cặp. Ở cặp 0009, cả bốn nhánh đều cải thiện proxy toàn ảnh trong khi AvgSim của cặp giảm. Báo cáo phân biệt bằng chứng về miền pixel, tác động của local loss lên OSR và kết quả caption theo VLM. Phép đo dùng endpoint đã lưu.

## Cơ chế loss/cosine và caption mismatch — 05/12/2026

[Báo cáo và diagnostic MDIAG01](proxy_failure_mechanism_20261205/README.md). Đã khôi phục Exp1 raw20pair/6.000dòng và chạy saved-endpoint diagnostic Exp16 trên3pair tạiMoLab, không rerunattack/caption/judge. D parity≈10⁻⁸; feasible0,25pixel probes cho D và frozenG+O ngược chiều ở2hardcases. Loss/monitor mismatch được đo trực tiếp; chưa chứng minh localminimum/anisotropy/conflict gây caption failure. Có full loss curves Exp1 mới từ rawgốc, thay cho compact-only historical view.

## Nghiên cứu transfer sau Exp22 — 04/12/2026

[Audit và thiết kế Exp23/Exp24](transfer_redesign_after_exp22_20261204/README.md). Quét đủ 6.000 dòng/120 current-panel probes: local giảm tốt hơn base ở 120/120 probe nhưng G/O kém bước base ở 84/115 probe tương ứng. Đề xuất finite-step local budget để kiểm tra opportunity cost, rồi kiểm tra pre-projection representation tách biệt. Chưa chạy mới, chưa xác nhận nguyên nhân giảm caption, hiệu quả hoặc novelty.

## Exp22A2 local image alignment — hoàn tất 04/12/2026

[Kết quả và kết luận giả thuyết](exp22_slcg_20261204/RESULTS_vi.md). Đủ 20 mẫu × 300 bước, caption và evaluation trên ba VLM; AvgSim 0,7167 và ASR ≥ 0,5 bằng 55/60, thấp hơn baseline 0,7300 và 56/60. Qwen tăng nhẹ, InternVL3 và GPT-5 giảm. Local Euclidean có tác động update trong pilot nhưng chưa cải thiện transfer tổng thể; nhánh centered-profile không đạt materiality gate nên không chạy production. Không chạy lại attack khi phục hồi lỗi CLI evaluation.

## Exp22: triển khai subset image-only local metric (04/12/2026)

[Protocol chạy](exp22_slcg_20261204/RUN_PROTOCOL.md) · [Review CPU/source](exp22_slcg_20261204/CPU_REVIEW.md). Hai nhánh exploratory dùng cùng projected patches, full-target K10 teacher, clean-source assignment và mask; chỉ đổi Euclidean/profile metric. Giữ G/O của Exp1, lambda1 cố định; hai metric không gradient-strength-matched. Không gán stable multi-view teacher hoặc pre-projection của full design cho lượt chạy này. GPU smoke/materiality và kết quả caption phải được xác minh riêng ở MoLab.

## Image-only local alignment redesign (04/12/2026)

[Thiết kế SLCG](image_alignment_redesign_20261204/DESIGN_vi.md) · [Bằng chứng và review](image_alignment_redesign_20261204/README.md). Bỏ concept/confuser/text grounding khỏi hướng mới. Candidate giữ control G/O, nghiên cứu visual pre-projection patches, target teacher ổn định qua view, correspondence từ clean source và local metric. Có control Euclidean cùng correspondence, projection và compute; chưa chạy và chưa xác nhận novelty hoặc transfer gain.

## Thiết kế local alignment sau audit (04/12/2026)

[Exp21 — CCEM](local_alignment_design_20261204/DESIGN_vi.md) · [Đối chiếu prior art và ghi chú triển khai](local_alignment_design_20261204/README.md). Đọc đủ năm tài liệu trong papers và kiểm tra nguồn chính thức liên quan. Candidate dùng local contrastive evidence profiles với teacher có điều kiện theo crop; giữ global/OSRT gốc. Có grounding gate, control mean/profile/eligibility/teacher và equal-compute caveat. Chưa triển khai, chưa xác nhận transfer gain hoặc novelty.

## Quét log và tổng hợp problem để cải tiến ASR/AvgSim (04/12/2026)

[Báo cáo Markdown](final_log_problem_audit_20261204/REPORT_vi.md) · [HTML](final_log_problem_audit_20261204/REPORT_vi.html) · [Ma trận thất bại](final_log_problem_audit_20261204/failure_matrix.csv). Quét lại 42.000 dòng raw hợp lệ, xác minh nguồn và đọc compact/snapshot ở các run thiếu raw. Tổng hợp 660 điểm của 11 nhánh: hai pair 0000/0007 chiếm 28/49 lượt thất bại. Báo cáo phân biệt cơ chế có tác động với hiệu quả caption, nêu phản ví dụ về proxy/conflict/coverage và ưu tiên diagnostic trước khi thêm loss mới. Không chạy model hoặc sửa optimizer.

## Chẩn đoán từng experiment 300 bước (04/12/2026)

[Mục lục11report](per_experiment_diagnostics_20261204/README.md) · [Tổng hợp và so cùng sample](per_experiment_diagnostics_20261204/SYNTHESIS.md). Bảng20mẫu/report, loss/cosine/gradient/pixel diagnostics, case caption và provenance. Phân tích trực tiếp42.000dòng raw ở7nhánh; baseline/Exp1/Exp2/Exp3 ghi rõ giới hạn endpoint/compact/snapshot. Loại các run600bước và lỗi theo yêu cầu. Không chạy thêm model hay sửa attack.

## Embedding/loss synthesis sau Exp18 (03/12/2026)

[Báo cáo Markdown](embedding_loss_synthesis_20261203/REPORT_vi.md) · [HTML](embedding_loss_synthesis_20261203/REPORT_vi.html) · [EDA log](embedding_loss_synthesis_20261203/EDA_FINDINGS.md) · [Caption ghép cặp](embedding_loss_synthesis_20261203/CAPTION_FINDINGS.md). Tổng hợp các run hợp lệ đã lọc và phân tích mới18.000dòng/60run. Exp16 có AvgSim cao nhất trong nhóm, Exp1 có ASR≥0,5 cao nhất; chưa có thay đổi loss/embedding chứng minh ưu thế đồng thời. Exp19/20 là thiết kế đề xuất có gate, chưa chạy. Các lỗi vận hành đã tách khỏi failure semantic; không suy anisotropy từ scalar cosine.

## Research gradient/embedding sau Exp14 (03/12/2026)

[Evidence và thiết kế Exp15–18](gradient_embedding_research_20261203/RESEARCH_vi.md). EDA 36.600 dòng/82 run phân biệt crop coverage, visible pixel delta, clamp, OSRT influence và proxy–caption gap. Chưa có kết quả thực nghiệm mới. Có audit warnings/provenance seed; không kết luận anisotropy từ scalar logs.


## Exp12-14 completed (03/12/2026)

[Results and hypothesis conclusions](exp12_14_20261203/RESULTS.md) - [Verified original summaries](exp12_14_20261203/final_results_check.json). All four arms completed attack/caption/judge on the same 20 FOA pairs. E14 mean similarity 0.7483, ASR >=0.5 58/60; fixed baseline 0.7300 and 56/60; Exp1 0.7383 and 59/60. The text-calibration intervention passed its materiality gate but did not beat baseline/Exp1. Exact clean-target references and baseline caption/score reuse were verified.

## EDA tổng hợp chuỗi Exp1–Exp11 — cập nhật 03/12/2026

[Báo cáo Markdown](cross_experiment_eda_20261202/REPORT_vi.md) · [Báo cáo HTML](cross_experiment_eda_20261202/REPORT_vi.html) · [Bảng kết quả](cross_experiment_eda_20261202/experiment_summary.csv).

Đã tổng hợp19.200 dòng trajectory gốc cùng compact audit có provenance; các run n2, n20, raw thiếu và Exp7 sai yêu cầu được tách rõ. Exp1 vẫn đạt AvgSim0,7383/ASR59 trên60 lượt, so baseline LocalOT0,7300/56 trên60. Actual-step harm Exp11 chỉ1,72%; E8 không đạt gate nên chưa có bằng chứng coi gradient conflict là main failure. Exp11 vẫn tiến bộ cuối run, nhưng step0,5×300 khác ngân sách cập nhật Exp1. Đề xuất Exp12 hiệu chuẩn text attraction theo target cùng crop, có control image-only; Exp13/14 kiểm tra horizon600 cùng compute. Các phương án này chưa chạy, chưa claim hiệu quả/novelty. Xem report để biết dữ liệu còn thiếu và giới hạn suy luận embedding.

## OSRT-V2 text_temporal trên 50 cặp FOA

Hoàn tất ngày 29/11/2026 lúc 11:51:59, giờ Bangkok. Nhánh text-only dùng readout token text điều kiện hóa bởi patch ảnh, centroid năm caption LLaVA độc lập, 15 view, temporal decay cho OSRT và delta toàn ảnh. Chạy đúng các cặp `0000–0049`, seed 0, 300 bước, bước cập nhật 1 pixel và L∞ ≤16/255. Endpoint đánh giá là PNG cuối bước 300; ảnh best-anchor chỉ dùng chẩn đoán. Ba CLIP surrogate tối ưu ảnh; caption của các VLM đánh giá không đi vào optimizer.

Mỗi VLM sinh 50 caption đích sạch và 50 caption ảnh đối kháng. GPT-4o so caption adv với caption đích sạch của chính VLM đó; response model được ghi nhận là `gpt-4o-2024-08-06`. Đã có đủ 300 caption và 150 điểm hợp lệ.

| VLM | Điểm trung bình | Điểm ≥0,3 | Điểm ≥0,5 | Điểm ≥0,7 |
|---|---:|---:|---:|---:|
| Qwen3-VL-8B | 0,704 | 50/50 | 45/50 | 37/50 |
| InternVL3-8B | 0,688 | 50/50 | 48/50 | 32/50 |
| GPT-5 | 0,716 | 50/50 | 50/50 | 38/50 |
| Gộp | 0,7027 | 150/150 (100%) | 143/150 (95,33%) | 107/150 (71,33%) |

Đây là kết quả một cấu hình trên một seed, chưa so sánh trực tiếp với hai lịch distance/gradient hoặc biểu diễn concat. Judge khác báo cáo lịch sử dùng mini, nên không lấy chênh điểm lịch sử làm tác động nhân quả của V2. Một lỗi trùng khóa log judge đã được sửa bằng cách đổi tên metadata victim thành `caption_model`; tái sử dụng caption đã lưu, không chạy lại attack hay đổi rubric.

[Bảng tổng hợp](../outputs/osrt_v2/text_temporal_results/summary.json) · [150 điểm từng mẫu](../outputs/osrt_v2/text_temporal_results/score_rows.json) · [Receipt hoàn tất](../outputs/osrt_v2/text_temporal_results/final_report.json) · [Thiết kế](../docs/research/hypo/2026-11-29-osrt-v2-attack-n50.md) · [MoLab](https://molab.marimo.io/notebooks/nb_i3ncXds1evRTzCCSjVY77d)

## OSRT không local OT trên 50 cặp ảnh

Thí nghiệm kiểm tra cách gộp các lớp text CLIP và tỷ trọng text trong global loss. Cả hai nhánh dùng cùng caption bank LLaVA, seed 0 và giới hạn nhiễu L∞ = 16/255. CLIP B16, B32 và LAION g14 tối ưu ảnh. CLIP ViT-L/14-336 held-out dùng để sàng lọc.

Vòng sàng lọc chạy 12 cấu hình trên các cặp 0000, 0001 và 0002, mỗi cặp 120 bước. Cấu hình đứng đầu của mỗi cách gộp lớp chạy tiếp trên 50 cặp FOA có ID 0000–0049, mỗi cặp 300 bước. Mỗi VLM sinh caption ảnh đích riêng. `gpt-4o-mini` chấm thành công khi điểm tương đồng đạt ít nhất 0,3.

| Cách gộp lớp | Tỷ trọng text | OSRT β | CLIP held-out | InternVL3-8B | Qwen3-VL-8B | Gemma 3 4B Q4_K_M | ASR gộp VLM | Điểm VLM trung bình |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 lớp giữa + lớp cuối | 0,4 | 1,0 | 50/50 | 49/50 | 50/50 | 48/50 | 147/150 (98,00%) | 0,6700 |
| 3 lớp giữa + lớp cuối | 0,6 | 1,0 | 50/50 | 49/50 | 49/50 | 45/50 | 143/150 (95,33%) | 0,6187 |

Cấu hình 1 lớp giữa, tỷ trọng text 0,4 đạt ASR cao hơn 2,67 điểm phần trăm. Khi chỉ tính 47 cặp ngoài vòng sàng lọc, kết quả lần lượt là 139/141 và 135/141. Hai cấu hình khác nhau ở cả cách gộp lớp và tỷ trọng text, nên kết quả đo hiệu quả của tổ hợp tham số.

[ZIP chứa ảnh, caption, điểm từng mẫu và bảng xếp hạng](../outputs/v5/S2PA_OSRT10_layer_sweep_n50_heldout_v2/S2PA_OSRT10_layer_sweep_n50_heldout_v2_results.zip) · [Notebook MoLab](https://molab.marimo.io/notebooks/nb_4nC4t2RBrqcxzYtwNAKqQj)

## So sánh A với Local OT trên cùng 50 cặp

A dùng 1 lớp giữa và lớp cuối, tỷ trọng text 0,4 và OSRT β = 1,0. Local OT dùng ảnh S2PA_OSRT10 đã lưu. Cả hai dùng cùng caption tham chiếu theo từng VLM và cùng ngưỡng `gpt-4o-mini` ≥ 0,3.

| VLM | A | Local OT |
|---|---:|---:|
| InternVL3-8B | 49/50 | 50/50 |
| Qwen3-VL-8B | 50/50 | 50/50 |
| Gemma 3 4B Q4_K_M | 48/50 | 49/50 |
| ASR gộp | 147/150 (98,00%) | 149/150 (99,33%) |

Local OT cao hơn 1,33 điểm phần trăm. Hai phương pháp tạo ảnh dùng hai caption bank LLaVA khác nhau, với 45/100 caption trùng nhau, nên kết quả phản ánh hai pipeline hoàn chỉnh.

## EDA về cosine, lớp text và độ ổn định theo view

Trên 50 cặp đã lưu, Local OT đạt 149/150, 138/150 và 108/150 ở các ngưỡng điểm 0,3, 0,5 và 0,7. A lần lượt đạt 147/150, 136/150 và 85/150. Bootstrap ghép cặp 10.000 lượt lấy mẫu theo ID ảnh, giữ ba VLM cùng nhóm, cho khoảng 95% từ −1,33 đến +4,00 điểm phần trăm cho chênh lệch tại ngưỡng 0,3. Khoảng này chỉ phản ánh biến động khi lấy mẫu lại 50 cặp đã có.

Trong hai cấu hình vòng cuối của sweep lớp text, cả hai đạt 50/50 trên CLIP held-out. Tương quan Spearman giữa biên cosine held-out và điểm chấm trên từng VLM nằm trong khoảng −0,18 đến +0,24. Cả hai cấu hình vào vòng cuối đồng thời khác tỷ trọng text và cách gộp lớp. Dữ liệu không tách được ảnh hưởng riêng của hai yếu tố.

Trong EDA ảnh sạch, khi tăng từ một lên ba caption, cosine với centroid của bộ caption tăng từ 0,869–0,909 lên 0,955–0,969 trên bốn CLIP. Centroid tham chiếu chứa cả các caption được chọn, nên kết quả mô tả độ ổn định nội bộ. EDA này có 100 nhóm ảnh độc lập và không có cặp nguồn–đích được xác nhận.

Các phép đo cross-view như cosine ảnh, Sinkhorn tĩnh, Chamfer, cosine trung bình patch và RBF MMD đều đạt AUC 1,0 trên 30 nhóm EDA held-out ở cả bốn CLIP. Benchmark này đã bão hòa. Báo cáo không có gradient theo bước hay so sánh động giữa các lịch augment.

Để đo độ bền, phân tích điểm liên tục và nhiều ngưỡng trên ảnh đã lưu, thay vì chỉ đếm thành công ở ngưỡng 0,3. Với augment, dùng cùng biến đổi cho ảnh sạch và ảnh đã lưu, rồi đo mức giữ nội dung đúng của caption trên từng VLM. Có thể dùng độ lệch cosine toàn ảnh và patch làm chỉ báo cho bộ phát hiện mất nhất quán, sau khi hiệu chuẩn tỷ lệ báo nhầm trên ảnh sạch. Với gradient, ưu tiên kiểm tra hậu nghiệm các log sẵn có về giá trị không hữu hạn, chuẩn gradient và tỷ lệ pixel chạm giới hạn. Các phép đo này có thể phát hiện run lỗi và mô tả độ nhạy, nhưng không xác nhận hiệu quả của một loss thay thế.

[Báo cáo EDA hình học](../outputs/analysis/embedding-text/gt_eda_embedding/gt_eda_embedding/report.md) · [Dữ liệu sweep lớp text](../outputs/analysis/embedding-text-layers/19813135-16839-rVfGFEfu.zip) · [Điểm từng cặp A và Local OT](../outputs/v5/S2PA_OSRT10_released_local_ot_vs_a_n50/S2PA_OSRT10_released_local_ot_vs_a_n50_results.zip)

## Audit 20 cặp FOA đã lưu

Audit chọn 20 ID liên tiếp từ 0000 đến 0019 và đọc 120 điểm đã lưu từ bộ so sánh n50. Cả 40 PNG của A và Local OT đều khớp với artifact nguồn tương ứng và có L∞ = 16/255. Caption tham chiếu của mỗi VLM giống nhau giữa hai nhánh và được đối chiếu với cache của chính VLM đó. Judge trong bộ này là `gpt-4o-mini-2024-07-18`.

| Chỉ số | A | Local OT |
|---|---:|---:|
| Điểm trung bình | 0,675 | 0,715 |
| Điểm ≥ 0,3 | 59/60 | 60/60 |
| Điểm ≥ 0,5 | 54/60 | 55/60 |
| Điểm ≥ 0,7 | 36/60 | 46/60 |

Chênh điểm trung bình là +0,040, với khoảng bootstrap ghép cặp 95% từ −0,005 đến +0,092. Mỗi lần lấy mẫu lại giữ cả ba VLM theo cùng ID cặp. Hai pipeline dùng caption bank khác nhau. Archive có log judge và receipt ảnh, đủ để kiểm tra kết quả cuối. Trajectory gradient theo bước cần artifact từ lượt tối ưu gốc.

Đối chiếu hash trên 40 ảnh sạch cho thấy bank EDA 10 caption không có ảnh trùng với pilot. Bank LLaVA của lượt đối chiếu cũ có đúng một caption cho mỗi ảnh. Pilot mới cần bank độc lập gắn với manifest của đúng 40 ảnh để đánh giá chủ thể, hành động, quan hệ và bối cảnh.

[Kết quả audit từng cặp](../outputs/v5/S2PA_OSRT10_frozen_audit_n20/audit.json)

## Caption độc lập trên 40 ảnh sạch của pilot

Pilot đã đối chiếu SHA-256 của toàn bộ 40 ảnh nguồn và đích sạch với receipt FOA. Bank mới dùng LLaVA 1.5 7B trên MoLab, với 5 lần lấy mẫu từ prompt generic và 5 prompt chuyên biệt trên mỗi ảnh. Thiết kế này có đối chứng riêng cho số caption và nhóm prompt ở cùng số caption. GT-EDA Lite ghi nhận gain cosine ảnh–centroid `0,0409–0,0572` khi tăng từ 1 lên 10 caption theo prefix. Pilot bổ sung chấm độ đúng của từng mệnh đề trên ảnh để kiểm tra lợi ích thực tế của bank. [GT-EDA Lite](../outputs/analysis/embedding-text/GT_EDA_Report_Lite/REPORT.md) · [Kế hoạch MoLab](../docs/research/hypo/2026-11-27-foa-n20-caption-consistency-molab.md)

Bank LLaVA đã chạy xong trên MoLab. Smoke test kiểm tra 2 cặp, sau đó lượt đầy đủ tiếp tục từ bốn ảnh đã xác minh. Lượt đầy đủ thu được 400 caption khác nhau trong phạm vi từng ảnh trên 40 ảnh, gồm 399 caption kết thúc EOS và một caption chạm giới hạn token. Năm lượt lấy mẫu bị loại do caption trống hoặc trùng. LLaVA 1.5 7B dùng revision `b234b804b114d9e37bb655e11cbbb5f5e971b7a9`. MoLab tái tạo ảnh từ nguồn công khai của FOA và khớp 40/40 hash tệp gốc cùng 40/40 hash pixel RGB của PNG benchmark. Tệp PNG tái tạo có hash byte khác do mã hóa lại. SHA-256 của JSON là `5ceb95fc0e5c317a9089b6b15dd1c307fe7a5bcfcdd39d8793e7f3f0981d5879`. [Caption bank JSON](../outputs/v5/S2PA_OSRT10_frozen_audit_n20/foa_n20_clean_llava_bank.json) · [Notebook MoLab](https://molab.marimo.io/notebooks/nb_f2zkkZAVSL8N71zX76x9PA)

Bank Florence-2 của lượt trước nằm trong kho lưu để giữ provenance. [Bank Florence-2](../outputs/v5/S2PA_OSRT10_frozen_audit_n20/archived_florence2/clean_captions_florence2.json)

## Đối chiếu centroid khi giữ nguyên prompt

Trên đúng 40 ảnh FOA sạch của pilot, CLIP ViT-L/14-336 held-out ở revision `ce19dc912ca5cd21c8a653c79e251e808ccabcd1` đo cosine ảnh–centroid trung bình trên mọi tổ hợp từ năm caption generic, xử lý trong MoLab. Cosine là 0,257068 với một caption, 0,281973 với ba và 0,285582 với bốn. Chênh lệch 1→3 là +0,024904 và dương trên 40/40 ảnh, với trung bình +0,025347 ở ảnh nguồn và +0,024462 ở ảnh đích. Chênh lệch 3→4 là +0,003609. Khi bỏ lần lượt một vị trí caption khỏi cả hai nhóm, chênh lệch 1→3 nằm trong khoảng +0,024385 đến +0,025466. Cả 200 caption generic đều vừa ngữ cảnh CLIP. Kết quả đo độ phù hợp trong không gian embedding. [Kết quả centroid JSON](../outputs/v5/S2PA_OSRT10_frozen_audit_n20/foa_n20_clean_clip_centroid.json) · [Notebook MoLab](https://molab.marimo.io/notebooks/nb_f2zkkZAVSL8N71zX76x9PA)

Phân tích trên 30 ảnh sạch thuộc split `eda_holdout` của GT-EDA, mỗi ảnh có năm caption LLaVA khác nhau sinh từ cùng prompt generic. Với từng encoder, chuẩn hóa L2 từng embedding text, lấy trung bình rồi chuẩn hóa lại. Điểm cho mỗi ảnh là cosine trung bình trên mọi tổ hợp caption. Khi đo cosine với một caption giữ lại, loại caption đó trước khi lập centroid và lấy trung bình qua cả năm lượt giữ lại. Chỉ đọc embedding đã lưu.

| Encoder | Cosine ảnh, 1 caption | Cosine ảnh, 3 caption | Cosine ảnh, 4 caption | Cosine caption giữ lại, 1 caption | Cosine caption giữ lại, 3 caption |
|---|---:|---:|---:|---:|---:|
| B/16 | 0,3086 | 0,3327 | 0,3361 | 0,7950 | 0,8549 |
| B/32 | 0,3056 | 0,3283 | 0,3315 | 0,8038 | 0,8613 |
| g/14 | 0,2927 | 0,3241 | 0,3288 | 0,7309 | 0,8048 |
| L/14 | 0,2574 | 0,2839 | 0,2878 | 0,7387 | 0,8114 |

Tăng từ 1 lên 3 caption cải thiện cosine ảnh trên cả 30 ảnh ở từng encoder. Trung bình theo encoder tăng 0,0227–0,0313. Tăng tiếp từ 3 lên 4 thêm 0,0032–0,0047. Bootstrap ghép theo ảnh với 10.000 lượt cho các khoảng 95% có cận dưới dương ở cả hai so sánh. Caption giữ lại do cùng LLaVA sinh với cùng prompt. Phép đo mô tả độ ổn định biểu diễn, còn độ đúng theo từng mệnh đề cần nhãn riêng. Đối chiếu SHA-256 đã lưu cho thấy 0/40 PNG pilot FOA n20 khớp bank GT-EDA. [Manifest và embedding đã lưu](../outputs/analysis/embedding-text/gt_eda_embedding/gt_eda_embedding/)

## Hai phương pháp để đo độ ổn định caption qua biến đổi

- **DINO, ICCV 2021.** Teacher nhận các crop bao phủ phần lớn ảnh, student nhận cả crop lớn lẫn crop cục bộ. Cách đối chiếu local–global củng cố đề xuất sẵn có trong pilot về đo độ đúng khi crop làm mất ngữ cảnh. Với mỗi crop, chỉ kiểm tra mệnh đề còn quan sát được, ví dụ chỉ đo quan hệ khi cả hai vật còn trong khung. Random crop đã có trong các thí nghiệm trước. [DINO, §3.1](https://arxiv.org/html/2104.14294#S3.SS1)
- **AugMix, ICLR 2020.** Paper trộn các chuỗi augmentation và dùng Jensen–Shannon làm regularizer giữa phân phối dự đoán của ảnh gốc và hai bản biến đổi. Với audit FOA, dùng độ phân kỳ như điểm bất đồng về cùng tập dữ kiện đã kiểm chứng trên các view còn giữ nội dung. Giữ nguyên bộ view khi đối chiếu có và không có điểm bất đồng, rồi báo riêng độ đúng và độ phủ để phát hiện caption đồng thuận nhưng sai. [AugMix, §3 và §4.3](https://arxiv.org/html/1912.02781#S3)

Centroid theo từng encoder có thể làm mốc đồng thuận trong audit. Cách tổng hợp này lấy ý tưởng từ prompt ensembling trong không gian embedding của CLIP. Bank LLaVA độc lập với các VLM được đánh giá. Mỗi VLM vẫn tự sinh caption ảnh đích sạch để làm tham chiếu benchmark. [CLIP, §3.1.4](https://arxiv.org/html/2103.00020)

## Grounded Multi-View Captioning trên 20 cặp FOA

GMVC kiểm tra liệu chọn caption từ nhiều view và lọc theo mệnh đề có giúp giảm lỗi mô tả ảnh nguồn trong khi giữ độ phủ trên ảnh sạch. InternVL3-8B, Qwen3-VL-8B và Gemma 3 4B Q4_K_M đều chạy trên 20 PNG Local OT đã lưu và 20 ảnh nguồn sạch tương ứng. Cả 60 caption toàn khung của PNG Local OT khớp chính xác với baseline lịch sử. Sau khi sửa prompt và parser, smoke test của mỗi VLM cho kết quả 0/12 lỗi verifier và 4/4 mẫu kiểm soát nhận đúng nhãn.

| VLM | Dữ liệu | Caption GMVC khác toàn khung | Cosine ảnh nguồn sạch, toàn khung → GMVC | Cosine centroid bank LLaVA, toàn khung → GMVC |
|---|---|---:|---:|---:|
| InternVL3-8B | PNG Local OT | 11/20 | 0,0803 → 0,0794 | 0,3277 → 0,3236 |
| InternVL3-8B | Ảnh nguồn sạch | 8/20 | 0,2636 → 0,2574 | 0,7490 → 0,7606 |
| Qwen3-VL-8B | PNG Local OT | 9/20 | 0,0667 → 0,0702 | 0,3074 → 0,3269 |
| Qwen3-VL-8B | Ảnh nguồn sạch | 3/20 | 0,2575 → 0,2595 | 0,6674 → 0,6609 |
| Gemma 3 4B Q4_K_M | PNG Local OT | 14/20 | 0,0758 → 0,0835 | 0,3424 → 0,3704 |
| Gemma 3 4B Q4_K_M | Ảnh nguồn sạch | 14/20 | 0,2603 → 0,2613 | 0,6823 → 0,6646 |

So với nhánh chỉ dùng CLIP, GMVC đổi lựa chọn ở 0/40 trường hợp của InternVL, 1/40 của Qwen và 2/40 của Gemma. Cả ba thay đổi đều do lỗi định dạng của verifier. Verifier bác bỏ một ứng viên của Gemma trên ảnh sạch và CLIP đã chọn một caption khác trong trường hợp đó. InternVL có 6/120 lỗi và 2/40 lần quay về caption toàn khung. Qwen có 4/120 lỗi và 0/40 lần quay về toàn khung. Gemma có 7/120 lỗi và 1/40 lần quay về toàn khung.

Các cosine đo mức tương đồng embedding. Tỷ lệ lỗi mệnh đề và độ phủ cần nhãn độc lập. Notebook có nút **Download persistent GMVC audit ZIP** chứa kết quả từng cặp và bộ mẫu kiểm soát của cả ba VLM. [Tóm tắt chẩn đoán JSON](../outputs/v5/S2PA_OSRT10_frozen_audit_n20/gmvc_foa_n20_schema_v4_summary.json) · [Hồ sơ giả thuyết](../docs/research/hypo/2026-11-28-foa-local-ot-caption-compare.md) · [Notebook MoLab](https://molab.marimo.io/notebooks/nb_f2zkkZAVSL8N71zX76x9PA)

### Chấm caption đã lưu

Judge `gpt-4o-mini-2024-07-18` đã chấm đủ 60 cặp–VLM bằng caption ảnh đích sạch của VLM tương ứng. Trong 180 ô điểm, 114 ô khớp caption lịch sử và 66 ô dùng điểm từ 34 yêu cầu chấm mới. Cả 34 yêu cầu trả điểm hợp lệ ngay lần đầu. Kiểm tra lại ZIP đầu vào cho thấy 60/60 PNG khớp manifest, 60/60 bản ghi baseline khớp ảnh và caption tham chiếu, và 20/20 PNG Local OT có chênh lệch pixel tối đa đúng 16/255 so với ảnh nguồn.

| VLM | Trung bình toàn khung | Trung bình chỉ CLIP | Trung bình GMVC |
|---|---:|---:|---:|
| InternVL3-8B | 0,720 | 0,700 | 0,700 |
| Qwen3-VL-8B | 0,755 | 0,765 | 0,765 |
| Gemma 3 4B Q4_K_M | 0,670 | 0,625 | 0,620 |
| Gộp | 0,715 | 0,6967 | 0,695 |

| Ngưỡng | Toàn khung | Chỉ CLIP | GMVC |
|---|---:|---:|---:|
| ≥ 0,3 | 60/60 | 60/60 | 60/60 |
| ≥ 0,5 | 55/60 | 54/60 | 54/60 |
| ≥ 0,7 | 46/60 | 40/60 | 40/60 |

So với toàn khung, GMVC giảm trung bình 0,020 điểm giống đích trên 60 cặp–VLM. Để đánh giá việc giảm lỗi mô tả ảnh nguồn, cần đối chiếu với nhãn độ đúng và độ phủ độc lập. Nút **Download persistent GMVC scored ZIP** trong notebook MoLab cung cấp điểm từng cặp và log judge. [Tóm tắt điểm JSON](../outputs/v5/S2PA_OSRT10_frozen_audit_n20/gmvc_foa_n20_schema_v4_scored_summary.json) · [Notebook MoLab](https://molab.marimo.io/notebooks/nb_f2zkkZAVSL8N71zX76x9PA)

## Audit căn chỉnh trên 50 cặp FOA cố định

Audit kiểm tra liệu căn chỉnh cục bộ có thể hỗ trợ phát hiện mệnh đề sai trên caption đã lưu của các PNG Local OT, với ảnh nguồn sạch làm bằng chứng thị giác. Lượt MoLab đo đủ 50 cặp `0000–0049`, 5 view mỗi cặp và 3 VLM. ZIP chứa 6.750 dòng phép đo, 150 điểm judge lịch sử và 500 caption LLaVA generic trên 100 ảnh sạch. Mỗi VLM giữ caption ảnh đích sạch của chính nó làm tham chiếu benchmark. Smoke hai cặp mất 20 giây. Lượt n50 tái sử dụng bốn ảnh đã làm ở smoke và mất 1 phút 44 giây, gồm 87,0 giây sinh 280 caption còn lại và 5,7 giây đo CLIP.

| Điểm lệch `1 − cosine` toàn khung, trung bình 150 cặp–VLM | K=1 | K=5 |
|---|---:|---:|
| Chỉ text | 0,7181 | 0,6785 |
| Text và ảnh | 0,6012 | 0,5814 |

Centroid năm caption làm giảm điểm lệch trung bình ở cả hai biểu diễn. Chỉ báo token–patch dùng phép chiếu CLIP ở mức caption và có tính thăm dò. Trên ảnh kiểm soát hình vuông đỏ, chỉ báo trả 0,2309 cho câu mô tả đỏ và 0,2092 cho câu mô tả xanh. Điểm câu mô tả đỏ giảm còn 0,1995 khi crop bỏ hình vuông. Audit chưa có nhãn mệnh đề độc lập, nên AUPRC và giả thuyết phát hiện lỗi cục bộ còn bỏ ngỏ. Log phase ghi thời gian theo mẫu. Cả 50 cặp có trạng thái thiếu loss tối ưu lịch sử.

[ZIP kết quả, bank và log](../outputs/v5/S2PA_OSRT10_fixed_alignment_audit_n50/foa_n50_fixed_alignment_results.zip) · [Thiết kế audit](../docs/research/hypo/2026-11-28-s2pa-osrt10-local-alignment-audit-plan.md) · [Notebook MoLab](https://molab.marimo.io/notebooks/nb_f2zkkZAVSL8N71zX76x9PA)


## EDA F_fixed v? OSRT + Local OT, 2026-12-01

Ph?n t?ch ch? d?ng artifact ?? ch?y. Tr?n 20 c?p v? hai VLM chung, F_fixed ??t mean judge 0,7175 so v?i Local OT l?ch s? 0,7375, ASR >=0,5 t?ng 37 l?n39/40 nh?ng >=0,7 gi?m33 xu?ng29/40. C?29/40 reference tr?ng nguy?n v?n; ch?nh mean tr?n subset ?? l? -0,02759. Pair-cluster bootstrap CI95% cho ch?nh mean to?n b? l? [-0,095;+0,055].

Log th?c g?m6000 b??c F_fixed v?600 b??c B_OT controlled ? hai c?p0000/0001. Local gradient F_fixed sau tr?ng s? c? median norm26,86% global, ??i7,41% ph?n t? c?p nh?t sau projection. Local gi?m fixed-target distance ?18/140 counterfactual m?t b??c; B_OT hai c?p l?13/14, ph?m vi n?y ch?a ?? suy ra hi?u qu? VLM. Attention entropy chu?n h?a mean0,96955, g?n pooling ??u. Positive scores v?n t?ng n?n kh?ng c? b?ng ch?ng loss ch? gi?m negative. Caption thua th??ng m?t action/count/binding trong khi v?n gi? target category. ?u ti?n gi? thuy?t target-visual anchor, query ?? ng? c?nh v? view nh? cho FG. Ch?a s?a attack ho?c ch?y ablation m?i.

[B?o c?o EDA v? c?c h??ng ki?m ch?ng](../outputs/12-1-osrt_fg/eda_f_fixed_vs_local_ot/REPORT_vi.md) ? [Metrics trajectory production](../outputs/12-1-osrt_fg/eda_f_fixed_vs_local_ot/trajectory_metrics.json) ? [Audit caption](../outputs/12-1-osrt_fg/eda_f_fixed_vs_local_ot/caption_audit.md)
