# Kiểm tra bằng chứng, 05/12/2026

Đối chiếu CPU bằng Python standard library và đọc source/report đã lưu; không chạy encoder, attack, caption hoặc judge. Mục tiêu kiểm tra là bảo đảm tổng hợp phương pháp phục vụ tăng đồng thời AvgSim và ASR≥0,5 không vượt quá bằng chứng.

## Bảng đã đối chiếu

Mỗi dòng gồm 20 cặp FOA × 3 VLM = 60 điểm; các điểm cùng cặp không độc lập. AvgSim là điểm judge caption, không phải CLIP cosine. Các CSV có cả ba dòng model và một dòng `pooled`: không cộng cả bốn dòng vì sẽ đếm đôi.

| Nhánh | Can thiệp | Bước | AvgSim | ASR≥0,5 | ASR≥0,7 |
|---|---|---:|---:|---:|---:|
| Baseline | OSRT + Local OT | 300 | 0,7300 | 56/60 | 48/60 |
| E1 | Bỏ OT; giữ G/O | 300 | 0,7383 | 59/60 | 47/60 |
| E11 | Alpha 0,5 | 300 | 0,6750 | 53/60 | 40/60 |
| E12 | Target-calibrated text attraction | 300 | 0,7200 | 57/60 | 44/60 |
| E12C | Image attraction control | 300 | 0,6967 | 56/60 | 40/60 |
| E15 | Năm large crops khác vị trí | 300 | 0,7217 | 55/60 | 44/60 |
| E16 | Chiếu giao epsilon và valid-image box | 300 | 0,7433 | 56/60 | 49/60 |
| E18 | Photo nhẹ hơn | 300 | 0,7050 | 57/60 | 42/60 |
| E22A2 | Projected-patch Euclidean local loss | 300 | 0,7167 | 55/60 | 44/60 |
| E14, tách riêng | Alpha 1, horizon dài hơn | **600** | 0,7483 | 58/60 | 49/60 |

Nguồn đối chiếu: [CSV model/pooled](../all_experiment_comparison_20261203/metrics_filtered.csv), [CSV threshold](../all_experiment_comparison_20261203/thresholds_filtered.csv), [JSON gốc E12/E12C/E14](../exp12_14_20261203/final_results_check.json), [JSON E15/E16/E18](../exp15_18_20261203/final_results_check.json), [JSON E22](../exp22_slcg_20261204/final_results_check.json). Số liệu khớp các bảng report được giao kiểm tra. E14 không thuộc so sánh cùng 300 bước; compute budget khác. E16 có mean cao nhất trong nhóm 300 bước nêu trên, E1 có ASR≥0,5 cao nhất; chưa có nhánh vượt E1 đồng thời hai chỉ tiêu. Không gọi các chênh lệch nhỏ này là ưu thế thống kê.

## Cấu hình và provenance cần giữ rõ

- E12C chỉ image-only ở **attraction term**: OSRT/controller vẫn fusion text; không phải toàn pipeline image-only. E22A2 thêm local image–image nhưng G/O vẫn fusion cũ. A2 chỉ kiểm tra projected patches/full-target K10 teacher với clean-source assignment/mask; chưa triển khai stable multi-view teacher hay pre-projection full design. Profile pilot không đạt materiality, không có n20 production. [Synthesis](../embedding_loss_synthesis_20261203/REPORT_vi.md), [E22 results](../exp22_slcg_20261204/RESULTS_vi.md).
- Các JSON summary E12–14, E15–18 và E22 ghi `judge: gpt-4o-mini`; references là clean-target caption của chính evaluated VLM, final endpoint được chấm và baseline cache được tái dùng. Đây là provenance summary, chưa phải audit response-model từng API record. Không biến yêu cầu judge thành bằng chứng mọi run lịch sử dùng cùng judge. Riêng OSRT-V2 n50 trong [reports index](../README.md) ghi response `gpt-4o-2024-08-06`, khác quy tắc hiện tại; không gộp vào bảng n20 trên.
- E2 có 19/60 baseline captions khác fixed cache; không diễn giải chênh baseline của lượt đó là hiệu ứng phương pháp. [Audit provenance](../cross_experiment_eda_20261202/REPORT_vi.md).

## E1 raw đã được khôi phục

[SYNTHESIS 04/12](../per_experiment_diagnostics_20261204/SYNTHESIS.md) còn ghi E1 compact-only, `NA raw`; đây là giới hạn lịch sử đã được **thay thế** ngày 05/12. [Recovery verification](../proxy_failure_mechanism_20261205/e1_recovery_local_verification.json) và [curve summary/source SHA](../proxy_failure_mechanism_20261205/E1_recovered_curve_summary.json) cung cấp 6.000 dòng/20 cặp. Mean D đầu 0,608249, cuối 0,188183; mean D250−D300 = 0,003504. Được dùng full curves mới khi tổng hợp; không tiếp tục nói E1 không có raw, cũng không tự nâng cấp giới hạn của baseline/E2/E3 nếu chưa khôi phục chúng.

## MDIAG01: đủ chứng minh mismatch cục bộ, chưa đủ gán nguyên nhân caption

[Raw ba pair](../proxy_failure_mechanism_20261205/mdiag01_results/0000.json), [0006](../proxy_failure_mechanism_20261205/mdiag01_results/0006.json), [0010](../proxy_failure_mechanism_20261205/mdiag01_results/0010.json), [independent checks](../proxy_failure_mechanism_20261205/MDIAG01_INDEPENDENT_REVIEW.json) và [results](../proxy_failure_mechanism_20261205/MDIAG01_RESULTS.md) ghi D parity khoảng 9,93e−9, 48 finite candidates, không caption/judge mới. Bước feasible 0,25 pixel giảm D nhưng tăng frozen G+O ở 0000/0010; bước theo G+O cho chiều ngược lại. Control 0006 thành công cả ba VLM vẫn có image–text conflict mạnh hơn hai hard cases.

Panel n3 được chọn post-hoc, frozen row300 crop/photo/weights tại saved post-update endpoint; logged G/O row300 là pre-update. Kết quả không chứng minh local minimum, anisotropy, conflict hay text gây caption failure; không đo toàn EOT distribution, không đo recipient/judge variability, không suy continued optimization sẽ tăng ASR. Repeat encode range 0 chỉ kiểm tra numerical repeatability.

## Tránh lặp hypothesis

Exp19 đã đề xuất target-versus-confusable-text margin; Exp20 đã đề xuất image metric calibration/representation audit; Exp21 đã thiết kế CCEM local contrastive profiles; Exp22 đã thử subset projected Euclidean/profile; Exp23 đã đề xuất finite-step local opportunity-cost budget; Exp24 đã đề xuất pre-projection representation ablation. Không đặt tên mới rồi coi các ý này là hypothesis chưa được đề xuất. Exp19/20/21/23/24 là **design**, không có benchmark gain được xác nhận trong các nguồn này. Nguồn: [Exp19/20](../embedding_loss_synthesis_20261203/REPORT_vi.md), [Exp21](../local_alignment_design_20261204/DESIGN_vi.md), [Exp22](../exp22_slcg_20261204/RESULTS_vi.md), [Exp23/24](../transfer_redesign_after_exp22_20261204/DESIGN_vi.md).
