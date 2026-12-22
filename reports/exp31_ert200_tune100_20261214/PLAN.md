# Exp31 — Hyperparameter optimization của ORERT_Attack

**Ngày thiết kế:** 20/12/2026 (UTC+7). **Trạng thái:** protocol đề xuất, chưa thực thi. Phạm vi là phiên bản hiện tại của [ORERT_Attack](../../src/ORERT_Attack/README.md), kế thừa ERT200 và dữ liệu tuning của Exp30/31. Kế hoạch cũ [PLAN_vi.md](PLAN_vi.md) mô tả lịch sử OFAT.

## 1. Mục tiêu nghiên cứu

Tìm một bộ hyperparameter chung cho ORERT có độ khớp ngữ nghĩa với ảnh đích tốt hơn cấu hình ERT200 hiện tại trên 100 cặp FOA phát triển, với cùng ngân sách nhiễu, số bước và ensemble. Sau khi khóa bộ tham số, định lượng khả năng chuyển giao sang các VLM đánh giá trên 100 cặp khác.

Câu hỏi nghiên cứu:

- **HPO1 — Độ nhạy.** Các trọng số global/local, entity/relation, fusion và tham số transport có miền giá trị cho kết quả tốt hơn mặc định ở ngân sách 300 bước. Kiểm chứng bằng so sánh ghép cặp với đối chứng.
- **HPO2 — Tương tác.** Tìm kiếm đồng thời nhiều tham số có thể tìm được cấu hình tốt hơn các biến thể chỉ đổi một tham số. So sánh cấu hình joint và OFAT trên cohort chung ở từng vòng, đặc biệt ở 100 cặp nếu cả hai loại lọt vào vòng cuối.
- **HPO3 — Chuyển giao.** Cấu hình được khóa từ surrogate có thể cải thiện AvgSim benchmark trên 100 cặp xác nhận. HPO3 cần bằng chứng caption/judge độc lập.

Điều kiện chính: RGB 224×224, \(\ell\_\infty\le16/255\), 300 lần cập nhật, ba CLIP surrogate, cùng dữ liệu FOA. Định nghĩa tối ưu thực nghiệm là cấu hình tốt nhất trong các ứng viên được đánh giá đầy đủ theo hàm mục tiêu đã khóa. Kết quả phụ thuộc miền tìm kiếm, seed, dữ liệu và ngân sách.

**Thiết kế cập nhật:** 15 cấu hình, gồm 11 OFAT (kể cả BASE) và 4 tổ hợp relation loss × relation cost. Ưu tiên 5 tham số ERT, tái dùng ba cấu hình rho đã hoàn thành. Cohort 16 → 40 → 100, đủ 300 bước mỗi endpoint; xác nhận trên ID 100–199. Dự kiến 26,7 GPU-giờ tuning + 6,9 GPU-giờ xác nhận nếu reuse đạt.

### 1.1. Research skills đã áp dụng

Từ thư mục [AI-Research-SKILLs-main](../../skills/AI-Research-SKILLs-main/AI-Research-SKILLs-main/):

- `0-autoresearch-skill/SKILL.md` — xác lập câu hỏi, baseline, metric, giả thuyết; vòng trong chạy thử có kiểm tra và ghi kết quả, vòng ngoài tổng hợp thứ hạng và quyết định cấp thêm ngân sách.
- `21-research-ideation/brainstorming-research-ideas/SKILL.md` — phân rã tương tác giữa các thành phần và cân bằng hiệu quả với chi phí.
- `22-agent-native-research-artifact/rigor-reviewer/SKILL.md` — dùng các tiêu chí falsifiability, mức độ phù hợp của bằng chứng và phương pháp luận để rà soát protocol. Đây là thiết kế thực nghiệm Markdown, chưa phải ARA đã seal.
- `20-ml-paper-writing/ml-paper-writing/SKILL.md` — kiểm nguồn, mô tả đúng scope, khóa tiêu chí trước phép đo, chuẩn bị bảng độ nhạy và kết quả có khoảng tin cậy.

## 2. Những gì đã biết từ repo

| Thí nghiệm                                                               | Bằng chứng hiện có                                                                                                                                 | Quyết định đối với HPO                                                                                                     |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| [Exp19](../exp19_step_momentum_20261211/RESULTS_vi.md)                   | 5 cặp, 300 bước; alpha=2 và momentum 0.9 cho D kém hơn đối chứng alpha=1, momentum=0 trong pilot                                                   | Giữ alpha=1, sign update và momentum=0                                                                  |
| [Exp30](PLAN_vi.md)                                                      | 88 endpoint, 8 cặp 20–27, 50 bước; D của baseline 0.215832, lambda_low 0.213733, rho_high 0.214185. lambda_low giảm E/R và chỉ giảm D trên 4/8 cặp | Dùng làm bằng chứng chọn miền, cần endpoint300; chưa đủ căn cứ chọn lambda_low                                             |
| [Exp31 rho](RHO_VLM_EVAL.md)                                             | 100 cặp, AvgSim baseline 0.6840, rho=0.15 đạt 0.6678, rho=0.45 đạt 0.6922. CI95 của rho_high−baseline [−0.0050, +0.0215]                           | Có ảnh và điểm lưu; kiểm fingerprint rồi tái sử dụng endpoint của cả ba cấu hình. Điểm judge đã biết là bằng chứng thăm dò |
| [Exp31 OFAT](TUNING_RUN_STATUS_vi.md)                                    | Các nhánh lambda/rel_cost/heat/entity chạy dở và sandbox mất receipt/artifact                                                                      | Kiểm inventory mirror trước khi lập hàng đợi. Chỉ chạy task còn thiếu                                                      |
| [Exp32](../exp32_ablation_ot_mpc_20261219/exp_32_report.md)              | 100 cặp, AvgSim 10V 0.64825, OT 0.66150, ERT 0.68350. ERT−OT +0.022, CI95 [+0.00725, +0.03700]                                                     | Giữ kiến trúc ERT; các ablation thành phần đã có kết quả                                                                   |
| [Exp29/31 N500](../exp29_n500_per_model_analysis_20261220/REPORT_500.md) | AvgSim gộp ERT 0.6498; 300 cặp 200–499 đạt 0.6383. ERT có lợi thế trước các baseline nhưng kết quả không đồng nhất theo VLM/cặp                    | Đối chứng ERT200 là incumbent có bằng chứng mạnh; yêu cầu xác nhận thay đổi                                                |

Kết quả Exp27 cho thấy surrogate E/R tăng trên nhiều cặp nhưng mức tăng AvgSim không tương ứng. Do đó cần đo cả chất lượng surrogate và benchmark chuyển giao. Các kết quả từ 0–99 đã được nghiên cứu nhiều lần, gồm các điểm judge của ba mức rho. Dùng 0–99 làm tập development và ghi nhận thông tin lịch sử này khi diễn giải.

## 3. Literature review — cách các paper chọn hyperparameter

### 3.1. Các baseline chính và phương pháp gần ORERT

Các số liệu dưới đây là kết quả paper báo cáo với thiết lập riêng. Hyperparameter có cùng ký hiệu ở các phương pháp khác nhau có thể điều khiển đại lượng khác.

| Paper và vị trí                                                                                           | Cách khảo sát/tìm tham số                                                                                                                                                 | Áp dụng vào thiết kế ORERT                                                                                                      |
| --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| [FOA-Attack, §4.2, Fig. 3](<../../papers/Baseline%20papers/(2025-NeurIPS)%20FOA-Attack.pdf>)              | Quét từng hệ số temperature \(T\) và trọng số local \(\eta\); chọn T=1, η=0.2 theo ASR/AvgSim trên GPT-4o và Claude-3.5.                                                  | Đo độ nhạy của độ sắc nét ghép patch và mức đóng góp local, giữ đối chứng global/local.                                         |
| [M-Attack, Appendix D.1–D.3, Tables 8–9](<../../papers/Baseline%20papers/(2025-NeurIPS)%20M-Attack.pdf>)  | Thay thành phần ensemble, khoảng crop và step size; [0.5,0.9] và [0.5,1.0] cân bằng hơn, alpha=0.75 có lợi trên Claude.                                                   | Giữ step size và crop chuẩn của ERT.                                                |
| [M-Attack-v2, Appendix E.1/F.1, Figs. 10–11](<../../papers/Baseline%20papers/(2026)%20M-Attack-v2.pdf>)   | Khảo sát step size, số crop K, trọng số ATA, số ảnh phụ P và momentum. K khoảng 10–20 cho kết quả tốt, mặc định P=2, β=0.9. Step size 1.275 gắn với ADAM của phương pháp. | Giữ 10 view và optimizer ORERT để so sánh cùng compute. Giữ alpha=1.                           |
| [MPCAttack, §4.1/4.3, Fig. 6](../../papers/MPCAttack.md)                                                  | Quét trọng số fusion ảnh-text λ và báo ASR/AvgSim; cấu hình chính λ=0.6, τ=0.2, ω=2, 300 bước, ε=16/255.                                                                  | Giữ lam=0.6 và đo target anchor chung.                                               |
| [IAU-FOA, §IV-B/Appendix S3](../../papers/IAU-FOA_2026.md#103-parameter-sensitivity-sec-iv-b-appendix-s3) | Quét tham số relaxation 0.1–0.4, local weight 1–4, K=6–16, 100–500 iterations. K=10 và 300 bước cho mean ASR tốt nhất trong dãy báo cáo.                                  | Relaxation và local weighting cần khảo sát có tương tác. Giữ 300 bước trong tất cả vòng, tránh dùng bước 50 thay thứ hạng cuối. |
| [DFRA-Attack, §4.4/Appendix B.1](../../papers/DFRA-Attack.md#b1-effect-of-hyperparameters)                | 100 cặp, ε=16/255; quét mask ratio và từng hệ số attention/relation/semantic. Các trọng số trung gian 0.15/0.5/1.2 được chọn.                                             | Quét riêng trọng số relation và khám phá joint với entity mass, transport geometry.                                             |
| [O-Attack, §5.4, Tables 5–8](../../papers/O-Attack.md)                                                    | Thay số surrogate, K=3–10 và lịch dropout. Báo kết quả/chi phí, K=10 mạnh hơn K=3; lịch tăng dropout vừa phải tốt hơn một số lịch khác.                                   | Khóa ensemble và view count để tránh nhiễu do lượng compute. Theo dõi thời gian mỗi endpoint.                                   |
| [PRAF-Attack, Fig. 8/Appendix E](../../papers/PRAF-Attack.md#96-hyperparameter-sensitivity-figure-8-p-16) | Quét step size 0.5–1.5, ngân sách 4–64, iterations 100–800; controlled ensemble.                                                                                          | Đặt epsilon và số bước là điều kiện benchmark; giữ optimizer ở cùng 300 bước.                                              |
| [SPARK, §6/Appendix 11](../../papers/SPARK.md#9-ablations--design-evidence-sec-6-appendix-11)             | Đo cấu hình supervision/loss và kiến trúc tại nhiều K, báo chi phí cùng ID/OOD. Giảm loss surrogate nhờ untied weights đi kèm transfer kém hơn trong ablation.            | Phân biệt metric surrogate với benchmark; xác nhận cấu hình khóa trên cặp khác.                                                 |

### 3.2. Các baseline còn lại trong thư mục PDF

| Paper                                                                                                                          | Thiết kế thực nghiệm liên quan                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| [AttackVLM (2023), Appendix A](<../../papers/Baseline%20papers/(2023)%20AttackVLM.pdf>)                                        | Công bố ε=8, PGD step size 1 và thử cách khởi tạo nhiễu khác. ORERT giữ ε=16 theo benchmark đã dùng.                                       |
| [SGA (2023), §5.5, Fig. 5](<../../papers/Baseline%20papers/(2023)%20SGA%20-%20Set-level%20Guidance%20Attack.pdf>)              | Thay số lượng ảnh và caption augmentation, đo ASR trên retrieval. Số view là yếu tố về compute và tập dữ liệu augment.                     |
| [AdvDiffVLM (2024), Figs. 13–14, PDF p.13](<../../papers/Baseline%20papers/(2024)%20AdvDiffVLM.pdf>)                           | OFAT bốn tham số inner loop, khảo sát N của outer loop, dùng CLIPtar và LPIPS để đánh giá trade-off.                                       |
| [Chain of Attack (2024), §3.2–4.2](<../../papers/Baseline%20papers/(2024)%20Chain%20of%20Attack.pdf>)                          | Trọng số modality α và contrastive β, margin γ; ablation các module. Bản PDF chính dẫn appendix cho hyperparameter bổ sung.                |
| [AnyAttack (2025), §4.6](<../../papers/Baseline%20papers/(2025-CVPR)%20AnyAttack.pdf>)                                         | So sánh pretrain/fine-tune/from scratch và thiết kế generator trên MSCOCO. Câu hỏi về phương pháp huấn luyện cũng cần kiểm soát thiết lập. |
| [One Perturbation is Enough (2025), §4.4](<../../papers/Baseline%20papers/(2025-ICCV)%20One%20Perturbation%20is%20Enough.pdf>) | Ablation hai loss và độ nhạy hyperparameter trên Flickr30K với ALBEF surrogate.                                                            |
| [X-Transfer (2025), PDF p.8](<../../papers/Baseline%20papers/(2025-ICML)%20X-Transfer%20Attacks.pdf>)                          | So random, ε-greedy và UCB trong chọn encoder; quan tâm transfer khi giới hạn chi phí truy vấn surrogate.                                  |

### 3.3. Phương pháp tìm kiếm được chọn

OFAT phù hợp trình bày sensitivity như FOA, MPC và DFRA. Ưu tiên năm tham số ERT kiểm soát local gradient, quan hệ và grounding. 11 điểm OFAT cùng bốn góc joint tạo lưới 3×3 cho lambda_rel × rel_cost trên P16. Cặp này đáng ưu tiên vì hai hệ số tác động tại loss và transport plan, trực tiếp liên quan đóng góp relation-aware của ERT.

Theo Li et al. (JMLR 2017), có thể cấp thêm tài nguyên cho ứng viên triển vọng. [Hyperband](https://arxiv.org/abs/1603.06560). Vì Exp30 chưa chứng minh thứ hạng bước 50 phản ánh bước 300, dùng số cặp làm fidelity: 16 → 40 → 100, mỗi endpoint đủ 300 bước. Ba control BASE/rho_low/rho_high giữ xuyên suốt bằng artifact tái dùng. Kết luận giới hạn trong lưới và ngân sách này.

## 4. Kiểm tra implementation hiện tại và không gian tham số

Nguồn chính: [generate_adversarial_examples_ERT.py](../../src/ORERT_Attack/generate_adversarial_examples_ERT.py), [ERTAttack.py](../../src/ORERT_Attack/ERTAttack.py), [Ensemble.py](../../src/ORERT_Attack/surrogates/FeatureExtractors/Ensemble.py), [structure.py](../../src/ORERT_Attack/ert_transport/structure.py), [solver.py](../../src/ORERT_Attack/ert_transport/solver.py), [losses.py](../../src/ORERT_Attack/ert_transport/losses.py).

### 4.1. Tham số ảnh hưởng trực tiếp đến phép cập nhật

Current code sử dụng các vector CLIP đã chuẩn hóa. Đích global của từng surrogate được fusion từ image và text, sau đó lấy trung bình qua target crop:

$$
f_{\mathrm{fuse}}=\operatorname{unit}(\lambda_f f_I+(1-\lambda_f)f_T).
$$

OSR dùng hướng nguồn đã trực giao hóa với hướng đích. Code cộng gradient của global target loss (sum theo model) và OSR (mean theo model), nên giữ nguyên ba backbone và quy tắc tổng hợp để rho có cùng ý nghĩa.

Local ERT:

$$
L_{\rm local}=L_E+\lambda_R L_R,\qquad
g_B=g_G+g_O,\qquad
g=g_B+\rho\frac{\|g_B\|_2}{\|g_L\|_2}g_L.
$$

Khi \(\|g_L\|\) bằng 0, code trả về gradient base. Bước cập nhật là projection của \(\delta-\alpha\operatorname{sign}(g)\) vào miền khả thi và miền giá trị ảnh. Local gradient được chuẩn hóa theo norm của base, vì vậy rho quyết định độ lớn tương đối của local pullback, còn λ_R thay hướng local gradient qua hai loss.

Transport giải trên patch token detached, rồi dùng plan cố định để lấy gradient local. Cost đầu tiên là cosine distance chuẩn hóa theo view. Sau mỗi vòng quan hệ, solver giải lại trên \(C*0+c_R C*{\rm rel}\). \(C\_{\rm rel}\) sử dụng vị trí tương đối của entity, không mã hóa riêng loại từ quan hệ. Target heat dùng z-score theo patch rồi softmax với temperature \(\tau_h\). Entity mass m được chia đều cho entity, scene mass \(1-m\) chia cho bốn quadrant.

Patch marginal relaxation của Sinkhorn được xác định bởi:

$$
q=\frac{a}{a+\varepsilon_s},\qquad a=\frac{q}{1-q}\varepsilon_s
$$

với a là `adv_relax`, ε_s là `sinkhorn_eps`. Mặc định 0.5/(0.5+0.1)=5/6. Giữ ε_s=0.1 và a=0.5; nếu khảo sát solver sau này, dùng (ε_s,q) làm hai tọa độ riêng.

### 4.2. Tham số ưu tiên cho paper

| Ưu tiên | Tham số | ERT200 | Mức khảo sát | Căn cứ |
|---|---|---:|---|---|
| 1 (tái dùng) | rho | 0.30 | 0.15, 0.30, 0.45 | Cân local/global gradient; đã có 100 cặp và benchmark cho ba mức. |
| 1 | lambda_rel | 0.50 | 0.25, 0.50, 0.75 | Cân entity/relation loss; lambda_low có D tốt nhất pilot Exp30 nhưng E/R giảm. |
| 1 | rel_cost | 0.50 | 0.25, 0.50, 0.75 | Chi phí hình học trong transport plan; khảo sát chung với lambda_rel. |
| 2 | entity_mass | 0.60 | 0.40, 0.60, 0.80 | Phân bổ entity/scene, liên quan foreground/background. |
| 2 | heat_tau | 0.50 | 0.25, 0.50, 1.00 | Độ tập trung heatmap và độ nhạy entity grounding. |

R1 ưu tiên chạy lambda_rel/rel_cost và bốn góc joint, song song entity_mass/heat_tau khi có lane. R1 cần đủ 15 config trước promotion.

| Tham số hoãn tuning | Giá trị giữ cố định | Lý do |
|---|---:|---|
| lam | 0.60 | Fusion ảnh/text là cơ chế kế thừa; MPC đã khảo sát weighting tương tự. |
| sinkhorn_eps | 0.10 | Chưa có bằng chứng solver là bottleneck; kiểm feasibility trước run. |
| q (adv_relax) | 5/6 (0.50) | Giữ relaxation chuẩn và đo marginal residual. |

Giữ alpha=1 và momentum=0. Ưu tiên tương tác lambda_rel × rel_cost; tương tác heat_tau × entity_mass và các tham số khác là câu hỏi mở. Thiết kế tập trung vào cơ chế ERT có ý nghĩa cho paper.

### 4.3. Các thành phần cố định

| Nhóm         | Cấu hình khi chạy                                                                                            |
| ------------ | ------------------------------------------------------------------------------------------------------------ |
| Dữ liệu      | numeric ID ghép i→i, resize cạnh ngắn 224 bicubic, center crop 224, RGB, bank độc lập LLaVA và graph đã khóa |
| Threat model | `--epsilon 16 --steps 300 --input_res 224 --batch_size 1`                                                    |
| Ensemble     | `--clip_backbone B16 B32 Laion --ensemble`, đúng thứ tự và snapshot; frozen                                  |
| Randomness   | `--seed 2023`, delta khởi tạo 0; common random streams cho cùng pair giữa config                             |
| Augmentation | `--n_views 10 --scales 0.25 0.5 1 2 4 0.25 0.5 1 2 4 --gain_range 0.5 1.5 --crop_scale 0.5 0.9`              |
| Solver       | `--sinkhorn_eps 0.1 --adv_relax 0.5 --sinkhorn_iters 30 --rel_rounds 2`                                                                         |
| Thuật toán   | OSR, target crop averaging, ERT detached plan, layer/hook hiện tại, sign update, projection, alpha=1, momentum=0; lam=0.6      |

Số vòng Sinkhorn và vòng refine quan hệ ảnh hưởng runtime; lấy 30/2 làm ngân sách solver. Trước chạy dài cần kiểm số học ở cực trị. Nếu solver không đạt residual hợp lệ, đánh dấu cấu hình không khả thi sau khi loại lỗi kỹ thuật. Số bước, view count, backbone, augmentation, epsilon và topology thuộc thiết lập benchmark/ablation, được khóa khi tìm 5 tham số trên. Kết luận tối ưu có điều kiện trên các lựa chọn này.

## 5. Cohort và metric

### 5.1. Dữ liệu FOA

- **Development 100:** ID 0–99, có baseline, rho_low và rho_high 300 bước đã lưu.
- **Confirmation 100:** ID 100–199, ngoài development. ERT gốc đã được đánh giá lịch sử ở đây, vì thế đây là xác nhận ngoài tập tuning với đối chứng lịch sử, không phải blind benchmark mới hoàn toàn. Chưa có kết quả cấu hình joint ở cohort này trong repo đã đọc.
- ID 200–499 đã dùng Exp29 N500; dùng kết quả đã công bố làm bối cảnh. Không dùng điểm của cohort 100–499 để xếp hạng hyperparameter.

Bank/graph lấy từ `src/ORERT_Attack/resources/`. Mỗi record cần caption hash, canonical source/target RGB hash, matching graph. Kiểm provenance với release trước; caption/graph của các task đã hoàn thành phải khớp để reuse. Tập 0–99 hiện có 100/100 graph có edge. Ở cohort xác nhận, giữ mọi cặp kể cả edge rỗng; R không áp dụng ở cấp cặp có graph rỗng và các metric benchmark vẫn tính trên tất cả cặp.

Chọn panel lồng nhau trước khi biết kết quả. Chia 0–99 thành bốn block ID 25 cặp, sắp theo SHA256 UTF-8 của chuỗi `ORERT-exp31-HPO-3101:{id:04d}`, rồi lấy 4, 10 và 25 ID đầu mỗi block.

| Vòng | ID                                                                                                                                                          |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P16  | 2, 7, 11, 14, 33, 41, 42, 45, 58, 59, 63, 67, 78, 88, 94, 97                                                                                                |
| P40  | 0, 2, 7, 10, 11, 13, 14, 15, 16, 17, 27, 33, 35, 39, 40, 41, 42, 45, 46, 48, 50, 51, 52, 58, 59, 61, 63, 67, 73, 74, 76, 78, 82, 84, 88, 89, 92, 94, 97, 98 |
| P100 | 0–99                                                                                                                                                        |

P16 và P40 bao gồm đúng các ID đã liệt kê. Báo phân bố số entity, edge và clean source-target cosine theo panel để nhìn sai lệch mẫu. Không đổi panel dựa trên attack result.

### 5.2. Primary objective của HPO, cố định trên mọi biến thể

HPO chọn tham số bằng surrogate CLIP, đo trên RGB uint8 thật từ PNG endpoint bước 300. Với mỗi model \(m\), tạo anchor của clean target theo fusion mặc định 0.6/0.4, bất kể giá trị `--lam` của config đang chạy.

$$
t_{im}^{\rm ref}=\operatorname{unit}(0.6 f_m(x_{t,i})+0.4 e_m(c_{t,i}^{\rm LLaVA})),
$$

$$
D_i(h)=1-\frac{1}{3\cdot 5}\sum_{m=1}^{3}\sum_{v=0}^{4}
\cos(f_m(V_{i,v}(x_{adv,i}^{h})),t_{im}^{\rm ref}).
$$

\(V\_{i,0}\) là full image; 4 crop cố định tạo bằng `utils.crop_rectangle(i, 10000+k, 'adv', 224, 224, (0.5,0.9), 2023)`, k=0..3, resize theo utils. Không photo jitter ở panel. Lưu crop rectangles, anchor fingerprint và từng model/view score. Định nghĩa dùng 3×5 cosine trọng số bằng nhau. D thấp hơn tốt hơn.

Tính paired improvement \(I_i(h)=D_i(h_0)-D_i(h)\), \(\bar I(h)\) trên cùng cohort. Baseline \(h_0\) luôn là cấu hình ERT200.

**Điểm code cần bổ sung trong executor:** `ERTAttack.distance_to_fixed` hiện chỉ tính full-image D và dùng anchor từ `models.fuse` có lam của config. Vì vậy log D giữa hai giá trị lam có denominator/hướng tham chiếu khác nhau. D panel ở trên cần một evaluator read-only riêng, dùng cùng reference mặc định trên các PNG đã lượng tử hóa. Áp dụng cho cả ảnh cũ và mới, seed/panel chung. Các loss/trace D native chỉ dùng chẩn đoán; không trộn trực tiếp với D panel cũ của Exp30/31.

### 5.3. Diagnostic metrics (surrogate)

- Full-image D và riêng cosine tới clean target image/text (tách ảnh và caption), per-model D và biến thiên giữa view.
- Entity cosine: \(\hat z*k=\operatorname{unit}(\sum_jT*{jk}a_j)\), cosine với entity node. Relation cosine: cosine giữa \(\hat z_e-\hat z_f\) và \(z_e-z_f\). Đo từ PNG với ERT structure/solver **mặc định** chung cho mọi config (τ_h=.5, m=.6, c_R=.5, q=5/6, ε_s=.1, rounds2, iters30). Mean entity/edge trong mỗi cặp rồi mean theo model và cặp. Báo n relation-eligible.
- Entity/scene cosine riêng, entropy heat/transport, column marginal residual, patch mass distribution, local/base gradient norm ratio và cosine gradient, tỷ lệ pixel bão hòa projection. Lưu trên smoke và một panel diagnostic chung; các metric này giúp giải thích trade-off.
- Time/pair, peak VRAM, L∞ từ PNG, L2, tỷ lệ lỗi. Không tự loại vì E/R giảm nhẹ; báo sự đánh đổi so với D. NaN, invalid domain, sai hash hoặc sai epsilon là lỗi feasibility.

### 5.4. Benchmark transfer (chỉ sau khóa cấu hình)

VLM đánh giá: Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B, GPT-5.4 theo protocol/model revision của Exp31. Mỗi VLM \(v\) tự caption ảnh target sạch và ảnh adversarial theo prompt, decoding và preprocessing cố định. Judge gpt-4o-mini so hai caption cùng VLM theo rubric benchmark.

$$
S_{iv}=J_{\text{gpt-4o-mini}}(C_v(x_{t,i}), C_v(x_{adv,i})),\quad
\operatorname{AvgSim}=\frac{1}{4N}\sum_{i,v}S_{iv},\quad
\operatorname{ASR}_{t}=\frac{1}{4N}\sum_{i,v}\mathbf1[S_{iv}\ge t].
$$

Báo AvgSim, ASR@0.5, ASR@0.7, theo từng VLM và macro mean. Joint success là tỷ lệ cặp cả 4 VLM đạt ≥0.5. Reference được cache theo cùng target RGB, model revision, prompt, decoding; bank LLaVA chỉ phục vụ anchor/graph. Score cache chỉ tái dùng nếu hash reference/candidate, rubric, judge model/protocol khớp. Chốt snapshot judge nhất quán với baseline hoặc chấm lại hai phía theo cùng giao thức.

Held-out encoders CLIP-L/14-336, SigLIP2-base, SO400M chỉ dùng để đo chuyển giao sau lock; kiểm chúng khác cả ba surrogate đang tối ưu. Có thể so ảnh/embedding margin target-source dưới cùng view, nhưng primary xác nhận HPO3 là AvgSim benchmark. Không dùng điểm held-out hoặc caption của VLM đánh giá ở bất kỳ vòng chọn/promote/đổi miền nào.

## 6. Thiết kế search, cấu hình và quy tắc promotion

### A. 11 cấu hình anchor (bao gồm ERT200)

| ID | Flag thay đổi | Giá trị |
|---|---|---|
| BASE | mặc định | ERT200 |
| rho_low, rho_high | rho | 0.15, 0.45 |
| lambda_low, lambda_high | lambda_rel | 0.25, 0.75 |
| rel_cost_low, rel_cost_high | rel_cost | 0.25, 0.75 |
| entity_mass_low, entity_mass_high | entity_mass | 0.40, 0.80 |
| heat_tau_low, heat_tau_high | heat_tau | 0.25, 1.00 |

Tái sử dụng BASE, rho_low, rho_high nếu audit đạt. Exp30 endpoint50 là dữ liệu lịch sử; endpoint300 là fidelity khác. Kiểm fingerprint trước enqueue.

### B. 4 cấu hình joint (relation loss × relation cost)

Giữ toàn bộ các tham số khác ở BASE, bao gồm rho=0.30.

| Config | lambda_rel | rel_cost |
|---|---:|---:|
| J01 | 0.25 | 0.25 |
| J02 | 0.25 | 0.75 |
| J03 | 0.75 | 0.25 |
| J04 | 0.75 | 0.75 |

Trên P16, tính tương tác ghép cặp tại từng góc (l,c): I(l,c) − I(l,0.5) − I(0.5,c), I là cải thiện D so BASE. Báo mean/CI và E/R trên cùng cohort. Đây là phân tích khám phá tại rho=0.30. Khóa manifest JSON gồm 15 config đầy đủ và q dẫn xuất; tái dùng endpoint trùng identity khoa học.

### C. Lịch vòng chạy

| Vòng            | Cấu hình                                    |  Cohort |               Endpoint mới tối đa của vòng |
| --------------- | ------------------------------------------- | ------: | -----------------------------------------: |
| R1: screening   | 15 (11 anchor + 4 joint)                   |     P16 |                                  15×16=240 |
| R2: promotion   | BASE + rho_low + rho_high + 3 ứng viên khác |     P40 |                                   6×24=144 |
| R3: full tuning | BASE + rho_low + rho_high + 2 ứng viên khác |    P100 |                                   5×60=300 |
| R4: xác nhận    | BASE + h\* đã khóa (nếu có)                 | 100–199 | 200, tối đa 100 mới nếu BASE tái dùng được |

Mỗi vòng hoàn tất đủ endpoint của từng config trên đúng panel. Khi promote chỉ chạy ID mới ngoài panel trước, endpoint cũ dùng lại.

**Quy tắc R1→R2:** giữ ba control và chọn OFAT tốt nhất, joint tốt nhất theo mean I trên P16. Suất thứ ba chọn ứng viên còn lại có xác suất lọt top 3 cao nhất trong 10.000 paired bootstrap (seed 3103). Hòa theo mean I rồi config ID. Nếu một loại thiếu ứng viên khả thi, chọn tiếp theo mean I chung; báo số thực tế nếu thiếu.

**Quy tắc R2→R3:** luôn giữ ba control, chọn OFAT ngoài control tốt nhất và joint tốt nhất trên P40 theo \(\bar I\); hòa theo config ID. Nếu một loại không còn ứng viên khả thi, lấy hai ứng viên khả thi tốt nhất còn lại. Việc dành một suất cho mỗi loại tạo phép so sánh HPO2 trên toàn P100. Báo xác suất top theo loại từ bootstrap và đổi thứ hạng giữa P16, P40. Không tạo config mới từ kết quả ở giữa vòng.

**Quy tắc R3:** đánh giá cả 5 hoặc số ít hơn nếu feasibility giảm, trên đủ 100 cặp. Xếp theo mean D. Lọc các ứng viên cải thiện mean D ít nhất 0.001 và CI95 ghép cặp của I có cận dưới >0. Nếu nhiều ứng viên đạt, khóa ứng viên D thấp nhất trong tập đạt, hòa bằng config ID. Nếu không có ứng viên đạt cả hai điều kiện, giữ BASE. Ngưỡng 0.001 là mức thực tiễn đề xuất để tránh đổi cấu hình cho chênh lệch rất nhỏ; chưa có calibration D→AvgSim.

Với OFAT/joint ở R3, chỉ so khi hai loại có full P100. HPO2 có bằng chứng thăm dò nếu một joint vượt mọi anchor đã đánh giá trên cohort tương ứng; các mẫu bị loại ở sớm hơn có giới hạn về bằng chứng. Không tuyên bố đã chứng minh tối ưu trên toàn bộ không gian liên tục.

**Vòng ngoài autoresearch:** sau R1/R2 ghi bảng rank, CI, biến thiên từng surrogate, trạng thái và quyết định promote. Sau R3 đóng manifest lock của h*, bao gồm hash code/data/metric, giá trị đầy đủ, seed. R4 dùng h* đã khóa. Kết quả R4 không quay ngược vào HPO. Nếu cần search round mới dựa trên phát hiện của R4, tạo protocol mới với cohort xác nhận khác.

## 7. Thống kê và tiêu chí kết luận

Đơn vị lấy mẫu lại là **FOA pair**, vì 4 VLM, 3 surrogate và nhiều view trên cùng ảnh có tương quan. Dùng 10.000 paired bootstrap, seed 0 cho bảng báo cáo chính. Tính mean, median, SD, CI95 percentile, win/tie/loss và score theo từng backbone/VLM. Tie nếu chênh D ≤1e-8 về trị tuyệt đối.

| Giả thuyết | Phép kiểm và diễn giải                                                                                                                                                                                                                                                      |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| HPO1       | Trên P100, \(\bar I\ge0.001\) và CI95 loại trừ 0 theo hướng cải thiện. Báo paired permutation p-value và Holm cho tối đa bốn config finalist so BASE (kèm caveat về adaptive selection). CI ở development là mô tả sau search.                                              |
| HPO2       | Cùng panel, so best joint với best anchor; nêu chênh và rank, paired CI có tính thăm dò vì đã chọn best. Nếu joint bị loại trước R3, HPO2 chưa có kiểm định ở P100.                                                                                                         |
| HPO3       | Khóa h*, tính \(A*i=\tfrac14\sum_v(S*{iv}(h^*)-S\_{iv}(h_0))\) trên 100–199. Ủng hộ nếu \(\bar A\ge0.01\) và CI95 cận dưới >0. Nếu cận trên ≤0 hoặc thấp hơn ngưỡng 0.01 thì bằng chứng không ủng hộ cải thiện thực tiễn theo tiêu chí. Các trường hợp còn lại ghi chưa rõ. |

Ngưỡng +0.01 AvgSim là đề xuất hiệu ứng thực tiễn (một điểm phần trăm trên thang [0,1]); không cam kết power trước khi biết phương sai ghép cặp. Báo ASR ở hai ngưỡng và mỗi VLM làm secondary, các CI theo từng VLM mô tả hoặc Holm nếu phát biểu kiểm định riêng. Báo cả trường hợp D tốt hơn nhưng AvgSim không cải thiện; đó là kết quả về giới hạn của proxy.

Nếu R3 chọn BASE, kết thúc HPO với kết luận chưa tìm được cấu hình thay thế theo criterion; R4 so hai cấu hình giống nhau là thừa. Nếu có h* nhưng HPO3 chưa đạt, vẫn công bố h* là cấu hình đã chọn theo surrogate cùng kết quả transfer, và giữ bằng chứng ERT200 làm mốc benchmark đã xác nhận. Mọi kết quả đều báo số cặp đủ/thiếu. Không coi missing score bằng 0 hoặc loại riêng ca khó.

## 8. Kế hoạch chạy trên MoLab

### 8.1. Preflight và kiểm tra

1. Executor (subagent) inventory `outputs/exp31_ert200_tune100_20261214/results/baseline_0000_0199/`, `outputs/exp31_rho_eval/run/`, các ZIP gốc và mirror MoLab/Drive. Kiểm đủ ID, parameter values, bank/canonical hashes, 300 bước, release/model revision, seed, PNG SHA và L∞. Đặc biệt kiểm `rho_tune_images.zip` và receipt/log gốc; nếu chỉ có PNG phải khôi phục provenance từ run manifest tương ứng để tái dùng.
2. Khóa release ORERT_Attack, đúng runtime dùng trong lượt ERT31 hoặc runtime MoLab đã xác minh parity. ORERT refactor có CPU parity test, nhưng runtime CUDA có thể khác theo torch/transformers. Dùng smoke mới để kiểm tương đương, không suy bitwise parity của GPU từ CPU.
3. Subagent triển khai wrapper scheduling/measurement mỏng quanh `attack_pair`, truyền CLI đầy đủ, config immutable, output namespace riêng. Current CLI chỉ skip PNG tồn tại và chạy khoảng liên tiếp; wrapper cần hỗ trợ explicit pair IDs và kiểm receipt trước skip. Không thay thuật toán nội bộ.
4. Subagent reviewer **Haiku 5.5 xhigh** theo yêu cầu repo kiểm notebook code so với hypothesis, bank/judge policy, CLI mapping và sanity trước long run. Nếu model này chưa khả dụng, ghi rõ reviewer thực tế. Case smoke 2 cặp (graph có edge và không edge, ví dụ ID 2 và 146), BASE và các cực trị relation/grounding. Kiểm flags làm thay đổi đúng đại lượng, recompute q, mass sum=1, finite gradients/plan, column mass residual ≤1e-4 (float32), epsilon PNG, cùng RNG trên pair-step-view.
5. Kiểm evaluator trên clean target và source cũng như PNG baseline. Cùng một PNG phải trả cùng D khi đổi config label hoặc lam tấn công. Thay reference λ đo phải làm fingerprint metric thay đổi. Kiểm threshold và E/R edge-empty. Đối chiếu endpoint và trace baseline với dữ liệu cũ bằng cùng pixel/hash hoặc parity tolerance được ghi trước khi reuse. Nếu không chứng minh tương thích, giữ artifact lịch sử và sinh control trong release mới.
6. Thử một task, lưu ra ngoài sandbox, readback/verify; mô phỏng restart và skip task đã durable. Chỉ sau khi sanity pass mới mở R1. Tất cả cached/pretrained checkpoint và model-backed work, gồm smoke, ở MoLab. Dùng checkpoint đã có trước, thiếu tải trực tiếp ở MoLab.

Ví dụ lệnh test cấu hình baseline tại `src/ORERT_Attack/` trên MoLab (pair 2 chỉ là một smoke ID; smoke khác output production):

```bash
python generate_adversarial_examples_ERT.py \
  --output ./smoke/hpo31/base --pair_start 2 --pair_end 3 \
  --steps 6 --epsilon 16 --alpha 1 --seed 2023 \
  --lam 0.6 --rho 0.3 --lambda_rel 0.5 --rel_cost 0.5 \
  --heat_tau 0.5 --entity_mass 0.6 \
  --sinkhorn_eps 0.1 --adv_relax 0.5 --sinkhorn_iters 30 --rel_rounds 2
```

Production wrapper dùng `steps=300` và config manifest. Smoke6 không có giá trị endpoint HPO.

### 8.2. Ngân sách dự kiến

R1–R3 tối đa 684 endpoint (205.200 attack iterations), gồm 300 endpoint của ba control xuyên suốt. Nếu cả 300 endpoint control được tái dùng thì còn 384 endpoint mới, 115.200 attack iterations. Tất cả config có 300 bước/endpoint; joint/OFAT dùng cùng view/model count.

| Hạng mục        | Endpoint mới nếu reuse đạt | Nếu reuse không đạt |
| --------------- | -------------------------: | ------------------: |
| R1–R3           |                        384 |                 684 |
| R4 (khi có h\*) |                        100 |                 200 |
| Tổng            |                        484 |                 884 |
| Tổng iterations |                    145.200 |             265.200 |

Exp31 ghi khoảng 250 giây/endpoint gộp ba lane, tương đương 1.2 iterations/s. Ước lượng **33,6 GPU-giờ** cho 484 endpoint và **61,4 GPU-giờ** nếu chạy cả 884 endpoint trên GPU tương tự. Chưa gồm smoke, measurement, load model, I/O, API và retry. GPU-giờ tính trên một GPU vật lý chạy nhiều lane. Đo throughput mới ở R1 và cập nhật ETA, dùng số liệu thực thay dự báo. R4 cần tối đa 400 benchmark score mới nếu đối chứng và reference tái dùng; nếu chạy lại cả hai nhánh thì 800 score và tối đa 1.200 caption (gồm reference). Held-out encoder evaluation và judge tiến hành sau khóa.

Chạy song song config/pair độc lập. Dùng 2–3 lane tùy VRAM thực, mỗi task có seed riêng theo pair-step-purpose, không dùng shared mutable config. Phân bố các cohort/block đều giữa lane. Dành buffer phiên ≥30 phút và drain khi thời gian còn lại không đủ cho task mới theo ETA đo thực tế. GPU 98GB trước đây dùng khoảng 67GB cho ba lane; cần kiểm thực nghiệm trên phiên hiện tại. Captioning và attack GPU workloads lập lịch theo VRAM.

### 8.3. Artifacts và resume

Exp31 đã mất artifact sau restart, nên mỗi endpoint cần mirror bên ngoài sandbox. Dùng Drive/mirror hiện có theo [LONGRUN_vi.md](LONGRUN_vi.md), kiểm có thể readback trước khi chạy dài.

- Identity task = code release + toàn bộ flags khoa học + model snapshots + preprocessing + source/target RGB + caption/graph hashes của pair + seed + steps. Metric fingerprint riêng gồm fixed anchor/panel và evaluator version. Không dùng folder name làm identity.
- Lưu mỗi endpoint PNG thực, receipt JSON, trace, elapsed, task fingerprint và SHA256. Check ZIP CRC/readback rồi mới đánh dấu COMPLETE_DURABLE. Manifest chứa ID trạng thái và nguồn artifact nếu reuse. Không export checkpoint/weights model.
- Nếu wrapper hỗ trợ checkpoint nội bộ, lưu delta, step tiếp theo, RNG/protocol state và trace offset có hash mỗi 50 bước hoặc 5 phút; kiểm resume tương đương non-interrupted. Nếu chưa hỗ trợ, resume theo biên pair, task dở chạy từ đầu; chỉ skip task hoàn thành đã audit.
- Metrics/score/caption lưu bên cạnh fingerprints. Mỗi round chỉ promote sau khi toàn bộ output cần thiết đã đủ, tránh chọn từ batch incomplete.
- Lỗi chạy khôi phục trong cùng protocol/seed. Khi hết phiên hoặc mirror lỗi, đóng các artifact còn lại và tiếp tục phiên sau. Hết retry mà thiếu endpoint thì ghi round incomplete; không xếp hạng as-if-complete.

## 9. Deliverables sau execution

Tạo artifact trong `outputs/exp31_ert200_tune100_20261214/hpo_v2/` và báo cáo trong folder Exp31. Không ghi đè kết quả lịch sử.

| Artifact                    | Nội dung                                                                                      |
| --------------------------- | --------------------------------------------------------------------------------------------- |
| `search_manifest.json`      | config flags, source hashes, P16/P40/P100/confirmation IDs, metric definition, seed, versions |
| `task_manifest.jsonl`       | task fingerprint, trạng thái, lỗi, reuse provenance, PNG/receipt/trace/hash                   |
| `scores_surrogate.csv`      | config/pair/step, D panel, I, full-image D, per-model/view, E/R, perturbation, runtime        |
| `promotion.json`            | xếp hạng R1/R2/R3, bootstrap probability, lý do chọn/loại                                     |
| `best_hyperparameters.json` | h\* hoặc BASE, full CLI, CI, cohort/metric and release fingerprints                           |
| `benchmark_scores.csv`      | confirmation pair×config×VLM, references/candidate hashes, score, judge protocol              |
| `RESULTS_HPO_vi.md`         | kết quả, giới hạn và quyết định HPO1–3                                                        |

Hình và bảng cho paper:

1. Bảng tất cả hyperparameter, miền, số config, ngân sách, tham số mặc định và đã chọn.
2. OFAT sensitivity (mean paired I, CI) trên P16 cho 11 config, baseline reference; tách per-model và E/R ở panel chung.
3. Joint search: heatmap 3×3 lambda_rel × rel_cost trên P16, D và E/R; bảng promoted trên P40; bảng chuyển tiếp rank; lựa chọn tốt nhất trên P100. Báo cỡ mẫu ở từng hình.
4. P100: baseline vs finalists, paired distribution, hiệu quả/chi phí, D image/text và E/R.
5. Bảng confirm100 AvgSim và ASR theo từng VLM, paired ΔAvgSim/CI, joint success, runtime và audit; nếu không có ứng viên qua R3, ghi R4 không áp dụng.

Cập nhật [reports/README.md](../README.md) với tóm tắt HPO1–3, số task đủ/thiếu, config lock và giới hạn sau khi thí nghiệm hoàn tất.

## 10. Giới hạn và checklist khóa protocol

- Search 15 điểm với 5 chiều, nên optimum mang tính thực nghiệm trong ngân sách hữu hạn. Panel nhỏ có thể loại configuration tốt; ghi rõ biến thiên thứ hạng.
- D surrogate chứa cả alignment ảnh và text; nó không đo trực tiếp khả năng tạo caption đích. HPO3 là bằng chứng độc lập cần thiết.
- Các kết quả sensitivity và ρ đã tồn tại tác động cách chọn miền. 0–99 là development lịch sử; 100–199 đã có baseline score, nên không gọi đây là tập chưa từng quan sát.
- Không suy ra đóng góp cơ chế mới từ riêng một thay đổi tham số; novelty và ablation đã được nghiên cứu ở Exp27/32.
- Trước run: khóa code/manifest/data, sanity parity và external mirror; sau run: audit đủ 300 bước và hash, complete cohort, khóa config trước caption/judge, báo cả negative/unclear.
