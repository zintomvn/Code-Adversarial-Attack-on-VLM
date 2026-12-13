# Exp22 — kết quả hoàn tất

Hoàn tất lúc **18:10:17 ngày 04-12-2026, giờ Bangkok**. E22A2 đã chạy đủ 20 cặp FOA × 300 bước, sinh 60 caption adversarial và chấm đủ 60 điểm trên Qwen3-VL, InternVL3 và GPT-5 bằng gpt-4o-mini. Reference là caption clean target của chính từng VLM. Không chạy lại baseline hoặc Exp1.

Mục tiêu nghiên cứu là tăng đồng thời AvgSim và ASR≥0,5 so với baseline OSRT + Local OT, và đối chiếu riêng với Exp1. **E22A2 chưa đạt mục tiêu này.**

## So sánh cùng 20 cặp

| VLM | Baseline AvgSim | Exp1 AvgSim | E22A2 AvgSim | Baseline ASR≥0,5 | Exp1 ASR≥0,5 | E22A2 ASR≥0,5 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL | 0.7250 | 0.7050 | 0.7350 | 18/20 | 19/20 | 19/20 |
| InternVL3 | 0.7150 | 0.7550 | 0.6900 | 18/20 | 20/20 | 17/20 |
| GPT-5 | 0.7500 | 0.7550 | 0.7250 | 20/20 | 20/20 | 19/20 |
| Gộp ba VLM | **0.7300** | **0.7383** | **0.7167** | **56/60** | **59/60** | **55/60** |

E22A2 giảm AvgSim `0.01333` so với baseline và `0.02167` so với Exp1; số điểm đạt ngưỡng 0,5 giảm lần lượt 1 và 4. Riêng Qwen tăng AvgSim so với cả hai; InternVL và GPT-5 giảm. Sáu mươi điểm là ba đánh giá trên cùng 20 cặp, không phải 60 ảnh độc lập.

| Ngưỡng judge score | Qwen3-VL | InternVL3 | GPT-5 | Gộp |
|---|---:|---:|---:|---:|
| ≥0.3 | 20/20 | 20/20 | 20/20 | 60/60 |
| ≥0.5 | 19/20 | 17/20 | 19/20 | 55/60 |
| ≥0.7 | 17/20 | 13/20 | 14/20 | 44/60 |

## Phạm vi kết luận

E22A2 là nhánh local Euclidean trên projected patch, teacher từ full clean target, assignment/mask từ clean source; giữ G/O và lịch crop/photo của Exp1. Hệ số local cố định bằng 1. Nhánh centered-profile E22C chỉ chạy diagnostic: mean actual-update change `0.000626683`, dưới gate `0.01`, nên không chạy production. E22A2 đạt `0.0760644743` và được review độc lập cho chạy tiếp. Đây là gate ảnh hưởng, không phải bằng chứng tăng ASR.

Vì C không có production score và hai metric chưa được cân bằng độ mạnh, kết quả này không xác nhận so sánh hiệu quả Euclidean với centered-profile. Kết luận có dữ liệu là cấu hình Euclidean A2 hiện tại chưa vượt baseline/Exp1 trên n20; không điều chỉnh lambda hoặc chạy thêm nhánh để thay thế kết quả.

## Kiểm tra và khôi phục evaluation

Đã kiểm tra 20 endpoint đúng bước 300, 6.000 dòng trajectory, PNG/receipt/source fingerprint và L∞≤16; 20 checkpoint hoàn chỉnh được đọc lại từ persistent disk cache, không có lỗi persistence. Mỗi VLM tái sử dụng chính xác 40 caption cache gồm clean-target và baseline, cùng 20 baseline judge scores; chỉ sinh 20 caption adversarial và 20 điểm mới. So với Exp1, đã đối chiếu trực tiếp **60/60 reference keys, nội dung caption, identity và image SHA**; sáu nguồn rows/captions cũ khớp manifest đã ghim.

Launcher evaluation ban đầu dừng vì evaluator chưa hỗ trợ `--fixed-baseline-cache-root`. Khôi phục bằng wrapper ngoài code đóng băng, chỉ đổi allowed experiment IDs từ evaluator đã kiểm tra trước đó; giữ nguyên adapter, prompt, model revisions, judge và cache identity. Không sửa attack, không chạy lại ảnh, không sinh lại baseline/reference. [Review khôi phục](EVALUATION_RECOVERY_REVIEW.md) và [provenance](evaluation_recovery_provenance.json).

## Artifact

- [ZIP toàn bộ kết quả](C:/Users/Mario/Documents/ResearchReports/osrt_exp22_slcg_20261204/exp22_all_results_complete.zip): 20,998,964 byte; 269 members; ảnh clean/adv, 6.000 dòng log production, smoke evidence, caption, điểm và provenance. SHA `b3afcea20815f3069279ca94d4d66c48ca1aaf2ba8da3c74fedda0f9305c0348`.
- [ZIP caption và evaluation](C:/Users/Mario/Documents/ResearchReports/osrt_exp22_slcg_20261204/exp22_evaluation_complete.zip): 226,015 byte; SHA `6760274a2512ab173828a30c48be12c1b42fc8f5c154e9537db9adfa296db104`.
- Raw đã giải nén: `C:/Users/Mario/Documents/ResearchReports/osrt_exp22_slcg_20261204/raw_results`.
- [Kiểm tra kết quả](final_results_check.json), [đối chiếu Exp1](comparison_existing_e1.json), [kiểm tra ZIP](final_archive_verification.json), [trạng thái cuối](current_status.json).

Hai ZIP đã kiểm tra CRC và SHA từng member; không chứa model weights, credentials hoặc tensor checkpoint optimizer. Checkpoint tiếp tục có ở MoLab; bản sao local bước 160 đã được xác minh riêng trước đó. Toàn bộ encode/model-backed execution nằm trong MoLab.
