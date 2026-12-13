# Exp12–14: kết quả hoàn tất ngày 03/12/2026

**Đính chính seed sau audit source:** protocol ghi `seed:0`, nhưng sampler augmentation thực tế kế thừa `SEED=2023` của historical ladder. Cả 36.600 dòng log đều có ADV/TARGET crop khớp sampler2023. Exp1 dùng cùng sampler nên so sánh ghép cặp không đổi; mô tả “seed0” bên dưới là nhãn metadata, không phải seed augmentation thực thi. Không thay code hoặc chạy lại thí nghiệm. [Bằng chứng audit](../gradient_embedding_research_20261203/source_error_audit.json).

Mục tiêu: tăng similarity caption và ASR so với baseline OSRT + Local OT và Exp1 OSRT bỏ Local OT. Benchmark giữ nguyên 20 cặp FOA, seed 0, ba VLM Qwen3-VL, InternVL3 và GPT-5. Mỗi điểm so caption adversarial với caption clean target của chính VLM đó; judge là gpt-4o-mini. ASR dưới đây dùng ngưỡng **điểm ≥ 0,5**, không phải cosine CLIP.

Pipeline hoàn tất lúc **09:12:43 Bangkok**, kiểm tra lại lúc **10:15 ngày 03/12**. Cả bốn nhánh chính đã xong attack, caption và judge; 82 checkpoint gồm 80 mẫu chính và hai mẫu pilot đã được đọc lại từ bộ nhớ lưu trữ, không có lỗi. Không chạy lại baseline hay Exp1.

| Phương pháp | AvgSim | ASR ≥ 0,5 | Số cặp ảnh |
|---|---:|---:|---:|
| Baseline OSRT + Local OT | 0,7300 | 56/60 (93,33%) | 20 |
| Exp1 OSRT không OT | 0,7383 | 59/60 (98,33%) | 20 |
| Exp12 calibrated text, α=1 × 300 | 0,7200 | 57/60 (95,00%) | 20 |
| Exp12C image-only control, α=1 × 300 | 0,6967 | 56/60 (93,33%) | 20 |
| Exp13 E1 loss, α=0,5 × 600 | 0,7067 | 56/60 (93,33%) | 20 |
| Exp14 E1 loss, α=1 × 600 | **0,7483** | **58/60 (96,67%)** | 20 |

Mỗi nhánh chính có 20 cặp × 3 VLM = 60 điểm, với ba VLM cùng đánh giá trên cùng cặp ảnh.

| Phương pháp | GPT-5 AvgSim / ASR | InternVL AvgSim / ASR | Qwen3-VL AvgSim / ASR |
|---|---:|---:|---:|
| Baseline | 0,750 / 20 trên 20 | 0,715 / 18 trên 20 | 0,725 / 18 trên 20 |
| Exp1 | 0,755 / 20 trên 20 | 0,755 / 20 trên 20 | 0,705 / 19 trên 20 |
| Exp12 | 0,740 / 20 trên 20 | 0,725 / 19 trên 20 | 0,695 / 18 trên 20 |
| Exp12C | 0,715 / 20 trên 20 | 0,675 / 17 trên 20 | 0,700 / 19 trên 20 |
| Exp13 | 0,680 / 17 trên 20 | 0,720 / 19 trên 20 | 0,720 / 20 trên 20 |
| Exp14 | 0,740 / 20 trên 20 | 0,740 / 19 trên 20 | 0,765 / 19 trên 20 |

Exp14 có AvgSim cao nhất trong bốn nhánh mới: tăng **0,0183** so với baseline và **0,0100** so với Exp1. ASR cao hơn baseline hai lượt thành công nhưng thấp hơn Exp1 một lượt. Đây là kết quả mô tả trên 20 cặp và một seed; chưa chứng minh ưu thế tổng quát. Exp14 dùng 600 bước so với 300 bước của Exp1, nên khác ngân sách tính toán.

Giả thuyết calibrated text của Exp12 đã tạo thay đổi đủ lớn theo gate định trước: cutoff 5.880/9.000 quan sát (65,33%), thay đổi trung bình 5,53% thành phần cập nhật thực tế. Tuy nhiên AvgSim cuối thấp hơn cả baseline và Exp1. Exp12 cao hơn image-only control 0,0233 điểm trung bình trong lần chạy này; không có bằng chứng để thay E1 bằng calibrated text. Exp13 không cải thiện AvgSim. Exp14 cho thấy kéo dài tối ưu với bước 1 có ích về điểm trung bình trong thiết lập hiện tại, nhưng chưa đạt đồng thời mục tiêu AvgSim và ASR vượt Exp1.

Pilot Exp12D chỉ có **2 cặp / 6 điểm**, AvgSim 0,6167 và ASR 6/6; không gộp vào kết quả n20.

Đã đối chiếu 240 caption/điểm adversarial của các nhánh chính và sáu caption/điểm pilot với cache: trạng thái hợp lệ, reference key và toàn bộ caption clean target khớp cache Exp1; caption và điểm Local OT khớp nguyên bản, không sinh lại. Điểm từng mẫu tái tạo đúng tất cả summary. ZIP đánh giá có 336 mục đã kiểm tra CRC và SHA từng mục; không chứa weights hay credentials.

- [Summary gốc từ MoLab](final_results_check.json)
- [Kiểm tra từng điểm, reference và baseline](final_evaluation_verification.json)
- [Điểm Exp1/baseline lấy lại từ cache cố định](fixed_comparison_metrics.json)
- [Trạng thái MoLab](MOLAB_STATUS.md)
- [ZIP caption, điểm và bằng chứng kiểm tra](C:/Users/Mario/Documents/ResearchReports/osrt_exp12_14_20261203/evaluation_results_complete.zip)
- [ZIP đầy đủ ảnh, trajectory, caption và điểm](C:/Users/Mario/Documents/ResearchReports/osrt_exp12_14_20261203/exp12_14_all_results_complete.zip)
- [Kiểm tra toàn bộ 36.600 dòng trajectory và 807 mục ZIP](full_dataset_verification.json)
- [Protocol đã khóa trước khi chạy](../cross_experiment_eda_20261202/EXP12_14_RUN_PROTOCOL_20261203.md)

SHA256 ZIP đánh giá: `c4adb970eb16093ef6bf0f32b0eeff28b2372cb2bbc36717bf3bbc97136b66d7` (700.675 byte). ZIP đầy đủ: 109.108.049 byte, SHA256 `cd3e1b86a3806c2ec9a30c2aec8cc1ce701bbdbd09334213930fd7d43c7e38d2`. Đã kiểm tra CRC, SHA của cả 807 mục, đủ 36.600 dòng liên tiếp và loss hữu hạn cho 82 mẫu chạy. Tất cả ảnh, log, caption và điểm đã giải nén tại `C:/Users/Mario/Documents/ResearchReports/osrt_exp12_14_20261203/raw_results`. Bản trên MoLab được giữ tại `/marimo/osrt_exp12_14_20261203`; notebook có hai nút tải bản đầy đủ hoặc chỉ caption/điểm.
