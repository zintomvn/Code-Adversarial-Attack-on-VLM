# Exp32 — EDA ablation 10V, local OT, ERT và MPC

## Mục tiêu và phạm vi

Kiểm tra tác động của local OT và entity–relation transport (ERT) đến khả năng chuyển giao caption so với 10V không local và MPC. Phân tích trên **100 cặp FOA ID 0–99**, 4 phương pháp và 4 VLM: GPT-5.4, InternVL3-8B, Gemma4-E4B và Qwen3-VL. Đây là phân tích hồi cứu, có 400 ảnh adversarial và 1.600 điểm; không chạy lại model trong phân tích này.

Ảnh A (10V không local) và B (10V + local OT) được tạo mới, mỗi nhánh 100 ảnh, 300 bước. Ảnh ERT là baseline Exp31 đã được người dùng chọn; ảnh MPC và điểm ERT/MPC là dữ liệu Exp31 được dùng lại. Ảnh MPC Exp31 khác hash bộ MPC trong bundle Exp28: **không trộn điểm Exp31 với ảnh MPC Exp28**. Caption và điểm A/B được sinh mới, dùng cùng caption đích sạch của từng VLM như dữ liệu cũ. Caption bank LLaVA dùng cho attack độc lập với VLM đánh giá.

Judge **gpt-4o-mini**, temperature 0, `max_tokens=100`, protocol SHA256 `bef7693aa3a84a10b5e12196996134a03d620cb3fbacfbace1fffaf73a7b8e72`. Điểm đo độ giống giữa caption của ảnh attack và caption clean target **do chính VLM đó tạo**, không phải chất lượng ảnh hoặc độ đúng của caption đối với ground truth. AvgSim là điểm trung bình; ASR là tỷ lệ điểm đạt ngưỡng. Số liệu này không phải kết quả judge gpt-4o.

## Kết quả chung

| Phương pháp | AvgSim ↑ | ASR ≥0,5 ↑ | ASR ≥0,7 ↑ | Số cặp đạt ≥0,5 trên cả 4 VLM |
|---|---:|---:|---:|---:|
| A — 10V không local | 0,64825 | 86,50% | 55,25% | 62/100 |
| B — 10V + local OT | 0,66150 | 86,50% | 61,75% | 64/100 |
| ERT | **0,68350** | **90,25%** | **63,50%** | **72/100** |
| MPC | 0,58875 | 77,25% | 50,00% | 41/100 |

Mỗi tỷ lệ gộp có mẫu số 400 điểm (100 cặp × 4 VLM); chỉ số đạt trên cả bốn VLM có mẫu số 100 cặp. ERT có AvgSim và ASR gộp cao nhất trong panel này. Ở ngưỡng 0,5, OT và không local cùng đạt 86,5%, nhưng ở 0,7 OT cao hơn 6,5 điểm phần trăm: ngưỡng quyết định mức chênh quan sát được.

## Theo VLM

Mỗi ô là **AvgSim / ASR ≥0,5**, n=100 cặp.

| VLM | 10V | 10V + OT | ERT | MPC |
|---|---:|---:|---:|---:|
| GPT-5.4 | 0,557 / 71% | 0,561 / 72% | **0,606 / 80%** | 0,425 / 49% |
| InternVL3 | 0,704 / 95% | **0,736 / 96%** | 0,727 / 96% | 0,706 / 96% |
| Gemma4-E4B | 0,636 / 86% | 0,635 / 85% | **0,679 / 89%** | 0,545 / 70% |
| Qwen3-VL | 0,696 / 94% | 0,714 / 93% | **0,722 / 96%** | 0,679 / 94% |

![AvgSim theo phương pháp và VLM](avgsim_per_vlm.png)

ERT hơn OT ở GPT-5.4 **+0,045**, Gemma **+0,044** và Qwen **+0,008**, nhưng thấp hơn OT trên InternVL **−0,009**. So với MPC, chênh lớn nhất ở GPT-5.4 (+0,181) và nhỏ nhất ở InternVL (+0,021). Do đó không diễn giải lợi ích gộp là tăng đồng đều trên mọi VLM.

## So sánh ghép cặp và độ nhạy

Trước hết lấy trung bình 4 VLM cho từng cặp, sau đó bootstrap **10.000 lần**, lấy mẫu 100 cặp có hoàn lại, `numpy.default_rng(0)`; khoảng là percentile 2,5–97,5%. Thắng/hòa/thua tính trên trung bình 4 VLM của từng cặp; hòa được xét với sai số số học 10⁻¹².

| So sánh | Δ AvgSim | CI95 bootstrap ghép cặp | Thắng / hòa / thua |
|---|---:|---:|---:|
| ERT − 10V | +0,03525 | [+0,02000; +0,05075] | 59 / 15 / 26 |
| ERT − OT | +0,02200 | [+0,00725; +0,03700] | 57 / 16 / 27 |
| ERT − MPC | +0,09475 | [+0,07200; +0,11875] | 78 / 5 / 17 |
| OT − 10V | +0,01325 | [−0,00076; +0,02750] | 45 / 15 / 40 |

CI ERT−OT dương trên cohort này; riêng OT−10V có khoảng chứa 0. Các khoảng là phân tích mô tả theo cặp, chưa điều chỉnh đa kiểm định; chúng không chứng minh cải thiện ngoài tập ảnh và VLM này. Đếm thắng ERT−MPC ở đây là **78** sau xử lý hòa bằng sai số 10⁻¹²; bảng tổng hợp gốc có thể đếm khác do số thực gần 0.

| Nhóm FOA | n | 10V | OT | ERT | MPC | ERT − OT |
|---|---:|---:|---:|---:|---:|---:|
| 0–19 | 20 | 0,66125 | 0,67625 | 0,70875 | 0,60500 | +0,03250 |
| 20–59 | 40 | 0,67438 | 0,69125 | 0,69750 | 0,61188 | +0,00625 |
| 60–99 | 40 | 0,61563 | 0,62438 | 0,65688 | 0,55750 | +0,03250 |

Chênh ERT−OT dương ở cả ba nhóm nhưng nhỏ ở nhóm 20–59. Đây là phân tích phân nhóm thăm dò; không coi các nhóm hoặc lựa chọn phương pháp hậu nghiệm là kiểm định độc lập.

## Kiểm tra ảnh và provenance

Đã kiểm độc lập 400 ảnh adversarial so với ảnh nguồn: tất cả RGB 224×224, **L∞=16/255** tại ít nhất một pixel và không vượt ngân sách; RMS nhiễu trung bình theo mức pixel lần lượt A **10,829**, OT **10,898**, ERT **10,957**, MPC **11,962**. RMS không phải thước đo chất lượng cảm nhận và không đủ giải thích chênh transfer.

Script kiểm **2.000 caption**, **1.600 điểm**, hash từng ảnh theo caption, mapping model/cặp/phương pháp, reference/candidate, judge và miền điểm; tất cả PASS. ZIP export gồm 1.197 member, CRC PASS, SHA256 `403f84edfcb78c3786d702446444291ef300b7c8e6fc09371b3023a8a37ece68`. Audit export cũng xác nhận member SHA; dữ liệu gồm 400 ảnh attack, 100 target và 100 source. Không đưa model weights vào export.

Lưu ý A/B là lần sinh/chấm mới trong khi ERT/MPC là lượt cũ; dùng chung reference và protocol làm giảm khác biệt nhưng không loại hết ảnh hưởng của phiên chạy, phiên bản backend API hay tính ngẫu nhiên của judge. Dữ liệu không phải thử nghiệm mù nhiều judge, và các khoảng trên không phản ánh bất định do judge/API thay đổi. Khả năng khái quát cần được kiểm tra trên cặp ảnh và VLM khác.

## Tái lập

- [Dữ liệu, ảnh, caption, điểm và archive](../../outputs/exp32_ablation_ot_mpc_20261219/).
- [Audit tải về](../../outputs/exp32_ablation_ot_mpc_20261219/DOWNLOAD_AUDIT.json) và [manifest](../../outputs/exp32_ablation_ot_mpc_20261219/EXPORT_MANIFEST.json).
- [Script EDA](analyze_exp32.py), chạy `python reports/exp32_ablation_ot_mpc_20261219/analyze_exp32.py` (CPU; không gọi model hay API).
- [Số liệu EDA đầy đủ](eda_metrics.json); [summary gốc](../../outputs/exp32_ablation_ot_mpc_20261219/evaluation/out/judge/summary.md).
