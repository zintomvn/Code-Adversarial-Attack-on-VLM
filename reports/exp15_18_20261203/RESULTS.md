# Exp15/16/18: kết quả hoàn tất

Kiểm tra trực tiếp MoLab lúc **20:18:45 ngày 03/12/2026 (UTC+7)**: 60/60 attack hoàn tất và vượt kiểm tra ảnh/checkpoint; 180/180 caption adversarial và điểm judge mới hoàn tất. Judge là `gpt-4o-mini`; reference là caption clean target của chính VLM tương ứng. Dùng ảnh `adv.png` tại bước 300, không chọn checkpoint theo điểm judge.

| Cấu hình | Average Sim (60 điểm) | ASR ≥ 0.5 |
|---|---:|---:|
| Baseline OSRT + Local OT, cache cố định | 0.7300 | 56/60 (93.33%) |
| Exp15: năm crop lớn | 0.7217 | 55/60 (91.67%) |
| Exp16: giới hạn pixel hợp lệ | **0.7433** | 56/60 (93.33%) |
| Exp18: photometric nhẹ | 0.7050 | **57/60 (95.00%)** |

Mỗi ô dưới đây là **Average Sim / số thành công trên 20 ảnh** với ngưỡng 0.5.

| Cấu hình | Qwen3-VL | InternVL | GPT-5 |
|---|---:|---:|---:|
| Baseline | 0.725 / 18 | 0.715 / 18 | 0.750 / 20 |
| Exp15 | 0.715 / 18 | 0.735 / 19 | 0.715 / 18 |
| Exp16 | 0.740 / 19 | 0.770 / 18 | 0.720 / 19 |
| Exp18 | 0.735 / 20 | 0.685 / 18 | 0.695 / 19 |

Exp16 cao hơn baseline 0.0133 điểm trung bình; Exp18 cao hơn baseline một trường hợp thành công nhưng điểm trung bình thấp hơn 0.025. Đây là kết quả trên 20 cặp ảnh, ba VLM; khoảng bootstrap theo cặp của chênh lệch Average Sim vẫn chứa 0 cho cả ba cấu hình. Chưa chứng minh cải thiện ổn định ngoài tập này.

Đã xác minh từng model/cấu hình có 20 cặp độc nhất và điểm hữu hạn trong [0,1]. 40 caption reference/baseline và 20 điểm baseline tái sử dụng trong mỗi cache khớp chính xác với cache cố định. Không chạy lại attack hay sinh lại baseline trong lần phục hồi caption/evaluation.

Dependency thiếu `accelerate` được bổ sung chỉ trên MoLab; giữ nguyên `torch==2.11.0` và `transformers==5.20.1`. Evaluation-only chạy 20:13:20–20:18:23 UTC+7. Không tải weights về máy local.

Artifact:

- [Bằng chứng kiểm tra kết quả](final_results_check.json)
- [Kiểm tra archive CRC/SHA](evaluation_archive_verification.json)
- [ZIP captions, scores và metadata](C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/exp15_16_18_evaluation_complete.zip)
- Raw JSON: `C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/raw_evaluation_complete/`.
- [ZIP đầy đủ ảnh attack và trajectory của 60 mẫu](C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/exp15_16_18_all60_attack_logs_images.zip): 60 receipt, 60 trajectory, đủ 18.000 dòng (300 bước/mẫu), 50.411.365 bytes. CRC và toàn bộ member SHA-256 đã kiểm tra; xem [bằng chứng](full_attack_archive_verification.json). Raw logs đã giải nén vào `C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/raw_attack_complete/`.

ZIP có 176 members, SHA-256 `ea5d39a44cc4a67a803e71e3f1a90d235f20426cc8e4fe29de6f039bca907758`; CRC và SHA-256 của toàn bộ 175 payload members đều đạt.
