# Đối chiếu MPC với Exp27 trên FOA 20–59 — 12/12/2026

Mục tiêu nghiên cứu: đối chiếu điểm MPC và ba nhánh Exp27 trên **cùng 40 cặp ảnh nguồn–đích FOA 20–59**, với caption đích sạch của chính VLM được chấm làm tham chiếu benchmark. Đây là phân tích hồi cứu artifact đã lưu, không chạy lại attack, VLM hoặc judge.

## Mapping ảnh

**Bundle được chỉ định không chứa 40 ảnh MPC tương ứng.** Manifest `new800` của `datasets/mpc_attack_full_bundle_v1` có 800 cặp; không cặp nào khớp cả hash RGB nguồn và đích với Exp27 20–59. Các tên `images/img/0/0020.png` là **vị trí** trong `new800`, không phải FOA pair ID 20. Ví dụ vị trí 20 của new800 là pair ID 128.

Tìm được artifact bổ sung sẵn có tại `datasets/h57_mpc200_pack`: **40/40 cặp khớp chính xác cả hash RGB nguồn và đích**. FOA ID giữ nguyên 20–59, còn vị trí MPC200 là:

| FOA ID | Vị trí MPC200 |
|---|---|
| 20–29 | 13–22 |
| 30–39 | 24–33 |
| 40–49 | 35–44 |
| 50–59 | 46–55 |

Đã tính lại hash PNG và RGB của 80 ảnh sạch Exp27 so với manifest, đồng thời mở các ZIP bên trong TAR MPC200 và xác minh **40/40 hash PNG adversarial khớp bản ghi judge**. Không hash adversarial nào trong 40 ảnh này xuất hiện ở bundle được chỉ định. Không giải nén hoặc tải weights.

## Kết quả trên Qwen3-VL-8B

Qwen là VLM chung giữa hai thí nghiệm. MPC có Gemma, Exp27 có InternVL; không gộp những VLM khác nhau vào bảng so sánh.

| Phương pháp | Số cặp | AvgSim | ASR ≥ 0,5 |
|---|---:|---:|---:|
| MPC | 40 | 0,6825 | 38/40 (95%) |
| Exp27 A — 10V | 40 | 0,7325 | 39/40 (97,5%) |
| Exp27 B — 10V + OT | 40 | 0,7525 | 39/40 (97,5%) |
| Exp27 C — 10V + ERT | 40 | **0,7675** | **40/40 (100%)** |

| Chênh lệch với MPC | ΔAvgSim | Bootstrap CI95% | Thắng / hòa / thua |
|---|---:|---|---|
| A − MPC | +0,0500 | [−0,0050; +0,1075] | 18 / 12 / 10 |
| B − MPC | +0,0700 | [+0,0175; +0,1250] | 21 / 7 / 12 |
| C − MPC | +0,0850 | [+0,0325; +0,1400] | 22 / 9 / 9 |

Bootstrap ghép cặp theo FOA ID, 10.000 lần, seed 20261212. Điểm càng cao thể hiện caption càng giống đích theo judge; đây không phải chỉ số chất lượng ảnh.

**Giới hạn:** Cả hai dùng `gpt-4o-mini` và caption đích sạch của chính Qwen, nhưng **0/40 caption tham chiếu trùng nguyên văn** giữa hai lượt. Chưa xác minh toàn bộ cấu hình sinh caption lịch sử tương đương; Exp27 hiện ghi greedy, max_new_tokens=64. Vì vậy bảng là **so sánh lịch sử trên cùng cặp ảnh**, chưa đủ để quy toàn bộ +0,0850 cho phương pháp ERT trong một thí nghiệm kiểm soát chung pipeline caption/reference. Không gọi các CI trên là bằng chứng hiệu quả phương pháp sau khi đã loại các yếu tố gây nhiễu.

Không có giả thuyết tối ưu mới được chạy. Kết quả hồi cứu cho thấy ERT đứng đầu trong các điểm đã lưu trên panel này; để kiểm định kiểm soát cần chấm các caption MPC với cùng reference Exp27, hoặc caption lại mọi nhánh bằng chung cấu hình trên MoLab.

## Artifact và tái lập

- [Bảng mapping, hash, điểm và caption](mapping_scores.csv)
- [Mapping JSON](mapping_scores.json)
- [Tóm tắt số liệu](comparison.json)
- [Script CPU](compare_saved.py): `python reports/mpc_exp27_comparison_20261212/compare_saved.py`
- [Xác minh độc lập](VERIFIER.json)

Nguồn MPC: `datasets/h57_mpc200_pack/h57_mpc200_victim_scores_v1.json`, `h57_mpc200_position_map_v1.json`, năm TAR export. Nguồn Exp27: input manifest/80 PNG sạch và `outputs/exp28_head2head_20261212/inputs/exp27_reference/judge_qwen3_vl.jsonl` (bản sao điểm Exp27 đã lưu).
