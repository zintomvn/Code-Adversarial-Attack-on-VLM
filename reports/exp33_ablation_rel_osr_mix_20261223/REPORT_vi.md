# Exp33: ablation relation loss, OSR và gradient mixing (FOA 0–99)

Ngày chạy: 23/12/2026. Attack và eval đã xong cả hai lane (MoLab, RTX Pro 6000).

> **Số liệu chính thức** từ `analyze_exp33.py` trên bằng chứng đã tải về (bootstrap 10.000 lần, seed 0):
> [analysis.md](../../experiments/exp33_ablation_rel_osr_mix_20261223/results/analysis.md), [kiểm tra bằng chứng](../../experiments/exp33_ablation_rel_osr_mix_20261223/results/VERIFICATION.txt).

## 1. Tóm tắt

- Bỏ relation loss, bỏ OSR hoặc cố định trọng số mixing **không làm AvgSim thay đổi ở mức phát hiện được**
  (Δ từ −0,011 đến +0,001; mọi CI95 chứa 0).
- ERT đầy đủ cao hơn 10 views không local (+0,031) và 10 views + local OT (+0,021) khi chấm lại trong cùng phiên.
  Hai nhánh này sinh bằng mã cũ (Exp27), nên chênh lệch còn lẫn khác biệt cài đặt.
- Theo quy tắc khóa trước khi chạy: không nêu relation hoặc OSR là đóng góp chính; mixing chỉ là chi tiết cài đặt.

## 2. Mục tiêu

Đo mức đóng góp của relation loss, orthogonal source repulsion (OSR) và gradient mixing thích nghi trong OR-ERT
đối với độ chuyển giao caption sang VLM. Ảnh được tối ưu trên ba CLIP surrogate; bốn VLM (Qwen3-VL-8B,
InternVL3-8B, Gemma-4-E4B, GPT-5.4) và judge `gpt-4o-mini` chỉ dùng để đo. Reference là caption ảnh đích sạch do
chính VLM được đánh giá tạo ra.

Giả thuyết hai phía, chỉ số chính ΔAvgSim = AvgSim(nhánh) − AvgSim(ERT). [Kế hoạch đầy đủ](../../experiments/exp33_ablation_rel_osr_mix_20261223/PLAN_vi.md).

## 3. Thiết kế

Chung: ε = 16/255, 300 bước, seed 2023, 10 views, ρ = 0,3, λ_R = η = 0,5, cặp FOA 0–99.

| Nhánh | Thay đổi so với ERT đầy đủ | Ảnh |
|---|---|---|
| ERT | đối chứng | baseline Exp31 rel sweep (commit `28b64294dd`), dùng lại |
| `no_rel` | `lambda_rel = 0`, `rel_cost = 0` | sinh mới |
| `no_osr` | `osr_weight = 0` | sinh mới |
| `no_mix` | γ cố định 0,414 thay cho γ thích nghi | sinh mới |
| `anchor` | ERT đầy đủ chạy lại, 5 cặp đầu mỗi lane | sinh mới |
| 10V, OT | 10 views không local; + local OT (k-means node) | ảnh Exp32, chỉ chấm lại |

Lane A: cặp 0–49. Lane B: cặp 50–99. Mỗi lane 155 ảnh (khoảng 215 giây/ảnh). Mọi nhánh, kể cả ảnh cũ, được
caption và chấm trong cùng phiên.

### Cổng kiểm

| Cổng | Điều kiện | Lane A | Lane B |
|---|---|---|---|
| G0 (6 bước) | ba nhánh cho ảnh khác anchor | đạt | đạt |
| G-D | \|mean(D_anchor − D_lưu)\| ≤ 0,008 | +0,0004, đạt | +0,0030, đạt |
| G-γ | trung vị γ trong [0,31; 0,55] | 0,468, đạt | 0,507, đạt |

## 4. Kết quả: thay cơ chế local (Exp32, đã có từ trước)

Mã Exp27, n = 100 cặp, chấm ngày 19/12. [Báo cáo Exp32](../../reports/exp32_ablation_ot_mpc_20261219/exp_32_report.md).

| Cấu hình | Local | Relation | OSR | Mixing | AvgSim | ASR ≥ 0,5 | ASR ≥ 0,7 | Đạt ≥ 0,5 cả 4 VLM | Δ so với ERT [CI95] |
|---|---|:-:|:-:|:-:|---|---|---|---|---|
| 10 views | không | ✗ | ✓ | — | 0,6483 | 86,50% | 55,25% | 62/100 | −0,0353 [−0,051; −0,020] |
| + local OT | k-means | ✗ | ✓ | ✓ | 0,6615 | 86,50% | 61,75% | 64/100 | −0,0220 [−0,037; −0,007] |
| **ERT** | entity | ✓ | ✓ | ✓ | **0,6835** | 90,25% | 63,50% | 72/100 | — |

## 5. Kết quả: bỏ từng thành phần (Exp33, mã ORERT)

### 5.1. Gộp 100 cặp

| Cấu hình | Local | Relation | OSR | Mixing | AvgSim | ASR ≥ 0,5 | ASR ≥ 0,7 | Đạt ≥ 0,5 cả 4 VLM | Δ so với ERT [CI95] | p | p Holm | thắng/hòa/thua |
|---|---|:-:|:-:|:-:|---|---|---|---|---|---|---|---|
| **ERT** | entity | ✓ | ✓ | ✓ | **0,6805** | 88,75% | 65,75% | 67/100 | — | — | — | — |
| w/o relation | entity | ✗ | ✓ | ✓ | 0,6700 | 89,25% | 63,50% | 65/100 | −0,0105 [−0,0255; +0,0043] | 0,16 | 0,49 | 37/16/47 |
| w/o OSR | entity | ✓ | ✗ | ✓ | 0,6815 | 88,75% | 66,25% | 61/100 | +0,0010 [−0,0138; +0,0158] | 0,87 | 1,00 | 46/12/42 |
| w/o adaptive mixing | entity | ✓ | ✓ | ✗ | 0,6788 | 89,25% | 64,75% | 69/100 | −0,0018 [−0,0158; +0,0120] | 0,84 | 1,00 | 41/20/39 |
| *10 views (ảnh Exp32)* | không | ✗ | ✓ | — | 0,6500 | 86,00% | 56,00% | 59/100 | −0,0305 [−0,0455; −0,0158] | <0,001 | mô tả | 27/12/61 |
| *+ local OT (ảnh Exp32)* | k-means | ✗ | ✓ | ✓ | 0,6598 | 87,00% | 60,75% | 63/100 | −0,0208 [−0,0353; −0,0065] | 0,005 | mô tả | 36/11/53 |

Thắng/hòa/thua tính cho nhánh so với ERT, trên trung bình 4 VLM mỗi cặp.

### 5.2. Theo VLM (n = 100)

AvgSim / ASR ≥ 0,5:

| Cấu hình | Qwen3-VL | InternVL3 | Gemma-4 | GPT-5.4 |
|---|---|---|---|---|
| **ERT** | 0,742 / 95% | 0,733 / 97% | 0,655 / 88% | 0,592 / 75% |
| w/o relation | 0,720 / 96% | 0,738 / 96% | 0,650 / 90% | 0,572 / 75% |
| w/o OSR | 0,726 / 94% | 0,750 / 98% | 0,665 / 89% | 0,585 / 74% |
| w/o adaptive mixing | 0,721 / 96% | 0,742 / 97% | 0,670 / 88% | 0,582 / 76% |
| *10 views* | 0,694 / 92% | 0,703 / 94% | 0,638 / 86% | 0,565 / 72% |
| *+ local OT* | 0,713 / 93% | 0,737 / 96% | 0,635 / 85% | 0,554 / 74% |

Δ AvgSim so với ERT [CI95, chưa hiệu chỉnh đa kiểm định]:

| Cấu hình | Qwen3-VL | InternVL3 | Gemma-4 | GPT-5.4 |
|---|---|---|---|---|
| w/o relation | −0,022 [−0,048; +0,003] | +0,005 [−0,015; +0,025] | −0,005 [−0,037; +0,027] | −0,020 [−0,058; +0,017] |
| w/o OSR | −0,016 [−0,041; +0,008] | +0,017 [−0,006; +0,041] | +0,010 [−0,018; +0,039] | −0,007 [−0,047; +0,032] |
| w/o adaptive mixing | −0,021 [−0,047; +0,005] | +0,009 [−0,015; +0,034] | +0,015 [−0,015; +0,046] | −0,010 [−0,049; +0,028] |
| *10 views* | −0,048 [−0,073; −0,024] | −0,030 [−0,061; +0,001] | −0,017 [−0,048; +0,012] | −0,027 [−0,065; +0,010] |
| *+ local OT* | −0,029 [−0,052; −0,006] | +0,004 [−0,018; +0,027] | −0,020 [−0,054; +0,012] | −0,038 [−0,074; −0,003] |

Không CI nào của ba nhánh bỏ thành phần loại được 0 ở bất kỳ VLM nào.

### 5.3. Theo lane

| Cấu hình | A: AvgSim | A: ASR ≥0,5 / ≥0,7 | A: Δ [CI95] | A: thắng/hòa/thua | B: AvgSim | B: ASR ≥0,5 / ≥0,7 | B: Δ [CI95] |
|---|---|---|---|---|---|---|---|
| ERT | 0,7080 | 93,5 / 71,0 | — | — | 0,6530 | 84,0 / 60,5 | — |
| w/o relation | 0,6905 | 93,0 / 67,5 | −0,0175 [−0,041; +0,006] | 18/6/26 | 0,6495 | 85,5 / 59,5 | −0,0035 [−0,022; +0,015] |
| w/o OSR | 0,6995 | 90,0 / 69,0 | −0,0085 [−0,031; +0,014] | 23/5/22 | 0,6635 | 87,5 / 63,5 | +0,0105 [−0,008; +0,029] |
| w/o mixing | 0,6990 | 92,5 / 70,5 | −0,0090 [−0,028; +0,010] | 17/11/22 | 0,6585 | 86,0 / 59,0 | +0,0055 [−0,015; +0,025] |
| 10 views | 0,6635 | 86,5 / 59,0 | −0,0445 [−0,065; −0,025] | 12/7/31 | 0,6365 | 85,5 / 53,0 | −0,0165 [−0,037; +0,005] |
| + local OT | 0,6725 | 89,5 / 64,5 | −0,0355 [−0,057; −0,015] | 15/5/30 | 0,6470 | 84,5 / 57,0 | −0,0060 [−0,025; +0,013] |

Số cặp đạt ≥ 0,5 trên cả 4 VLM:
ERT 39/28, w/o relation 37/28, w/o OSR 30/31, w/o mixing 37/32, 10 views 28/31, local OT 33/30 (lane A/lane B,
trên 50 cặp mỗi lane).

### 5.4. Δ theo VLM ở từng lane (CI95, chưa hiệu chỉnh đa kiểm định)

| Lane, cấu hình | Qwen3-VL | InternVL3 | Gemma-4 | GPT-5.4 |
|---|---|---|---|---|
| A, w/o relation | −0,008 [−0,046; +0,028] | +0,006 [−0,020; +0,034] | −0,012 [−0,048; +0,022] | −0,056 [−0,110; −0,006] |
| A, w/o OSR | +0,008 [−0,024; +0,042] | +0,004 [−0,028; +0,036] | +0,004 [−0,030; +0,038] | −0,050 [−0,110; +0,006] |
| A, w/o mixing | +0,004 [−0,022; +0,030] | −0,004 [−0,032; +0,024] | +0,020 [−0,010; +0,050] | −0,056 [−0,106; −0,008] |
| B, w/o relation | −0,036 [−0,068; −0,002] | +0,004 [−0,024; +0,034] | +0,002 [−0,052; +0,058] | +0,016 [−0,034; +0,066] |
| B, w/o OSR | −0,040 [−0,076; −0,006] | +0,030 [−0,002; +0,066] | +0,016 [−0,028; +0,062] | +0,036 [−0,014; +0,088] |
| B, w/o mixing | −0,046 [−0,088; −0,002] | +0,022 [−0,018; +0,062] | +0,010 [−0,044; +0,064] | +0,036 [−0,024; +0,094] |

Hiệu ứng theo VLM không lặp lại giữa hai lane: Qwen3-VL giảm ở B nhưng không ở A; GPT-5.4 giảm ở A nhưng tăng ở B.
Cả ba nhánh trong một lane dùng chung một cột đối chứng nên các chênh lệch cùng dấu không phải bằng chứng độc lập.
Không diễn giải theo VLM.

### 5.5. Kho?ng c?ch cosine t?i ??ch khi b?t OSR

D l? trung b?nh tr?n ba CLIP surrogate c?a 1 tr? cosine similarity gi?a embedding to?n ?nh sau perturbation v? vector ??ch c? ??nh. Vector ??ch k?t h?p embedding ?nh ??ch s?ch v?i embedding v?n b?n ??ch. D ???c ghi sau b??c c?p nh?t. Gi? tr? th?p h?n ngh?a l? g?n ??ch h?n.

| C?p FOA | Kh?ng OSR | C? OSR | ? c? ? kh?ng | T?ng | Gi?m | B?ng |
|---|---:|---:|---:|---:|---:|---:|
| 0?49 | 0,16570 | 0,17156 | +0,00587 | 39 | 11 | 0 |
| 50?99 | 0,16944 | 0,17329 | +0,00385 | 36 | 14 | 0 |
| **0?99** | **0,16757** | **0,17243** | **+0,00486** | **75** | **25** | **0** |

T?nh t? final_D trong receipts c?a ert v? no_osr. CI95% c?a ? g?p l? [+0,00323; +0,00645], t?nh b?ng bootstrap percentile gh?p c?p v?i 10.000 l?n l?y m?u v? seed 42. ??y l? ph?n t?ch th?m d?.

#### C?c th?nh ph?n loss ? b??c 300

So s?nh trace c?a anchor ch?y l?i v? no_osr tr?n 10 c?p 0?4 v? 50?54.

| Loss | Kh?ng OSR | C? OSR | T?ng | Gi?m | B?ng |
|---|---:|---:|---:|---:|---:|
| Global target G | ?2,481146 | ?2,461251 | 10 | 0 | 0 |
| Orthogonal source O | 0,085743 | 0,029870 | 0 | 10 | 0 |
| Entity L_E | 0,587704 | 0,583504 | 4 | 6 | 0 |
| Relation L_R | 0,234462 | 0,234299 | 5 | 5 | 0 |

L_E t?ng ? c?c c?p 1, 3, 50, 54. L_R t?ng ? c?c c?p 1, 3, 52, 53, 54. C?c c?p c?n l?i gi?m t??ng ?ng. Trace l?u gi? tr? loss d?ng scalar. C?n ?o cosine gi?a gradient local v? gradient global tr?n c?ng tr?ng th?i ?? ki?m tra gradient conflict tr?n 100 c?p.

### 5.5b. Theo nhóm cặp (AvgSim)

| Cấu hình | 0–19 | 20–59 | 60–99 |
|---|---|---|---|
| ERT | 0,7125 | 0,7044 | 0,6406 |
| w/o relation | 0,7025 | 0,6813 | 0,6425 |
| w/o OSR | 0,7075 | 0,6956 | 0,6544 |
| w/o mixing | 0,7125 | 0,6931 | 0,6475 |
| *10 views* | 0,6725 | 0,6625 | 0,6262 |
| *+ local OT* | 0,6713 | 0,6756 | 0,6381 |

### 5.6. Anchor (ERT chạy lại, 5 cặp mỗi lane)

| Lane | AvgSim anchor | Δ so với ảnh ERT lưu trên cùng 5 cặp [CI95] |
|---|---|---|
| A | 0,7400 | +0,040 [−0,005; +0,110] |
| B | 0,6650 | −0,010 [−0,065; +0,040] |

D của anchor khớp ảnh lưu (cổng G-D đạt) nhưng điểm VLM vẫn dao động giữa hai lần chạy: trung bình |ΔAvgSim| mỗi
cặp là 0,050 trên 10 cặp anchor. Mức này lớn hơn nhiều so với Δ trung bình của ba nhánh bỏ thành phần; n = 10 còn nhỏ.

## 6. Kết luận theo giả thuyết

| Giả thuyết | Dự đoán trước khi chạy | Kết quả | Hành động theo protocol |
|---|---|---|---|
| H1 relation | `no_rel` thấp hơn, dưới 0,015 | −0,011, CI chứa 0 | bỏ "Relation" khỏi claim chính |
| H2 OSR | `no_osr` thấp hơn, nhỏ | +0,001, CI chứa 0 | bỏ OSR khỏi đóng góp chính |
| H3 mixing | `no_mix` thấp hơn, chưa rõ cỡ | −0,002, CI chứa 0 | mô tả mixing là chi tiết cài đặt |

"Không phát hiện khác biệt" không có nghĩa hiệu ứng bằng 0: với n = 100, hiệu ứng nhỏ hơn khoảng 0,015 nằm dưới
độ phân giải của thí nghiệm.

## 7. Hệ quả cho paper

- Bảng ablation có thể giữ cả ba hàng như kết quả trung thực, nhưng không viết rằng relation, OSR hay mixing làm
  tăng transfer.
- Lợi thế so với local OT chưa được quy cho thành phần nào. Hai việc nên làm, cùng bằng mã ORERT:
  1. ablation entity node so với k-means node (thành phần chưa được tắt riêng);
  2. sinh lại 10 views và local OT để bảng ablation chỉ dùng một bộ mã (200 ảnh, khoảng 12 giờ GPU).

Cả hai việc này **chưa chạy**.

## 8. Sai lệch và giới hạn

- Cặp 0–99 là tập phát triển; một judge.
- γ cố định 0,414 (trung vị của Exp32) thấp hơn trung vị đo lại 12–18%.
- 10 views và local OT sinh bằng mã Exp27, khác mã của ERT đối chứng.
- Bộ ảnh ERT của Exp32 và ERT đối chứng Exp33 khác nhau (0/100 ảnh trùng); trên 100 cặp AvgSim gần nhau (0,6835 và
  0,6805, chấm ở hai phiên).
- Chấm lại cùng ảnh ở phiên mới (cặp 50–99): ba VLM local lệch không quá 0,004, GPT-5.4 cao hơn khoảng 0,03. Không
  so số tuyệt đối giữa các phiên.
- Sandbox lane A bị thu hồi một lần khi đang attack và chạy tiếp từ Drive; không tính lại cặp đã có.
- Hai flag `--osr_weight`, `--gamma_fixed` trong `src/ORERT_Attack` **chưa commit**; notebook nhúng bản đã sửa (mặc
  định cho ảnh trùng từng bit với bản commit, kiểm bằng `test_x33.py`).

## 9. Dữ liệu và tái lập

- Bằng chứng trên máy (không nằm trong git): `experiments/exp33_ablation_rel_osr_mix_20261223/results/` gồm `exp33_laneA.zip`, `exp33_laneB.zip`,
  hai thư mục đã giải nén `lane_A/`, `lane_B/` (ảnh, receipt, caption, điểm), `analysis.md`, `VERIFICATION.txt`.
- Kiểm tra: mỗi lane 305 receipt khớp sha256 ảnh, không ảnh nào vượt L∞ 16 theo receipt, 305 ảnh được chấm trùng byte
  với ảnh attack/đối chứng, 1220 ô điểm khớp file judge.
- Bản gốc trên Drive: `Exp33_ablation/4994613503/lane{A,B}/`.
- Notebook và test: `experiments/exp33_ablation_rel_osr_mix_20261223/molab/`.
- Chạy lại phân tích (CPU):

```
python experiments/exp33_ablation_rel_osr_mix_20261223/analyze_exp33.py experiments/exp33_ablation_rel_osr_mix_20261223/results/lane_A experiments/exp33_ablation_rel_osr_mix_20261223/results/lane_B
```

## 10. Phân tích bổ sung: concept retention trên caption Exp33

**Mục tiêu nghiên cứu.** Kiểm tra liệu tín hiệu giảm compositional drift của Exp32 có xuất hiện lại khi đánh giá trong phiên Exp33 hay không và liệu các ablation riêng lẻ có ảnh hưởng đến mức giữ concept ngoài vật chính. Phân tích hồi cứu từ caption đã lưu, không sinh ảnh hay gọi model mới.

Dùng cùng danh sách concept và regex của [Problem Analysis](../eda_paper_problem_analysis_20261222/scripts/concepts.py) trên 20 cặp FOA 0–19 × 4 VLM. Mỗi concept chỉ được tính khi xuất hiện trong caption đích sạch của chính VLM đó. Đọc caption từ `results/lane_A/eval/refs/target_<model>.jsonl` và `results/lane_A/eval/<config>/description/adversarial_<model>.jsonl`. Tỷ lệ là tổng lần khớp chia cho tổng lượt concept đủ điều kiện. Bootstrap 10.000 lần theo cặp, NumPy `default_rng(0)`, CI percentile 95%.

| Cấu hình | Ngoài vật chính (373) | Vật chính (76) | Thuộc tính (121) | Hành động (62) | Vật khác (124) | Bối cảnh (66) | ERT − nhánh, ngoài vật chính [CI95] |
|---|---:|---:|---:|---:|---:|---:|---|
| ERT | 57,6% | 88,2% | 48,8% | 61,3% | 63,7% | 59,1% | — |
| 10V | 50,9% | 90,8% | 42,1% | 56,5% | 54,0% | 56,1% | +6,7 [+2,0; +11,3] |
| Local OT | 54,4% | 86,8% | 43,0% | 58,1% | 59,7% | 62,1% | +3,2 [−1,3; +7,6] |
| w/o relation | 56,0% | 89,5% | 48,8% | 53,2% | 61,3% | 62,1% | +1,6 [−4,2; +6,6] |
| w/o OSR | 57,6% | 84,2% | 46,3% | 67,7% | 66,9% | 51,5% | 0,0 [−3,7; +4,1] |
| w/o adaptive mixing | 58,7% | 92,1% | 45,5% | 66,1% | 67,7% | 59,1% | −1,1 [−5,5; +3,5] |

Đơn vị chênh lệch là điểm phần trăm. ERT giữ nhiều concept ngoài vật chính hơn 10V, nhưng lợi thế so với Local OT nhỏ hơn lần đánh giá Exp32 (+6,2 điểm, CI95 [+1,3; +10,9]). Ba ablation có CI chứa 0. Chỉ số hành động của ERT cao hơn nhánh bỏ relation 8,1 điểm (CI95 [−5,9; +24,2]), nên chưa đủ bằng chứng cho claim cải thiện quan hệ hoặc hành động. Chỉ số này đo mention bằng từ khóa, không kiểm binding hay quan hệ trực tiếp. Cùng 20 cặp development, ảnh ERT khác giữa hai lần đánh giá và chưa hiệu chỉnh đa kiểm định. Cần xác nhận trên cặp chưa dùng để tuning.
