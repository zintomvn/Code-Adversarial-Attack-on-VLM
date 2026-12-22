# REPORT_500 — Phân tích gộp 500 cặp FOA (0–499): ERT so với 6 baseline trên 4 VLM

**Ngày:** 20/12/2026 · **Nhánh:** `research/paper` · **Trạng thái:** hoàn tất; số liệu tính lại từ điểm thô
**Nguồn dữ liệu:** cặp 0–199 từ Exp31 (`outputs/exp31_eval_run/`), cặp 200–499 từ Exp29 N500 (`outputs/exp29_n500_20261219/`).
**Báo cáo liên quan:** [`REPORT_200-499.md`](REPORT_200-499.md) (chỉ 300 cặp 200–499, có ví dụ caption và phân tích lỗi chi tiết hơn) · [`BASELINE_COMPARISON_200_499_vi.md`](../exp29_ert_scale_ablation_20261213/BASELINE_COMPARISON_200_499_vi.md).
**Phương pháp viết:** skill `ml-paper-writing` (mỗi phần nêu claim, bằng chứng, sai số; mục Limitations riêng).

---

## 0. Tóm tắt

**Mục tiêu nghiên cứu.** Hai câu hỏi, cả hai cần 500 cặp mới trả lời được:

- **H1 (hiệu quả).** ERT (10 view, ε = 16/255, 300 bước) tạo ảnh đối kháng chuyển giao ngữ nghĩa mục tiêu sang VLM chưa thấy tốt hơn cả 6 baseline, ở từng VLM chứ không chỉ ở trung bình.
- **H2 (độ tin cậy của H1).** Lợi thế của ERT không do chọn cặp hay do tuning: nó giống nhau trên khối phát triển (cặp 0–99, từng dùng ở Exp27/28/30/31), khối trung gian (100–199) và khối held-out (200–499).

Tiêu chí bác bỏ H1: ở một VLM bất kỳ, CI 95% của ERT − baseline tốt nhất chứa 0. Tiêu chí bác bỏ H2: hiệu số của lợi thế giữa hai cohort có CI loại trừ 0 với độ lớn thực tế đáng kể.

**Kết luận.** H1 và H2 đều được ủng hộ.

1. **ERT hạng 1 trên cả 4 VLM**, AvgSim **0.650**, so với M-Attack-v2 0.562 (+0.088 [+0.077, +0.100]) và MPC 0.557 (+0.093 [+0.082, +0.104]). CI hẹp hơn khoảng 25% so với chỉ dùng 300 cặp.
2. **ERT lớn hơn hoặc bằng mọi baseline ở mọi ngưỡng 0.1–0.9 trên cả 4 VLM** (đường ASR@t không bị cắt).
3. **Độ bền vững trên 4 VLM là điểm khác biệt rõ nhất:** 62.0% số cặp ERT đạt ≥ 0.5 trên *cả bốn* VLM, so với 36.2% (M-Attack-v2) và 31.2% (MPC), chênh +0.258 [+0.210, +0.306] và +0.308 [+0.260, +0.356]. Ở ngưỡng 0.7: 22.8% so với 10.6% và 9.4%.
4. **Lợi thế đồng nhất giữa các cohort (H2).** ERT − M-Attack-v2: +0.086 (0–99), +0.091 (100–199), +0.088 (200–499). Hiệu số giữa hai cohort bằng −0.001 [−0.024, +0.022]. Khối phát triển không cho kết quả cao hơn khối held-out, nên không thấy dấu hiệu tuning làm phồng kết quả.
5. **Lợi thế khác nhau theo VLM, ổn định giữa hai cohort:** lớn nhất ở GPT-5.4 (+0.132 so với v2, +0.180 so với MPC) và Gemma-4 (+0.105, +0.117); nhỏ nhất ở InternVL3 (+0.050, +0.019).
6. **ERT không thắng mọi cặp:** thấp hơn M-Attack-v2 ở 114/500 cặp (22.8%) và thấp hơn MPC ở 93/500 (18.6%) trên AvgSim.
7. **Giới hạn chính:** một judge (gpt-4o-mini, điểm theo bậc 0.1), một lần chạy mỗi cặp, ảnh baseline do chủ benchmark sinh. Chưa xác minh được rằng ERT ở Exp31 và Exp29 dùng đúng cùng cấu hình. Xem mục 8.

![Hình 1](figures_500/fig1_mean_500.png)
*Hình 1. Điểm judge trung bình theo VLM trên 500 cặp (thanh sai số = CI 95% chuẩn tắc).*

---

## 1. Thiết lập

| Mục | Giá trị |
|---|---|
| Tập cặp | FOA source–target pairs, id 0..499 (n = 500). Cohort A = 0–199 (Exp31), cohort B = 200–499 (Exp29) |
| Method | ERT, M-Attack-v2, MPC-Attack, FOA-Attack, M-Attack, X-Transfer-Paired, AttackVLM |
| VLM | Gemma-4-E4B, Qwen3-VL-8B, InternVL3-8B (3 VLM mở), GPT-5.4 (API) |
| Tham chiếu / ứng viên | Caption của chính VLM cho ảnh mục tiêu sạch / cho ảnh đối kháng; prompt "Describe this image in one concise sentence, no longer than 20 words." |
| Judge | gpt-4o-mini, điểm bậc 0.1 (cả hai cohort; Exp31 ghi nhiệt độ 0 và 5.600 điểm, không thiếu, không lỗi) |
| Chỉ số | Mean; ASR@t = tỉ lệ cặp có điểm ≥ t; AvgSim = trung bình 4 VLM theo cặp; "đạt trên cả 4 VLM" = điểm ≥ t ở mọi VLM |
| Thống kê | Bootstrap theo cặp, 10,000 lần, seed 0, resample cặp chung cho cả 4 VLM. Hiệu số giữa hai cohort (DiD): resample độc lập trong từng cohort |

**Kiểm tra gộp dữ liệu.** Cột AvgSim của ERT trong `per_pair_scores.csv` (Exp31) trùng giá trị tôi tính lại từ 4 cột VLM, sai lệch tối đa 1e-16. Cohort B đã được kiểm ở [`REPORT_200-499.md`](REPORT_200-499.md) mục 1 (đủ 300 cặp ở mọi ô, khớp `SUMMARY.json`). Các số trong báo cáo này cho cohort A và B riêng lẻ khớp bảng của hai báo cáo trước.

---

## 2. Kết quả tổng hợp

### 2.1 Điểm trung bình (in đậm = tốt nhất mỗi cột)

| Method | Gemma-4-E4B | Qwen3-VL-8B | InternVL3-8B | GPT-5.4 | AvgSim |
|---|---:|---:|---:|---:|---:|
| Ours-ERT | **0.637 ± 0.017** | **0.689 ± 0.015** | **0.702 ± 0.014** | **0.572 ± 0.019** | **0.650 ± 0.012** |
| M-Attack-v2 | 0.532 ± 0.020 | 0.623 ± 0.019 | 0.651 ± 0.016 | 0.440 ± 0.021 | 0.562 ± 0.014 |
| MPC-Attack | 0.519 ± 0.020 | 0.634 ± 0.017 | 0.682 ± 0.015 | 0.392 ± 0.022 | 0.557 ± 0.013 |
| FOA-Attack | 0.412 ± 0.022 | 0.539 ± 0.022 | 0.580 ± 0.019 | 0.312 ± 0.022 | 0.460 ± 0.017 |
| M-Attack | 0.379 ± 0.022 | 0.523 ± 0.022 | 0.546 ± 0.020 | 0.266 ± 0.020 | 0.428 ± 0.016 |
| X-Transfer-Paired | 0.148 ± 0.017 | 0.288 ± 0.024 | 0.275 ± 0.022 | 0.160 ± 0.017 | 0.218 ± 0.016 |
| AttackVLM | 0.033 ± 0.006 | 0.027 ± 0.006 | 0.021 ± 0.005 | 0.021 ± 0.005 | 0.026 ± 0.004 |

### 2.2 ASR@0.5 / @0.7 / @0.9 (%)

| Method | Gemma-4-E4B | Qwen3-VL-8B | InternVL3-8B | GPT-5.4 |
|---|---|---|---|---|
| Ours-ERT | 84 / 56 / 10 | 91 / 63 / 18 | 93 / 67 / 19 | 75 / 43 / 6 |
| M-Attack-v2 | 68 / 36 / 5 | 80 / 53 / 12 | 87 / 58 / 11 | 51 / 23 / 1 |
| MPC-Attack | 65 / 34 / 4 | 85 / 54 / 12 | 91 / 65 / 14 | 43 / 19 / 1 |
| FOA-Attack | 46 / 23 / 2 | 67 / 41 / 6 | 75 / 45 / 7 | 32 / 13 / 1 |
| M-Attack | 41 / 17 / 1 | 65 / 38 / 6 | 70 / 39 / 6 | 26 / 8 / 1 |
| X-Transfer-Paired | 10 / 3 / 0 | 29 / 13 / 2 | 28 / 10 / 2 | 10 / 2 / 0 |
| AttackVLM | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

![Hình 3](figures_500/fig3_asr_curves_500.png)
*Hình 3. ASR@t theo ngưỡng t, mỗi panel một VLM, 500 cặp. ERT (đường đậm) lớn hơn hoặc bằng mọi baseline ở mọi ngưỡng 0.1–0.9 trên cả 4 VLM.*

Thứ hạng method trong từng VLM trùng khớp giữa hai cohort ở cả 4 VLM. Thứ tự là ERT > M-Attack-v2 > MPC > FOA > M-Attack > X-Transfer > AttackVLM ở Gemma-4 và GPT-5.4, và ERT > MPC > M-Attack-v2 > FOA > M-Attack > X-Transfer > AttackVLM ở Qwen3-VL và InternVL3. Thứ tự độ khó của VLM với các method chính là InternVL3 < Qwen3-VL < Gemma-4 < GPT-5.4 (điểm giảm dần).

---

## 3. Phân tích từng VLM (500 cặp)

Mỗi bảng xếp theo điểm trung bình giảm dần. "Điểm 0" là tỉ lệ cặp judge cho 0. Cột cuối là tỉ lệ cặp ERT cao hơn / bằng / thấp hơn method ở hàng đó. Với M-Attack-v2 và MPC, 16–31% cặp hoà do điểm lượng tử hoá.

### 3.1 Gemma-4-E4B

| Hạng | Method | Mean ± CI95 | Median | ASR@0.5 | ASR@0.7 | ASR@0.9 | Điểm 0 | ERT − method [CI95] | Thắng / hoà / thua của ERT |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | Ours-ERT | 0.637 ± 0.017 | 0.70 | 84.0% | 55.8% | 9.6% | 0.8% | — | — |
| 2 | M-Attack-v2 | 0.532 ± 0.020 | 0.50 | 68.0% | 36.0% | 4.6% | 2.4% | +0.105 [+0.084, +0.125] | 55 / 23 / 22 % |
| 3 | MPC-Attack | 0.519 ± 0.020 | 0.50 | 64.8% | 34.4% | 3.6% | 3.4% | +0.117 [+0.099, +0.136] | 60 / 21 / 20 % |
| 4 | FOA-Attack | 0.412 ± 0.022 | 0.40 | 46.0% | 23.0% | 2.4% | 8.8% | +0.225 [+0.203, +0.247] | 73 / 17 / 11 % |
| 5 | M-Attack | 0.379 ± 0.022 | 0.40 | 41.0% | 17.2% | 1.4% | 13.6% | +0.258 [+0.235, +0.280] | 78 / 14 / 8 % |
| 6 | X-Transfer-Paired | 0.148 ± 0.017 | 0.10 | 9.6% | 2.6% | 0.2% | 46.0% | +0.488 [+0.467, +0.510] | 95 / 3 / 2 % |
| 7 | AttackVLM | 0.033 ± 0.006 | 0.00 | 0.2% | 0.0% | 0.0% | 78.2% | +0.604 [+0.585, +0.621] | 99 / 1 / 0 % |

ERT hơn M-Attack-v2 +0.105 và MPC +0.117; hai baseline này ngang nhau ở VLM này. ERT đạt ASR@0.7 là 55.8% so với 36.0% và 34.4%.

### 3.2 Qwen3-VL-8B

| Hạng | Method | Mean ± CI95 | Median | ASR@0.5 | ASR@0.7 | ASR@0.9 | Điểm 0 | ERT − method [CI95] | Thắng / hoà / thua của ERT |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | Ours-ERT | 0.689 ± 0.015 | 0.70 | 91.0% | 63.2% | 17.8% | 0.2% | — | — |
| 2 | MPC-Attack | 0.634 ± 0.017 | 0.70 | 84.6% | 53.6% | 11.6% | 0.8% | +0.055 [+0.039, +0.072] | 47 / 29 / 23 % |
| 3 | M-Attack-v2 | 0.623 ± 0.019 | 0.70 | 79.6% | 53.4% | 12.2% | 1.2% | +0.066 [+0.048, +0.084] | 47 / 30 / 23 % |
| 4 | FOA-Attack | 0.539 ± 0.022 | 0.50 | 66.8% | 40.8% | 6.2% | 4.8% | +0.150 [+0.131, +0.170] | 63 / 22 / 15 % |
| 5 | M-Attack | 0.523 ± 0.022 | 0.50 | 65.0% | 37.8% | 6.4% | 7.4% | +0.166 [+0.146, +0.185] | 66 / 20 / 14 % |
| 6 | X-Transfer-Paired | 0.288 ± 0.024 | 0.20 | 28.6% | 13.4% | 2.2% | 30.0% | +0.401 [+0.378, +0.425] | 88 / 7 / 5 % |
| 7 | AttackVLM | 0.027 ± 0.006 | 0.00 | 0.0% | 0.0% | 0.0% | 81.8% | +0.662 [+0.646, +0.678] | 100 / 0 / 0 % |

Mức chênh vừa phải (+0.066 so với M-Attack-v2, +0.055 so với MPC). ASR@0.9 của ERT là 17.8%, so với 12.2% và 11.6%.

### 3.3 InternVL3-8B

| Hạng | Method | Mean ± CI95 | Median | ASR@0.5 | ASR@0.7 | ASR@0.9 | Điểm 0 | ERT − method [CI95] | Thắng / hoà / thua của ERT |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | Ours-ERT | 0.702 ± 0.014 | 0.70 | 92.8% | 66.8% | 18.6% | 0.0% | — | — |
| 2 | MPC-Attack | 0.682 ± 0.015 | 0.70 | 91.2% | 64.6% | 13.6% | 0.4% | +0.019 [+0.005, +0.033] | 39 / 31 / 30 % |
| 3 | M-Attack-v2 | 0.651 ± 0.016 | 0.70 | 86.6% | 58.4% | 11.0% | 0.4% | +0.050 [+0.034, +0.067] | 45 / 28 / 27 % |
| 4 | FOA-Attack | 0.580 ± 0.019 | 0.60 | 74.8% | 45.0% | 7.4% | 2.8% | +0.122 [+0.104, +0.141] | 60 / 22 / 18 % |
| 5 | M-Attack | 0.546 ± 0.020 | 0.50 | 70.2% | 38.6% | 6.4% | 4.2% | +0.156 [+0.138, +0.174] | 66 / 20 / 14 % |
| 6 | X-Transfer-Paired | 0.275 ± 0.022 | 0.20 | 28.2% | 10.0% | 2.2% | 29.0% | +0.427 [+0.404, +0.449] | 91 / 5 / 4 % |
| 7 | AttackVLM | 0.021 ± 0.005 | 0.00 | 0.0% | 0.0% | 0.0% | 86.4% | +0.681 [+0.665, +0.695] | 100 / 0 / 0 % |

InternVL3 là VLM dễ bị đánh lừa nhất và là nơi các method gần nhau nhất. ERT − MPC chỉ +0.019 [+0.005, +0.033], tức khoảng một phần năm bậc điểm 0.1; ERT thắng 39%, thua 30%. Cận dưới CI gần như không đổi so với 300 cặp (+0.004 → +0.005) vì điểm ước lượng cũng giảm nhẹ (+0.023 → +0.019). Đây vẫn là chênh lệch nhỏ nhất trong báo cáo và chưa hiệu chỉnh đa so sánh. Ở VLM này MPC hơn M-Attack-v2 rõ: +0.031 [+0.016, +0.046].

### 3.4 GPT-5.4

| Hạng | Method | Mean ± CI95 | Median | ASR@0.5 | ASR@0.7 | ASR@0.9 | Điểm 0 | ERT − method [CI95] | Thắng / hoà / thua của ERT |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | Ours-ERT | 0.572 ± 0.019 | 0.60 | 74.6% | 42.6% | 5.6% | 1.8% | — | — |
| 2 | M-Attack-v2 | 0.440 ± 0.021 | 0.50 | 51.2% | 23.0% | 1.4% | 7.8% | +0.132 [+0.110, +0.154] | 61 / 18 / 21 % |
| 3 | MPC-Attack | 0.392 ± 0.022 | 0.40 | 43.0% | 19.2% | 1.4% | 11.6% | +0.180 [+0.156, +0.205] | 66 / 16 / 18 % |
| 4 | FOA-Attack | 0.312 ± 0.022 | 0.30 | 32.0% | 12.6% | 1.0% | 21.4% | +0.260 [+0.238, +0.283] | 78 / 12 / 10 % |
| 5 | M-Attack | 0.266 ± 0.020 | 0.20 | 25.6% | 7.6% | 0.6% | 24.6% | +0.306 [+0.285, +0.328] | 84 / 9 / 7 % |
| 6 | X-Transfer-Paired | 0.160 ± 0.017 | 0.10 | 10.4% | 2.4% | 0.2% | 46.0% | +0.412 [+0.390, +0.435] | 91 / 5 / 4 % |
| 7 | AttackVLM | 0.021 ± 0.005 | 0.00 | 0.0% | 0.0% | 0.0% | 85.4% | +0.551 [+0.531, +0.570] | 98 / 2 / 0 % |

Chênh lớn nhất: ERT hơn M-Attack-v2 +0.132 và MPC +0.180. FOA và M-Attack có 21% và 25% điểm 0 trên GPT-5.4; ERT chỉ 1.8%, M-Attack-v2 7.8%, MPC 11.6%. MPC thua M-Attack-v2 rõ ở đây (mục 6).

---

## 4. ERT so với từng baseline

| ERT − … | Gemma-4-E4B | Qwen3-VL-8B | InternVL3-8B | GPT-5.4 | AvgSim |
|---|---|---|---|---|---|
| M-Attack-v2 | +0.105 [+0.084, +0.125] | +0.066 [+0.048, +0.084] | +0.050 [+0.034, +0.067] | +0.132 [+0.110, +0.154] | +0.088 [+0.076, +0.100] |
| MPC-Attack | +0.117 [+0.099, +0.136] | +0.055 [+0.039, +0.072] | +0.019 [+0.005, +0.033] | +0.180 [+0.156, +0.205] | +0.093 [+0.082, +0.104] |
| FOA-Attack | +0.225 [+0.203, +0.247] | +0.150 [+0.131, +0.170] | +0.122 [+0.104, +0.141] | +0.260 [+0.238, +0.283] | +0.189 [+0.176, +0.202] |
| M-Attack | +0.258 [+0.235, +0.280] | +0.166 [+0.146, +0.185] | +0.156 [+0.138, +0.174] | +0.306 [+0.285, +0.328] | +0.221 [+0.208, +0.234] |
| X-Transfer-Paired | +0.488 [+0.467, +0.510] | +0.401 [+0.378, +0.425] | +0.427 [+0.404, +0.449] | +0.412 [+0.390, +0.435] | +0.432 [+0.416, +0.448] |
| AttackVLM | +0.604 [+0.585, +0.621] | +0.662 [+0.646, +0.678] | +0.681 [+0.665, +0.695] | +0.551 [+0.531, +0.570] | +0.624 [+0.612, +0.636] |

Win rate của ERT trên AvgSim: 73% (v2), 78% (MPC), 91% (FOA), 95% (M-Attack). Hai baseline cuối bảng là sàn hoặc bản thích nghi: AttackVLM có độ trùng từ vựng với tham chiếu rất thấp và chạm sàn điểm; X-Transfer-Paired là bản thích nghi theo cặp của giao thức phổ quát gốc, không đại diện cho X-Transfer gốc.

---

## 5. Lợi thế của ERT có đồng nhất giữa các cohort không? (H2)

Đây là phân tích chỉ 500 cặp mới làm được: tách khối phát triển (0–99, từng dùng khi thiết kế và tuning ERT ở Exp27/28/30/31) khỏi khối held-out (200–499). Nếu tuning làm phồng kết quả thì lợi thế phải cao hơn ở 0–99.

### 5.1 Theo khối 100 cặp (AvgSim)

| Khối cặp | Ours-ERT | M-Attack-v2 | MPC-Attack | FOA-Attack | M-Attack | ERT − v2 [CI95] | ERT − MPC [CI95] |
|---|---:|---:|---:|---:|---:|---|---|
| 0-99 | 0.684 | 0.597 | 0.589 | 0.505 | 0.447 | +0.086 [+0.063, +0.110] | +0.095 [+0.072, +0.118] |
| 100-199 | 0.651 | 0.559 | 0.552 | 0.448 | 0.415 | +0.091 [+0.067, +0.117] | +0.099 [+0.075, +0.124] |
| 200-299 | 0.652 | 0.574 | 0.582 | 0.497 | 0.462 | +0.078 [+0.053, +0.104] | +0.070 [+0.044, +0.094] |
| 300-399 | 0.626 | 0.540 | 0.536 | 0.439 | 0.417 | +0.086 [+0.060, +0.113] | +0.090 [+0.066, +0.113] |
| 400-499 | 0.637 | 0.537 | 0.526 | 0.413 | 0.402 | +0.100 [+0.072, +0.127] | +0.111 [+0.088, +0.134] |

![Hình 2](figures_500/fig2_gain_by_block.png)
*Hình 2. ERT − baseline (AvgSim) theo khối 100 cặp, CI 95% bootstrap. Đường chấm tách Exp31 (0–199) khỏi Exp29 (200–499).*

Lợi thế của ERT dao động trong khoảng +0.078 đến +0.100 (so với M-Attack-v2) và +0.070 đến +0.111 (so với MPC); cận dưới CI thấp nhất là +0.044 (MPC, khối 200–299), không khối nào gần 0. Khối phát triển 0–99 (+0.086) không cao hơn khối held-out 200–499 (+0.088).

### 5.2 Hiệu số giữa hai cohort (difference-in-differences)

Mỗi ô: lợi thế ở cohort A (0–199) → cohort B (200–499), kèm hiệu B − A và CI 95%.

| ERT − … | Gemma-4-E4B | Qwen3-VL-8B | InternVL3-8B | GPT-5.4 | AvgSim |
|---|---|---|---|---|---|
| M-Attack-v2 | +0.106 → +0.104 (Δ -0.001 [-0.042, +0.040]) | +0.055 → +0.074 (Δ +0.019 [-0.017, +0.054]) | +0.056 → +0.046 (Δ -0.010 [-0.042, +0.024]) | +0.139 → +0.127 (Δ -0.013 [-0.058, +0.033]) | +0.089 → +0.088 (Δ -0.001 [-0.024, +0.022]) |
| MPC-Attack | +0.125 → +0.112 (Δ -0.013 [-0.051, +0.025]) | +0.054 → +0.056 (Δ +0.003 [-0.032, +0.036]) | +0.013 → +0.023 (Δ +0.010 [-0.017, +0.038]) | +0.196 → +0.169 (Δ -0.027 [-0.079, +0.022]) | +0.097 → +0.090 (Δ -0.007 [-0.029, +0.015]) |
| FOA-Attack | +0.223 → +0.226 (Δ +0.004 [-0.040, +0.047]) | +0.154 → +0.148 (Δ -0.005 [-0.045, +0.035]) | +0.136 → +0.113 (Δ -0.023 [-0.060, +0.014]) | +0.252 → +0.266 (Δ +0.015 [-0.033, +0.060]) | +0.191 → +0.188 (Δ -0.002 [-0.030, +0.024]) |
| M-Attack | +0.258 → +0.258 (Δ +0.000 [-0.046, +0.046]) | +0.183 → +0.154 (Δ -0.029 [-0.070, +0.011]) | +0.179 → +0.140 (Δ -0.039 [-0.077, -0.002]) | +0.327 → +0.293 (Δ -0.034 [-0.080, +0.011]) | +0.236 → +0.211 (Δ -0.025 [-0.052, +0.000]) |

- **19 trong 20 ô có CI chứa 0.** Ô duy nhất loại trừ 0 là InternVL3 × M-Attack (−0.039 [−0.077, −0.002]). Với 20 kiểm định không hiệu chỉnh, kỳ vọng khoảng một ô như vậy xảy ra do ngẫu nhiên.
- Với AvgSim, ERT − M-Attack giảm −0.025 [−0.052, +0.000], sát biên. Phần giải thích hợp lý là cohort B khó hơn với ERT và các method khác nhưng M-Attack gần như không đổi (xem `REPORT_200-499.md` mục 7); đây là mô tả, chưa kiểm chứng.
- **Giới hạn của phép kiểm:** với 200 và 300 cặp, nửa độ rộng CI của hiệu số trên AvgSim khoảng 0.023. Nghĩa là chỉ loại trừ được khác biệt cohort lớn hơn khoảng 0.025 AvgSim; khác biệt nhỏ hơn thì dữ liệu không nói được. "Không thấy chênh" khác với "chứng minh bằng nhau".
- Tương tự với độ bền vững trên 4 VLM: khoảng cách ERT − M-Attack-v2 ở tiêu chí "≥ 0.5 trên cả 4 VLM" là +0.290 (A) và +0.237 (B), hiệu −0.053 [−0.155, +0.048]; với MPC: +0.315 và +0.303, hiệu −0.012 [−0.108, +0.087]. Không có thu hẹp có ý nghĩa.

**Kết luận H2:** không có dấu hiệu lợi thế của ERT là sản phẩm của tuning trên khối phát triển.

---

## 6. Độ bền vững trên cả bốn VLM

Một cuộc tấn công có giá trị thực tế khi ảnh đánh lừa được nhiều VLM cùng lúc. Chỉ số: tỉ lệ cặp có điểm ≥ t ở **mọi** VLM.

| Method | ≥ 0.5 trên cả 4 VLM | (0–199 / 200–499) | ≥ 0.7 trên cả 4 VLM | (0–199 / 200–499) |
|---|---:|---|---:|---|
| Ours-ERT | 62.0% (310/500) | 66.5% / 59.0% | 22.8% (114/500) | 23.0% / 22.7% |
| M-Attack-v2 | 36.2% (181/500) | 37.5% / 35.3% | 10.6% (53/500) | 10.0% / 11.0% |
| MPC-Attack | 31.2% (156/500) | 35.0% / 28.7% | 9.4% (47/500) | 9.0% / 9.7% |
| FOA-Attack | 18.6% (93/500) | 19.0% / 18.3% | 6.6% (33/500) | 5.0% / 7.7% |
| M-Attack | 14.8% (74/500) | 16.0% / 14.0% | 3.0% (15/500) | 2.0% / 3.7% |
| X-Transfer-Paired | 3.6% (18/500) | 2.0% / 4.7% | 0.2% (1/500) | 0.5% / 0.0% |

![Hình 4](figures_500/fig4_all4_success.png)
*Hình 4. Tỉ lệ cặp đạt ≥ 0.5 (trái) và ≥ 0.7 (phải) trên cả 4 VLM.*

- ERT đạt 62.0% (310/500) ở ngưỡng 0.5. Hiệu so với M-Attack-v2: +0.258 [+0.210, +0.306] (ERT thành công mà M-Attack-v2 không: 157 cặp; chiều ngược lại: 28 cặp). So với MPC: +0.308 [+0.260, +0.356] (174 so với 20 cặp).
- Ở ngưỡng 0.7: ERT 22.8%, hiệu so với v2 +0.122 [+0.084, +0.160] (82 so với 21 cặp), so với MPC +0.134 [+0.098, +0.170] (80 so với 13).
- Kết quả này nhất quán về hướng với Exp28 (ERT 68/100 so với MPC 38/100 cặp ≥ 0.5 trên cả bốn VLM, +30 điểm phần trăm). Hai tập cặp chồng lấn nên không phải bằng chứng độc lập.

Phân bố số VLM mà ảnh đạt ≥ 0.5:

| Method | 0 VLM | 1 | 2 | 3 | 4 VLM |
|---|---:|---:|---:|---:|---:|
| Ours-ERT | 4 | 19 | 48 | 119 | 310 |
| M-Attack-v2 | 27 | 35 | 103 | 154 | 181 |
| MPC-Attack | 14 | 47 | 102 | 181 | 156 |
| FOA-Attack | 75 | 71 | 128 | 133 | 93 |
| M-Attack | 84 | 95 | 123 | 124 | 74 |
| X-Transfer-Paired | 303 | 77 | 71 | 31 | 18 |

Chỉ 4 cặp ERT thất bại ở cả bốn VLM, so với 27 (M-Attack-v2), 14 (MPC), 75 (FOA), 84 (M-Attack). Phần lớn cặp của ERT (310 + 119 = 429, tức 86%) thành công ở ít nhất ba VLM.

**Chuyển giao sang mô hình đóng.** Tỉ số điểm GPT-5.4 trên trung bình 3 VLM mở:

| Method | GPT-5.4 / TB 3 VLM mở (500 cặp) | 0–199 | 200–499 |
|---|---:|---:|---:|
| Ours-ERT | 0.85 | 0.85 | 0.84 |
| M-Attack-v2 | 0.73 | 0.73 | 0.73 |
| MPC-Attack | 0.64 | 0.63 | 0.65 |
| FOA-Attack | 0.61 | 0.65 | 0.58 |
| M-Attack | 0.55 | 0.54 | 0.56 |

ERT giữ 85% điểm khi sang GPT-5.4, ổn định giữa hai cohort (0.85 và 0.84). M-Attack-v2 giữ 73%, MPC 64%. Nguyên nhân chưa được kiểm chứng (chưa có ablation tách yếu tố thiết kế của ERT).

---

## 7. Độ khó của cặp và các trường hợp thất bại

### 7.1 Lợi thế theo độ khó

Độ khó được định nghĩa bằng proxy **độc lập với ERT, M-Attack-v2 và MPC**: trung bình AvgSim của FOA-Attack và M-Attack (chia ba nhóm theo tercile). Dùng trung bình của bốn baseline sẽ gây hồi quy về trung bình, vì hai trong số đó là các baseline đang được so sánh.

| Nhóm | n | ERT | M-Attack-v2 | MPC | ERT − v2 [CI95] | ERT − MPC [CI95] |
|---|---:|---:|---:|---:|---|---|
| Khó | 174 | 0.549 | 0.445 | 0.446 | +0.104 [+0.082, +0.127] | +0.104 [+0.083, +0.124] |
| Trung bình | 160 | 0.661 | 0.568 | 0.562 | +0.093 [+0.072, +0.113] | +0.099 [+0.081, +0.118] |
| Dễ | 166 | 0.744 | 0.677 | 0.669 | +0.067 [+0.052, +0.084] | +0.076 [+0.061, +0.091] |

Lợi thế của ERT lớn nhất ở nhóm khó và nhỏ nhất ở nhóm dễ (+0.104 so với +0.067 trước M-Attack-v2; +0.104 so với +0.076 trước MPC). Hệ số góc của mức tăng theo proxy độ khó là −0.099 (v2) và −0.069 (MPC). Hiệu ứng nhỏ hơn so với chỉ dùng 300 cặp (+0.118 so với +0.053), nên phần chênh ở 300 cặp có lẽ phóng đại. Mọi nhóm đều có CI cách 0.

![Hình 5](figures_500/fig5_pair_difficulty_500.png)
*Hình 5. Trái: ERT so với max(v2, MPC) trên từng cặp. Phải: điểm trung bình theo tercile độ khó.*

### 7.2 Khi ERT thua

- ERT thấp hơn M-Attack-v2 ở **114/500 cặp (22.8%)** (22 cặp hoà), thấp hơn MPC ở **93/500 (18.6%)** (18 hoà). Theo cohort: 41/200 (20.5%) và 73/300 (24.3%) với v2; 33/200 (16.5%) và 60/300 (20.0%) với MPC. Tỉ lệ thua nhích lên ở cohort B, phù hợp với việc ERT giảm nhẹ ở cohort đó (chưa kiểm định).
- Phân vị AvgSim của ERT: P5 = 0.40, P25 = 0.575, P50 = 0.675, P75 = 0.75, P95 = 0.85. 6 cặp < 0.3; 20 cặp < 0.4; 83 cặp ≥ 0.8.
- **Cặp khó với mọi method** (trung bình 5 method thấp nhất): 431, 416, 384, 105, 482.
- **Cặp ERT thua rõ nhất so với max(v2, MPC):** 345, 294, 274, 217, 477, 450, 175, 312. **Cặp ERT thắng rõ nhất:** 224, 413, 122, 149, 11, 472, 420, 182. Ví dụ caption chi tiết cho cặp 224, 345, 413, 431 có trong [`REPORT_200-499.md`](REPORT_200-499.md) mục 6.3.

---

## 8. MPC so với M-Attack-v2 (500 cặp)

| VLM | MPC − M-Attack-v2 [CI95] |
|---|---|
| Gemma-4-E4B | -0.012 [-0.033, +0.008] |
| Qwen3-VL-8B | +0.011 [-0.007, +0.029] |
| InternVL3-8B | +0.031 [+0.016, +0.046] |
| GPT-5.4 | -0.048 [-0.071, -0.025] |
| AvgSim | -0.005 [-0.016, +0.007] |

Ở mức AvgSim hai method ngang nhau, nhưng thứ hạng đảo chiều theo VLM: MPC hơn rõ trên InternVL3 (+0.031), kém rõ trên GPT-5.4 (−0.048), và chưa tách khỏi 0 trên Gemma-4 và Qwen3-VL. So với kết quả 300 cặp, 500 cặp làm rõ hơn chênh lệch trên InternVL3 và GPT-5.4. Điều này cho thấy một VLM bất kỳ là chưa đủ để xếp hạng hai method này.

---

## 9. Mức độ bằng chứng và hạn chế (Limitations)

1. **Một judge duy nhất**, điểm theo bậc 0.1, 16–31% cặp hoà khi so ERT với v2 hoặc MPC trên từng VLM. Không có judge thứ hai hay chấm lặp. Judge được kiểm gián tiếp ở `REPORT_200-499.md` (tương quan r = 0.75 với độ trùng từ vựng), không chứng minh hiệu chuẩn đúng.
2. **Một lần chạy mỗi (cặp, method).** CI phản ánh phương sai giữa các cặp, không gồm phương sai theo seed của thuật toán tấn công hay tính ngẫu nhiên của caption GPT-5.4.
3. **Hai cohort do hai đợt chạy khác nhau.** Tôi chưa xác minh từ manifest rằng ERT ở Exp31 (cặp 0–199) và Exp29 (cặp 200–499) dùng chính xác cùng cấu hình, cùng commit, cùng tiền/hậu xử lý, và cũng chưa xác minh ảnh baseline của cohort A lấy từ cùng bản benchmark `c99a062` như cohort B. Hai cohort cho kết quả rất sát nhau (mục 5), nhưng đây không phải bằng chứng cho giả định này.
4. **"Khối phát triển" 0–99 chỉ là gần đúng.** Các thí nghiệm Exp27/28/30/31 dùng nhiều tập con khác nhau trong khoảng 0–199; tôi dùng 0–99 làm đại diện mà không đối chiếu từng đợt. Nếu ERT chịu ảnh hưởng của tuning ở cặp nào đó trong 100–199, nó nằm ở khối "trung gian".
5. **Không hiệu chỉnh đa so sánh.** 6 baseline × 5 góc nhìn cho so sánh chính, thêm 20 ô DiD. Ô sát biên: ERT − MPC trên InternVL3 (cận dưới +0.005, độ lớn +0.019).
6. **Sức mạnh kiểm định có hạn ở mục 5**: chỉ loại trừ khác biệt cohort lớn hơn ~0.025 AvgSim.
7. **X-Transfer-Paired** là bản thích nghi theo cặp, **AttackVLM** nằm ở sàn thang điểm. Cả hai không phải đối thủ có ý nghĩa.
8. **Báo cáo mô tả ERT hơn bao nhiêu và ở đâu, không giải thích vì sao.** Chưa có ablation số view hay thành phần của ERT trên các cặp khó.
9. **Chuẩn đo** theo quy ước repo (tham chiếu là caption của chính VLM cho ảnh mục tiêu sạch, judge gpt-4o-mini) nên không so trực tiếp được với bài báo dùng tham chiếu hay judge khác.

---

## 10. Dữ liệu và tái lập

| Mục | Đường dẫn |
|---|---|
| Điểm Exp31 (cặp 0–199, 7 method × 4 VLM) | `outputs/exp31_eval_run/per_pair_scores.csv` |
| Điểm Exp29 (cặp 200–499) | `outputs/exp29_n500_20261219/extracted/{ert,baselines}/` |
| Số liệu phân tích 500 cặp | [`figures_500/analysis_500.json`](figures_500/analysis_500.json) |
| Script | [`scripts/analyze_500.py`](scripts/analyze_500.py), [`scripts/all4_did.py`](scripts/all4_did.py), [`scripts/gen_tables_500.py`](scripts/gen_tables_500.py) |

Tái lập: `python scripts/analyze_500.py outputs/exp31_eval_run/per_pair_scores.csv outputs/exp29_n500_20261219/extracted <thư mục ra>` (cần numpy, matplotlib; chạy không dùng `python -I` vì numpy nằm trong user-site).

**Việc tiếp theo đề xuất (chưa làm):** (i) xác minh manifest Exp31 và Exp29 cho giả định ở mục 9.3; (ii) judge thứ hai hoặc chấm lặp trên một tập con; (iii) chạy lại ERT nhiều seed trên một tập con để có phương sai theo seed; (iv) ablation số view và thành phần ERT trên nhóm cặp khó; (v) mở rộng sang cặp 500–999 để có thêm một khối held-out.
