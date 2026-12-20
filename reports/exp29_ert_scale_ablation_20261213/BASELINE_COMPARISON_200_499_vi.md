# Exp29 N500 — ERT so với 6 baseline trên FOA 200–499 (20/12/2026)

**Mục tiêu.** Đo ERT (ORERT_Attack @32fdcfd, ε=16, 300 bước) so với AttackVLM, FOA-Attack, M-Attack, M-Attack-v2, MPC-Attack và X-Transfer-Paired trên cùng 300 cặp FOA 200–499, cùng 4 VLM, cùng judge.

## Cách đo

- Ảnh baseline: `datasets/benchmark/VLM-Adversarial-Attack-Benchmark` (commit `c99a062f`), thư mục `Adversarial-Images/<phương pháp>-Eps16/{200..499}.png`. 1.800 ảnh đều được kiểm sha256 với `Metadata/benchmark-audit.json` (0 sai lệch), L∞ ≤ 16/255.
- Cặp ảnh: sha256 nguồn và đích của 300 cặp trong input Exp29 khớp `foa-source-target-pairs.json` (0/300 sai lệch). Bộ FOA của benchmark giống từng pixel với ảnh FOA đã chấm ở Exp31 (10/10 mẫu kiểm).
- Reference: caption của chính từng VLM trên ảnh đích sạch, dùng lại đúng các caption đã sinh cho lần chấm ERT (không sinh lại).
- VLM: Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B (chạy trong MoLab), GPT-5.4 (API). Judge `gpt-4o-mini`, rubric `eval_protocol_v32`, ngưỡng ASR 0,5 và 0,7.
- AvgSim: trung bình 4 VLM trên mỗi cặp. CI95: bootstrap ghép cặp theo cặp ảnh, 10.000 lần, seed 0.

## Điểm trung bình theo VLM (n = 300 mỗi ô)

| Phương pháp | Gemma-4 | Qwen3-VL | InternVL3 | GPT-5.4 | **AvgSim** |
|---|---|---|---|---|---|
| **Ours-ERT** | 0,6240 | 0,6783 | 0,6910 | 0,5597 | **0,6383** |
| M-Attack-v2 | 0,5197 | 0,6043 | 0,6447 | 0,4330 | 0,5504 |
| MPC-Attack | 0,5120 | 0,6220 | 0,6677 | 0,3903 | 0,5480 |
| FOA-Attack | 0,3977 | 0,5300 | 0,5783 | 0,2933 | 0,4498 |
| M-Attack | 0,3663 | 0,5240 | 0,5507 | 0,2670 | 0,4270 |
| X-Transfer-Paired | 0,1460 | 0,2860 | 0,2713 | 0,1653 | 0,2172 |
| AttackVLM | 0,0293 | 0,0247 | 0,0183 | 0,0213 | 0,0234 |

## ASR (tỉ lệ cặp có điểm ≥ 0,5 / ≥ 0,7)

| Phương pháp | Gemma-4 | Qwen3-VL | InternVL3 | GPT-5.4 |
|---|---|---|---|---|
| Ours-ERT | 0,83 / 0,53 | 0,90 / 0,60 | 0,92 / 0,65 | 0,72 / 0,41 |
| M-Attack-v2 | 0,66 / 0,35 | 0,76 / 0,49 | 0,84 / 0,57 | 0,50 / 0,22 |
| MPC-Attack | 0,63 / 0,35 | 0,82 / 0,51 | 0,89 / 0,60 | 0,42 / 0,18 |
| FOA-Attack | 0,44 / 0,22 | 0,66 / 0,41 | 0,75 / 0,44 | 0,29 / 0,12 |
| M-Attack | 0,38 / 0,16 | 0,64 / 0,41 | 0,71 / 0,40 | 0,25 / 0,09 |
| X-Transfer-Paired | 0,09 / 0,03 | 0,28 / 0,14 | 0,28 / 0,12 | 0,11 / 0,02 |
| AttackVLM | 0,00 / 0,00 | 0,00 / 0,00 | 0,00 / 0,00 | 0,00 / 0,00 |

## ERT trừ baseline (AvgSim, ghép cặp)

| Baseline | Chênh trung bình | CI95 | ERT thắng (tỉ lệ cặp) |
|---|---|---|---|
| M-Attack-v2 | +0,0878 | [+0,0722; +0,1037] | 0,73 |
| MPC-Attack | +0,0903 | [+0,0764; +0,1042] | 0,75 |
| FOA-Attack | +0,1884 | [+0,1707; +0,2060] | 0,90 |
| M-Attack | +0,2112 | [+0,1942; +0,2278] | 0,93 |
| X-Transfer-Paired | +0,4211 | [+0,3992; +0,4425] | 0,99 |
| AttackVLM | +0,6148 | [+0,5977; +0,6314] | 1,00 |

## So với cặp 0–199 (Exp31, cùng pipeline ảnh)

| Phương pháp | AvgSim 0–199 | AvgSim 200–499 | Đổi |
|---|---|---|---|
| Ours-ERT | 0,6671 | 0,6383 | −0,0288 |
| M-Attack-v2 | 0,5783 | 0,5504 | −0,0279 |
| MPC-Attack | 0,5701 | 0,5480 | −0,0221 |
| FOA-Attack | 0,4763 | 0,4498 | −0,0265 |
| M-Attack | 0,4306 | 0,4270 | −0,0036 |
| X-Transfer-Paired | 0,2184 | 0,2172 | −0,0012 |
| AttackVLM | 0,0289 | 0,0234 | −0,0055 |

Khoảng cách ERT − M-Attack-v2 gần như không đổi giữa hai nhóm cặp (+0,0889 trên 0–199, +0,0878 trên 200–499); ERT − MPC +0,0970 rồi +0,0903. Nhóm 200–499 khó hơn với hầu hết phương pháp, nên mức giảm của ERT không riêng cho ERT.

## Nhận xét và giới hạn

- ERT cao nhất ở cả 4 VLM và cả hai ngưỡng ASR. Trong hai baseline mạnh nhất, lợi thế nhỏ nhất là so với MPC trên InternVL3 (+0,023) và lớn nhất là so với M-Attack-v2 trên GPT-5.4 (+0,127).
- Hai baseline mạnh nhất đổi thứ hạng theo VLM: MPC-Attack hơn M-Attack-v2 trên Qwen (0,622 so với 0,604) và InternVL (0,668 so với 0,645), thua nhẹ trên Gemma (0,512 so với 0,520) và thua rõ trên GPT-5.4 (0,390 so với 0,433).
- X-Transfer-Paired là phiên bản ghép cặp tự điều chỉnh, không phải giao thức universal gốc; AttackVLM gần 0 trên cả 4 VLM.
- Ảnh baseline do chủ benchmark sinh, ảnh ERT do nhóm sinh trong MoLab; cùng ε, số bước và cặp, nhưng tính toán (GPU, seed, batch) không đồng nhất.
- Phân tích mô tả, một judge, chưa hiệu chỉnh đa kiểm định; CI chỉ lấy mẫu theo cặp ảnh, không tính nhiễu judge.

## Dữ liệu

- Drive `Exp29_N500/baselines/`: 24 zip `baseline_<phương pháp>_<VLM>.zip` (caption, điểm), `COMPARISON_*.md`, `per_pair_scores_*.csv` (300 hàng × 28 cột). Ảnh ERT: `Exp29_N500/attack_A`, `attack_B`; điểm ERT: `Exp29_N500/eval/`.
- Trong sandbox MoLab (lane B v4): `/marimo/exp29/baselines/`. Script điều khiển: `baseline_eval.py` và `baseline_eval2.py` (bản hàng đợi chạy song song, dùng cho lần chạy cuối; lần đầu dừng ở FOA/MPC/M-Attack và được chạy tiếp, mọi bước đều resume từ file jsonl).
