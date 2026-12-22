# Exp31 (tiếp) — quét `lambda_rel` và `rel_cost` (21/12/2026)

## Mục tiêu nghiên cứu

Đo độ nhạy của ERT 300 bước theo hai tham số `lambda_rel` (cân bằng entity loss và relation loss) và `rel_cost` (chi phí quan hệ trong transport plan), cùng cách làm với lần quét `rho` của Exp31 ([RHO_VLM_EVAL.md](RHO_VLM_EVAL.md)). Surrogate CLIP (B16, B32, LAION g-14) chỉ tối ưu; VLM và judge chỉ đo.

- H1: đổi `lambda_rel` sang 0.25 hoặc 0.75 làm thay đổi D và AvgSim so với 0.50.
- H2: đổi `rel_cost` sang 0.25 hoặc 0.75 làm thay đổi D và AvgSim so với 0.50.

## Cấu hình (OFAT, mỗi cấu hình đổi đúng một tham số)

| Config | `lambda_rel` | `rel_cost` | Endpoint |
|---|---:|---:|---:|
| baseline | 0.50 | 0.50 | 100 (chạy lại) |
| lambda_low | **0.25** | 0.50 | 100 |
| lambda_high | **0.75** | 0.50 | 100 |
| rel_cost_low | 0.50 | **0.25** | 100 |
| rel_cost_high | 0.50 | **0.75** | 100 |

Giữ nguyên: `rho=0.3 lam=0.6 heat_tau=0.5 entity_mass=0.6 sinkhorn_eps=0.1 adv_relax=0.5 sinkhorn_iters=30 rel_rounds=2 alpha=1 epsilon=16 steps=300 seed=2023`, 10 view, ba surrogate. Dữ liệu: FOA ID 0–99, caption bank LLaVA và graph bank trong `src/ORERT_Attack/resources/`.

Code: `src/ORERT_Attack` (ghim commit), gọi đúng hàm tấn công của nó, không viết lại thuật toán. Runtime: stack có sẵn của MoLab như Exp31 (torch 2.11, transformers 5.20.1).

Bốn góc joint J01–J04 trong [PLAN.md](PLAN.md) không thuộc lượt này.

## Cổng kiểm tra trước khi chạy dài

- **G0 (smoke):** cặp 0, 6 bước, cả 5 config. Đạt khi: flag trong log đúng bảng trên, L∞ ≤ 16, gradient hữu hạn, ảnh của 4 biến thể khác baseline.
- **G1 (báo cáo parity, không chặn):** so baseline mới của cặp đầu mỗi lane với PNG baseline Exp31 cũ nếu có, chỉ ghi vào log.
- Baseline luôn chạy lại trong cùng lượt: lần đối chứng GPU ngày 18/12 cho thấy hai lần chạy không trùng pixel, nên không dùng lại được ảnh cũ. Caption tham chiếu của ảnh đích sạch thì dùng lại của lần đo `rho`.

## Đo

- **Chính (chọn tham số):** D ở bước 300 trên surrogate, ghép cặp với baseline, I = D_baseline − D_config. `lam` không đổi giữa các config nên D so trực tiếp được.
- **Chẩn đoán:** L_E, L_R theo bước.
- **Thăm dò (như `rho`, không dùng để chọn):** AvgSim, ASR@0.5, ASR@0.7 trên Qwen3-VL, InternVL3, Gemma-4-E4B, GPT-5.4. Mỗi VLM tự caption ảnh đích sạch làm tham chiếu; judge gpt-4o-mini.
- CI95 bootstrap ghép cặp, 10.000 lần, seed 0. Có 4 phép so sánh nên đọc kèm hiệu chỉnh Holm.
- Quyết định: thay mặc định chỉ khi mean I ≥ 0.001 và p bootstrap hai phía đã hiệu chỉnh Holm < 0.05; nếu nhiều config đạt, lấy D thấp nhất. 0–99 là tập development đã dùng nhiều lần.

## Chi phí và lưu trữ

- Khoảng 230 giây mỗi endpoint (đo ở Exp29/31): 500 endpoint ≈ 32 GPU-giờ. Hai GPU song song: khoảng 16 giờ mỗi lane, tức hai phiên, phải resume.
- Lane A: cặp 0–49, lane B: cặp 50–99. Mỗi lane chạy đủ 5 config, xen kẽ theo cặp. Mọi so sánh ghép cặp nằm trên cùng một sandbox và GPU; kết quả dở vẫn so được.
- Checkpoint theo cặp: PNG adversarial, trace từng bước, receipt (tham số, SHA256, L∞, D, thời gian) lên Drive, đọc lại so SHA rồi mới đánh dấu xong. Resume bỏ qua cặp đã xác nhận; cặp dở (~4 phút) chạy lại từ đầu.

## Trạng thái

21/12 (~02:05 giờ VN): lane A đang chạy trên MoLab (RTX Pro 6000, G0 PASS, ~215 s/endpoint), chưa nối Drive nên chưa có bản sao ngoài sandbox. Lane B đã import nhưng chưa chạy vì tài khoản dường như chỉ giữ được 2 sandbox. Link và bước chạy: [RUN_STEPS_vi.md](molab_rel_sweep/RUN_STEPS_vi.md).
