# Exp28 — phạm vi hiện hành: ERT so với MPC

**Cập nhật user ngày 13/12/2026: bỏ PRAF.** Phạm vi hiện hành được quy định tại [SCOPE_ERT_MPC_20261213_vi.md](SCOPE_ERT_MPC_20261213_vi.md). Bản trước thay đổi giữ tại [DESIGN_WITH_PRAF_ORIGINAL_vi.md](DESIGN_WITH_PRAF_ORIGINAL_vi.md).

**Mục tiêu:** so sánh ERT với MPC trên đúng 100 cặp FOA 0–99, cùng epsilon và giao thức đánh giá. Dùng lại 100 ảnh ERT và 100 ảnh MPC đã có nếu audit hợp lệ, không chạy lại attack. Mỗi VLM dùng caption clean target của chính nó làm reference; gpt-4o-mini chấm caption attack so với reference đó.

Phạm vi đủ là **200 ảnh attack, 1.200 caption và 800 điểm judge**, bốn VLM như kế hoạch đã thực thi. Không có PRAF trong mẫu số hoặc bảng xếp hạng hiện tại. Giữ H8 và ngưỡng ban đầu, bao gồm chênh lệch 60–99 phải dương; **H9 = NOT_APPLICABLE**. Kết luận phải dựa trên audit scope giảm, không thay lịch sử lượt ba-method bị lỗi. Không chấm lại cache hợp lệ.

---

## Nội dung thiết kế ba phương pháp trước thay đổi — chỉ lưu lịch sử

Các mục dưới đây bị thay thế bởi scope ngày 13/12 ở trên khi có khác biệt, đặc biệt mọi yêu cầu PRAF và tổng số 1.600 caption/1.200 judge. Không dùng chúng để khởi chạy lại pipeline cũ.

Ngày 12/12/2026. Trạng thái: thiết kế, khóa trước khi chạy. Lý do: [đánh giá Exp27](../exp27_ert_transfer_20261212/ANALYSIS_NEXT_vi.md), vấn đề P1.

**Mục tiêu nghiên cứu:** kiểm tra xem phương pháp hiện tại (OSR + 10 view + ERT, tức E27C) có cho caption của VLM giống ảnh đích hơn MPCAttack và PRAF hay không, khi cả ba chạy trên cùng cặp ảnh, cùng ngân sách nhiễu và được chấm cùng một cách. Mỗi VLM tự mô tả ảnh đích sạch làm chuẩn; gpt-4o-mini so chuẩn đó với caption của cùng VLM trên ảnh tấn công.

## 1. Thiết lập công bằng

| Yếu tố | Giữ giống nhau cho cả ba |
|---|---|
| Ảnh | FOA (nguồn NIPS17 i, đích COCO i), cắt giữa 224×224, đúng file và hash đã dùng ở Exp26/27. Đây cũng là bộ ảnh của paper MPC và PRAF (FOA 1.000 cặp) |
| Cặp | FOA 0–99 (100 cặp, yêu cầu người dùng 12/12). 0–19 đã dùng để chọn ERT; 20–59 đã dùng để kiểm chứng; 60–99 chưa từng dùng. Báo riêng từng nhóm |
| Ngân sách | ε = 16/255, 300 bước, cùng ảnh lưu PNG 8-bit, kiểm tra L∞ ≤ 16 sau lượng tử hóa |
| Đánh giá | Bốn VLM: Qwen3-VL-8B, InternVL3-8B (nf4, greedy, 64 token, cùng revision như Exp27), **Gemma-4-E4B** (`google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`) và **GPT-5.4** qua API, cùng prompt; judge gpt-4o-mini, rubric `eval_protocol_v32` như Exp27. Mỗi VLM dùng caption của chính nó trên ảnh đích sạch làm chuẩn |
| Ảnh MPC | **Không chạy lại attack MPC** (yêu cầu người dùng 12/12): dùng 100 ảnh đã có của lượt MPC200 (xem mục 1b) |
| Phiên | ERT và PRAF sinh ảnh mới; caption và judge của cả ba chạy trong cùng một lượt MoLab. Không dùng lại điểm MPC cũ |

Mỗi phương pháp dùng **code gốc và surrogate mặc định trong paper của nó**: MPC (CLIP B/16, B/32, LAION G/14, DINOv2, InternVL3-1B; λ = 0,6, τ = 0,2, ω = 2 như lượt MPC200), PRAF (`ensemble_5models`, sửa ε thành 16 theo paper). ERT dùng ba CLIP như Exp27, tức ít surrogate hơn hai baseline. Không chỉnh tham số baseline.

## 1b. Dùng lại ảnh MPC đã lưu

`datasets/mpc_attack_full_bundle_v1` (810 ảnh của tập 1.000 cặp) **không** chứa cặp FOA 0–99. Ảnh cần dùng nằm trong `datasets/h57_mpc200_pack`. Đã trích 100 ảnh (PNG RGB 224×224) vào `outputs/exp28_head2head_20261212/inputs/mpc_adv/`, kèm `mpc_manifest.json`. Đã kiểm tra:

- 100/100 hash ảnh tấn công trùng với bản ghi judge của MPC200 (cả Qwen và Gemma).
- Hash RGB nguồn và đích của 100/100 cặp trùng với dữ liệu ERT.
- Cấu hình: code gốc MPCAttack (commit `7b195a5b`), ε = 16, 300 bước, α = 1, λ = 0,6, τ = 0,2, ω = 2, seed 2023, chạy chia tiến trình.

Điểm MPC cũ (rubric FOA, caption chuẩn khác) **không** đưa vào so sánh; chỉ dùng lại ảnh.

## 2. Thước đo

- **Chính:** AvgSim gộp bốn VLM (trung bình bốn điểm của mỗi cặp), ghép theo cặp, bootstrap cụm theo cặp 10.000 lần, seed 0.
- **Phụ:** ASR ở ngưỡng 0,5 và 0,7, theo từng VLM; kết quả riêng cho 0–19, 20–59 và 60–99; riêng GPT-5.4 (VLM đóng); held-out M trên CLIP-L/14-336, SigLIP2-base và SO400M (cả ba không là surrogate của phương pháp nào trong cấu hình này).
- **Chẩn đoán cho Exp29:** tỷ lệ caption có từ hoa văn mới; tỷ lệ caption sai màu, số lượng hoặc chữ so với caption chuẩn (luật từ khóa cố định, ghi trong code).
- **Tái lập:** AvgSim của ERT trên 20–59 so với Exp27 (cùng ảnh nguồn và đích, cùng code).

## 3. Quy tắc quyết định (khóa trước khi chạy, n = 100)

| Giả thuyết | Đạt khi | Loại khi |
|---|---|---|
| H8: ERT hơn MPC | ΔAvgSim ≥ +0,02 **và** cận dưới CI95 > 0 | ΔAvgSim ≤ 0 |
| H9: ERT hơn PRAF | ΔAvgSim ≥ +0,02 **và** cận dưới CI95 > 0 | ΔAvgSim ≤ 0 |

Còn lại là UNCLEAR. Các phép đo phụ không đổi kết luận, nhưng phải báo cả khi ngược dấu.

- **H8 và H9 đạt:** phương pháp mạnh hơn hai baseline trên bộ ảnh này. Tiếp theo: Exp29 (novelty thuộc tính và hoa văn, dev trên 0–59), rồi tập test mới ≥100 cặp có VLM đóng.
- **Một trong hai bị loại:** tìm thành phần baseline mạnh hơn mình (đa mô hình của MPC, lớp trung gian và độ phân giải tăng dần của PRAF) bằng ablation trước khi thêm novelty.
- **UNCLEAR:** mở rộng số cặp, không chỉnh tham số.

## 4. Rủi ro và giới hạn

- GPT-5.4 phải qua một lần gọi thử trên MoLab trước khi chạy hàng loạt (GPT-5 từng trả 404). Nếu lỗi, báo rõ và giữ kết quả ba VLM mở; không tự đổi model. H8/H9 khi thiếu GPT-5.4 được đánh dấu tạm thời.
- MPC và PRAF dùng 5 surrogate (CLIP B/16, B/32, LAION, DINOv2, InternVL3-1B), ERT dùng 3 CLIP: không cân bằng số surrogate. InternVL3-1B cùng họ với victim InternVL3-8B, nên điểm InternVL3 có lợi cho baseline; kết quả phải báo theo từng VLM.
- Code gốc có thể không chạy được với transformers 5.20.1; nếu phải vá, chỉ vá phần tương thích, ghi diff và chứng minh không đổi phép tính.
- Còn 200 lượt attack (ERT, PRAF); 1.600 caption và 1.200 lượt judge. Ước tính khoảng 8–11 giờ, chưa đo.
- Gemma-4-E4B cần transformers 5.x, khác môi trường còn lại (4.57.1), nên phải tạo venv riêng trong MoLab; việc cài gói cần người dùng đồng ý.
- 0–59 đã từng được xem kết quả ERT; kết quả 60–99 là phép đo sạch nhất và phải được nêu cạnh con số gộp. H8/H9 chỉ được gọi là đạt khi 60–99 cũng cùng chiều (ΔAvgSim > 0).
