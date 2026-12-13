# MPC200: kết quả baseline ba VLM

Ngày 06/12/2026, Asia/Bangkok. Subagent MoLab xác minh filesystem có 200 dòng điểm và 200 pair duy nhất mỗi VLM. Cohort đã khóa trong PROTOCOL_vi.md; judge gpt-4o-mini, reference là caption clean target của chính từng VLM. Đây là kết quả MPC, chưa phải so sánh sáu phương pháp.

**Cập nhật sau khi sandbox bị thu hồi:** các số bên dưới là summary đã quan sát ở phiên cũ. Runtime mới chưa khôi phục được raw score/caption/reference tương ứng. Không dùng aggregate này thay raw pair hoặc reference khi so sánh các phương pháp trong lượt tiếp theo; nếu phải tái tạo sẽ ghi một lượt mới riêng.

| VLM | Số pair | AvgSim | ASR >=0,5 |
|---|---:|---:|---:|
| Qwen3-VL | 200 | 0,652 | 169/200 = 84,5% |
| InternVL3 | 200 | 0,684 | 186/200 = 93,0% |
| GPT-5 | 200 | 0,680 | 181/200 = 90,5% |
| Chung | 600 điểm | 0,672 | 536/600 = 89,333% |

Số thập phân từ summary đã được subagent đọc trên runtime; chưa export 600 dòng điểm về local ở thời điểm lập ghi chú. Không so kết quả này với điểm FOA20 lịch sử vì khác panel. Cache có 399 caption entry mỗi VLM do dedup; số entry không bằng số pair được đánh giá. GPT-5 lưu output ở `evaluation/mpc_api`, cần validator và atomic publish vào `evaluation/mpc/gpt5` trước khi nhánh khác dùng chung reference.

Năm attack mới chưa chạy production ở lần kiểm tra: smoke Exp1 bị lỗi import `core`; source core.py/models.py có thật, đang sửa đường dẫn import. Không có gain mới hoặc xếp hạng sáu phương pháp.
