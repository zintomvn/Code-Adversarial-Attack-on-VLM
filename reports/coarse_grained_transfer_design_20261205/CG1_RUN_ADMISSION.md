# H-CG1: admission cho lượt MoLab

Người dùng yêu cầu chạy MoLab, hiển thị log và checkpoint. Ngày 05/12/2026.

Mục tiêu: kiểm tra cross-surrogate lookahead trên G+O coarse-global có tăng transfer, AvgSim và ASR so matched OSRT_NOLOCAL hay không. Phương pháp và các đối chứng theo REPORT_vi.md; không chạy H-CG2 cùng lượt đầu.

## Lượt được phát hành trước

Chỉ CPU contract checks không model, source review và MoLab smoke ngắn trên một cặp FOA đã xác minh mapping. Tất cả encode/backward pretrained ở MoLab. Không tải model weights về local.

Smoke phải kiểm: B so source base gốc; Z với eta0 bypass so B; A/M finite; L-infinity PNG; checkpoint rồi tiếp tục với RNG/controller đúng; đọc lại persistent storage thật. Không suy resume thành công từ việc chỉ tồn tại file checkpoint trong runtime. Lưu receipt và review độc lập trước production.

## Production có điều kiện

Giữ cặp development FOA0000–0019 nếu manifest khớp, ba surrogate gốc, năm photo views, text bank và fusion gốc. B/A/M300bước là mục tiêu equal-step. External encoder chỉ đo; reference là caption clean-target của chính VLM; judge gpt-4o-mini. Không tự sinh lại reference đã xác minh.

Ledger hiện có hard construction cap300giây/ảnh, tính conservatively cả startup. Smoke phải đo invocation time và ước lượng300bước. Không tự nới cap; nếu vượt, báo thời gian đo và chọn protocol ngân sách có ghi rõ thay đổi trước production. Không gọi endpoint rút ngắn là300bước. B_compute chỉ định sau khi có actual encoder-call accounting của M.

## Log và checkpoint

UI phải hiển thị đúng trạng thái preparing/review/smoke/production, arm, pair, step, thời điểm log mới nhất và checkpoint đã được xác minh; không dùng trạng thái completed lịch sử làm tiến độ mới.

Checkpoint chứa delta, bước hoàn thành, RNG, controller/panel cần để resume, source/config/input hashes. Lưu atomic và kiểm checksum/readback. Từ chối resume khi identity khác. Lưu ít nhất mỗi10bước, khi hoàn tất pair và trước graceful stop. Storage bền vững phải có bằng chứng readback trước khi tuyên bố an toàn khôi phục. Không bảo đảm không thể mất dữ liệu nếu provider gặp sự cố; ghi rõ cửa sổ bước giữa các checkpoint.

Tại thời điểm viết admission chưa xác nhận runtime hoạt động hoặc smoke/production đã chạy. Trạng thái thực do deployment receipt và MOLAB_STATUS.md ghi nhận.
