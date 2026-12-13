# Phương án tái tạo riêng cho phạm vi năm phương pháp

Trạng thái: chuẩn bị, **chưa chạy compute mới**. Ngày 06/12/2026, Asia/Bangkok. Người dùng yêu cầu bỏ Exp15 và tiếp tục các phương pháp còn lại; raw artifact của sandbox cũ chưa khôi phục được. Phương án này chỉ dùng nếu không khôi phục được dữ liệu đủ để resume, và sau khi storage qua kiểm tra đổi sandbox thật.

## Mục tiêu và danh tính

Tái tạo dữ liệu có thể kiểm chứng để so sánh MPC, Local OT, Exp1, Exp16 và H-CG1 A trên cùng 200 cặp MPC. Giữ 300 bước, epsilon16, alpha1, model revisions, seed và loss đã khóa. Không coi việc tái tạo là gain nghiên cứu mới hoặc resume thành công của phiên cũ.

Run ID dự kiến: `mpc200_scope5_recovery_20261206_r2`, đặt ở root riêng. Ghi `generation_id` vào input manifest và tính lại SHA để protocol/fingerprint mới tách khỏi phiên cũ ngay cả khi RGB hoặc caption greedy trùng nhau. Không ghi đè root cũ, receipt cũ hay ledger cũ.

Giữ nguyên bundle khoa học 548b1e7e…f5dd36d và dùng scheduler năm phương pháp ngoài cây source đã khóa. Không gọi helper chuyển tiếp dựa trên proof cũ khi raw proof chưa khôi phục được.

## Phần tái sử dụng và phần phải tái tạo

- Dùng lại 200 adversarial MPC PNG trong archive local đã xác minh; không chạy lại attack MPC.
- Tạo lại bank LLaVA độc lập 400 source/target trên MoLab nếu không tìm được raw bank cũ.
- Tạo reference clean target mới của từng VLM và dùng chung giữa năm phương pháp trong lượt mới. Không thay reference bằng aggregate hoặc LLaVA bank.
- Tái tạo raw attack bị mất của bốn nhánh còn lại, tối đa 800 endpoint ×300bước. Không tạo công việc Exp15.
- Hoàn tất 3.000 điểm judge adversarial, chia theo đúng prefix20/50/100/200. Reference/caption cache dedup theo identity, không sinh lại phần đã hoàn tất trong chính lượt mới.
- Summary MPC cũ 0,672 và 536/600 vẫn là lịch sử; không ghép vào bảng matched-pair của lượt mới khi thiếu raw caption/reference tương ứng.

## Ngân sách và phiên chạy

Đây là allocation của **lượt mới riêng**, không phải reset thời gian đã dùng của lượt cũ. Ghi old spent budget là UNKNOWN khi không có ledger, không tạo ledger cũ rỗng. Allocation dự kiến của H-CG1 A trong lượt mới: 200 construction × cap300giây gồm startup; tối đa60.000giây nếu dùng đủ từng reservation. Mỗi endpoint vẫn cần đủ300bước mới được chấm là complete; không thay endpoint thiếu bước bằng nhãn complete300.

Dùng một worker GPU mặc định theo phép đo vận hành lịch sử: hai endpoint tuần tự441,096giây so với448,734giây khi chạy song song. Đây là dữ liệu chọn lịch chạy, không tái sử dụng endpoint đã mất làm kết quả mới.

Controller có deadline vận hành trước giới hạn12giờ của MoLab, khoảng10,5–11giờ tính theo session thật; flush artifact rồi ghi trạng thái cần phiên mới. Không mở construction H-CG1 khi không đủ thời gian cho cap và flush. Job không hoàn tất vì wind-down phải giữ trace và trạng thái pending/interrupted, không gọi là complete. Resume chỉ nhận endpoint có receipt và SHA hợp lệ; ledger đã cấp phải được khôi phục đúng.

## Điều kiện trước chạy dài

1. Backup ngoài ephemeral sandbox đạt phép thử ghi/cập nhật → đổi sandbox → khôi phục đúng SHA/nội dung. File đăng ký qua file browser phải dưới giới hạn và dùng đúng path; chia raw trace thành shard thay vì bỏ dữ liệu.
2. Source/controller mới qua CPU review và kiểm tra không có Exp15, không chạy lại attack MPC, không trộn generation hoặc giả dữ liệu cũ.
3. Tất cả weights và pretrained runs chỉ ở MoLab; ưu tiên checkpoint có sẵn rồi mới fetch thiếu ở MoLab. Không đưa `.env`, auth hoặc HF weights vào archive artifact.
4. Sáu GPU smoke ngắn trên lượt mới: Exp1, Exp16, Local OT, H-CG1 A/B/Z. Kiểm finite, budget, exact B/Z parity, checkpoint RNG/controller và backup có thể khôi phục. Không chạy smoke Exp15.
5. Gate review mới ràng buộc release/adapter/generation và storage proof mới. Không dùng summary proof cũ để giả một lần admission mới đã chạy.
