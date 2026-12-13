# Khôi phục sau khi MoLab thu hồi sandbox

Ngày 06/12/2026. Phạm vi mới theo người dùng: MPC, Local OT, Exp1, Exp16 và H-CG1 A; bỏ Exp15. Mục tiêu vẫn là so sánh trên cùng 200 cặp, caption ba VLM và judge gpt-4o-mini.

## Dữ liệu đã xác minh ở workspace local

- Archive MPC gốc có đủ 200 adversarial PNG và ảnh sạch, SHA256 đã khóa trong protocol. Không cần tạo lại attack MPC.
- Bundle input/source 98.193.035 byte, source patch cũ 548b1e7e…f5dd36d và receipt/summary đã lưu.
- Summary MPC lịch sử có 600 điểm được quan sát ở sandbox cũ. File local chỉ lưu summary/proof, không có đủ raw caption/reference/score để dùng thay cache.
- Overlay bỏ Exp15 17.392 byte, SHA256 `8b0745db68d966f530b90d44f39dd209dd1cea31e3a26de54eba918f475105f5`, đã qua review source/CPU. Overlay không sửa cây source cũ hoặc fingerprint Local OT.

## Giới hạn của lần kiểm tra storage trước

ZIP được đọc lại thành công từ pickle trên đĩa của sandbox cũ. Điều đó chứng minh file và checksum lúc ấy, nhưng không chứng minh cloud đã lưu và có thể phục hồi sau khi sandbox bị thu hồi. Sandbox mới hiện chỉ khôi phục một số cache cũ; chưa tìm thấy raw MPC200 và ledger/checkpoint mới. Download backup từng được hiển thị trong notebook nhưng chưa có bằng chứng download hoàn tất ở máy local.

Theo [chính sách storage MoLab](https://marimo.io/pages/molab/storage), file đăng ký qua file browser và cache có các quy tắc lưu riêng; cache chịu giới hạn có thể thay đổi. [Compute MoLab](https://docs.marimo.io/guides/molab/) có giới hạn phiên 12 giờ. Thời gian benchmark nhiều ngày cần được tổ chức thành các phiên có backup kiểm chứng.

## Kiểm tra đang thực hiện

1. Kiểm tra các bản lưu đã đăng ký, storage/Drive có sẵn và download liên quan; không coi output snapshot cũ là raw artifact đã phục hồi.
2. Probe storage: upload ZIP qua file browser, thay nội dung bằng ghi atomic ở đúng path đã đăng ký, ghi SHA mới, shutdown rồi khởi tạo sandbox khác và xác minh SHA/nội dung khôi phục. Kết quả probe chưa được coi là đạt trước khi đổi sandbox thực.
3. Thử bridge loopback để lưu ZIP artifact không chứa model weights vào ignored outputs local. Chỉ dùng nếu Chrome cho phép đúng origin và có nonce; không vô hiệu hóa CORS/PNA hoặc cơ chế xin quyền của trình duyệt. Phải kiểm tra dữ liệu từ browser tới local rồi khôi phục vào kernel mới.
4. Chỉ gọi là resume khi khôi phục được raw artifact, identity và ledger thật. Không tạo 600 dòng điểm từ aggregate, không tạo ledger rỗng giả và không gọi chạy lại từ đầu là resume.

Nếu raw cũ không thể khôi phục, một lượt tái tạo cần run ID/provenance riêng và reference thực mới; giữ summary cũ là lịch sử, không trộn nó với dữ liệu mới. Quyết định triển khai tiếp theo chỉ sau khi storage được kiểm chứng và kế hoạch tái tạo được ghi rõ.
