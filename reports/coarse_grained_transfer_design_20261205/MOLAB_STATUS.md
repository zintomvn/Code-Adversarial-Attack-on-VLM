# H-CG1 trên MoLab

[Notebook và log](https://molab.marimo.io/notebooks/nb_i3ncXds1evRTzCCSjVY77d). Ngày 05/12/2026. Tìm ô **H-CG1 GPU checks** ở cuối notebook. Bảng được đặt cập nhật 10 giây một lần và đọc trực tiếp file trạng thái của worker.

## Benchmark đã khởi động

Sau khi phục hồi đúng thứ tự cộng gradient, B và Z khớp PNG byte-for-byte với Exp1 trên GPU cho smoke pair 0000 hai bước. SHA256 chung `68f97fdbfffe768fa242fefd33960e398b1dd060a5cae667c79b57834a1edc55`.

Supervisor đang chạy B, A và M, mỗi nhánh 20 cặp × 300 bước. Dashboard **H-CG1 benchmark** ở cuối notebook hiển thị log mỗi 10 giây. Kiểm tra trực tiếp đã thấy B/0000 ở bước 143/300 và bản archive checkpoint quanh bước 140 đọc lại từ storage thành công. SHA256 ZIP `aa2bb898eb3662f62a5bc8d473668a12cd54e2294520005711ca0f76040aa8b5`. Runtime root `/marimo/__marimo__/cache/cg1_foa20_300_20261205`. Mỗi bước có checkpoint atomic, và khoảng mỗi 10 bước có archive readback riêng.

Lượt này chạy B/A/M cùng số bước. B_compute tạm để ngoài lượt do B sau sửa parity có 30 encoder backward mỗi bước, bằng A/M, dù số forward và wall time khác. Chưa chạy held-out/caption/judge. Các mục dưới đây ghi lại smoke và chẩn đoán trước benchmark.

Smoke M, pair 0000, hoàn tất 2/2 bước trên RTX PRO 6000. Lượt model kéo dài 31,35 giây gồm startup, với 2,25 giây trong vòng tối ưu. Delta L∞ bằng 2 pixel. Checkpoint được ghi atomic, nạp lại bằng tiến trình Python riêng trên MoLab và xác minh bằng ZIP persistent cache. SHA256 checkpoint `762a42c400caedfd105e83c0603b73f790c1faf7854ccc43a3ecfd3ed259b594`. SHA256 ZIP đọc lại `6174f6589eeaffa6b2b090acca8a4d6d2b4d4cab21e6fec8d98dbd0d6105a265`. Notebook có nút tải ZIP chứa checkpoint, trace và manifest.

Resume M đã được thử bằng worker dừng sau checkpoint bước 1 và worker mới chạy đến bước 2. PNG cuối, delta, histories, panel và encoder counts khớp lần chạy liên tục. SHA256 checkpoint bước 1 là `4c07b0a08ad88fd383949a6d9a8f1efa70ec688604052a45f506d60e85655dd6`, bước 2 là `a26dd460ec2006db90f50f04036ad8d401833040819bcd755b11fe7e27abf73e`.

**Parity baseline cần sửa trước benchmark.** B và Z khớp PNG. Exp1 gốc với B lệch 2.760/150.528 kênh pixel sau hai bước, độ lệch tối đa 2. Crop, gains và loss bước đầu khớp trong sai số số học. Đang kiểm tra việc giữ đúng thứ tự tính gradient G/O của Exp1. Ba kiểm tra CPU trên encoder giả lập đã qua nhưng chưa phát hiện sai khác này.

Timing M, pair 0000, 20 bước hoàn tất trong 29,96 giây gồm startup. Đo 15 bước sau warmup được 0,921 giây/bước. Ngoại suy 300 bước gồm startup là 287,91 giây trên cặp đầu, sát cap 300 giây. Đây là dự báo từ một cặp. Cần giới hạn tổng runtime mỗi ảnh gồm startup và thời gian trước resume.

Lượt GPU checks đầu fail khi chương trình Exp1 gốc thiếu module `core` do cách gọi Python, đã chạy lại với đường dẫn module rõ ràng. Lượt thử resume đầu có lỗi cú pháp launcher giả lập sự cố, đã thay bằng script riêng và kiểm lại thành công. Hai lỗi đó xảy ra trước các worker tương ứng hoàn tất.

Chưa có điểm held-out, AvgSim hoặc ASR mới.
