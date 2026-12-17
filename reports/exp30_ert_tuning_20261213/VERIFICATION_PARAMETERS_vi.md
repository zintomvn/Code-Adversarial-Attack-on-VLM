# Kiểm chứng độc lập lưới tham số ERT

Mục tiêu là xác nhận mỗi nhánh chỉ thay một tham số độc lập và cùng đo bằng chuẩn Exp28. [Thiết kế OFAT](DESIGN_vi.md) áp dụng cho 11 cấu hình. Toàn bộ kiểm tra tại máy cục bộ chỉ dùng mã, dữ liệu sẵn có và fixture, không nạp mô hình.

## Smoke OFAT trên MoLab

**Đạt 22/22 lượt và 66/66 bước.** Bản xuất `parameters_smoke.zip` có 22.239.609 byte và 207 mục, SHA khớp nguồn theo lệnh kiểm bên dưới. Đã đối chiếu cấu hình, fingerprint, thứ tự bước, tham chiếu E/R, G và O đầu bước cùng bảng tổng hợp. 22 ảnh RGB 224×224 đều có L∞ tính lại bằng 3 pixel. Mỗi cặp có 11 hash PNG khác nhau ở 11 cấu hình.

Hai lượt kiểm bổ sung dùng mã nền Exp28 không qua adapter trên cặp 20 và 21. Đối chứng OFAT khớp các tham số gốc và ảnh sau 3 bước trùng từng byte với bản gốc ở cả hai cặp. So sáu dòng log tương ứng, các giá trị loss và D giống nhau. Có sai khác số học nhỏ ở một số chẩn đoán gradient, lớn nhất khoảng 7,48 × 10⁻⁷ ở cosine giữa OSR và thành phần cục bộ. Thời gian, fingerprint và trường D bổ sung có thể khác. Phép kiểm xác nhận đầu ra PNG của hai lượt ngắn. Chưa kiểm tính đồng nhất ở bước 50 hoặc hiệu quả trên VLM.

## Kiểm tra gói trước smoke

**Đạt kiểm tra tĩnh** cho `outputs/exp30_ert_tuning_20261213/exp30_parameters_bundle.zip`, SHA256 `fd4ad062e9681c68605472bc5a59469645e1ec1897f83fab12efd1f33800d3c4`. Gói có 1.523.685 byte, 31 mục ZIP duy nhất. CRC và từng SHA khớp manifest. Tám tệp nền và 17 tệp đầu vào giữ nguyên từng byte so với gói đầu vào đã kiểm trước đó. Năm tệp Python trong thư mục code khớp bản cục bộ.

- [Adapter](../../experiments/exp30_ert_tuning_20261213/pilot_parameters.py) chỉ dùng hai hàm nạp mã và giới hạn số bước từ tệp trợ giúp. Phần thay crop trong tệp đó không được gọi. Các hàm tạo gain, biến đổi quang học, lấy crop cả hai phía, tính cập nhật và chiếu pixel đều lấy nguyên từ Exp28. Đối chứng có đủ năm giá trị gốc. Mỗi biến thể chỉ thay một giá trị độc lập. Khối lượng cảnh phụ thuộc tổng khối lượng thực thể.
- Các nhánh đổi τ hoặc m có thêm một lần dựng cấu trúc gốc cho chẩn đoán. Khi đo E/R, mã tạm khôi phục các hằng số Exp28, kể cả chi phí quan hệ, rồi trả lại giá trị đang thử trong `finally`. Mỗi cấu hình chạy trong một tiến trình riêng. Không diễn giải thời gian dựng cấu trúc bổ sung thành chênh lệch chi phí của riêng 50 bước cập nhật.
- Điểm D được tính từ chính năm view gốc bằng `1 + panel_G / 3`. Đây là hệ quả của việc `panel_G` lấy âm của tổng cosine ba surrogate rồi trung bình theo view. [Bộ tổng hợp](../../experiments/exp30_ert_tuning_20261213/summarize_parameters.py) chỉ xếp hạng ở bước 50 khi đủ lưới. [Scheduler](../../experiments/exp30_ert_tuning_20261213/scheduler_parameters.py) gọi đúng adapter OFAT.

## Kiểm tra độc lập kết quả

[verify_parameters.py](verify_parameters.py) dùng chung các phép kiểm ZIP, receipt, PNG, RGB, L∞, thứ tự bước và bảng xếp hạng với [verify_run.py](verify_run.py). Phần OFAT kiểm riêng fingerprint, revision của ba encoder, giá trị các tham số trong giao thức, hệ số quan hệ trong loss, bộ tham số đo cố định và dữ liệu tham chiếu E/R trên hai ảnh sạch. Đối chiếu G, O và cosine crop ở bước đầu giữa các cấu hình khi ảnh còn trùng nhau. Các log không ghi từng giá trị gain, nên bằng chứng về lịch quang học gồm mã gốc đã kiểm hash, seed, chỉ số đầu bước và đối chiếu PNG gốc nếu có.

Thử bằng hai ZIP tổng hợp gồm 22 lượt × 3 bước và 88 lượt × 50 bước, cả hai đạt. Thử đổi sai chỉ số đầu tiên của `lambda_low` cặp 20, chương trình từ chối đúng vị trí. Chỉ số kiểm bằng fixture không phải số liệu thực nghiệm trên MoLab.

Chạy từ thư mục gốc với đường dẫn của ZIP tương ứng. Bộ kiểm tự nhận đối chứng trong `parity_original/` của ZIP smoke. Tùy chọn `--parity` nhận tệp riêng khi bản xuất gốc nằm ngoài ZIP smoke.

```powershell
python -B reports/exp30_ert_tuning_20261213/verify_parameters.py outputs/exp30_ert_tuning_20261213/parameters_smoke.zip --steps 3 --sha256 d49c70215657bf5ce0c77db20528dd30a5ac745c1f1fb123dde91d9fff520a53
python -B reports/exp30_ert_tuning_20261213/verify_parameters.py grid.zip --steps 50
```
