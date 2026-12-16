# Kiểm chứng độc lập Exp30 • Thiết kế dịch crop đã dừng

Hồ sơ này thuộc [thiết kế cũ](DESIGN_SPATIAL_SUPERSEDED_vi.md). Lưới đã [dừng khi đổi phạm vi](EXECUTION_STATUS_vi.md). Kết quả kiểm tra dưới đây không áp dụng cho [thiết kế OFAT](DESIGN_vi.md).

**Smoke trên MoLab đạt 14/14 lượt và 42/42 bước.** Đã đối chiếu ZIP tải về với SHA nguồn, tính lại hình học từng view và L∞ của từng PNG. Đủ điều kiện kỹ thuật cho pilot 50 bước trên FOA 20–27. Đây chưa phải kết quả đánh giá caption.

**Đạt kiểm tra CPU cho smoke kỹ thuật 3 bước, FOA 20–21 × 7 cấu hình trên MoLab.** Kết luận ngày 13/12/2026 áp dụng cho `outputs/exp30_ert_tuning_20261213/exp30_bundle.zip`, 1.518.945 byte, SHA256 `10cf9a9ae52e6190c1b03408e4c45a9145fb5f8dfb49b216432022176998e8de`. Bản cũ có tệp đánh giá API không dùng đã được thay thế trước kết luận này.

Mục tiêu của pilot là sàng lọc tác động của dịch crop đối xứng và hai trọng số ERT lên phép đo surrogate trên FOA 20–27. Smoke chỉ xác minh đường thực thi. Người kiểm độc lập không chạy GPU, không nạp trọng số, không gọi API và không sửa mã. Mẫu kiểm dùng tensor CPU, tệp tạm và dữ liệu đầu vào sẵn có. Haiku 5.5 xhigh không có trong danh mục phiên làm việc, nên một tác nhân kiểm độc lập khác thực hiện phần này.

## Bằng chứng

| Hạng mục | Kết quả |
|---|---|
| Kiểm thử của dự án | `python -m unittest discover -s tests -p 'test_exp30*.py' -v` đạt 9/9. Lần đầu lỗi fixture trích hàm crop thiếu hằng số. Sau khi tác giả sửa, kiểm thử lịch crop thật đạt. |
| Toàn vẹn gói | CRC đạt, 29 mục ZIP không trùng gồm manifest và 28 tệp. Mọi SHA khớp. 8 tệp nền khớp từng byte với Exp28, 3 tệp pilot khớp thư mục thí nghiệm. Notebook giải mã ra đúng ZIP và đúng SHA. |
| Đầu vào | Đủ đúng 8 cặp 20–27 và 16 PNG RGB 224×224. Hash file, RGB và caption đúng, từng bản ghi khớp đầu vào Exp28. Caption đích LLaVA khớp đồ thị và mọi cặp có cạnh. |
| Hình học | Tái tạo độc lập 8 × 50 lịch từ bản `historical_ladder.py` thực. Cả 2.000 khung cơ sở giữ kích thước, đối xứng, đúng offset đã ghi và không vượt biên. Có 1.099 khung dịch đủ 8 pixel, 22 khung dịch 0. Tổng số view phân biệt cộng trong từng bước là 3.978/4.000, khớp [bảng hình học](GEOMETRY.json). |
| Tensor CPU độc lập | Cả 7 cấu hình có fingerprint của giao thức thử khác nhau. Trên tensor tổng hợp, cặp 21 bước đầu, pixel của 10 view khớp gọi crop trực tiếp, tâm patch lưới 7×7 khớp phép ánh xạ về ảnh gốc. Kiểm phép chiếu lặp, L∞ trước/sau lượng tử hóa ≤16. |
| Tiếp tục và tổng hợp | Receipt và PNG khớp thì bỏ qua, PNG hỏng thì không bỏ qua, fingerprint khác bị từ chối. Fixture giả 56 hàng ở 3 bước không xếp hạng, đủ 56 hàng ở 50 bước cho 7 hạng đúng thứ tự và chênh với đối chứng. Chuyển 1 receipt sang đang chạy thì bảng xếp hạng trống. |

## Diễn giải và điều kiện đọc kết quả

[Adapter](../../experiments/exp30_ert_tuning_20261213/pilot.py) giữ nguyên crop đích và bỏ cả hệ số cường độ lẫn gain RGB phía ảnh được đánh giá. `plain` giữ 10 crop gốc. `paired0` lặp đôi 5 khung đầu. `shift` dịch hai phía theo khoảng trống khả dụng. So sánh `shift−paired0` bao gồm thay đổi diện tích phủ. So sánh `shift−plain` kiểm tra thêm việc thay 10 crop độc lập bằng 5 cặp. Cả bảy cấu hình đều tắt quang học, nên không có đối chứng trực tiếp cho tác dụng tắt VIA.

Chỉ số xếp hạng là D trung bình trên ảnh đầy đủ và bốn crop cố định. Với ba surrogate, định nghĩa cho `panel_D = 1 + panel_G / 3` tới sai số số học. Hai số không phải hai nguồn bằng chứng độc lập. Điểm E/R là cosine ở từng vùng và hiệu vector. Pilot chưa có phép đo thuộc tính hay vai có hướng trong [đề xuất cơ chế](MECHANISM_vi.md), chưa có điểm held-out hoặc VLM. Khi đánh giá caption, mỗi VLM dùng reference đích sạch riêng, gpt-4o-mini chấm và bank LLaVA vẫn độc lập.

**Quy tắc kiểm smoke.** Đối chiếu 14 receipt duy nhất, 42 bước liên tiếp, fingerprint và offset từng bước với lịch, trường số hữu hạn, hash PNG, ảnh RGB và L∞ tính lại từ ảnh nguồn. [Bộ tổng hợp](../../experiments/exp30_ert_tuning_20261213/summarize.py) kiểm hash và cuối chuỗi nhưng không tự kiểm hết các mục trên. [Điều kiện resume](../../src/exp/exp28_head2head/attack.py#L539) xác nhận receipt và PNG, chưa xác minh đầy đủ trajectory/offset. Đơn vị khôi phục là cặp đã hoàn thành, cặp dở chạy lại từ đầu. Kiểm CPU không xác nhận môi trường MoLab, thời gian, VRAM, lưu trữ bền vững hoặc hiệu quả chuyển giao.

## Kiểm lại ZIP kết quả

[verify_run.py](verify_run.py) chỉ đọc ZIP và ghi kết quả JSON ra stdout. Cần Python, Pillow và gói đầu vào đúng SHA ở trên. Chạy từ thư mục gốc, thay tên tệp theo bản xuất. Thêm `--sha256` kèm digest do MoLab cung cấp để đối chiếu cả tệp tải xuống.

```powershell
python -B reports/exp30_ert_tuning_20261213/verify_run.py outputs/exp30_ert_tuning_20261213/plain_smoke.zip --steps 3 --configs plain --sha256 8fcadc7f02f35be68c415e9ca7bbab43b787c911ca1d0ab074a0f11c38b85006
python -B reports/exp30_ert_tuning_20261213/verify_run.py outputs/exp30_ert_tuning_20261213/smoke_all.zip --steps 3 --sha256 b9199a04d5dd54d849b6c1234f1da41b2880590b58cdf7c79d8908fdf35595ab
python -B reports/exp30_ert_tuning_20261213/verify_run.py grid.zip --steps 50
```

Mỗi thư mục `<config>/steps<3 hoặc 50>/` cần `protocol.json`, `view_offsets/<ID>.jsonl` và `E27C_10V_ERT/<ID>/{receipt.json,trajectory.jsonl,adv.png}`. ID có bốn chữ số. Chương trình kiểm thêm ảnh sạch, tham chiếu E/R và bảng tổng hợp `screen_steps<3 hoặc 50>.json` nếu có. Khi thiếu ảnh sạch xuất cùng run, chương trình vẫn tính lại L∞ với ảnh gốc từ gói đầu vào đã khóa. Trường `summary_verified` cho biết bảng tổng hợp có mặt và đã đối chiếu hay không. Trường `scope=subset` chỉ xác nhận các cấu hình khai báo.

Đã kiểm thử bằng hai ZIP tổng hợp có 14 receipt/42 dòng và 56 receipt/2.800 dòng. Khi cố tình thay số bước của bản ghi dịch crop đầu tiên, chương trình từ chối và chỉ đúng cấu hình, cặp và bước. Các số lượng này mô tả dữ liệu kiểm thử. Bản sửa đường dẫn import bằng `PYTHONPATH` trên MoLab không đổi SHA gói khoa học đã kiểm.

## Artifact thực từ MoLab

**Smoke riêng `plain` đạt.** Tệp `plain_smoke.zip` nêu trong lệnh đầu có 1.860.859 byte và 20 mục. SHA khớp nguồn, CRC và hai manifest đạt. Cả hai receipt của cặp 20 và 21 hoàn thành, 6 dòng trajectory và 6 dòng tọa độ đúng lịch. L∞ tính lại từ ảnh RGB là 3 pixel ở cả hai cặp. Gói con không kèm bảng xếp hạng và chưa bao gồm sáu cấu hình khác.

**Smoke đủ bảy cấu hình đạt.** Tệp `smoke_all.zip` có 13.018.317 byte và 136 mục, SHA khớp nguồn và CRC đạt. Mọi tệp dưới `run/` của gói con `plain` giữ nguyên từng byte. Đã kiểm 14 receipt, 42 bước liên tiếp và 42 bản ghi offset, gồm 420 vị trí crop. Đủ 14 PNG RGB 224×224 đúng hash, L∞ tính lại đều bằng 3. Giao thức, fingerprint, bảng tổng hợp `screen_steps3.json` và các điểm cuối đều khớp. Trạng thái vẫn là tạm thời và không có xếp hạng. Đã rà [scheduler](../../experiments/exp30_ert_tuning_20261213/scheduler.py) SHA256 `faeab0ca87fb194ec1f950c75d79446390525725c8eef9899beb0dc8adad691d`, tách tiến trình theo cấu hình, giữ khóa riêng, xuất thư mục run và giữ nguyên gói khoa học.
