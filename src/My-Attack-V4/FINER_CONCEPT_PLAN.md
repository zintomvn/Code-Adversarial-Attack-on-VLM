# Kế hoạch dùng mã gốc FINER để sinh concept trong V4

Chuyển `concept.py` sang gọi nguyên bản ba script trích xuất concept dương của FINER tại commit `d67831696e122d01c9823114835f7f50fa07b44c`. Điểm vào của V4 vẫn nhận caption bank đã lưu. FINER tự dựng prompt, chạy vLLM và parse kết quả. Mã V4 chuyển đổi dữ liệu đầu vào và ghép kết quả về đúng ảnh, đúng caption. [Mã FINER tại commit đã chọn](https://github.com/ExplainableML/finer/tree/d67831696e122d01c9823114835f7f50fa07b44c/train/generate_training_data)

## Thứ tự triển khai

| Bước | Phụ thuộc | Phạm vi tệp |
|---|---|---|
| PR 1. Pin FINER | Bắt đầu từ phiên bản V4 hiện tại | `.gitattributes` và `vendor/finer` trong repo V4 |
| PR 2. Đổi điểm vào | PR 1 | `concept.py`, hướng dẫn trong `README_FINER.md`, và notebook MoLab gọi CLI này |
| PR 3. Xác nhận độ khớp | PR 2 | Bộ dữ liệu kiểm tra 40 caption và kết quả pilot mới dưới `datasets/concept_banks/my-attack-v4/` |

## PR 1. Pin FINER tại commit đã chọn

- [ ] Copy nguyên byte các tệp FINER vào `vendor/finer` tại đúng commit. Đóng gói cùng `concept.py` khi chạy trên MoLab.
- [ ] Đối chiếu SHA-256 của ba tệp prompt, ba tệp tiện ích tương ứng, `general_utils.py`, `params.py` và ba script sinh phrase với Git blob upstream.
- [ ] Kiểm tra import các tiện ích với đường dẫn giới hạn trong tiến trình gọi FINER. Các module upstream dùng cả import theo package và import trực tiếp `general_utils`. Giữ cách import trong mã gốc. [Thư mục tiện ích FINER](https://github.com/ExplainableML/finer/tree/d67831696e122d01c9823114835f7f50fa07b44c/train/generate_training_data/utils)

## PR 2. Đổi điểm vào `concept.py`

- [ ] Dùng `caption.py` đọc `source.jsonl` và `target.jsonl`. Lập ánh xạ `row` về `role`, `image`, `image_sha256` và `caption_index`. Ghi Parquet với cột `caption` theo đúng thứ tự ánh xạ.
- [ ] Gọi `generate_obj.py`, `generate_attr.py` và `generate_rel.py` trong chế độ trích xuất dương mặc định. Lấy model và tham số từ `params.py`. Giữ nguyên system prompt, few-shot, chat template, giới hạn 512 token đầu vào, và parser của tác giả. [Tham số FINER](https://github.com/ExplainableML/finer/blob/d67831696e122d01c9823114835f7f50fa07b44c/train/generate_training_data/params.py)
- [ ] Giữ ba sidecar Parquet gốc. Chúng có cột `row` và lần lượt là `objects_phrase`, `attribute_phrase`, `relation_phrase`. Khi xuất JSONL cho V4, ghép theo `row`, giữ nguyên giá trị phrase và đặt vào trường `phrase` của từng loại concept. Kiểm tra đủ hàng và duy nhất trước khi ghi.
- [ ] Bỏ bộ sinh Transformers và các giới hạn token khai báo lại trong `concept.py` sau khi điểm vào mới chạy được. Cập nhật notebook gọi CLI và tài liệu trong cùng bước. Kiểm tra `negative_samples.py` vẫn đọc được trường `phrase` qua một mẫu nhỏ. Các module FINER cũ còn được V4 và replay import nên nằm ngoài phạm vi thay đổi này.

## PR 3. Xác nhận độ khớp

- [ ] Dùng chính 40 caption của pilot `finer-defaults-pilot-40` làm đầu vào, đối chiếu đường dẫn ảnh, hash, chỉ số và nội dung caption. Bản mốc đã xác nhận đủ 40 caption và 120 cụm từ có nội dung.
- [ ] Với cùng tokenizer và caption mẫu, so prompt render từng ký tự với prompt mà builder upstream tạo, gồm system prompt, few-shot và lượt user cuối. Kiểm tra cả caption dài hơn 512 token bằng chính hàm cắt token của FINER.
- [ ] So kết quả parse cho dòng `PHRASE=`, dòng có dấu hai chấm, phản hồi nhiều dòng và phản hồi thiếu tag với parser gốc. System prompt yêu cầu một dòng `PHRASE=`, còn parser gốc có fallback dùng dòng đầu có nội dung. Kiểm tra định dạng phản hồi thô độc lập với dữ liệu đã parse. Sidecar FINER ghi cụm từ đã parse. [Parser gốc](https://github.com/ExplainableML/finer/blob/d67831696e122d01c9823114835f7f50fa07b44c/train/generate_training_data/utils/general_utils.py#L152)
- [ ] Chạy điểm vào mới trên MoLab với cùng revision model, vLLM và cấu hình trên manifest của bản mốc. Đối chiếu 120 cụm từ theo `row` với lượt gọi trực tiếp script gốc và với JSONL đầu ra. Ghi rõ từng chênh lệch nếu có. Pilot có ba lượt chạy script và 120 đầu ra. So số này với bản mốc để phát hiện lần gọi model lặp thêm.
- [ ] Lưu sidecar và JSONL ở thư mục kết quả mới. Ghi commit FINER, revision model và phiên bản vLLM vào manifest. Chỉ mở rộng sang toàn bộ bank sau khi điểm vào mới vượt qua kiểm tra prompt, parser và ánh xạ dữ liệu.

## Kiểm tra pstack

- **Laziness Protocol** dùng `params.py` làm nguồn cấu hình duy nhất và gọi ba script gốc trực tiếp.
- **Sequence Work into Verifiable Units** kiểm tra lần lượt checkout, điểm vào và lượt chạy MoLab.
- **Prove It Works** kiểm tra prompt render và đối chiếu từng cụm từ xuất ra từ lượt chạy thật.
