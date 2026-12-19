# Hội nghị có hạn nộp trong tháng 1–3/2027

Tra cứu ngày 16/12/2026, cho đề tài tấn công đối kháng chuyển giao có đích lên VLM. Hạn nộp có thể đổi, nên mở lại trang chính thức trước khi lên lịch.

**Giờ AoE (UTC−12):** hạn 23:59 AoE là 18:59 ngày hôm sau ở Việt Nam.

## Khuyến nghị

- **Mục tiêu chính: ICCV 2027.** Hợp chủ đề nhất và đủ thời gian làm ablation. Hạn nộp bài chưa được công bố.
- **Phương án thay thế: ICIP 2027** (31/3). Chỉ dùng nếu quyết định **không** nộp ICCV. Khi bài còn đang được ICCV xét thì không được nộp sang ICIP.

## 1. Hạn đã đọc trên trang chính thức

| Hội nghị | Đăng ký / abstract | Nộp bài | Báo kết quả | Số trang | Nơi, ngày tổ chức |
|---|---|---|---|---|---|
| [IJCAI](https://2027.ijcai.org/ijcai-2027-call-for-papers-main-track/) | 4/1 | 11/1 | 21/4 | 7 + 2 trang tài liệu tham khảo | Kyoto, 7–13/8 |
| [ICML](https://icml.cc/Conferences/2027/CallForPapers) | 14/1 | 22/1 | Loại sớm 23/2; cuối 3/5 | 8 | Rio de Janeiro, 31/7–6/8 |
| [KDD, đợt 2](https://kdd2027.kdd.org/research-track-call-for-papers/) | 18/1 | 25/1 | 3/5 | 8 | San Jose, 1–5/8 |
| [USENIX Security, đợt 2](https://www.usenix.org/conference/usenixsecurity27/call-for-papers) | 19/1 (bắt buộc) | 26/1 | 6/5 | 13 | Denver, 11–13/8 |
| [UAI](https://www.auai.org/uai2027/important_dates) | Không có | 26/2 | 1/6 | 8 | Toronto, 16–20/8 |
| [ICIP](https://2027.ieeeicip.org/important-dates/) | Không thấy | 31/3 | 6/8 | 6, tính cả tài liệu tham khảo | Singapore, 29/11–3/12 |

### Điều kiện đáng lưu ý

- **ICML:** phí 20 USD mỗi bài, hạn đóng 28/1. Mỗi bài phải chỉ định một tác giả làm reviewer.
- **IJCAI:** phí 100 USD cho bài không phải bài "primary", đóng trước 18/1. Bài không có tác giả nào đứng trên bài IJCAI 2027 khác được miễn.
- **USENIX Security:** bài về ML phải liên quan tới cộng đồng bảo mật hệ thống. Phụ lục đạo đức được khuyến khích mạnh.
- **ICML, IJCAI, KDD, UAI:** cấm nộp song song với hội nghị hoặc tạp chí có kỷ yếu.

## 2. Hạn chưa xác nhận trên trang chính thức

| Hội nghị | Hạn (ước đoán hoặc nguồn bên thứ ba) | Ghi chú |
|---|---|---|
| [ICCV](https://iccv.thecvf.com/Conferences/2027/Dates) | Khoảng 5–8/3 ([ước đoán](https://www.opencurious.com/ai-conference-deadlines/iccv-2027)) | Trang chính thức chỉ có hạn demo và workshop. Hội nghị ở Hong Kong, 3–7/10 |
| [IJCNN](https://mldeadlines.com/conference/ijcnn-2027/) | 31/1 | Cape Town, 14–18/6; báo kết quả khoảng 15/3 |
| [ARR tháng 1, cho ACL 2027](https://draftreferee.com/en/notes/arr-january-2027) | 4/1 | Ít hợp chủ đề. Ngày commit chưa chắc chắn |
| ICANN | 31/3 | Trang tổng hợp ghi là ước đoán |
| [ACM Multimedia](https://trybibby.com/conference-deadlines/acm-mm-2027) | Khoảng tháng 4 | Ngoài khung tháng 1–3. Trang chính thức chặn truy cập tự động |

**Chưa tìm được ngày:** CCS 2027 (trang chính thức chặn truy cập tự động), COLM 2027 (chưa công bố).

**Đã đóng:** CVPR 2027 (16/11/2026). Workshop CVPR có thể mở nhận bài sau khi công bố danh sách, dự kiến khoảng 23/12.

## 3. Độ hợp và khả năng kịp

| Hội nghị | Độ hợp đề tài | Kịp không (đánh giá của AI) |
|---|---|---|
| IJCAI | Khá | Không, ablation chưa có |
| ICML | Khá, nhưng đòi phân tích sâu | Rất rủi ro |
| KDD, USENIX Security | Thấp | Rủi ro |
| IJCNN | Khá, cạnh tranh nhẹ hơn | Có, nếu viết bản gọn |
| UAI | Thấp, thiên về xác suất | Có |
| **ICCV** | **Cao nhất** | **Có** |
| **ICIP** | Khá | **Có** |

## 4. Lịch đề xuất cho ICCV

Chi tiết các nhánh ablation ở [REPORT_vi.md, mục 6](../../reports/novelty_ablation_20261216/REPORT_vi.md).

| Thời gian | Việc | GPU cho attack (ước tính) |
|---|---|---|
| Đến 31/12 | Bốn nhánh quyết định, hai seed | 54 giờ |
| Đầu tháng 1 | Chọn hướng: khớp theo vật thể hay bản gọn | |
| Đến 15/1 | Bảng ablation đầy đủ | 54 giờ |
| Đến 5/2 | ERT đủ 1.000 cặp | 54 giờ |
| Đến 5/2 | Thêm PRAF, O-Attack và một VLM thương mại | Chưa ước tính |
| Tháng 2 | Viết bài, vẽ hình, xin góp ý | |
| Đầu tháng 3 | Nộp ICCV | |

162 giờ attack tương đương khoảng 18 ngày nếu chạy 9 giờ mỗi ngày. Con số này chưa gồm caption, judge và hai baseline mới.

**Mốc quyết định (đầu tháng 1):** nếu ERT không hơn cụm k-means, nộp ICCV với bản gọn khi đường cong theo góc xoay đích cho kết quả rõ. Nếu đường cong cũng yếu, chuyển sang ICIP.

## Việc cần kiểm tiếp

- Hạn chính thức của ICCV 2027 trên trang CVF.
- Quy định của trường: hạn bảo vệ, có bắt buộc bài được nhận trước khi tốt nghiệp không. ICIP báo kết quả ngày 6/8, ICCV chưa công bố ngày.
