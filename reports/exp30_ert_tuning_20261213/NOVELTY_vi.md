# Đóng góp nào còn đáng kiểm tra sau khi đọc sáu paper?

**Mục tiêu nghiên cứu.** Tách đóng góp của việc gắn chi tiết với đúng thực thể và vai quan hệ khỏi lợi ích chung của augmentation, local matching và ensemble. Rà soát sáu tài liệu trong `papers/` ngày 13/12/2026, đối chiếu thêm một số công trình gần chủ đề. Một số tệp trong repo là bản trích phương pháp. Không đủ cơ sở khẳng định ưu tiên tuyệt đối.

| Công trình và phần đã đọc | Thành phần đã có | Tuyên bố cần tránh | Phép phân biệt có giá trị |
|---|---|---|---|
| [IAU-FOA](../../papers/IAU-FOA_2026.md), §3, §10.4, [bản gốc](https://arxiv.org/abs/2610.06977) | VIA điều chỉnh cường độ và kênh RGB, local OT không cân bằng thích nghi, so cả DI, SIM, Admix, SSA, SIA | Bỏ sáng hoặc đổi loại augmentation tự nó tạo novelty | Cùng số view, so 5 crop lặp đôi, 5 cặp dịch, 10 crop độc lập. Kiểm riêng VIA và tắt VIA ở cùng ngân sách. |
| [DFRA](../../papers/DFRA-Attack.md), §3.2–3.3 | Mặt nạ chung theo saliency, quan hệ bằng ma trận tương đồng vùng và attention | ERT là phương pháp đầu tiên khớp quan hệ giữa vùng | Giữ cùng hai node. Tráo vai, đổi predicate và đo xem tín hiệu thay đổi đúng chiều. Attention có hướng được về mặt đại số nhưng chưa tự định nghĩa ai đang làm gì. |
| [MPC](../../papers/MPCAttack.md), §3.2 | Phối hợp encoder từ nhiều cách huấn luyện | Chênh ở Exp28 do graph gây ra | Cố định ba CLIP, đổi duy nhất cách đưa A/R vào cùng plan. Giữ MPC làm đối chứng hệ thống. |
| [O-Attack](../../papers/O-Attack.md), §4.2–4.4 | Neo ngữ nghĩa ảnh–text và tối ưu đồng thuận khi lấy mẫu không gian biểu diễn | Dùng text, fusion hoặc đồng thuận là mới | So thay đúng một cụm từ trên vùng sở hữu và vùng khác của cùng ảnh, giữ fusion toàn ảnh cố định. |
| [PRAF](../../papers/PRAF-Attack.md), [bản gốc](https://arxiv.org/abs/2605.09902) | Lịch độ phân giải, lựa chọn lớp và lọc patch | Thay độ phân giải hoặc chọn patch là mới | Cố định độ phân giải và lớp, biến đổi tọa độ đúng theo crop. Chỉ đối chiếu tài liệu, không mở lại nhánh PRAF. |
| [SPARK](../../papers/SPARK.md), §1–2 | Học khởi tạo từ cặp nguồn–đích | Giảm số bước ở pilot đồng nghĩa tăng hiệu quả tính toán | So các phương pháp ở cùng khởi tạo, bước và số forward, đo GPU thực. |

[FOA](https://arxiv.org/abs/2505.21494) đã kết hợp global và OT trên cụm local. [Dong và cộng sự](https://openaccess.thecvf.com/content_CVPR_2019/papers/Dong_Evading_Defenses_to_Transferable_Adversarial_Examples_by_Translation-Invariant_Attacks_CVPR_2019_paper.pdf) đã nghiên cứu dịch ảnh khi tối ưu transfer. Dịch cửa sổ crop đối xứng làm thay đổi biên nội dung, khác phép dịch toàn cảnh. Các đối chứng này cần để phân biệt nguyên nhân, chưa đủ tạo đóng góp độc lập.

[ARO](https://arxiv.org/abs/2210.01936) đã chia khả năng hiểu thuộc tính, quan hệ và thứ tự. [CREPE](https://arxiv.org/abs/2307.04838) học biểu diễn cho dự đoán predicate bằng CLIP. [SABER](https://arxiv.org/abs/2610.22602) nghiên cứu gán thuộc tính và đối chứng tráo đổi. [Flow-CLIP](https://arxiv.org/abs/2610.21937) dùng thay đổi bằng chứng cục bộ để hiệu chỉnh khớp ảnh–văn bản. Bản thân khái niệm binding, câu phủ định, so chênh lệch embedding hoặc đổi vai đã có tiền lệ.

## Giả thuyết có thể bảo vệ

Trong sáu mô tả đã đọc, chưa thấy cùng cơ chế dùng **cột transport gắn với từng thực thể làm vùng đọc, rồi đối chiếu thay đổi bằng chứng văn bản giữa hai vùng có vai đã định danh**, kèm kiểm tra tính ổn định khi đổi crop và đối chứng tráo vai. [Công thức](MECHANISM_vi.md) chỉ cần một thuộc tính được nêu tường minh cho một chủ thể nếu có vùng so sánh hợp lệ. Hướng này tiếp nối đề xuất graph trong các báo cáo MPC nội bộ. Đóng góp có thể nằm ở tín hiệu đo được, cách nối nó vào ERT và bằng chứng chuyển giao qua VLM.

Bác bỏ diễn giải cơ chế nếu cụm chỉ danh từ cho kết quả ngang bằng, nếu đảo vai không ảnh hưởng tới kết quả, nếu tín hiệu không ổn định ngay trên ảnh đích sạch hoặc nếu chỉ cải thiện tỷ lệ nhắc tên vật. Mức tăng proxy khi chưa cải thiện caption không xác nhận transfer. Pilot hiện tại mới kiểm cách lấy crop và trọng số ERT. Không gán kết quả đó cho cơ chế A/R đề xuất.
