# Exp30 • Độ nhạy của ERT khi thay từng tham số

**Mục tiêu nghiên cứu** là xác định riêng ảnh hưởng của năm tham số gradient, hàm mất mát và đặc trưng cục bộ lên ERT. Mỗi lượt chỉ thay một tham số so với Exp28. Các biến đổi ảnh của Exp28 được giữ nguyên. Thiết kế này thay thế [kế hoạch dịch crop](DESIGN_SPATIAL_SUPERSEDED_vi.md) theo yêu cầu mới ngày 13/12/2026.

## 1. Đối chứng và mười thay đổi độc lập

Phương pháp OFAT (*one factor at a time*) dùng chung một đối chứng ERT, mỗi tham số có hai mức quanh giá trị gốc. Mỗi ô thấp hoặc cao trong bảng là một cấu hình khác nhau. Mọi tham số ở các hàng còn lại đều lấy giá trị gốc.

| Nhóm | Tham số | Thấp | Gốc | Cao | Tác động trực tiếp cần kiểm |
|---|---|---:|---:|---:|---|
| Gradient | ρ, `RHO_LOCAL` | 0,15 | 0,30 | 0,45 | Tỷ lệ chuẩn gradient cục bộ so với tổng gradient global và OSR trước bước lấy dấu |
| Hàm mất mát | λ, `LAMBDA_REL` | 0,25 | 0,50 | 0,75 | Tỷ trọng quan hệ trong `L_E + λ L_R`, khi hệ số chi phí trong transport vẫn là 0,50 |
| Chi phí ghép vùng | κ, `REL_COST` | 0,25 | 0,50 | 0,75 | Trọng số của sai lệch bố cục khi tính lại kế hoạch ghép patch với node, trong khi λ vẫn là 0,50 |
| Đặc trưng | τ, `HEAT_TAU` | 0,25 | 0,50 | 1,00 | Độ tập trung của trọng số patch dùng để tạo vector và tâm của từng thực thể đích |
| Phân bổ khối lượng | m, `ENTITY_MASS` | 0,40 | 0,60 | 0,80 | Phần khối lượng dành cho thực thể. Cảnh nhận phần còn lại `SCENE_MASS = 1 − m` |

Tổng cộng **11 cấu hình**. Thấp và cao của ρ, λ, κ là 0,5 và 1,5 lần giá trị gốc. Hai mức τ chia đôi và nhân đôi nhiệt độ để khảo sát độ sắc của phân bố trên thang nhân. Hai mức m dịch cùng 0,20 trên thang tỷ lệ. Với E thực thể, mỗi thực thể nhận m/E và mỗi trong bốn nút cảnh nhận (1−m)/4. Thay đổi phần cảnh là hệ quả bắt buộc của chuẩn hóa tổng khối lượng bằng 1. Không ghép hai mức tốt nhất thành cấu hình thứ mười hai.

[Đoạn tạo cấu trúc](../../src/exp/exp28_head2head/transport.py#L81), [chi phí quan hệ](../../src/exp/exp28_head2head/transport.py#L193), [ghép gradient](../../src/exp/exp28_head2head/attack.py#L266) và [hàm mất mát](../../src/exp/exp28_head2head/attack.py#L399) xác định vị trí tác động. Sau chuẩn hóa chuẩn gradient cục bộ, tăng λ chưa chắc tăng độ lớn đóng góp cục bộ. Tương tự, thay đổi chuẩn trước khi lấy dấu có thể cho ảnh cuối giống hệt. Báo các hash PNG trùng nhau và số cặp có thay đổi thực tế.

## 2. Các thành phần cố định

- Dùng FOA 20–27, đúng hash ảnh RGB 224×224, mapping nguồn–đích, caption LLaVA độc lập, [đồ thị](../../src/exp/exp28_head2head/graphs.json) và prompt của Exp28. Sáu cặp có hai thực thể, một cặp có ba và một cặp có bốn. Giữ nguyên nhãn và các cạnh.
- Giữ [đường tạo view gốc](../../src/exp/exp28_head2head/attack.py#L94). Cùng seed 2023 và lịch từng cặp, từng bước. Mười view dùng dãy hệ số cường độ (0,25, 0,5, 1, 2, 4) lặp hai lần và gain riêng từng kênh RGB trong [0,5, 1,5], giới hạn về [0,255] trước khi crop. Giữ mười crop phía ảnh đang tối ưu, mười crop đích, cách nội suy và ánh xạ vị trí patch. Không thêm dịch, lặp crop hay tắt quang học.
- Giữ ba CLIP B/16, B/32 và LAION g/14 cùng revision, trọng số đồng đều, hook, chuẩn hóa, fusion 0,6 ảnh + 0,4 text, OSR, bước 1, momentum 0, L∞ tối đa 16 và phép chiếu pixel của Exp28. Giữ Sinkhorn ε 0,1, 30 vòng, hệ số nới lỏng 0,5 và hai vòng cập nhật chi phí quan hệ.
- Giữ ngân sách pilot 50 bước cho tất cả cấu hình. So sánh các điểm cùng bước. Endpoint 300 bước của Exp28 không thể thay cho đối chứng ở bước 50. Chỉ thực thi có mô hình trong MoLab. Không thêm mô hình, loss thuộc tính, cơ chế gán vai, lệnh caption hoặc judge.
- Cùng một thước đo cho mọi nhánh. Chỉ số chính dùng cùng vector đích và cùng ảnh đầy đủ cộng bốn crop kiểm cố định. Với các chỉ số phụ E/R, dùng cấu trúc đo dựng ở τ=0,50, m=0,60 và chi phí quan hệ κ=0,50 của Exp28 cho mọi cấu hình. Không để nhánh đổi đặc trưng tự thay luôn chuẩn đánh giá. Nếu chưa chứng minh được tính cố định này, chỉ trình bày E/R nội bộ từng nhánh, không xếp hạng bằng E/R.

## 3. Đối chiếu thí nghiệm trước

| Tiền lệ | Điểm cần phân biệt |
|---|---|
| [Exp19](../exp19_step_momentum_20261211/RESULTS_vi.md) | Đã khảo sát độ dài bước và momentum. Cả hai bị khóa trong OFAT. |
| [Exp26](../exp26_cert_20261212/IMPLEMENTATION_SPEC.md), [Exp27](../exp27_ert_transfer_20261212/RESULTS_vi.md), [Exp28](../exp28_head2head_20261212/RESULTS_vi.md) | Có ERT ở mức gốc. Các bản tổng hợp đã kiểm không có đầy đủ panel năm view tại bước 50 của tám cặp để dùng làm đối chứng. Ưu tiên tái sử dụng nếu khôi phục được artifact đúng đầu vào, cấu hình, ngân sách và phép đo. |
| [Exp29](../exp29_ert_scale_ablation_20261213/DESIGN_vi.md) | A3, A5, A6, A7 loại hẳn thành phần. A8 chia đều theo số node. Với E bằng 2, 3 hoặc 4, khối lượng thực thể khi chia đều là E/(E+4), không bằng 0,40 hay 0,80. Không sửa Exp29. |
| [Thiết kế Exp30 cũ](DESIGN_SPATIAL_SUPERSEDED_vi.md) | Đã tắt cả hệ số cường độ và gain RGB, có nhánh thay crop và thay hai tham số cùng lúc. Không lấy bất kỳ hàng nào làm đối chứng hoặc dữ liệu OFAT. |

## 4. Phép kiểm và quy tắc đọc kết quả

**Trước khi tính điểm**, xác nhận đúng một tham số độc lập thay đổi so với đối chứng, cùng lịch quang học và tọa độ cả hai phía, cùng đầu vào, cùng seed và model revision. Tách release, log, fingerprint và thư mục lưu khỏi pilot cũ. Kiểm smoke cặp 20–21, 3 bước cho mỗi cấu hình dự kiến, tối đa 22 lượt và 66 bước. Không tái dùng smoke của nhánh không gain. Kiểm độc lập hash PNG, RGB, L∞, receipt, thứ tự bước, giá trị hữu hạn và tính nhất quán của giao thức.

**Lưới dev** có 11 × 8 = 88 điểm cuối, 4.400 bước nếu không có artifact tương đương. Mỗi cặp là một đơn vị thống kê. Tính D ở bước 50 bằng trung bình 1 − cosine với fusion target cố định qua ba surrogate và năm view kiểm. Với mỗi tham số báo hai chênh lệch ghép cặp, mức thấp trừ gốc và mức cao trừ gốc. D thấp hơn là tốt hơn. Báo từng cặp, trung bình, số thắng/hòa/thua, thứ hạng khi lần lượt bỏ một cặp và khoảng bootstrap mô tả nếu có. Giữ đủ 10 so sánh dù kết quả bất lợi. Xếp hạng theo D trung bình tăng dần khi đủ 88 điểm, đồng điểm sắp theo tên để tái lập và ghi là hòa.

**Giới hạn suy luận.** Nếu cả hai mức không cải thiện D so với gốc thì dữ liệu hiện tại không ủng hộ đổi tham số đó. Một mức đứng đầu do một cặp duy nhất là tín hiệu yếu. OFAT không ước lượng tương tác hoặc chứng minh tối ưu toàn cục. Tám cặp đã được quan sát ở các thí nghiệm cũ. [Phân tích Exp27–28](ANALYSIS_vi.md) cho thấy cải thiện proxy có thể đi kèm thay đổi AvgSim rất nhỏ. Không kết luận về thuộc tính, vai, AvgSim, ASR hoặc khả năng chuyển giao từ pilot này.

Encoder held-out và VLM không tham gia chọn mức. Giao thức benchmark hiện có vẫn dùng caption ảnh đích sạch do chính từng VLM sinh làm reference, gpt-4o-mini so với caption của cùng VLM trên ảnh được đánh giá. Phạm vi hiện tại chỉ là sàng lọc tham số surrogate.
