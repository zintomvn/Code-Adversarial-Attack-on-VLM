# ERT cải thiện phần nào của chuyển giao giữa VLM?

**Mục tiêu nghiên cứu.** Kiểm tra khi nào căn chỉnh cấu trúc của ERT đi cùng cải thiện caption ở nhiều VLM trên cùng cặp FOA. Đây là phân tích hồi cứu ngày 13/12/2026. Không tạo ảnh, caption hoặc điểm judge mới. [Mã tính lại](audit_saved.py) kiểm SHA-256 của ba ZIP và graph, đủ 240 + 800 điểm, ghép đúng reference và candidate theo VLM, cặp và cấu hình. [Bảng số đầy đủ](SAVED_AUDIT.json).

Mỗi điểm do gpt-4o-mini so caption ảnh được đánh giá với caption **ảnh đích sạch do chính VLM ấy tạo**. Bank LLaVA độc lập cấp dữ liệu cho phương pháp. Lấy trung bình đều các VLM trong từng cặp rồi bootstrap 10.000 lần trên ID cặp, NumPy seed 0. Khoảng 95% là percentile, chưa hiệu chỉnh nhiều phép so sánh. Các kiểm tra bổ sung không thay đổi H4–H9 đã đăng ký.

## 1. Chênh lệch phụ thuộc đối chứng

| So sánh | n cặp × VLM | ΔAvgSim | CI95 | Thắng / hòa / thua theo cặp |
|---|---:|---:|---:|---:|
| Exp27 ERT − 10V | 40 × 2 | +0,02125 | [−0,00375 đến +0,04625] | 18 / 11 / 11 |
| Exp27 ERT − OT | 40 × 2 | +0,00375 | [−0,02250 đến +0,02875] | 15 / 13 / 12 |
| Exp28 ERT − MPC | 100 × 4 | +0,09125 | [+0,06599 đến +0,11700] | 73 / 5 / 22 |

Ở [Exp27](../exp27_ert_transfer_20261212/RESULTS_vi.md), H4 đạt trên margin held-out so với 10V, H5 chưa rõ so với OT và H7 chưa rõ trên caption so với 10V. H6 đạt ngưỡng tăng ít nhất 0,05 cho cả E và R ở 33/40 cặp so với 10V. Khi đổi đối chứng sang OT và chỉ yêu cầu **cả hai proxy tăng nghiêm ngặt**, 39/40 cặp đạt, nhưng AvgSim trong 39 cặp chỉ thắng 14, hòa 13, thua 12. Đây là thống kê có điều kiện sau khi nhìn dữ liệu. Nó cho thấy độ lớn của vấn đề khi dùng phục hồi cấu trúc để chọn cấu hình.

So ERT với OT, Qwen tăng 0,015, InternVL giảm 0,0075. Ở ngưỡng phụ 0,7, số cặp cùng đạt trên hai VLM là 28/40 với ERT và 31/40 với OT. Chênh điểm thấp nhất trong hai VLM, lấy trung bình theo cặp, là −0,0025 với CI95 [−0,040 đến +0,035]. Chưa có bằng chứng rằng ERT thắng OT về độ ổn định giữa VLM.

Ở [Exp28](../exp28_head2head_20261212/RESULTS_vi.md), H8 đạt. Cả nhóm 60–99 có ΔAvgSim +0,099375. MPC dùng năm surrogate, có InternVL3-1B cùng họ với InternVL3-8B được đánh giá. ERT dùng ba CLIP. Đây là so sánh hai hệ đầy đủ. [Thiết kế gốc](../exp28_head2head_20261212/DESIGN_vi.md) không cô lập tác dụng của local transport hoặc cân bằng compute.

| VLM Exp28 | ERT | MPC | ΔAvgSim và CI95 | ERT dưới 0,5 | Chỉ VLM này dưới 0,5 |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-8B | 0,720 | 0,672 | +0,048 [0,012 đến 0,085] | 4 | 2 |
| InternVL3-8B | 0,734 | 0,722 | +0,012 [−0,015 đến 0,039] | 3 | 0 |
| Gemma-4-E4B | 0,667 | 0,549 | +0,118 [0,073 đến 0,165] | 13 | 6 |
| GPT-5.4 | 0,604 | 0,417 | +0,187 [0,136 đến 0,238] | 24 | 14 |

Bỏ GPT-5.4 khỏi phép tính nhạy cảm, Δ còn +0,05933. Chỉ lấy Qwen và InternVL, Δ còn +0,030 [0,0065 đến 0,0530]. Mức tăng lớn nhất và số lần chưa đạt nhiều nhất đều ở GPT-5.4. Chưa thể quy nguyên nhân cho kiến trúc vì cách tiền xử lý, caption và reference cũng khác nhau.

**Độ ổn định theo ảnh.** ERT đạt 356/400 lượt, nhưng chỉ 68/100 cặp đạt ≥0,5 trên cả bốn VLM. MPC có 307/400 lượt và 38/100 cặp. Có 36 cặp chuyển từ chưa đạt sang đạt đồng thời và 6 cặp đi chiều ngược lại, chênh +30 điểm phần trăm [19 đến 42]. Tại 0,7, số cặp cùng đạt là 35 và 11. Trung bình chênh điểm thấp nhất của mỗi cặp là +0,172 [0,125 đến 0,220]. Đây là phân tích bổ sung cho AvgSim.

**Không gộp hai lần đo.** Trên 40 cặp chồng lấn × hai VLM, reference trùng 80/80, hash tệp PNG ERT trùng 0/80 lượt (40 ảnh phân biệt trong mỗi lần chạy), caption candidate trùng 6/80, điểm trùng 48/80. Trong sáu bộ câu giống nhau có một điểm khác. SHA tệp khác có thể do mã hóa PNG, chưa chứng minh RGB khác. Không coi hai lần chạy là 80 cặp độc lập, không dùng độ lệch này để ước lượng riêng nhiễu của judge.

## 2. Thuộc tính có bị gán sai hay chỉ không được nhắc?

[Đồ thị](../../src/exp/exp28_head2head/graphs.json) có 148 cạnh với 67 chuỗi nhãn khác nhau. Chỉ 23/100 cặp có từ chỉ màu trong ít nhất một node theo từ điển của script. Năm cặp có ít nhất hai node chứa màu. Đòi hai màu trong hai node để tạo ví dụ tráo đổi sẽ khiến phần lớn dữ liệu không cung cấp tín hiệu.

| Tập | Reference có từ màu | Candidate giữ đủ từ màu | Candidate có màu mới so với reference | Giữ đủ số đếm viết bằng chữ |
|---|---:|---:|---:|---:|
| Exp27 OT | 34/80 | 3/34 | 11/80 | 5/12 |
| Exp27 ERT | 34/80 | 4/34 | 15/80 | 6/12 |
| Exp28 MPC | 185/400 | 23/185 | 70/400 | 15/55 |
| Exp28 ERT | 185/400 | 33/185 | 79/400 | 24/55 |

Đếm tập từ tiếng Anh, gộp grey/gray, số từ two đến ten. Kết quả nhận biết thiếu hoặc thêm từ, không kiểm tra chúng thuộc về vật nào. “Orange” có thể là tên quả. Một màu mới có thể đúng với ảnh dù reference bỏ qua. Mẫu số 185 là lượt caption, không tương đương 185 ảnh.

Đọc thủ công toàn bộ 20 bộ reference–ERT của năm cặp nhiều node màu. Mỗi hàng dưới đây theo dõi **một** chi tiết có trong cả bốn reference. Đếm khi câu nói rõ đúng màu đi với đúng loại vật, không suy màu từ giống loài. Đây là kiểm tra thăm dò bởi một người đọc, chưa chấm mù.

| FOA | Chi tiết theo dõi | Số VLM nhắc đúng trong ERT | Điều đáng lưu ý |
|---|---|---:|---|
| 12 | ngựa trắng | 4/4 | Chỉ InternVL giữ cả lông trang trí đỏ. |
| 27 | gấu bông trắng | 0/4 | Gemma nói bề mặt trắng. Không đủ bằng chứng cho đảo màu giữa hai gấu. |
| 34 | bình trắng | 0/4 | Vẫn có bình và hình trang trí ở nhiều câu. |
| 49 | ngựa trắng | 0/4 | Cả bốn còn ngựa, cả bốn thêm chi tiết kiến trúc hoặc hoa văn. |
| 84 | toa tàu xanh lam | 2/4 | Gemma và GPT-5.4 giữ màu toa tàu, bầu trời có thể biến mất. |

Với cặp 95, bank ghi mèo con trắng, các reference có cả hamster và ferret. Cách xử lý là báo riêng độ phủ và bất đồng của bank với reference. Không thay reference bằng bank, không đưa caption đánh giá vào tối ưu. Với cặp 49, giữ đúng danh từ và thiếu màu là hai kết cục khác nhau. Vì vậy cần đo **nhắc đủ thuộc tính** trước khi tính **gán đúng khi có nhắc**, cùng một cột riêng cho sai vai rõ ràng.

## 3. Hệ quả cho thiết kế

Giữ OT làm đối chứng gần nhất, ERT gốc làm đối chứng của phiên bản mới và MPC làm mốc so hệ thống. Không dùng một ngưỡng ASR đã gần trần để chọn tham số. Chỉ đo transfer sau khi khóa cấu hình. Dùng [thiết kế cơ chế](MECHANISM_vi.md) để phân biệt mất vật, mất chi tiết và đảo vai. Nhánh thử nghiệm đầu tiên thay riêng augmentation và cường độ ERT, nên chưa trả lời câu hỏi về loss thuộc tính.

Tái lập từ thư mục gốc với `python reports/exp30_ert_tuning_20261213/audit_saved.py`. Cần ba ZIP gốc trong outputs như khai báo trong script. Dữ liệu đánh giá không đi vào pilot.
