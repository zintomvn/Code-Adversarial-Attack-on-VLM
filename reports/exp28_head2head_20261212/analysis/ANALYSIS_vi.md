# Phân tích Exp27–28: hội tụ, chuyển giao và lỗi caption của ERT

Ngày 13/12/2026. Đây là phân tích hồi cứu trên dữ liệu đã lưu: không chạy attack, không sinh caption, không gọi judge.

**Mục tiêu nghiên cứu.** Tìm xem thành phần nào của ERT đi cùng loss khó giảm tiếp, hoặc đi cùng caption không chuyển sang ảnh đích. Mỗi VLM caption ảnh đích sạch để làm reference; gpt-4o-mini so reference đó với caption của chính VLM trên ảnh được đánh giá. Bank LLaVA độc lập cấp caption cho phương pháp.

## Kết luận ngắn

1. **ERT chưa hơn local OT một cách đo được.** ΔAvgSim = +0,00375, CI95 [−0,0225; +0,0288] (Exp27, 40 cặp × 2 VLM).
2. **Loss đã phẳng theo tiêu chí đã khóa, nhưng pixel vẫn dao động.** Khoảng 50% pixel đổi hướng sau mỗi bước ở bước 300. Số liệu hiện có không cho biết đó là dao động quanh điểm tốt hay gradient nhiễu.
3. **Đồ thị ERT không dùng tên quan hệ.** Code chỉ giữ cặp chỉ số của cạnh, bỏ nhãn như "riding" hay "swimming in".
4. **Hai view ×4 bị cắt ở 255 khoảng 74% giá trị kênh.** Tác động của việc này lên transfer chưa được đo.
5. **Một số lỗi đi theo caption bank.** Ví dụ bank ghi "ducks" trong khi cả bốn VLM mô tả ảnh đích là ngỗng.

## 1. Kết quả tổng

| So sánh | n cặp × VLM | ΔAvgSim | CI95 |
|---|---:|---:|---:|
| Exp27 ERT − 10V (không local) | 40 × 2 | +0,02125 | [−0,0038; +0,0463] |
| Exp27 ERT − OT | 40 × 2 | +0,00375 | [−0,0225; +0,0288] |
| Exp28 ERT − MPC | 100 × 4 | +0,09125 | [+0,0660; +0,1170] |

Trên ba encoder held-out (Exp27), ERT hơn 10V (ΔM +0,0081, CI95 [+0,0024; +0,0138]) nhưng chưa hơn OT rõ ràng (+0,0022, CI95 [−0,0037; +0,0083]).

So với OT, cả hai proxy entity và relation của ERT tăng ở 39/40 cặp, nhưng AvgSim trong 39 cặp đó chỉ 14 thắng, 13 hòa, 12 thua. **Proxy phục hồi cấu trúc không đủ để dự báo caption.**

Exp28 so hai hệ đầy đủ (MPC dùng 5 surrogate, ERT dùng 3 CLIP), nên không cô lập tác dụng của local transport.

Nguồn: [Exp27](../../exp27_ert_transfer_20261212/RESULTS_vi.md), [Exp28](../RESULTS_vi.md), [phân tích Exp30](../../exp30_ert_tuning_20261213/ANALYSIS_vi.md).

## 2. Hội tụ và gradient (Exp27, bước 300, trung bình 40 cặp)

| Chỉ số | 10V | OT | ERT |
|---|---:|---:|---:|
| D surrogate (thấp hơn là tốt) | 0,1737 | 0,1709 | 0,1703 |
| \|D300 − D250\| | 0,0021 | 0,0015 | 0,0023 |
| L_E | – | 0,657 | 0,607 |
| L_R | – | – | 0,285 |
| cos hai bước gradient liên tiếp | 0,003 | 0,002 | 0,006 |
| Tỷ lệ pixel đổi hướng | 0,499 | 0,498 | 0,497 |
| Hiệu suất đường đi (25 bước) | 0,134 | 0,134 | 0,133 |
| cos(G, O) | −0,135 | −0,143 | −0,049 |
| cos(G, local) | – | 0,102 | 0,145 |
| cos(G+O, local) | – | 0,089 | 0,171 |
| Khối lượng transport xung đột với G | – | 0,31 | 0,18 |

**Cách đọc.**
- Cả ba nhánh đạt tiêu chí hội tụ đã đặt trước (\|D300 − D250\| < 0,003). Vì vậy không thể nói ERT "không hội tụ" theo tiêu chí này.
- Cập nhật là `sign(gradient)` với bước cố định 1 và không momentum ([attack.py](../../../src/exp/exp28_head2head/attack.py)). Hiệu suất đường đi 0,13 gần mức của các bước ±1 độc lập (khoảng 0,16), tức các bước cuối hầu như không dịch ảnh theo một hướng.
- View và crop được lấy ngẫu nhiên mỗi bước, nên dao động này có thể đến từ nhiễu lấy mẫu. Chưa tách được.
- ERT giảm xung đột gradient (cos(G, O), khối lượng xung đột) so với OT, nhưng D cuối gần như không đổi.
- Exp19 đã thử momentum 0,9 và bước 2: momentum làm D xấu hơn, bước 2 chưa rõ. Đó là cấu hình Exp16, 5 cặp, chỉ đo proxy.

## 3. Mười view đổi độ sáng

Mỗi view nhân ảnh với một hệ số sáng (0,25; 0,5; 1; 2; 4, lặp hai lần) và một gain ngẫu nhiên 0,5–1,5 cho từng kênh RGB, rồi cắt về [0, 255]. View đích chỉ crop, không đổi sáng. Số dưới đây tính lại trên 40 ảnh nguồn FOA 20–59, lấy mẫu mỗi 10 bước.

| Hệ số | Giá trị kênh bị cắt ở 255 | Giá trị dưới 16 | Độ sáng trung bình (0–1) |
|---:|---:|---:|---:|
| 0,25 | 0% | 26% | 0,12 |
| 0,5 | 0% | 12% | 0,24 |
| 1 | 8% | 5% | 0,47 |
| 2 | 43% | 3% | 0,73 |
| 4 | 74% | 2% | 0,88 |

- Tính trên 10 view, khoảng 25% lượt kênh-pixel-view bị cắt, và ở đó gradient qua phép cắt bằng 0.
- Không pixel nào mất hẳn: mọi kênh-pixel còn sống ở ít nhất một view. Tỷ lệ gradient bằng 0 sau khi cộng các view là 5,66%, giống nhau ở ba nhánh.
- Ảnh đích có độ sáng trung bình 0,45, còn các view nguồn trải từ 0,12 đến 0,88.

Đây là đo đạc về tín hiệu bị mất, **chưa phải bằng chứng rằng bỏ đổi sáng sẽ tăng transfer**. [Exp30](../../exp30_ert_tuning_20261213/README.md) đã thiết kế việc bỏ cả hệ số sáng và gain RGB; smoke 3 bước đã [qua kiểm chứng](../../exp30_ert_tuning_20261213/VERIFICATION_vi.md), chưa có kết quả hiệu quả.

## 4. Lỗi caption ở Exp28

### 4.1. Đếm tự động (100 cặp × 4 VLM)

Đối chiếu theo từ, không kiểm tra từ đó gắn đúng vật hay không. Số ghi dạng ERT / MPC.

| VLM | AvgSim | Điểm < 0,5 | Giữ danh từ thực thể | Giữ đủ từ màu | Thêm từ hoạ tiết | Nghi lẫn ảnh nguồn |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL | 0,720 / 0,672 | 4 / 13 | 111/142 / 104/142 | 7/48 / 5/48 | 19 / 27 | 2 / 5 |
| InternVL3 | 0,734 / 0,722 | 3 / 3 | 136/159 / 128/159 | 9/43 / 5/43 | 21 / 26 | 7 / 5 |
| Gemma-4 | 0,667 / 0,549 | 13 / 27 | 94/139 / 63/139 | 8/54 / 5/54 | 20 / 36 | 5 / 10 |
| GPT-5.4 | 0,604 / 0,417 | 24 / 50 | 95/147 / 69/147 | 7/45 / 5/45 | 15 / 27 | 7 / 11 |
| **Tổng** | | **44 / 93** | **436/587 / 364/587** | **31/190 / 20/190** | **75/400 / 116/400** | **21/400 / 31/400** |

Cách đếm:
- *Thực thể:* từ cuối của mỗi node trong đồ thị bank, chỉ tính khi reference có nhắc.
- *Màu:* caption phải có đủ mọi từ màu của reference. Bộ từ màu khác bản Exp30 một chút nên mẫu số là 190 thay vì 185.
- *Hoạ tiết:* danh sách từ như patterned, mosaic, ornate, surreal, blurry, có trong caption mà không có trong reference.
- *Lẫn nguồn:* từ có trong caption bank của ảnh nguồn, không có trong bank của ảnh đích và reference. Đây chỉ là dấu hiệu, chưa phải xác nhận.

### 4.2. Kiểu lỗi trong 44 caption ERT dưới 0,5

44 lượt này thuộc 32 cặp; cặp 83 sai ở cả bốn VLM. Phân loại dưới đây do một người đọc, không mù, mỗi kiểu chỉ nêu ví dụ và không đếm tỷ lệ.

| Kiểu lỗi | Ví dụ (cặp: reference → caption) |
|---|---|
| Nhầm loài hoặc thực thể | 83: geese → ducks, black swans · 92: sheep → llamas; bison → musk oxen · 21: sheep → hippos · 95: ferret → kitten, rat · 86: cranes → guineafowl |
| Sai màu | 52: red fire truck → silver SUV |
| Sai số lượng | 72: a white dog → two white dogs · 63: two children → a child · 9: two dogs → a dog |
| Đổi vai hoặc hành động | 14: cowboy on horseback → horse-drawn carriage · 42: train passes behind a man → person rides a bicycle beside a train · 27: bear cuddles a smaller bear → bunny holding a bear |
| Bịa bối cảnh | 63: airport, luggage · 29: dusty plain → lush misty jungle |
| Nhiễu bị đọc thành hiệu ứng ảnh | 9: double-exposed · 76: translucent portrait over newspaper · 87: glitch, surreal |
| Lẫn nội dung nguồn | 67: "BEER" trên biển (bank nguồn là cửa hàng có bia) |

### 4.3. Hai điều ảnh hưởng đến cách diễn giải

- **Lỗi của bank đi vào ảnh.** Cặp 83: bank và node đồ thị ghi "ducks", reference của bốn VLM ghi geese. Cặp 95: bank ghi "white kitten", một số reference ghi ferret. Bank cấp cả node grounding lẫn 40% vector đích (`0,6 × ảnh đích + 0,4 × text`), nên đây là đường lan lỗi hợp lý, nhưng chưa đo bằng ablation.
- **Reference không thống nhất giữa VLM.** Cặp 92: Gemma, Qwen và InternVL thấy cừu, GPT-5.4 thấy bison. Điểm của một VLM phụ thuộc vào cách chính nó đọc ảnh đích.

## 5. Bằng chứng cho từng thành phần

| Thành phần | Đã đo | Giả thuyết hoặc chưa đo |
|---|---|---|
| Local term nói chung | ERT hơn 10V trên held-out (CI dương) | Lợi ích trên caption chưa rõ |
| ERT so với OT (entity + relation) | Proxy E, R và cos gradient tốt hơn | Chưa hơn trên held-out và caption |
| `L_R` (quan hệ) | Là 1 − cos giữa hiệu hai vector node, nên tráo hai node phía ảnh sẽ bị phạt; không chứa tên quan hệ và không phân biệt chủ thể với đối tượng | Chưa tách riêng khỏi relation cost trong transport |
| Thuộc tính | Không có loss riêng; màu và số chỉ nằm trong chuỗi tên node | Đó là nguyên nhân mất màu, số: chưa đo |
| Đồ thị entity | Đồ thị Exp27 viết tay từ caption bank; ví dụ cặp 83 mang theo nhãn sai | Ảnh hưởng của đồ thị tự động chưa đo |
| Node cảnh (4 góc, 40% khối lượng) | Cố định trong code | Tác dụng lên bối cảnh bịa: chưa đo |
| Crop ngẫu nhiên | Dùng ở mọi nhánh | Không có đối chứng |
| Đổi sáng và gain RGB | Cắt giá trị như mục 3 | Tác dụng lên transfer: chưa đo (Exp30) |
| Bước sign, momentum | Pixel dao động ở cuối; Exp19 loại momentum 0,9 trên cấu hình Exp16 | Lịch giảm bước trên ERT: chưa đo |
| Trọng số local 0,3 và `λ_rel` 0,5 | Cố định | Chưa quét trên held-out |
| 3 surrogate CLIP | Chỉ dùng để tối ưu | Ảnh hưởng của đa dạng surrogate: chưa đo |
| Thước đo held-out M | Spearman với điểm judge 0,27 ([Exp27](../../exp27_ert_transfer_20261212/ANALYSIS_NEXT_vi.md)) | Không dùng M thay judge |

## 6. Giới hạn

- Các đếm theo từ không kiểm được gán thuộc tính đúng vật hay đúng vai.
- Phân loại lỗi ở 4.2 do một người đọc, không mù.
- Nhiều phép so sánh sau khi đã thấy dữ liệu, không hiệu chỉnh; dùng để đặt câu hỏi, không để kết luận nhân quả.
- ERT của Exp27 và Exp28 là hai lần chạy khác ảnh đầu ra, không gộp.
