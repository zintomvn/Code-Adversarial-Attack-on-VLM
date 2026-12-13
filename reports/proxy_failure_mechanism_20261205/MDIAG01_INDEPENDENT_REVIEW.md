# Review độc lập kết quả đầy đủ MDIAG01

Kết luận: **PASS về artifact identity, source pins, số học, parity và phạm vi**. Đây là diagnostic của ba saved endpoint Exp16 đã chọn sau khi biết outcome, không phải một method mới hoặc đánh giá population.

ZIP SHA `ccba4f6308666a72cc7b8b9a95292f9548014f248bb8438b6ad38681d39335b2` khớp; 22 ZIP members qua CRC và member SHA. Ba raw JSON local giống chính xác bytes trong archive. Raw pair0000 SHA đúng `8a0265221956a4e8543d7c4550328aef52eb3cef63ed583c4bb98dfd28a2f19d`, giải quyết hoàn toàn caveat reserialization ở smoke review.

Đã kiểm tra cả 48 finite candidates, source/input pins, pair IDs, scalar change=after−before, movement≤alpha và không có caption/judge hoặc candidate PNG. Max error: D logged 9,9341e−9; G split scalar 1,7881e−7; gradient split 1,0239e−8; clean-target formula 1,7881e−7. Ba repeat D có range0 ở cả ba pair. [Số liệu và hashes](MDIAG01_INDEPENDENT_REVIEW.json).

## Kết quả cơ chế

| Pair | cos(gD,gGO) | cos(g_image,g_text) | D-step0,25: ΔD / ΔGO | GO-step0,25: ΔD / ΔGO |
|---|---:|---:|---:|---:|
| 0000 | −0,00667 | −0,25372 | −0,021575 / +0,000971 | +0,000291 / −0,026103 |
| 0006 | +0,03084 | −0,72521 | −0,020461 / −0,000319 | −0,001108 / −0,025439 |
| 0010 | +0,00126 | −0,00688 | −0,020689 / +0,001190 | +0,000535 / −0,028643 |

D và frozen G+O có gradient gần trực giao trên ba state này. Quan trọng hơn raw angle, finite probes xác nhận tối ưu đại lượng này có thể làm đại lượng kia kém đi: ở pair0000/0010, D-step giảm D nhưng tăng GO; GO-step giảm GO nhưng tăng D. Pair0006 có thể cải thiện cả hai ở step0,25. Đây là **objective–monitor mismatch có finite evidence**, không chỉ một tương quan giữa các ảnh.

Pair0006 là control đã thành công trên ba VLM nhưng image/text gradient cosine âm mạnh nhất. Pair0010 có regression GPT nhưng cosine gần zero. Vì thế trong panel đã chọn này, raw image/text conflict không là một chỉ báo đủ cho failure. Không suy từ ba ví dụ thành “conflict luôn vô hại” hoặc một predictor population.

Tìm thấy các hướng cải thiện D và frozen GO trong neighborhood đã đo. Không thể nói mọi endpoint đã hết đường cải thiện; đồng thời không thể từ hữu hạn probes xác định optimum toàn kỳ vọng EOT, toàn cục hoặc nguyên nhân lỗi caption. Candidate không được dùng làm endpoint mới và không được chấm caption, nên chưa có bằng chứng performance intervention.

D(clean target) lần lượt 0,116974;0,113566;0,116928. Chúng khác zero vì reference là fusion image/text. Đây là reference level, không phải lower bound/ceiling của mọi ADV. Không lấy D=0 làm điều kiện target-image semantics đã phục hồi.

Không có held-out encode mới trong panel này; không gọi kết quả là direct proof transfer gap trên ba pair. Các kết quả hỗ trợ sửa cách đọc progress log và thiết kế controlled intervention, không đủ chọn loss mới chắc chắn tăng ASR/AvgSim.
