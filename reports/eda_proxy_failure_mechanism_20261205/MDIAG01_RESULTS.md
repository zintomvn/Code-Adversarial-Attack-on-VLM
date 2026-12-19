# MDIAG01: kết quả đo trực tiếp quanh endpoint Exp16

Đã thực thi trên MoLab ngày 05/12/2026: smoke pair0000 lúc00:42, panel0006/0010 hoàn tất00:46:26 giờ Bangkok. Chỉ encode/backward/probe trên saved PNG; không chạy lại attack, không đổi endpoint, không sinh caption hoặc judge. Ba pair chọn sau khi biết outcome, không đại diện population. Protocol: [DIAGNOSTIC_PROTOCOL.md](DIAGNOSTIC_PROTOCOL.md).

## 1. Identity và numerical checks

- Giữ đúng ba frozen surrogate revisions và preprocessing của run Exp16; dùng cached weights trên MoLab, không tải mới.
- D tính lại so log endpoint: absolute error khoảng9,93×10⁻⁹ ở cả ba pair.
- Cùng input encode ba lần: observed D range0. Đây là numerical repeatability, không phải attack/recipient/judge run-to-run noise.
- Scalar G_image+G_text và gradient sum khớp G trong tolerance float32; clean-target fusion formula khớp measurement. Raw JSON và source pins có trong bundle.
- Các candidate feasible, giữ valid-image box và epsilon16. Không lưu candidate PNG hoặc chọn ảnh để chấm. Saved main images không thay đổi.

## 2. Tách geometry image/text

| Pair | D ADV endpoint | D clean target với cùng fusion | ADV–target image cosine | ADV–target text cosine | Clean target–target text cosine | Điểm Qwen / InternVL / GPT đã lưu |
|---|---:|---:|---:|---:|---:|---|
| 0000 | 0,175865 | 0,116974 | 0,882231 | 0,353400 | 0,296755 | 0,4 /0,8 /0,5 |
| 0006 | 0,171071 | 0,113566 | 0,890600 | 0,362893 | 0,316617 | 0,9 /0,9 /0,7 |
| 0010 | 0,191234 | 0,116928 | 0,873545 | 0,335457 | 0,297012 | 0,6 /0,6 /0,4 |

Các cosine là mean ba surrogate trên full image. Score không đo lại. Clean-target D khác0 đúng công thức fusion; nó không phải lower bound/ceiling cho mọi ADV. D=0 không phải điều kiện cần cho đúng semantic target.

ADV gần caption LLaVA hơn chính ảnh target sạch trên cả ba pair, trong khi image-target cosine còn dưới1. Đây là một đặc điểm geometry của mục tiêu fusion, không tự chứng minh text overfitting gây hại. Cần can thiệp riêng có native evaluation để gán causality; không lấy bảng này làm lý do tự tăng image weight hoặc cắt text.

## 3. Monitor D và frozen training panel gần như đi theo hai hướng khác

| Pair | cos(gD, gG+O) | cos(gG_image, gG_text) | cos(gG,gO) |
|---|---:|---:|---:|
| 0000 | −0,00667 | −0,25372 | −0,45536 |
| 0006 | +0,03084 | **−0,72521** | −0,30345 |
| 0010 | +0,00126 | −0,00688 | −0,59389 |

Đây là gradients pixel tại cùng saved endpoint. G/O dùng row300 crop/photo/target crop/weights được giữ cố định; D dùng full image và full-target fused reference. Vì vậy khác hướng có thể đến từ spatial support, photometric transformations, OSRT, model weighting và fusion; phép đo này không cô lập từng nguyên nhân đó. Không gọi đây là lỗi implementation: loss và monitor được định nghĩa khác nhau từ đầu.

Control0006 thành công cả ba VLM lại có image–text gradient conflict mạnh hơn hai mẫu có failure. Do đó raw conflict không phải điều kiện đủ để gán failure trong panel này. N3 post-hoc không chứng minh conflict vô hại nói chung hoặc không có tác động theo thời gian.

## 4. Finite step0,25 pixel: trade-off được đo thật

Giảm loss là số âm. Mỗi candidate xuất phát từ cùng endpoint; sign direction đi qua đúng projection Exp16. Đây không phải ảnh benchmark mới.

| Pair | Hướng candidate | ΔD full | Δ(G+O) trên frozen panel |
|---|---|---:|---:|
| 0000 | −sign(gD) | **−0,021575** | +0,000971 |
| 0000 | −sign(gG+O) | +0,000291 | **−0,026103** |
| 0006 | −sign(gD) | **−0,020461** | −0,000319 |
| 0006 | −sign(gG+O) | −0,001108 | **−0,025439** |
| 0010 | −sign(gD) | **−0,020689** | +0,001190 |
| 0010 | −sign(gG+O) | +0,000535 | **−0,028643** |

Ở hai hard cases0000/0010, làm monitor D tốt hơn có thể làm frozen loss kém hơn; làm frozen loss tốt hơn có thể làm D kém hơn. Đây là bằng chứng finite về objective-monitor mismatch tại hai endpoint, không chỉ từ raw gradient cosine.

Trong16 candidates mỗi pair (8 gradient-directed và8 random), tất cả finite. Một số bước0,5/1/2 cũng cải thiện một objective, nhưng không chọn radius theo judge và không gọi radius tốt nhất là method mới. Raw chi tiết: [0000](mdiag01_results/0000.json), [0006](mdiag01_results/0006.json), [0010](mdiag01_results/0010.json).

## 5. Những giả thuyết được làm rõ

**Sai cách tính D:** không có bằng chứng numerical bug trên panel; D reproduced đến10⁻⁸. Nếu thấy loss giảm còn D tăng, trước hết xét hai định nghĩa objective/view khác nhau, không mặc định logging sai.

**Optimizer đứng ở một endpoint không còn bước cải thiện:** không đúng trong neighborhood đã thử của cả ba mẫu. Có feasible0,25pixel steps giảm fixed D hoặc frozen G+O rõ hơn numerical repeatability. Điều này không loại trừ một local minimum ở radius nhỏ hơn, không đánh giá optimum của toàn EOT distribution và không chứng minh tiếp tục300 bước sẽ tăng caption score.

**Image–text conflict gây failure:** conflict hiện diện nhưng không phân biệt success/hard trong ba mẫu. Không có intervention native để kết luận nguyên nhân. Các gradient tách đúng fusion normalization nên không thể đổ lỗi cho việc quên normalization trong phép đo này.

**Surrogate cosine cao nhưng semantic chưa đủ:** pair0000 đã có image-target cosine0,882 nhưng Qwen vẫn mô tả sai action/object; pair0010 đạt0,874 nhưng GPT vẫn mất lakeside/shore context. Điều này đặt giới hạn thực nghiệm cho việc dùng một scalar global feature làm chứng nhận caption đúng. Nó chưa chứng minh tất cả lỗi là do representation, thay vì recipient/readout hoặc reference variation.

**Noise:** deterministic encode lặp đúng và parity tốt không hỗ trợ numerical noise là nguyên nhân ở panel. Chưa có repeated caption/judge nên evaluation noise còn chưa định lượng. Không dùng repeat range0 để tuyên bố mọi loại noise bằng0.

## 6. Phạm vi quyết định

Bằng chứng mới đủ để không ưu tiên rerun toàn benchmark/600steps chỉ vì thấy curve chậm hoặc cosine chưa đạt1. Hướng tiếp theo cần cô lập yếu tố view/monitor và đo transfer, thay vì tự thêm local/whitening/gradient solver từ một correlation. Diagnostic này không đề xuất winner hay chứng minh nguyên nhân duy nhất của caption failure.

Ngân sách: smoke internal13,14s + remaining worker18,32s, khoảng36s gồm startup theo wrapper; shared wall gồm review pause khoảng249s, dưới cap20phút. Không có API caption/judge cost mới. GPU không còn owned jobs sau khi hoàn tất.

Archive local: `C:/Users/Mario/Documents/ResearchReports/mdiag01_endpoint_20261205/mdiag01_complete.zip`,945.293byte, SHA256 `ccba4f6308666a72cc7b8b9a95292f9548014f248bb8438b6ad38681d39335b2`. Deployer xác minh CRC/SHA22members và persistent-cache readback; không chứa model weights. [Independent review](MDIAG01_INDEPENDENT_REVIEW.json) đã PASS: byte SHA của ba raw JSON khớp archive, đủ48candidates finite, identity/parity/bounds và phép tính before/after đã được đối chiếu. Caveat JSON reserialization của smoke đã được giải quyết bằng raw bytes, không rerun.
