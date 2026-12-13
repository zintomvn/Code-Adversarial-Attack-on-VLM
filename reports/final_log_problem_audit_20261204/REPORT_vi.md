# Problem audit từ toàn bộ log hợp lệ còn lưu

Ngày 04/12/2026. Mục tiêu: xác định điểm yếu có bằng chứng để cải thiện đồng thời ASR và AvgSim. Đây là phân tích artifact đã lưu; không chạy lại attack, encode hoặc judge.

## 1. Phạm vi quét và cách hiểu “thành công”

Giữ baseline, Exp1/2/3/4.1/11/12/12C/15/16/18. “Experiment thành công” ở đây nghĩa là run hợp lệ đã hoàn tất, không có nghĩa mọi sample đều đánh lừa VLM. Giữ yêu cầu loại Exp13/14 chạy 600 bước, các run lỗi Exp4/5/6, Exp7 sai geometry và pilot n2.

Đã quét lại toàn bộ raw trajectory còn lưu của 7 nhánh 300 bước: **42.000 dòng,140 pair-runs**. Exp11/12/12C có 18.000 dòng; Exp15/16/18 có 18.000 dòng; Exp4.1 có 6.000 dòng. Nguồn baseline/Exp1/Exp2/Exp3 chỉ còn endpoint, compact hoặc snapshot tại local. Không gọi các bản compact là full raw, không đếm những dòng đã mất như đã quét.

Các script kiểm tra SHA, thứ tự bước, giá trị hữu hạn và cấu hình; báo cáo nhóm ghi rõ phạm vi từng phép kiểm tra. Một số cosine là null khi norm bằng 0; không đổi null thành 0 hoặc coi đó là NaN. Không quét run 600 bước để suy ra kết luận ở đây.

Ngoài trajectory, đã tổng hợp **660 điểm** từ 11 nhánh×20 cặp×3 VLM trong [failure_matrix.csv](failure_matrix.csv), với nguồn metrics và SHA tại [failure_matrix.json](failure_matrix.json). Có49 lượt score<0,5;33 lượt trên mỗi cặp là quan sát lặp giữa 11 phương pháp và 3 VLM, không phải 33 ảnh độc lập. Exp2 có caveat về baseline cache lịch sử; không gộp các cache baseline khác nhau thành cùng một realization.

Nguồn kiểm tra trực tiếp: [nhóm cũ](FINDINGS_early.md), [Exp11/12/12C](FINDINGS_e11_e12.md), [Exp15/16/18](FINDINGS_e15_e18.md). Bảng mẫu, curve và caption đầy đủ nằm trong [11 report riêng](../per_experiment_diagnostics_20261204/README.md).

## 2. Problem lớn nhất: mục tiêu surrogate chưa phân biệt đủ lỗi caption

Kiểm tra provenance bổ sung: nhóm cũ có 246 đường dẫn artifact trong phạm vi, gồm 132 JSON, 32 JSONL, 80 PNG và 2 log runtime. Có 24 bản sao nội dung, được ghi riêng và không tính thành quan sát mới. Exp4.1 có 6.000 khóa pair/step duy nhất. Exp11/12/12C khớp 78 lượt SHA; Exp15/16/18 khớp 60 trajectory SHA. Các mẫu số này khác nhau, không cộng thành số ảnh độc lập. Exp2 có 14/60 điểm baseline lịch sử khác cache cố định, mean 0,726667 thay vì 0,7300.

**Bằng chứng mạnh nhất không phải một correlation đơn lẻ, mà là nhiều phản ví dụ cùng hướng:**

- Exp18 có fixed distance cuối0,18362, tốt hơn Exp16 khoảng 0,18734; AvgSim lại0,7050 so với 0,7433.
- Exp15 tăng tốc độ giảm proxy và spatial support nhưng AvgSim0,7217/ASR55 trên 60, thấp hơn Exp1 với 0,7383/59 trên 60.
- Exp12 có 2 pair bị ít nhất một VLM trượt: mean D300≈0,18151, tốt hơn 18 pair đạt3/3 vớiD≈0,19825. Image-target cosine của nhóm thất bại≈0,906 cũng cao hơn nhóm thành công≈0,883. Nhóm nhỏ chỉ là phản ví dụ, không là population test.

**Điều đã xác định:** D hoặc image cosine cao không đủ để đảm bảo object/action/relation đúng trong caption. **Điều chưa xác định:** nguyên nhân là anisotropy, attention, patch grounding hay geometry nào. Các scalar log không chứa vector/covariance để trả lời.

Hệ quả cho tối ưu: dừng dùng “D giảm hơn” làm tiêu chí chính chọn loss mới. Cần một diagnostic phân biệt target với mô tả gần nhưng sai chi tiết trên calibration độc lập; chỉ sau đó mới thử auxiliary loss. Không dùng caption/reference của VLM benchmark để chọn gradient hoặc negative.

## 3. Failure tập trung ở một số semantic pattern

| Pair | Số lượt thất bại /33 | Nội dung cần kiểm tra |
|---|---:|---|
|0000|15|Vật chó cắn và tương tác với người: red toy/toothbrush, tư thế/hành động|
|0007|13|Toàn cảnh phố, ban công, tháp đồng hồ bị rút thành facade/mural/sign|
|0009|5|Số lượng chó, toy, snow và bối cảnh|
|0011|3|Train, rocky gorge/tunnel và quan hệ không gian|
|0016|3|Loại quả, số giỏ và bối cảnh|
|0019|3|Giant scissors và hành động holding|

Hai pair0000/0007 chiếm28/49 lượt thất bại, khoảng 57,1%, trong bảng mô tả này. Việc tập trung không cho phép tune riêng hai ảnh rồi báo đó là gain tổng quát. Nó giúp chọn loại diagnostic cần xây dựng: object subtype, action binding và scene context.

Caption tham chiếu là câu của mỗi VLM trên clean target, không phải ground-truth annotation đầy đủ. Một số bất đồng còn xuất phát từ bank attack: ở Exp3,4/5caption bank của pair0000 nhắc toothbrush, trong khi nhiều benchmark reference nhắc red toy. Singleton của G cũng có bất đồng này; không quy riêng cho centroid T. Cần kiểm tra độ đúng và tính nhất quán của bank độc lập trước khi tăng trọng số text.

## 4. Thêm hoặc giảm text attraction chưa sửa được lỗi

Exp3 thêm centroid loss đạtAvgSim0,6817/ASR54 trên 60. Exp12 calibrated text đạt0,7200/57 trên 60; Exp12C image-attraction control đạt0,6967/56 trên 60. Cả ba thấp hơn Exp1.

G/O của Exp3 dùng ADV crop với singleton fusion; T dùng toàn ảnh với centroid nămcaption; fixed D lại đo full-frame fusion cố định. Cùng tên “semantic alignment” không có nghĩa chúng cùng reference hoặc cùng gradient direction. Regret của Exp3 lớn không đủ để chứng minh riêngT gây ra, vì raw curve đầy đủ không còn ởlocal.

Exp12 đã đổi cập nhật đủ lớn trong pilot nhưng không có lợi ích endpoint. Clean-target text cosine không phải semantic upper bound để mặc định tắt nhánh text khi đạt mức đó. Exp12C chỉ bỏ text attraction trongG; OSRT/controller vẫn dùng fusion, nên không gọi đây là pipeline hoàn toàn image-only.

Ưu tiên: giữ G/O của Exp1 làm control. Khi nghiên cứu loss, trước hết kiểm tra parity của công thức fusion tách thành image/text term; giữ nguyên normalizerc=||0,6v+0,4t|| và reduction. Tách công thức nhưng giữ hệ số đúng chỉ là phép viết lại, không phải cải tiến.

## 5. Spatial coverage và augmentation là cơ chế thật, không phải nghiệm tối ưu

Exp15 có union crop100% mỗi bước; gradient nonzero và visible update tăng rõ ở biên/góc. Tuy vậy caption kém Exp1. Vì thế giả thuyết “pixel biên chưa được cập nhật là nguyên nhân chính” chưa được xác nhận.

Exp18 giảm clipping và tăng agreement giữa gradient các view nhưng vẫn giảm AvgSim. Vì thế không thể tiếp tục coi “augmentation mạnh làm mất semantic” là lời giải thích đủ cho mọi thất bại. Tác dụng của augmentation lên transfer cần ablation endpoint, không chỉ clean-view cosine.

Exp4.1 giảm điểm xuống0,6283/51 trên 60. Nhưng brightness và resolution được gắn theo cùng index; ADV bị down/up resolution còn target không nhận biến đổi tương ứng. Dữ liệu không tách được blur/information loss, brightness–resolution coupling và mismatch target/ADV. Không suy rằng mọi multi-resolution đều thất bại.

Ưu tiên: không ghépExp15/18 vào base mặc định. Nếu nghiên cứu view mới, tách một yếu tố mỗi lần, giữ đủ crop và so cùng compute. Không bỏ ADV crop hoặc đưa resolution thấp trở lại mà không có diagnostic.

## 6. Gradient conflict thường xuyên nhưng bước thực sự có hại ít hơn

QuétExp11/12/12C thấy raw G/O cosine âm lần lượt45,42%/50,78%/56,82%. Tuy nhiên Exp11 có 2622 bước raw conflict mà bước thực vẫn là descent bậc nhất cho cảG vàO. Các probe sparse ở Exp12/C cũng có phản ví dụ tương tự.

Exp11: actual first-order harm103/6000 bước; finite probes G tăng 0/100, O tăng 2/100. Exp12/C chỉ lưu applied dots ở 100 bước mỗi arm: harm1/100 và 0/100, không ngoại suy thành tỷ lệ của 6000 bước. Exp15/16/18 có applied dots đầy đủ:84/91/132 trên 6000 bước.

Harm ở đây dùng cosine(gradient component, actual projected step)>1e−6 khi norm khác0. Đây là dự báo bậc nhất, không đồng nghĩa finite loss tăng. BỏO trong shadow vẫn đổi khoảng 12–16%actual update ởcác run mới; O không vô tác dụng, nhưng mức can thiệp không chứng minh hiệu quả caption.

Ưu tiên: chưa chọn PCGrad/QP như fix chính. Cần log gradient temporal cosine thực sự, finite probe cùng crop/photo/reference/detached weights và ảnh hưởng lên caption ởmatched ablation. Norm ổn định không thay thế temporal direction; norm view lớn không thay thế LOO-update influence.

## 7. Miền pixel có mismatch, nhưng saturation không khóa toàn ảnh

Exp1-like update chỉ chặn delta trong±16; source+delta có thể ngoài[0,255]. Photo được áp trước clamp, nên latent vượt255 có thể trở về miền hợp lệ ởview tối, dù ảnh lưu bịclip. Exp16 sửa miền khả thi và hidden out-of-range bằng 0 đúng thiết kế.

Kết quảExp16: AvgSim0,7433 so baseline0,7300, ASR cùng 56/60. So Exp1 chỉ tăng AvgSim0,005 nhưng mất3 lượt ASR. Gain so baseline tập trung ở InternVL; GPT-5 giảm. Đây là candidate projection hợp lý, chưa phải fix semantic đồng đều.

Không đồng nhất epsilon-bound occupancy, valid-image blocking, photo saturation, delta movement và PNG magnitude. Pixel chạm biên vẫn đi inward được. VớiExp16, outward blocking tính cả valid-image box và epsilon; không gọi đó là toàn bộ gradient chết doepsilon. Không có bằng chứng ảnh adversarial toàn bộ đã không cập nhật được nữa.

## 8. Convergence chậm, nhiễu loss và lỗi số học là ba vấn đề khác nhau

Exp11 alpha0,5×300 tối ưu chậm hơn Exp1 alpha1×300; t90 quan sát trung bình≈140,65 so Exp12≈84,9, Exp15≈74,5. Các t90 này tính theo bestD quan sát của từng run, không phải cùng optimum, không dùng để xếp hạng chất lượng.

G/O thay crop, reference và detached weights nên objective không dừng. Raw loss âm hoặc tăng cục bộ không tự chứng minh lỗi. Các quét raw mới không thấy NaN/Inf hay vi phạm cấu hình trong phạm vi kiểm tra. Không có stationarity test để kết luận local minimum.

Cần so cùng sample và cùng endpoint, không dùng regret nhỏ hơn làm bằng chứng caption tốt hơn. Các report riêng đã ghi loss G/O, fixed D, late std/slope, per-model outcome và caption để kiểm tra vấn đề này.

## 9. Thứ tự ưu tiên cải tiến

|Ưu tiên|Công việc|Bằng chứng xuất phát|Điều kiện để tiếp tục|
|---|---|---|---|
|1|Audit chất lượng bank và lỗi object/action/context|49 failures tập trung, bank/reference bất đồng|Calibration độc lập và rule chọn caption không dùng benchmark judge|
|2|Đo khả năng phân biệt target với mô tả gần nhưng sai|Proxy tốt vẫn fail, Exp12 failure image cosine cao|Clean target phải phân biệt được alternatives; nếu không, bác bỏ metric/loss|
|3|Giữ Exp1 và Exp16 làm hai control, cô lập auxiliary loss|Exp1 ASR cao; Exp16 mean cao nhưng regressions|Lambda = 0 parity; không ghép đổi view,projection,embedding cùng lúc|
|4|Audit raw/pre-projection/projected embeddings|Chưa có covariance hoặc gradient temporal vectors|Đủ calibration độc lập; không fit inverse covariance trên 20 ảnh|
|5|Chỉ sửa view/gradient khi có actual-step/finite-probe premise|Conflict/coverage/agreement không đủ dự báo transfer|Matched ablation cùng compute và endpoint, theo dõi model regressions|

Một hướng loss có thể kiểm tra là giữ attraction/OSRT gốc và thêm relative margin với alternatives đã kiểm chứng. Đây là hypothesis, không phải kết luận đã có hiệu quả. Nếu clean surrogate không phân biệt đúng alternatives hoặc chỉ làm proxy tăng mà ASR giảm, không triển khai thêm độ phức tạp.

## 10. Tiêu chí đánh giá để tránh lặp lại sai lầm

Primary: AvgSim và ASR≥0,5 cùng tốt hơn control. Báo ASR≥0,3/0,7 như sensitivity analysis, không đổi threshold sau kết quả. Báo từng VLM, paired bootstrap theo image ID và mọi regression. Mean tăng nhờ một VLM không đồng nghĩa transfer tốt hơn nói chung. N20 đã được dùng nhiều lần nên cần xác nhận trên pairs/seed chưa dùng phát triển.

Không dùng held-out encoders hoặc VLM/judge benchmark để tối ưu loss hoặc chọn checkpoint. Không chạy lại baseline/cache đã có. Mọi model-backed diagnostic vẫn phải ở MoLab. Các đề xuất ở đây là kế hoạch, không phải run mới hay bảo đảm sẽ vượt baseline.
