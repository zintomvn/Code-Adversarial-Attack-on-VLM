# MDIAG01: endpoint geometry và finite-neighborhood diagnostic

Mục tiêu: phân biệt proxy mismatch/transfer gap với dấu hiệu tối ưu chưa dừng trong Exp16; không tạo attack method mới hoặc chọn endpoint theo judge. Mục tiêu nghiên cứu dài hạn vẫn là cải thiện đồng thời AvgSim/ASR; diagnostic không đo hiệu quả method mới.

Trạng thái: protocol khóa trước kết quả diagnostic mới. Chỉ thực hiện model-backed execution trong MoLab. Không sửa source/config/ảnh endpoint đã báo cáo. Không chạy lại toàn benchmark; tìm raw Exp1 có sẵn trước.

## Panel và exposure

Ba pair 0000, 0006, 0010: hard Qwen, control thành công cả ba, và regression GPT ở Exp16. Đây là selection sau khi biết outcome, chỉ dùng tìm cơ chế, không đại diện population và không xác nhận efficacy. Không dùng reference caption VLM hoặc judge score trong bất kỳ gradient/candidate selection nào. Chỉ dùng independent LLaVA singleton bank của run gốc.

## Inputs và identity

Exp16 source/target224, ADV PNG bước300, receipt, last trajectory row và code source pins. Input ZIP SHA `3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90`; caption bank SHA `37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e`. Endpoint/source/target RGB phải khớp receipt và source manifest. Model/checkpoint pins phải đúng ba surrogate đã dùng; cache-first, weights không được ra local.

E16 cập nhật alpha1, delta/source nguyên pixel, chiếu đồng thời vào valid-image box và epsilon16: saved ADV có thể tái dựng visible delta bằng ADV−source. Kiểm tra integer pixels, bounds và artifact identity. Nếu chưa chứng minh được tương đương latent delta thì chỉ gọi diagnostic trên saved PNG, không gọi continuation chính xác. Không dùng giả định đó cho E1 vì E1 có thể có hidden out-of-range delta.

## Phép đo bắt buộc

1. Đo full-image fixed D và image-only/text-only source/target cosine trên đúng từng surrogate, rồi mean. So D với logged endpoint; lặp cùng encode ba lần để đo numerical repeatability, không coi đây là run-to-run variation.
   Đo thêm D(clean source) và D(clean target) với cùng q. Với rho=i_target·c_target, kiểm tra i_target·q=(0,6+0,4rho)/sqrt(0,52+0,48rho). D(clean target) thường không bằng0 do q chứa text; không dùng D=0 làm chuẩn target-image recovery. Đây chỉ là scalar reference diagnostic, không thêm objective.
2. Khóa một panel đúng crop/photo/target crop/weights của row300. Encode clean source/target, singleton text và source fusion theo code gốc. Đo G/O ở saved endpoint. Không so scalar này với logged pre-update losses như thể cùng trạng thái.
3. Tách G thành image/text đúng đại số: q=(0.6i+0.4t)/z, z cố định; G_image=−sum w(0.6/z)a·i, G_text=−sum w(0.4/z)a·t. Xác nhận scalar/gradient sum khớp G trong tolerance đã log. Không thay OSRT/controller hoặc coi đây là pipeline image-only.
4. Gradient trên cùng delta: gD, gG_image, gG_text, gO, gG+O. Lưu norm, pairwise cosines và projected actual directional dot. Chỉ finite loss probes mới được diễn giải là đo loss thay đổi.
5. Cho mỗi hướng giảm D hoặc giảm G+O, probe step size 0.25/0.5/1/2 pixel, cùng E16 projection. Đo cả D và frozen-panel G/O trước/sau. Thêm 8 random-sign directions tại radius0.5, seed20261205, độc lập judge; chỉ để kiểm tra neighborhood, không chọn artifact mới.

Không cập nhật ảnh chính, không ghi đè ADV, không dùng candidate làm warm start. Không có caption/judge mới hoặc hyperparameter sweep. Các candidate là measurement-only và không cần giữ PNG.

## Diễn giải đã khóa

- Một candidate làm fixed-panel loss hoặc D giảm vượt numerical repeatability chứng minh còn hướng cải thiện trong neighborhood đã đo; không chứng minh caption tăng hoặc là nguyên nhân thất bại.
- Không có candidate tốt hơn chỉ là không tìm thấy trong hữu hạn hướng/radius; không chứng minh local minimum, epsilon infeasibility hoặc optimum toàn cục.
- D tăng/giảm và G+O tăng/giảm khác nhau là objective-monitor mismatch; G/O ở panel cố định không phải toàn kỳ vọng EOT 300 bước.
- Gradient image/text âm không tự chứng minh harmful conflict; phải kiểm tra finite G/O/D và không suy effect caption khi không có intervention benchmark.
- Không thêm whitening, đổi fusion, đổi crop, momentum hoặc loss mới trong diagnostic.

## Budget và checks

Tối đa 20 GPU-phút cho panel3 trên surrogate đã ghim, không chạy model-backed CPU local. CPU chỉ kiểm tra công thức, detach, projection/identity và output schema. Smoke một pair trước; nếu identity/parity/finite thất bại thì dừng với lỗi, không chạy dài để cứu kết quả. Sau parity đạt chạy đủ panel3, report cả kết quả null.

Held-out encoder nếu có sẵn và revision xác nhận có thể đo endpoint riêng, không gradient, không dùng chọn candidate. Nếu không có thì report chưa đo, không tải model mới chỉ để mở rộng panel này. Chưa có held-out measurement thì không gọi diagnostic chứng minh transfer gap trên riêng panel3.
