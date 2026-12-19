# Rà soát tĩnh pipeline Exp27 ERT — 17/12/2026

Mục tiêu: đối chiếu công thức và code ERT, tìm phần dư và rủi ro xung đột. Không chạy model, attack hoặc API. Đây là rà soát tĩnh và đối chiếu kết quả đã lưu, không phải kiểm chứng thực thi mới.

## Kết luận

Chưa phát hiện lỗi dấu gradient hoặc đường truyền gradient bị cắt sai trong vòng attack. ERT là Entity–Relation Transport. Tên Ensemble Representation Transfer được đề xuất trước đó trong hội thoại không đúng tên đã lưu của Exp27.

## Phát hiện

1. Global loss cộng ba surrogate, OSR lấy trung bình. Hệ số tương đối là 1/3. Với hướng OSR đơn vị và trực giao với target, tổng hai loss tương đương kéo về target xoay arctan(1/3), khoảng 18,43 độ. Nếu residual nguồn dưới epsilon thì OSR bằng zero và phép xoay không áp dụng. Orthogonality trong không gian feature không bảo đảm gradient pixel đồng thuận.
2. Relation có hai cơ chế khác nhau: chi phí vị trí trong solver và loss hướng chênh lệch feature. Code bỏ nhãn quan hệ, chuyển cạnh thành lân cận vô hướng. Đảo cạnh không đổi hai cơ chế. Không diễn giải như hiểu predicate có hướng.
3. Plan được giải từ feature và vị trí rồi detach; outer local loss gồm feature và relation-feature, không gồm trực tiếp spatial cost. Đây là cập nhật surrogate với plan cố định; không được diễn giải là gradient đầy đủ của một objective transport xuyên qua solver, hoặc bảo đảm giảm objective mỗi bước.
4. Crop chỉ chứa một phần ảnh nhưng mỗi crop vẫn phải phân bổ đầy đủ node mass của tất cả entity. Nếu layout đích vượt kích thước crop, quan hệ vị trí không thể khớp hoàn toàn. Đây là căng thẳng thiết kế, chưa phải lỗi số học được chứng minh trên run.
5. Chuẩn hóa heatmap theo từng entity làm mất độ tin cậy tuyệt đối. Entity grounding yếu vẫn nhận 0,6/E mass. Mass bảo đảm mức ghép feature, không bảo đảm vật thể xuất hiện trong caption VLM.
6. Rho=0,3 chỉ ràng buộc chuẩn L2 của gradient local trước sign. Nó không giới hạn phần trăm pixel đổi dấu hoặc bảo đảm từng loss giảm. Gradient local rất nhỏ nhưng khác zero vẫn bị khuếch đại lên ngân sách này. Không có chặn chuẩn nhỏ ngoài trường hợp bằng zero.
7. Relation loss có thêm ràng buộc so với entity loss nhưng chưa được cô lập bằng ablation. Khi entity recovery hoàn hảo thì relation-feature cũng bằng zero (với các chênh lệch không suy biến); điều này không chứng minh relation loss dư trong quá trình tối ưu.
8. Nhánh OT so với ERT thay nhiều yếu tố: node, mass, nới marginal và relation. Chênh lệch không cô lập đóng góp graph. Proxy entity/relation dùng chính surrogate và cấu trúc attack, nên là diagnostic, không phải bằng chứng đo độc lập.

## Phần dư có thể tách ở phiên bản kế tiếp

- core.py còn helper FGV2 cũ không được attack chính gọi.
- transport.py còn conflict_penalty, hằng số và đối số conflict phục vụ Exp26; Exp27 không truyền penalty.
- attack vẫn lấy gradient token G/O và tính kappa mỗi bước local chỉ để log conflict, kể cả khi tắt diagnostics.
- prepare_context luôn xây k-means dù chỉ chạy ERT; nhiều forward/pullback dành cho panel và log có thể đặt sau cờ diagnostics.
- Comment, tên Surrogate26 và PATCH_EXPONENT_CERT còn nguồn gốc Exp26, dễ gây nhầm với nhánh CERT đã bỏ.

Không sửa code lịch sử: các kết quả có fingerprint/hash gắn với phiên bản này. Cleanup nên tạo phiên bản riêng; thay thuật toán phải được ablation.

## Bằng chứng hiện có

RESULTS_vi.md: ERT hơn no-local trên held-out M (+0,00809, CI dương), chưa hơn OT rõ ràng. AvgSim ERT−OT chỉ +0,00375; ERT−no-local +0,02125 với CI chứa zero. Chưa đủ cơ sở bỏ local hoặc khẳng định relation bắt buộc. Kế hoạch novelty_ablation_20261216 đã có NO_LOCAL, OT_MATCHED, NO_OSR, SHUFFLED_GRAPH và NO_RELATION; kiểm trạng thái trước khi chạy để tránh trùng.
