# Những điểm phải khóa trước khi triển khai CCEM

Đây là bổ sung kỹ thuật cho [thiết kế](DESIGN_vi.md), chưa phải protocol cho phép tự chạy production. Không có số đo mới.

## 1. Visibility rule cụ thể, nhưng không giả làm chứng minh semantic

Đặt E_mk(x)=F_mk,b0(x). Một rule có thể kiểm chứng là:

```text
q_mkv = valid_k
        * I[E_mk(clean target crop) >= a_mk]
        * I[abs(E_mk(photo_v(clean target crop))
                - E_mk(clean target crop)) <= u_mk]
```

valid_k là audit nội dung độc lập của positive/confuser, không phải ADV confidence. Các ngưỡng a, u và b0 phải fit trên calibration rồi kiểm tra validation độc lập. Rule chỉ chứng nhận độ ổn định của phép đo; nó không chứng minh một concept tồn tại. Cần occlusion grounding và các clean crop không có concept để đo false positives. Nếu patch signal không có tính phân biệt, không triển khai local loss.

Trước run phải khóa: cách tạo query, rule kiểm tra negative, thresholds, tau, Huber eta, lambda và cadence đo. Không chọn sau khi thấy judge score của benchmark. Tối đa ba concept là cấu hình prototype, không phải con số tối ưu đã được chứng minh.

## 2. Chi phí cần tính đúng

Loop hiện tại có12vision forwards/encoder/bước: năm full-photo controller, năm ADV crop, một clean target crop và một full-image monitor. Teacher photo-matched thêm năm target forwards không gradient, thành17forwards/encoder/bước nếu không có cache hợp lệ. Ba encoder tương ứng36→51vision forwards/bước.

Local backward đi trên graph ADV đã có, nhưng vẫn tăng backward compute và memory. Cùng năm gradient views không đồng nghĩa cùng ngân sách tính toán. Phải đo walltime, peak memory và số forward/backward thực; báo cả equal-step và equal-compute control. Nếu local loss dùng fixed teacher clean thay vì matched photo thì chi phí khác, cần ghi theo arm.

## 3. Giới hạn của signature

F(b)=mean sigmoid((r−b)/tau) là smooth survival profile, không phải CDF theo chiều thông thường. Lưới hữu hạn chỉ là signature, không xác định duy nhất distribution. Hai tập patch khác nhau có thể cùng signature. Marginal profiles không giữ co-occurrence hay quan hệ không gian; không claim đã giải quyết left/right, holding hoặc shape.

Histogram và differentiable distribution losses đã có prior art: [Histogram Loss](https://arxiv.org/abs/1611.00822), [Hue-Net](https://arxiv.org/abs/1912.06044). Contribution candidate là một cơ chế local evidence có teacher/crop validity trong attack cụ thể, không phải phát minh histogram loss.

Không cần tính transport plan hoặc Sinkhorn cũng không đủ để gọi descriptor hoàn toàn không liên quan OT: trong một chiều, tích phân chênh lệch tuyệt đối giữa hai CDF bằng Wasserstein-1. Finite-grid Huber discrepancy ở đây không đúng bằng công thức đó, nhưng vẫn thuộc nhóm distribution discrepancies đã biết. Novelty candidate phải dựa vào observable và clean-reference eligibility đã kiểm chứng, không dựa vào việc bỏ tên OT.

## 4. Dynamic gradient budget là ablation riêng

Norm budget chỉ giới hạn độ lớn của local gradient trước sign. Nó không giới hạn phần trăm pixel đổi dấu sau sign hoặc projection, không bảo đảm finite G/O giảm và không phải novelty. Nếu cần dùng, log cùng lúc norm ratio, sign-change fraction, actual projected movement và same-view finite probes. Fixed-lambda arm phải tồn tại để tách local descriptor khỏi controller.
