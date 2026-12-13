# Exp22 — independent CPU/source review

Ngày 04-12-2026. Reviewer: fusion_geometry_research. Không chạy pretrained model hoặc tải weights local.

## Trạng thái ban đầu

Đã kiểm tra `local_ops.py` so với [protocol](RUN_PROTOCOL.md): projected patch Euclidean squared loss và centered-profile squared loss, cùng detached teacher/W/mask, q không normalize lại, lambda cố định. Công thức reduction đúng scope đã khóa: Euclidean `.5 sum_d`; profile `.5 mean_K`; weighted mean patch; local scalar mean model/view sẽ được kiểm tra ở runner.

Empty mask tạo local loss zero có graph và gradient zero; không tự chuyển thành loss khác. Prototype K=10 từ full target, cosine K-means deterministic seed 2023. Correspondence chỉ dựa clean-source; top50%-margin theo median hiện tại, ties có thể tăng active fraction. Đây là engineering heuristic, không semantic certification hay independent calibration.

Đã chỉ ra với agent implementation hai metadata cần chỉnh trước freeze: counts cần tính lại theo center cuối; teacher cần trace và maximum eigenvalue của `E^T E/K`. Không yêu cầu đổi metric.

**Chưa kết luận runner/orchestration/evaluation PASS ở trạng thái này.** File `attack.py` được thấy lúc kiểm tra vẫn là bản copied E1 đang được implementation agent thay thế. Bản review cuối phải ghim source/bundle SHA, kết quả synthetic CPU tests và MoLab GPU smoke riêng. CPU source review không chứng minh mô hình chạy đúng hoặc tăng ASR.

## Giới hạn diễn giải đã khóa

`trace(M)=1−||mean(T)||²≤1`, `L_profile≤trace(M) L_Euclidean`. Hai coefficient cùng lambda=1 không tạo gradient-strength-matched experiment. Materiality gate không đạt chỉ nói cấu hình này chưa đổi update đủ, không bác bỏ mọi centered metric. Không trace-normalize hoặc tự tăng lambda để qua gate sau khi xem dữ liệu.

Center prototype không tự loại hướng mean. Uniform W không tạo teacher signature zero nói chung. Rank prototype tối đa K−1 không phải population vision anisotropy. Không thêm local text, confuser, current-ADV assignment, whitening hoặc thay G/O trong hai arm chính.

## Review runner lần đầu và kiểm tra arithmetic

Đã đọc bản runner Exp22 được cập nhật: G/O giữ target crop độc lập, source fusion, detached weights từ full-photo/crop reward, beta1 và sign/delta-only projection. Local clean source dùng đúng photo/crop box của adv; teacher full-target K10 được detach; target 5-view chỉ diagnostic. Local term mean qua ba model và năm views đúng protocol.

Đã chạy 7 independent synthetic checks, tất cả PASS: PSD metric equivalence; gradient equivalence; empty-mask loss/gradient; teacher/mask detach; trace upper bound; trace identity; deterministic K-means. Tất cả dùng tensor ngẫu nhiên, không pretrained encoder. Một ví dụ uniform teacher signature có norm 0,189645, xác nhận không mặc định zero.

Implementation test suite lúc kiểm tra đầu có 4/5 PASS, 1 ERROR do test fixture dùng p float64 nhưng `attack.unit` ép T/s sang float32. Đã báo implementation agent sửa fixture; đây không phải bằng chứng production có dtype lỗi. Test arithmetic runner D/Z đã khớp exact Exp1 về G/O, gradient cosine/norm, fixed distance, bounds, view metadata và PNG byte identity trên 3 bước. Hai local arms chạy finite bằng arithmetic encoder.

Finite probes trong bản được đọc dùng step1 fixed panel cho mọi lần probe. Đây là fixed-panel convergence diagnostic; sau step1, nó không phải phép đo finite change của objective trên current sampled view. Không dùng nhãn finite probe để diễn giải như current-view causal attribution.

Chưa release production trong review này: cần sửa test fixture, kiểm tra checkpoint giữa pair, gate source/trace binding và MoLab smoke thực tế. Các bước đó thuộc bản review cuối; source còn đang được implementation agent cập nhật.

## Review sau checkpoint: PASS cho bước MoLab smoke

Đã chạy lại suite trên source cập nhật: **6/6 synthetic CPU tests PASS**. Dtype fixture được sửa. Test mới xác nhận resume giữa pair và cắt phần trace chưa được commit tạo lại đúng kết quả uninterrupted run. Đây vẫn là arithmetic encoder không weights; không gọi là GPU smoke.

Đã đọc checkpoint implementation: lưu delta, histories, fixed panel, distance, elapsed và SHA trace; load `weights_only=True`; kiểm tra fingerprint/arm/pair, shape, finite/budget, step range và prefix SHA; chỉ giữ prefix đến checkpoint đã commit. Crop/photo được lấy từ RNG theo pair/step, nên không cần lấy lại RNG encoder stochastic. Teacher được tính lại deterministic. Checkpoint mỗi 10 bước và cuối pair, atomic replace. Không thấy thay đổi đường update G/O từ việc thêm checkpoint.

Sparse probes hiện có **cả current panel lẫn fixed step1 panel**, giải quyết giới hạn attribution ở review trước. Metadata có teacher tensor SHA, assignment q/mask SHA và trace/maximum eigenvalue metric; cluster counts đã được tính lại theo center cuối.

Kết luận source khoa học: có thể chuyển sang MoLab smoke theo protocol. Production 300 bước còn phụ thuộc GPU evidence thực tế và release gate gắn source/trace hash; CPU review không tự cấp bằng chứng materiality. Ở bản source được đọc, runner kiểm tra gate allowed flag/arm nhưng orchestration vẫn phải bảo đảm hash binding trước long run.

## Gate và orchestration đã được kiểm tra bổ sung

`release_gate.py` hiện kiểm tra code/input/bank pins và protocol fingerprint, receipt/trace/image/checkpoint identity cùng SHA, teacher tensor equality giữa các arm, q/mask equality A2/C, D/Z baseline-update PNG parity, finite/ROI/budget và prototype/correspondence degeneracy. Materiality được quyết định độc lập theo từng arm; shared numeric/parity/identity error fail-closed toàn bộ. Arm inactive không được tự tăng lambda.

Orchestration đã thêm chờ review độc lập actual pilot tối đa 30 phút trước production. Payload internal release phải có approved=true, SHA gate, SHA code manifest và đúng allowed configs. Đây là review nội bộ của bằng chứng thực tế, không phải yêu cầu người dùng cấp quyền lần nữa. Trước khi có actual artifact, tài liệu này chỉ xác nhận source contract.

Đã phát hiện builder xuất format manifest khác orchestration; báo implementation/deployment agent thống nhất `BUNDLE_SHA256.json` mapping path→digest trước freeze. GPU smoke chỉ được triển khai sau khi bundle manifest/CRC/member SHA đã xác minh. Không thay đổi thuật toán để giải quyết vấn đề đóng gói này.
