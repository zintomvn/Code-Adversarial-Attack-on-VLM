# Exp28 — blocker sau smoke thực tế

**Trạng thái: FAIL cho phép chạy production đầy đủ.** Receipt `exp28_verifier_recheck_20261213.json` và PASS v2 không còn đủ để cho phép chạy head-to-head; cần sửa gate, build lại và kiểm tra lại hash trước production. Không sửa code runtime trong lượt audit này.

Executor báo trên MoLab: tất cả checkpoint đã cache, 100 ảnh MPC import hợp lệ, ERT smoke PASS nhưng PRAF smoke FAIL. Supervisor vẫn khởi chạy ba worker ERT production. Executor đang dừng đúng các process Exp28 và giữ artifact/lỗi PRAF.

## Nguyên nhân gate

`supervisor.run_smoke()` ghi `ok` và `returncode` riêng từng method. Trong `run()`, `healthy = [m for m, r in smoke.items() if r.get('ok')]`; lỗi mỗi method được thêm vào `errors`, nhưng chỉ khi **không có method khỏe nào** mới raise. `run_lanes(..., healthy, ...)` vì vậy được gọi khi chỉ ERT khỏe. Kết quả cuối có thể error, nhưng compute và các stage sau đã chạy trước đó.

Điều này được ghi rõ ở docstring và được test chủ động: `test_smoke_gate_excludes_a_failing_method_and_the_run_ends_in_error` chỉ yêu cầu PRAF không chạy production và cuối cùng state error. Test không yêu cầu ERT hoặc các stage held-out/caption/judge phải dừng. Vì vậy 105 test PASS trước đó phản ánh policy cho phép partial method, không chứng minh gate admission toàn bộ hai method.

Ngoài ra, `returncode` được ghi vào smoke result nhưng không nằm trong điều kiện `healthy`. Smoke output cũ hợp lệ có thể che một lần chạy mới có returncode khác 0 nếu không chặn riêng.

## Yêu cầu sửa và regression

Chỉ cho phép production khi **đủ đúng cả ERT và PRAF**, mỗi smoke có `ok is True`, `returncode == 0` và output thuộc lượt smoke hiện tại. Mọi method fail/missing phải chặn toàn bộ production cũng như held-out, caption và judge; giữ log/status/failure artifact để chẩn đoán.

Các test bắt buộc bằng fakes:

1. ERT pass / PRAF fail: không có 300-step command của bất kỳ method nào, không có held-out/caption/judge command.
2. PRAF pass / ERT fail: cùng điều kiện trên.
3. Thiếu một result smoke hoặc result sai tên: không cho production.
4. Result `ok=True` nhưng returncode khác 0: không cho production.
5. Cả hai pass: vẫn đủ đúng 200 lượt attack, MPC chỉ import 100 ảnh, không có MPC attack command.
6. Chạy lại sau smoke fail không được dùng stale smoke output làm bằng chứng thành công mới.

Nguyên nhân PRAF smoke thực tế phải được lấy từ log riêng; không suy từ gate bug hoặc thay đổi tham số phương pháp để vượt smoke. Vá tương thích cần diff, chứng minh không đổi phép tính, build/hash mới và verifier PASS mới.
