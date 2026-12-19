# Exp12–14: protocol triển khai 03/12/2026

Authorization: người dùng yêu cầu khởi động session, cài và chạy experiment, caption/evaluation và hiển thị log. Không chạy lại Exp1–11 đã hoàn tất. Mục tiêu tăng AvgSim và ASR≥0,5 so LocalOT và Exp1, chưa có kết quả mới hoặc bảo đảm ưu thế.

Giữ cả ADV crop và target crop,5brightness/RGB views, singleton bank, source fusion, fused rewards của dynamic controller, OSRT directions/beta1,eps16/255,momentum0. Không whitening hoặc đổi surrogate. VLM được đánh giá không tham gia optimizer.

| Arm | Nội dung | Scope |
|---|---|---|
| E12D_OSRT_calibration_audit | Exp1 update nguyên bản, chỉ đo shadow calibration | pair0/1×300 |
| E12_OSRT_target_calibrated_text | Gcal=sum_views,models w/c[.6(1−a·v)+.4relu(rho−a·t)]/5 | 20pair×300 nếu gate đạt |
| E12C_OSRT_image_attraction_control | Gimage=sum .6w/c(1−a·v)/5; OSRT/controller vẫn fusion | 20pair×300 nếu gate đạt |
| E13_OSRT_half_step_600 | Original G/O, alpha0,5 |20pair×600 |
| E14_OSRT_unit_step_600 | Original G/O, alpha1 |20pair×600 |

v là unit clean target crop cùng step; t là unit singleton caption; a là unit adv photo/crop; c=||.6v+.4t|| và rho=v·t detach. Không normalize lại coefficients sau cutoff. Tại hinge=0 chọn subgradient0. Target text không biến thành semantic upper bound. Giữ original rewards để cô lập gradient loss; realized weights đổi theo quỹ đạo là bình thường.

Khóa materiality gate **trước** E12D: trên600steps, cutoff fraction của observations (model/view/step) với a·t−rho>1e−4 ít nhất20%, đồng thời mean fraction actual projected delta-coordinate updates thay đổi giữa baseline và shadow calibrated ≥1%. Denominator15model-view observations mỗi step. Gate chỉ kiểm tra can thiệp có tác động, không chứng minh nó tốt hơn hoặc text gây hại. Nếu không đạt thì không chạy E12/E12C. Không dùng judge để sửa threshold. E13/E14 vẫn kiểm tra horizon trên cơ sở E11 tiếp tục tiến bộ cuối run.

Chuẩn bị source độc lập, CPU arithmetic review, actual GPU smoke mỗi arm và kiểm tra đọc lại checkpoint archive trước chạy dài. E12D giữ update tương đương Exp1; probes/shadows không ghi history. Finite probe cùng photo/crop/target/weights, không encode target VLM hoặc dùng held-out để chọn hướng.

Endpoint đánh giá:300choE12/C,600choE13/14. Lưu checkpoint300của600step runs để audit; không chọn best bằng judge. 600step gấp2compute so300, phải so E13 với cảE11 và E14. Không resume exact optimizer từ PNG; code phải giữ state/history nếu resume thực sự hoặc restart pair và archive trace cũ.

Tất cả model/caption/judge ở MoLab. Dùng checkpoint cache trước, missingweights tải trực tiếp MoLab. Caption Qwen3-VL/InternVL3/GPT-5, judgegpt-4o-mini; exact same-VLM clean-target caption/reference và fixedLocalOT caption/scorecache; không tái sinh baseline. Dùng20cặpFOA0000–0019,seed0; tập này exploratory. Export checkpoint và rawlogs/captions/scores không weights về local thường xuyên.

Log notebook đầu trang cập nhật10giây: state từngarm, mẫu/steps, losses/cosines/cutoff, gradients,checkpoint errors và caption/evaluation counts. Session bị reclaim trước đó nên giữ code/results riêng root mới và không ghi trạng thái stale như đang chạy.
