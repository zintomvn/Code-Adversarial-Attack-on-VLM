# Vì sao loss/cosine tốt hơn nhưng caption/ASR chưa tăng?

Audit ngày 05/12, chỉ đọc dữ liệu đã lưu. **Không có một nguyên nhân duy nhất đã được chứng minh.** Có bằng chứng riêng cho tiến bộ surrogate còn tiếp diễn, mismatch giữa local surrogate và G/O, chuyển giao không đồng đều và common-mode geometry. Chúng không tương đương “kẹt local minimum”.

Nguồn: đủ **6.000 dòng raw E16**, compact metrics đã tính từ **6.000 dòng E1**, và finite probes đã lưu của E22. [convergence_evidence.json](convergence_evidence.json) ghi từng pair/SHA; [audit_convergence.py](audit_convergence.py) tái lập. E16 dùng valid-pixel projection, còn E1 delta-only projection: không coi hai trajectory là lặp lại cùng cấu hình.

## 1. E16 chưa plateau đồng loạt ở bước300

`D` là fixed full-image fused distance **sau update**, càng thấp càng tốt; `1−D` là cosine tương ứng. Reference full image/text cố định nên so D qua các bước có nghĩa hơn so raw G/O, vốn đổi crop/photo/target crop/controller. G/O nằm trước update; không trộn hai thời điểm khi diễn giải một bước.

| Phép đo E16, 20 mẫu | Kết quả |
|---|---:|
| Mean D300 | .1873448 |
| Mean D200−D300, gain100 bước cuối | **+.0092962** |
| Mean D250−D300, gain50 bước cuối | **+.0037245** |
| Mẫu gain100 dương | 18/20 |
| Mẫu gain50 dương | 16/20 |
| Mẫu đạt best sau bước250 | 17/20 |
| Mean OLS slope251–300 | −.00010382/bước |
| Mean std D251–300 | .00298394 |
| Mean D300−min D đã quan sát | .00474490 |
| Mean visible update changed, last50 | 64.14% |
| Mean outward-blocked, last50 | 4.40% |

Phần lớn mẫu còn cải thiện proxy ở cuối, dù mức cải thiện giảm và có jitter. Ảnh hưởng stochastic crop/photo không cho phép kết luận local minimum từ một đoạn D rung. Phần tử ở epsilon-bound vẫn có thể đi vào trong; không có bằng chứng tất cả pixel đã đóng băng. Đếm update là pixel-channel elements, không phải pixel RGB độc lập.

Một cờ mô tả **post hoc**, không phải gate dừng hay chứng minh optimality: `|D250−D300|≤.002` và `|slope251–300|≤.00002`. Chỉ pair11 và18 thỏa (2/20). Đổi tolerance sẽ đổi số lượng; không được biến cờ này thành kết luận “hai mẫu ở local minimum”. Không có vector gradient temporal/Hessian/neighborhood search để xác nhận điều đó.

## 2. Mẫu khó và control không phân tách bằng plateau đơn giản

| Pair | Gain last100 | Gain last50 | Slope last50 | Std last50 | Best step | Regret | D300 | Qwen / Intern / GPT score |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0, khó | −.001014 | +.002450 | −.0001243 | .003128 | 295 | .002737 | .175865 | .4 / .8 / .5 |
| 7, khó | +.004147 | +.000729 | −.0001518 | .002805 | 287 | .005522 | .177078 | .8 / .4 / .5 |
| 10, khó | +.017589 | +.007169 | −.0001634 | .003338 | 295 | .003236 | .191234 | .6 / .6 / .4 |
| 16, khó | +.012355 | +.005461 | −.0001149 | .002414 | 291 | .006248 | .182159 | .8 / .4 / .7 |
| 6, control | +.002110 | +.004063 | −.0001578 | .005156 | 285 | .010378 | .171071 | .9 / .9 / .7 |
| 14, control | +.008833 | +.001301 | −.0000740 | .001453 | 248 | .002173 | .197515 | .9 / .8 / .9 |
| 18, control | +.024734 | −.001447 | −.0000191 | .002608 | 276 | .008606 | .241233 | .9 / .7 / .8 |

Pair10/16 có proxy còn tăng rõ nhưng một VLM vẫn thất bại; pair18 gần phẳng hoặc xấu đi theo endpoint50 bước mà cả ba VLM thành công. Pair14 D cuối cao hơn pair0/7 nhưng điểm cao hơn. Khó khăn semantic/transfer không được nhận diện bằng một ngưỡng D chung trên20 mẫu này.

Pair0 cho thấy endpoint và slope có thể khác câu chuyện: D200→300 xấu đi nhẹ nhưng D250→300 tốt hơn. Pair18 slope OLS hơi âm nhưng D250→300 xấu đi vì vị trí endpoint trong chuỗi rung. Cần báo cả net gain, slope, variance và best-step regret, không chọn một số thuận lợi.

E1 compact có dấu hiệu tương tự: pair0 last50 slope chỉ −.00000285 nhưng regret .00487 và best216; pair18 slope **dương** .00003049, best277, regret .01084, trong khi E1 vẫn thành công cả ba VLM ởpair18. Pair10 E1 còn slope−.00020186 và best299. Các trường hợp này bác bỏ kết luận mọi failure là plateau và mọi success đều hội tụ đơn điệu.

## 3. E22 đã đo được một trade-off mà cosine/gradient norm đơn lẻ che mất

E22 local/base norm last50≈.7156, làm8,26% update sau sign/projection khác base. Nó không phải local loss “không ảnh hưởng”. Trong120 current-panel probes, trước update khớp train G/O/local chính xác, giữ cùng crop/photo/reference/W/mask/model weights:

- Local candidate tốt hơn base candidate về local loss **120/120** (meanΔ−.005346).
- G kém base84/120 (meanΔ+.001505), nhưng G vẫn giảm so before ở120/120; không gọi đây là G tăng.
- O kém base115/120 (meanΔ+.003314), actual O tăng so before3/120.
- Local actual tăng so before10/120, dù vẫn tốt hơn base. Tối ưu tổng không nhất thiết giảm từng component ở mọi bước.

Đây là sự phân bổ tiến bộ giữa các objective đo được trong cùng trạng thái, không phải chứng minh local gây giảm caption. Endpoint E22 .71667/55 trên60 thấp hơn E1 .73833/59 và Local OT .730/56; CI bootstrap chênh lệch AvgSim vẫn chứa0. Kết quả không ủng hộ tăng local lambda như cách sửa mặc định. Centered-profile C không có production endpoint; không suy kết luận metric C từ A2.

Local Euclidean với unit p, q detach chưa normalize thỏa `.5||p−q||²=.5(1+||q||²)−p·q`: nó kéo về barycenter, không trực tiếp ràng buộc “người cầm kéo”, “hai chó chơi trên tuyết” hoặc “người cưỡi ngựa”. Điều này giải thích **loss đang yêu cầu gì**, chưa chứng minh một quan hệ semantic cụ thể bị mất vì loss đó. Teacher entropy≈2.13/maximum2.3026 và query variance≈.00817 cũng chưa chứng minh collapse hoặc semantic correspondence đúng.

## 4. Cập nhật bằng chứng ANISO mới: common mode có thật, nhưng chưa là nguyên nhân failure đã xác định

`outputs/analysis/clip_eda_hypotheses.md`, phần **ANISO-EDA Dec4**, ghi một nghiên cứu khác với pool512 ảnh release chưa dùng và200 LLaVA captions, NEW500 n250 và E60 n60. Đây là dữ liệu mới hơn các report trước chỉ có scalar n20; không nên lặp lại phát biểu “chưa từng đo anisotropy”.

Theo summary đó, unrelated-image raw cosine mean .49/.47/.38 trên B16/B32/g14 giảm về≈0 sau centering; top10 dimensions mang82–88% image mean-vector energy. Raw source–target cosine≈.50/.48/.36 cũng giảm về≈0 sau centering. **Common-mode anisotropy được đo trong các population đó.** Tuy nhiên centered target cosine không cải thiện native-score association đạt CI>0 trên ít nhất hai surrogate cho cả hai recipients; kết luận frozen của study là **INCONCLUSIVE**. Centered OSRT pilot cũng không có hỗ trợ held-out, không phải native improvement.

Giới hạn: pool/cohort/model recipients khác E16 n20 (NEW500 dùng Qwen/Gemma thay InternVL/GPT); HF preprocessing khác FOA tensor path; summary không chứa trong audit này toàn bộ vector/covariance gốc. Không tự động suy centering/whitening sẽ sửa caption, cũng không dùng high raw cosine≈.85 làm semantic certainty khi có common-mode floor.

Phần **transfer-gap EDA Dec5**, NEW500 n250, còn báo failed pairs có surrogate alignment thấp hơn successes (.772/.783 so .811/.814) và partial association vẫn dương. Đây là bằng chứng lower surrogate fit và phù hợp với giả thuyết under-optimization, nhưng chưa tách thiếu steps khỏi giới hạn reachable optimum hoặc pair difficulty chưa đo hết. Không mâu thuẫn E16: n20 có vài failure proxy khá cao; điều kiện mẫu, objective và recipients khác. Không áp ngưỡng .81 đã chọn từ outcome của exposed NEW500 làm gate “thành công semantic” cho E16.

Phần GC-EDA mới cũng ghi endpoint conflict có nhưng không dự báo failure, image–text conflict không có bằng chứng gây hại. Điều đó phù hợp yêu cầu phân biệt raw gradient disagreement với actual finite loss change và caption endpoint.

## 5. Có cần rerun? Diagnostic tối thiểu, một thay đổi

Chưa cần chạy một loss mới để giải thích log này. Nếu muốn kiểm định giả thuyết “thiếu budget” trên E16, thay **duy nhất horizon300→600**, giữ source/target/crop/photo/indexed seed/G/O/beta1/alpha1/epsilon16/valid projection. Chọn trước cả bốn mẫu khó0/7/10/16 và ba controls6/14/18; không chọn theo mức tăng judge sau khi chạy. Giữ PNG300 và checkpoint300; chấm mù endpoint300/600 trong cùng session, cùng model-specific clean references/judge. Không chọn best PNG theo judge, không đổi lambda hoặc semantic target.

Đo thêm surrogate fixed-image cosine tại300/400/500/600 và independent held-out encoder measurements trên cùng ảnh để tách “thêm bước tăng proxy” khỏi “proxy không chuyển giao”. Surrogate chỉ tối ưu; held-out chỉ đo. Không fit threshold hoặc chọn hyperparameter theo benchmark judge. Đây là diagnostic có đối chứng theo horizon, không bảo đảm tăng ASR. Trước khi chạy cần xác nhận checkpoint E16 có đủ state để tiếp tục chính trajectory; nếu không phải khởi tạo lại matched300/600 run và ghi rõ khác biệt runtime, không gọi đó là exact resume.

Không dùng bước này để đồng thời thử whitening, local metric hoặc caption bank mới. Nếu600 vẫn tăng proxy nhưng held-out/caption không tăng, budget không phải lời giải đủ. Nếu proxy cũng phẳng, vẫn chưa phân biệt epsilon constraint, metric, stochastic schedule hoặc local minimum bằng dữ liệu đó.

## 6. E1 raw có thể khôi phục mà không chạy model không?

**Cập nhật sau audit:** đã tìm thấy 20 persisted pair ZIP của E1, khôi phục và xác minh đủ6.000 dòng. [Receipt/SHA recovery](e1_recovery_local_verification.json), [full curves](E1_recovered_mean_curves.svg). Không chạy lại attack. Đoạn dưới giữ lịch sử vị trí archive đã được tìm kiếm; không còn có nghĩa E1 raw thiếu local.

Local compact E1 đã có đủ20 mẫu và thống kê từ6.000 dòng, cùng SHA từng nguồn. `RAW_LOGS_LOCATION.md` ghi raw archive **chỉ ở MoLab**: `/marimo/osrt_ablation_20261201/convergence_analysis/raw_attack_artifacts.zip`,145.158.023 bytes, SHA `089a2ed8d0f4149be555eca0168069b2010d96dad86d19fc359633f4b79748ed`, gồm E1/E2 tổng12.000 dòng. Scan tên archive local trong ResearchReports chưa thấy bản raw này; `raw_evaluation_audit.zip` chỉ là caption/eval, không thay được trajectory.

Có thể tải hoặc khôi phục archive/persistent cache đó bằng thao tác file, không encoder/new attack. Đã gửi đường dẫn/SHA cho agent phụ trách browser để kiểm tra read-only; audit hiện không khẳng định remote archive còn tồn tại. Trong lúc chờ, không dựng lại dữ liệu per-step E1 từ mean hoặc các checkpoint đã chọn.
