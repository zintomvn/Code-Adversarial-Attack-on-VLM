# So sánh các phương pháp trên bộ MPC200

Ngày lập: 06/12/2026, Asia/Bangkok. Người dùng đã yêu cầu upload và chạy attack, caption, evaluation trên MoLab, có log trực tiếp và tối ưu chạy song song.

## Điều chỉnh theo yêu cầu người dùng: bỏ Exp15

Ngày 06/12/2026, người dùng yêu cầu bỏ Exp15 và tiếp tục các phương pháp còn lại. Phạm vi hiện hành gồm **MPC, Local OT, Exp1, Exp16 và H-CG1 A**, cùng 200 cặp và ba VLM: tổng **3.000 điểm judge** khi hoàn tất. Exp15 không được xếp thêm attack, caption hoặc judge và không nằm trong bảng so sánh hiện hành. Giữ artifact Exp15 cũ riêng để bảo toàn provenance. Đây là thay đổi phạm vi do người dùng yêu cầu, không phải kết luận về hiệu quả Exp15.

Giữ nguyên input, caption bank, model revisions, loss, seed, epsilon và 300 bước của các nhánh còn lại. Scheduler loại Exp15 đặt ngoài cây source đã khóa, vì Local OT đưa toàn bộ wrapper source vào fingerprint; không đổi fingerprint hoặc sửa receipt của endpoint đã hoàn tất. Review chuyển tiếp ràng buộc release cũ, hash scheduler mới và phạm vi năm phương pháp. Sandbox cũ đã bị MoLab thu hồi; chỉ tái sử dụng endpoint/cache đã khôi phục và xác minh từ archive bền vững. Ledger ngân sách H-CG1 được giữ nguyên.

Các phần mô tả sáu nhánh bên dưới là protocol gốc; điều chỉnh phạm vi này được ưu tiên khi xếp lịch và lập bảng mới. Các mốc 20/50/100/200 hiện phải ghép đúng năm phương pháp còn lại.

## Mục tiêu nghiên cứu

Đo AvgSim và ASR của MPC, baseline Local OT, Exp1, Exp16, Exp15 và H-CG1 A trên cùng 200 cặp của baseline MPC. Đây là benchmark mở rộng cohort, không phải chạy lại panel FOA20 lịch sử. Kiểm tra phương pháp nào cải thiện caption transfer khi giữ cùng ảnh, epsilon và số bước. Không suy cơ chế hay tính mới từ bảng xếp hạng.

## Cohort và danh tính

- Archive: `outputs/mpc_negative_n200_20261104_r2_final.zip`.
- SHA256: `360f6f836545ddfa0ffaa4a2c6b9d99be5e2f2c255618428d0eab28145217407`.
- Dùng toàn bộ `pairs_200.json`, theo đúng thứ tự trong manifest. Giữ cả ID gốc và chỉ số cohort; không sắp xếp chuỗi tên file để tạo pairing mới.
- Xác minh SHA của ảnh nguồn/đích, RGB sau Resize bicubic / CenterCrop224 và adversarial PNG. Các phương pháp attack dùng cùng clean RGB224. Caption clean target dùng cùng một biểu diễn được khóa cho cả sáu phương pháp; không trộn reference ảnh full-resolution với ảnh crop mà không ghi rõ.
- MPC đã có 200 adversarial PNG và historical PNG validation với L-infinity tối đa16. Chỉ tái sử dụng sau khi kiểm lại danh tính và budget. Không tái chạy attack đã hợp lệ.
- Điểm caption cũ của archive thuộc protocol Qwen2.5, không tái sử dụng cho benchmark ba VLM này.

## Phương pháp

| Nhánh | Định nghĩa |
|---|---|
| MPC | Ảnh `mpc_original`, source tác giả, 300 bước, epsilon16, alpha1; xác minh cấu hình archive |
| Local OT | Baseline lịch sử S2PA_OSRT10 với local OT; giữ công thức, controller và caption fusion gốc |
| Exp1 | `E1_OSRT_no_OT`: bỏ Local OT khỏi đường G+O lịch sử |
| Exp16 | `E16_OSRT_feasible_pixels`: chỉ đổi phép chiếu pixel so Exp1 |
| Exp15 | `E15_OSRT_five_large_crops`: chỉ đổi vị trí năm crop lớn so Exp1 |
| H-CG1 A | All-model first-order lookahead: trung bình gradient tại delta và shadow state của toàn ensemble; không phải nhánh cross-surrogate M |

Giữ 300 bước, epsilon16/255, alpha1/255 và lịch crop/photo có base seed2023 của các nhánh OSRT. Không sửa loss hay giảm bước để tăng tốc. Việc đưa cohort200 vào code vốn khóa FOA20 phải qua adapter có manifest mới; không gọi kết quả đó là endpoint FOA20 cũ. H-CG1 giữ construction cap hiện hành300giây/ảnh gồm startup; endpoint thiếu bước phải đánh dấu rõ, không ghi complete300. Thời gian chạy, số encoder calls và overhead được báo riêng vì equal-step không có nghĩa equal-compute.

## Caption bank, caption benchmark và judge

Caption bank tối ưu hóa/audit là LLaVA độc lập, được khóa theo hash RGB, model revision, prompt và decoding. Bank trong MPC ZIP được tạo bởi Qwen3-VL nên không đủ điều kiện thay thế LLaVA. Tìm cache đúng ảnh trước; nếu thiếu thì tạo trong MoLab. Không dùng caption của VLM đang đánh giá làm bank.

Ba VLM dùng protocol cũ: Qwen/Qwen3-VL-8B-Instruct revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, OpenGVLab/InternVL3-8B-hf revision `259a3b64a14623c0ec91a045cb43f7c5af5fa6af`, và `gpt-5-2025-08-07`. Giữ prompt, decoding và quantization đã khóa. Judge `gpt-4o-mini` so caption adversarial với caption clean target của chính VLM đó. Dùng chung reference cache giữa sáu phương pháp khi cả image/model/prompt/decoding identity khớp. Reference bank và LLaVA bank có vai trò riêng.

Surrogate CLIP chỉ tối ưu; held-out encoder chỉ đo. Không cho judge, caption benchmark hay held-out metric tham gia chọn bước, trọng số hoặc hyperparameter.

## Tốc độ, sanity và log

Subagent chuẩn bị và kiểm tra code; subagent độc lập review contract/hypothesis trước long run. CPU chỉ chạy kiểm tra không pretrained. Model weights, smoke và production đều ở MoLab, ưu tiên cache sẵn. Không tải/export weights về local.

Sau source review, chạy GPU smoke trên vài cặp để kiểm finite, budget PNG, parity Exp1 với adapter, khác biệt đúng chủ đích của Exp15/16/A, checkpoint identity và storage readback. Chọn số worker theo VRAM và throughput đo thật; không tăng số tiến trình khi chỉ làm giảm tốc hoặc gây OOM. Các nhánh/chunk độc lập và API có thể chạy song song; không cho nhiều worker ghi chung cache/index thiếu khóa. Mỗi model caption local nên xử lý nhiều nhánh khi đã load để tránh load lại liên tục.

Amendment lịch chạy trước attack production: xử lý các mốc prefix20→50→100→200 của manifest đã khóa. Tại mỗi mốc, hoàn tất cả năm nhánh attack mới trên cùng chunk trước khi chấm, rồi so với MPC trên đúng prefix đó. Giữ300bước và protocol/fingerprint full200; `--pairs` chỉ chọn shard thực thi. Caption/judge cache tăng đơn điệu theo mốc, không sinh lại caption hay judge đã khớp identity. Lưu snapshot provisional trước khi mở rộng. Mỗi bảng tạm cần đủ sáu phương pháp trên cùngNpair và baVLM; bảng200 cuối vẫn là kết quả chính. Không chọn prefix theo điểm và không dừng nhánh vì kết quả tạm thấp. Amendment chỉ đổi thứ tự để rút ngắn thời gian có tín hiệu ghép cặp.

Log hiển thị notebook URL, GPU, stage, method, pair, step, loss, thời điểm cập nhật, completed/200 và errors. Log API có retry hữu hạn và không in secret. Checkpoint/archive lưu atomic, có receipt readback và hash. Chỉ resume khi code/config/input identity khớp. Không nhận status lịch sử làm tiến độ mới.

## Phân tích và hoàn tất

Báo số mẫu hợp lệ/missing/error, AvgSim từng VLM và trung bình ba VLM, ASR theo ngưỡng repo >=0,5; bổ sung >0,5 riêng để thấy độ nhạy. So chênh lệch ghép theo pair với MPC và Local OT; bootstrap theo pair, giữ ba VLM cùng cluster. Kết quả tạm thời phải ghi rõ số pair chung và không so mean trên các tập khác nhau. Bảng chính chỉ gọi đủ200 khi đủ200 ảnh và600 điểm mỗi phương pháp. Cập nhật summary sau khi có kết quả xác minh, không ghi gain trước khi đo.
