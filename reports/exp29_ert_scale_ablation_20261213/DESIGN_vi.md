# Exp29 — ERT 1.000 cặp và ablation theo thành phần

Ngày thiết kế: 13/12/2026. Trạng thái: **thiết kế, chưa triển khai/chạy**. Yêu cầu user: tái lập 100 ảnh đã mất; mở rộng ERT theo mốc 100/200/500/1.000; ablation tương ứng; đánh giá Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B, GPT-5.4; lưu ảnh/checkpoint/kết quả lên Drive trong điều kiện phiên MoLab tối đa 12 giờ.

**Mục tiêu nghiên cứu:** đo khả năng chuyển giao có đích của ERT ở quy mô 1.000 cặp và xác định đóng góp từng thành phần bằng so sánh ghép cặp, cùng ảnh, seed, ngân sách nhiễu và giao thức đánh giá. Mỗi VLM caption ảnh target sạch làm reference của chính nó; gpt-4o-mini so reference đó với caption ảnh attack của cùng VLM. Caption bank xây attack phải là LLaVA độc lập.

## 1. Cohort và cách dùng bốn mốc

“1.000 ảnh” trong kế hoạch này được hiểu là **1.000 cặp source–target, một ảnh attack/cấu hình/cặp**. Có 10 cấu hình nên tạo 10.000 ảnh attack cuối. Không phải 1.000 ảnh tổng chia cho các cấu hình.

| Mốc báo cáo | Cặp tích lũy | Cặp mới phải sinh | Vai trò |
|---|---|---:|---|
| N100 | 0–99 | 100 | tái lập bộ cũ, kiểm chứng pipeline/lưu trữ |
| N200 | 0–199 | 100 | thêm test 100–199 |
| N500 | 0–499 | 300 | thêm test 200–499 |
| N1000 | 0–999 | 500 | thêm test 500–999, phân tích chính |

Chỉ chạy mỗi `(method_fingerprint, pair_id)` đúng một lần; mốc sau đọc lại artifact mốc trước. Không tính chi phí như bốn bộ độc lập 100+200+500+1.000. Tại mỗi mốc, chạy Full ERT trên phần cặp mới trước, sau đó 9 ablation trên đúng phần cặp mới, đánh giá bốn VLM, publish bảng mốc rồi mới chuyển mốc kế tiếp. Không loại ablation chỉ vì kết quả N100 yếu. Nếu cần tạm dừng vì ngân sách, ghi mốc/cấu hình chưa hoàn tất, không gọi là nghiên cứu ablation đầy đủ.

Nguồn raw đã có: `datasets/resources/images/bigscale/nips17/` (1.000 PNG), `datasets/resources/images/target_images/1/` (1.000 JPG). **Mapping phải theo numeric stem i→i**, không lấy ordinal của ImageFolder/sort từ điển. Audit CPU cho thấy numeric mapping với Resize short side224 BICUBIC + CenterCrop224 khớp RGB nguồn và đích 100/100 dev100; mapping từ điển chỉ khớp 2/100. Trước chạy phải tạo canonical 224×224 PNG và manifest source/target/RGB hash đủ 1.000 cặp; giữ 0–99 byte/RGB khớp archive cũ.

0–99 đã được xem trong Exp26–28; báo như phần tái lập/exploratory. 100–999 là phần mới của dự án, không chọn lại pair theo score/độ khó, báo riêng n=900. Không gọi đó là độc lập với mọi paper công khai. Không chỉnh hyperparameter sau khi xem kết quả test mới.

## 2. Chuẩn bị bank/graph trước attack

- Bank LLaVA và graph hiện mới xác minh đủ 0–99. Chuẩn bị caption **nguồn lẫn đích** cho 100–999 bằng LLaVA độc lập trên MoLab, reuse caption đã khóa đúng image hash. Không dùng bốn victim để xây bank. Đây là bước còn thiếu, không giả định đã có bank1.000.
- Graph extractor cố định, không dùng kết quả attack/judge: lấy entity/attribute và edge được caption LLaVA nói rõ. Có thể dùng parser CPU theo luật hoặc một text parser độc lập đã pin; phải chọn và ghi rõ trước chạy, không giả định tự động hóa đã hoàn tất. Giữ graph0–99; review audit100% graph mới trước khi khóa release (900 graph là khối lượng công việc riêng).
- Không tự bịa entity/relation để ép đủ nút/cạnh. Nếu caption không có relation rõ, graph không-edge hợp lệ, `L_R=0`, relation cost=0; đánh dấu `relation_eligible=false`. Tất cả cặp vẫn vào AvgSim/ASR; phân tích relation report n hợp lệ và toàn cohort, không hạ ngưỡng hoặc loại ca khó âm thầm.
- Khóa `inputs_manifest`, `caption_bank`, `graphs`, extractor/version/review SHA trước attack. Sửa graph sau review tạo release mới và làm vô hiệu cache attack liên quan, không ghi đè.

## 3. Công thức Full ERT cố định

Giữ đúng E27C/Exp28: ba surrogate CLIP B/16, B/32, LAION g/14 pin revision; epsilon16 pixel, 300 bước, alpha1, momentum0, feasible pixel projection, 10 photo/spatial views, mean target crop, fusion0,6image+0,4text, uniform model weights. Local = L_E+0,5L_R; relation transport cost0,5, hai vòng; mass entity0,6/scene0,4; Sinkhorn epsilon0,1, 30 vòng, patch exponent0,5/(0,5+0,1); node marginal exact. Gradient update `g=gG+gO+0,3||gG+gO||/||gL|| * gL`. Zero gradient xử lý rõ, không NaN.

Các ablation không đổi surrogate, hook/token layer, normalization feature, crop seed, photo seed, image transform hoặc projection trừ toggle được liệt kê. Diagnostics không tác động update; frozen panel mỗi100 bước + đầu/cuối, checkpoint resume mỗi50 bước hoặc tối đa5phút. Full phải fake-parity với code Exp28 và có test diagnostics/resume on/off trước GPU.

## 4. Ma trận bắt buộc: Full + 9 ablation, ở mọi mốc

| ID | Tên | Thay đổi duy nhất có chủ đích | Câu hỏi |
|---|---|---|---|
| F | Full ERT | không đổi | phương pháp đầy đủ |
| A1 | No global attraction | không đưa gG vào update; vẫn tính nó cho common scale control | G đóng góp gì? |
| A2 | No OSR | không đưa gO vào update; vẫn tính nó cho common scale control | OSR đóng góp gì? |
| A3 | No local | `g=gG+gO`, bỏ toàn bộ gradient local | local structure có ích không? |
| A4 | Shared crop, 10 photos | 10 view giữ photo gains/scales và 10 forward, dùng cùng adv rectangle và cùng target rectangle mỗi bước; view0 giữ nguyên | lợi ích của đa dạng spatial crop, tách khỏi số forward |
| A5 | No relation cost | `REL_COST=0`, plan chỉ feature cost; vẫn giữ L_R | bố cục trong transport có ích không? |
| A6 | No relation loss | `LAMBDA_REL=0`, giữ relation cost/rounds trong plan | loss relation feature có ích không? |
| A7 | No relation mechanism | `REL_COST=0` và `LAMBDA_REL=0`, giữ entity/scene nodes, mass và relaxed solver | tổng cơ chế relation và tương tác cost/loss |
| A8 | Uniform node mass | cùng nodes/grounding/graph; mỗi node mass=1/K, không đổi solver | prior chia60%entity/40%scene |
| A9 | Balanced transport | patch exponent=1, cùng node marginal/feature+relationcost/loss | nới lỏng marginal phía source |

A1/A2 dùng **common-scale control**: tính `s=stopgrad(0,3||gG+gO||/max(||gL||,eps))` tại trạng thái hiện tại như Full, nhưng update chỉ gO+s*gL (A1) hoặc gG+s*gL (A2). Như vậy không vô tình đổi hệ số local chỉ vì bỏ một base term. Tính gradient bị bỏ cho scale không được đưa lại vào update, không dùng held-out để calibrate. Ghi cả norm trước/sau scale. Một biến thể deployment renormalize theo base còn lại chỉ là extended, không trộn với A1/A2 chính.

F/A5/A6/A7 tạo thiết kế2×2 relation cost on/off × relation loss on/off; báo interaction bằng contrast ghép cặp, không xem A7 là xóa một toggle đơn. A4 đo gói đa dạng spatial view của cả ảnh attack lẫn target aggregation; không cô lập riêng crop phía attack, cũng không phải ablation thuần số view. Chạy1/5view khác compute và là extended. A8 không chứng minh riêng grounding tốt hơn kmeans; với đúng6entity thì60%/6=40%/4=1/10, mass vốn đã uniform nên A8 là null treatment: phải báo strata theo số entity, giữ cặp đó trong chỉ số tổng, không gán bằng chứng hiệu ứng riêng. A9 đổi solver constraint nhưng giữ phần còn lại.

**Extended tùy chọn, không đưa vào tổng10cấu hình:** semantic node shuffle (control grounding), scene-node removal (phải báo thay đổi marginal), fixed local coefficient thay norm matching, image-only fusion, 1/5view compute-unmatched, kmeans teacher control. Những phần này chưa được kết luận bởi ma trận chính; nếu muốn chạy ở mọi mốc phải tăng kế hoạch/count trước khi xem dữ liệu, không tự chọn theo score test.

## 5. Đánh giá bốn VLM và giữ reference chung

Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B và GPT-5.4; pin/settings kế thừa protocol thực thi Exp28 và xác minh trước launch. Mỗi VLM chỉ caption mỗi clean target **một lần** cho release này, reuse cùng reference cho10cấu hình/mọi mốc theo image hash+model revision+prompt/settings. Victim caption không được quay lại xây bank/graph hoặc tối ưu.

VLM local: cùng prompt ngắn, greedy, max64 new tokens, NF4 nơi protocol quy định, tokenizer/processor pin. GPT-5.4: đúng API path/prompt/detail/reasoning/max_output_tokens đã khóa từ Exp28, một preflight thực tế trước batch, không tự thay model khi404. gpt-4o-mini dùng rubric eval_protocol_v32 pinSHA, temperature0, raw score[0,1]. Không lỗi API nào biến thành score0. Retry transient có giới hạn; lỗi auth/quota dừng branch ngay và checkpoint.

Mỗi n và10cấu hình: clean reference4n, attack caption40n, **44n caption**, **40n judge scores**. N100/200/500/1000 tương ứng4.400/8.800/22.000/44.000 caption và4.000/8.000/20.000/40.000 judge **tích lũy**, không cộng lại. GPT-5.4 tối đa11.000 ảnh API caption; judge40.000 score logic ởN1000, chưa kể retry. Chưa tính thêm bank LLaVA và extended. Dự toán token/chi phí bằng pilot nhỏ và usage thật trước batch; không nhầm đây là chi phí miễn phí của GPU.

Sau attack+ACK Drive của Full ở mỗi mốc, ưu tiên caption Full sớm nếu còn budget; sau ablation, caption/chấm phần mới theo arm từng phần, không bắt một phiên phải xong toàn bộ. Thứ tự cohort/method không được lệch với session: round-robin deterministic các ablation trong phần cặp mới; mỗi mốc giữ phiên bản model/settings cố định. Bảng chính publish khi đủ mọi arm/VLM, bảng tạm ghi rõ missing và provisional.

## 6. Chỉ số, thống kê và kết luận

- Chính: AvgSim cân bằng theo pair rồi bốn VLM; so Full−ablation theo cùng pair/reference. ASR>=0,5 và>=0,7 kèm numerator/denominator theo từng VLM, pooled và từng cohort. Không coi ASR gần trần là bằng chứng duy nhất.
- Bootstrap cluster pair10.000 lần, seed0, cùng index bootstrap cho mọi arm/VLM. TạiN1000, family9contrast chính Full−A1..A9: điều chỉnh nhiều so sánh bằng Holm trên p-value permutation sign-flip ghép cặp hai phía (fixed10.000draws,+1correction) ởalpha0,05, và báo CI95 chưa chỉnh rõ ràng. Ngưỡng thực tiễn đã khóa đề xuất ΔAvgSim>=0,02. Kết luận thành phần được hỗ trợ khi mean>=0,02, CI95lower>0 vàHolm p<0,05; còn lại UNCLEAR/không hỗ trợ, không gọi “thành phần vô ích” từ nonsignificance.
- N100/N200/N500 là interim mô tả, không dừng/chọn arm/tune theo p-value; phân tích chínhN1000 và riêng unseen100–999. VìN1000 có100cặp đã xem trước, kết luận confirmatory về thành phần trên dữ liệu mới chỉ được nêu nếu contrast tương ứng trên100–999 cũng đạt ngưỡng hiệu ứng/CI/Holm trong family9 của subset này; kết quả chỉ đạt ởpooled1000 phải ghi exploratory, không tuyên bố khái quát cho900cặp mới. Không cộng bằng chứng bốn mốc như bốn thí nghiệm độc lập. N100 là reproducibility/exploratory.
- Quan hệ cost/loss: contrast2×2 và interaction exploratory; report theoVLM dù ngược dấu. Báo completeness/failedimage/VLM ởmọi bảng; không đổi mẫu số âm thầm. Đánh giá reliability/additionalseeds phải kế hoạch riêng, một seed không chứng minh độ ổn định đa-seed.
- Held-out CLIP-L/14-336, SigLIP2-base, SO400M chỉ đo sau attack, không là surrogate hoặc dùng chọn hyperparameters. Không dùng held-out margin thay caption AvgSim.
- MPC/PRAF không thuộc yêu cầu ERT ablation hiện tại. Có thể đối chiếu MPC trên prefix có đủ artifact/protocol chung như phụ lục; không tự lấy aggregateMPC200 để lấp baseline1000, không chạy lại PRAF đã bỏ.

## 7. Chi phí và lịch dưới12giờ

Tốc độ tham khảo receiptExp28:100Full,3lane≈6,714giờ attack. Chưa có runtime từng ablation và4VLM ởN1000 nên đây là dự toán conservative, phải pilot đo lại. Lấy cùng tốc độ để lập budget:

| Mốc tích lũy | Full-only giờ | 10cấu hình giờ attack | Phiên hữu ích9h tối thiểu xấp xỉ |
|---:|---:|---:|---:|
| 100 | 6,7 | 67,1 | 8 |
| 200 | 13,4 | 134,3 | 15 |
| 500 | 33,6 | 335,7 | 38 |
| 1000 | 67,1 | 671,4 | 75 |

Đây là giờ tường có cùng một GPU chạy3lane, chưa gồm chuẩn bị bank/graph, khởi tạo/tải weights, caption, judge, syncDrive hoặc lỗi. Không hứa kết thúc trong một phiên12h hoặc một ngày. NoLocal/ablation có thể nhanh hơn; không dùng giả định đó để giảm budget trước pilot. Con số75 phiên là cận dưới quy đổi9giờ compute hữu ích, không phải lịch vận hành đã bảo đảm. Nếu giữ72 task/phiên thì cần khoảng139 phiên attack; nếu tăng96 task/phiên sau pilot thì khoảng105 phiên, trước đánh giá. Cần báo riêng số phiên thực tế khi chốt kích thước job.

Phiên attack khởi đầu giới hạn **72 pair-arm task** (24/lane≈4,8h ởtốcđộ cũ), tối đa tăng96task nếuđoP95+init+uploaddưới9h. Không nhồi nguyênmốc1000 hoặcFull+ablation vào một supervisor12h. 10h30ngừng nhận task mới, 11h checkpoint+drain, 11h30thoát; 30phút cuối dự phòng, thời gian tính từsandbox allocation không chỉlúcattack bắt đầu. Caption/judge tách job vì thời gian khác, mỗi job códeadlinevàcheckpoint tương tự.

## 8. Drive-first: điều kiện không thể bỏ qua

Drive user chỉ định: https://drive.google.com/drive/folders/1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2 . Kết nối hiện **chưa được xác minh choExp29**. Ưu tiên NativeRemoteStorage củaMoLab choGoogleDrive; không giả định folder đã là POSIXmount hoặc có thể ghi bằngconnector từchat. Nếu dùngAPIadapter, OAuth/credential phải ởMoLabSecrets, không vàoZIP/log/localrepo.

**Không cho launch attack trước thử nghiệm khôi phục:** upload1artifacttestcóPNG+manifest → lấy remoteID → đọc lại vàSHAkhớp → tắt/relaunchphientest → kéo lại đúngfile từDrive vàSHAkhớp. Kiểm tra quota và quyềncreate/read/update/delete-test; không thử bằngsecret/weights. Nếu chưaACK, trạng thái `BLOCKED_STORAGE`, không chạy thử100ảnh rồi mới nốiDrive.

**Mỗi pair-arm hoàn tất:** atomicsavePNG/receipt/log → packimmutableZIP cótoànảnhPNGcuốivàstep100/200, manifestSHA → uploadDrive ngay → remote readbackSHA/size/CRC → ghi commitACK nhỏ → mớiđánh dấu `COMPLETE_REMOTE`. Notebook hiển thị `LOCAL_DONE/REMOTE_ACK`, không gọi complete chỉvìprocess xong. MộtZIPsummary chỉchứascore/receipt **không thay checkpointảnh**. Uploadchậm/failhoặcoutbox>3pair dừng dispatch; không xóa bảnlocalchưaACK. Có2bản: Drive vàmirrorlocaldownload đãSHA, mirrorkhôngthayDrivegate.

**Trong pair:** checkpointstep50 vàtốiđa5phút chứa deltafloat32, step,RNGPython/NumPy/torchCPU/CUDA, scheduler/pairseed, warmstatehistoriesnếucode dùng, diagnosticsstate/counters vàfingerprint. Không chứa modelweights/env/token. Uploadversionimmutable+ACK; resumetừcheckpointchỉsaukhi testcontinuous-vs-resume đủbađiểm interruptiontrênMoLab. Nếu khôngbit-identical, fallbackrestartchỉpairchưacomplete, bảo toànđãACK vàkhôngghépscorecủaảnhkhácSHA.

Caption/judgeflusheachrow, pack/uploadtốiđa20rowhoặc60giây; APIđãgửi nhưngchưaACKremote cóthể bịgọilạisaucrash nênkhônghứa exactly-once billing. LưuresponseID/usage/cachekey trướcACK, checkDriveledgertrướcretry; `UNKNOWN_REMOTE` reconciletrướcgọilại. KhôngđưaAPIkeyvàoidentity.

Xem CHECKPOINT_PROTOCOL_vi.md và IMPLEMENTATION_SPEC.md để triển khai, kiểm thửkill/networkfail/storagefull/resume. Modelweights giữtrongMoLabcache, khônguploadDrivehoặctảilocal. NativeMoLabstoragechỉlàcachephụ, khônglàbảolãnhPNG.

## 9. Tái lập100ảnhcũ và trạng thái bắt đầu

LượtFullN100 mới lưu run_idriêng, đối chiếutừngPNGvới `ERT_EXPECTED_IMAGE_HASHES.json` củaExp28. KhớpSHA thì ghi `reproduced_exact`; khôngkhớpthìghi `new_replication`, reportpixel/lossenvironmentdifferencesvà**caption/judge lạiảnhmới**. TuyệtđốikhônggánđiểmExp28cũchoPNGmớikhácSHA. Khôngghiđèảnh/receipt/scorelịch sử.

Thiết kế này chưa khởi chạy model, chưa cài package, chưa ghiDrive. Trước chạy cầnđủ1000manifest/bank/graphrelease, Drivehandshake, cache/modelAPIpreflight, code/test/independentverifierPASS vàrunbudget/pilot đãđo. Không yêucầuduyệt lạiquyếtđịnhđãđượcusercho phép; chỉhỏikhi códependency/quyềnnốimới thực sựthiếu.

## Nguồn vận hành đã kiểm tra

- MoLab12h/idle90phút và giới hạnstorage: https://docs.marimo.io/guides/molab/
- NativeRemoteStorage: https://docs.marimo.io/guides/working_with_data/remote_storage/
- Drive resumableupload/checksum: https://developers.google.com/workspace/drive/api/guides/manage-uploads ; https://developers.google.com/workspace/drive/api/reference/rest/v3/files
