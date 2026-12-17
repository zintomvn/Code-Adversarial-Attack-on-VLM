# Exp29 — dự thảo ablation thành phần và mở rộng ERT

Ngày 13/12/2026. Trạng thái **thiết kế, chưa chạy**. Đây là phương án nghiên cứu để main agent hợp nhất, không phải cấu hình đã được kiểm tra GPU.

**Mục tiêu nghiên cứu:** kiểm tra hiệu quả của ERT khi mở rộng từ 100 lên 1.000 cặp FOA, và xác định phần nào của global attraction, OSR, spatial views, entity/scene nodes, transport và relation chịu trách nhiệm cho thay đổi caption transfer. Surrogate CLIP chỉ tối ưu; held-out và VLM chỉ đo. Mỗi VLM dùng caption clean target của chính nó làm reference; judge gpt-4o-mini.

## 1. Cohort và các mốc lồng nhau

- Dùng đúng ánh xạ FOA NIPS17 source i → COCO target i, ID 0–999, không đồng nhất numeric ID của cohort MPC khác khi chưa so hash.
- Các mốc là prefix `S100⊂S200⊂S500⊂S1000`, lần lượt 0–99, 0–199, 0–499, 0–999. Tăng mốc chỉ thêm 100, 300, 500 cặp mới, không chạy lại prefix hoàn tất.
- ID 0–99 đã được xem kết quả và được dùng xây phương pháp. Đánh giá tái lập trên 100 cặp này tách khỏi kiểm chứng mới 100–999. Báo chính phần mới 100–199 / 200–499 / 500–999 và toàn bộ 100–999; con số gộp prefix không được gọi là test hoàn toàn mới.
- Chạy lại ERT 0–99 là lượt mới có run_id/fingerprint riêng vì PNG Exp28 không còn. So PNG SHA với 100 SHA cũ; nếu khác thì caption/judge cũ không xác nhận được ảnh mới. Không tuyên bố đã khôi phục ảnh gốc chỉ vì tên file/loss gần nhau.
- Trước chạy cần manifest đủ 1.000 cặp: file/RGB SHA source-target, caption LLaVA độc lập, graph, decoding và crop. Raw ảnh đã được kiểm tra: `datasets/resources/images/bigscale/nips17/{i}.png` và `target_images/1/{i}.jpg` đều đủ ID0–999. PILRGB→Resize cạnh ngắn224 bicubic→CenterCrop224 khớp dev100 cả hai vai100/100 khi dùng **numeric filename i→i**. Mapping theo ordinal của ImageFolder/lexicographic chỉ khớp2/100, nên tuyệt đối không dùng ordinal đó làm FOA ID. Hiện bank độc lập mới chứng minh dev100; chưa có900caption/graph còn lại đã xác minh.

## 2. Chuẩn đầy đủ và bất biến

F = full ERT phải cho update/PNG giống Exp27/28 với fake models cùng seed. Giữ ba surrogate pin, token đầu vào block cuối, centering, normalization, 10 view, photo scales, crop streams, epsilon16, alpha1, mu0, 300 bước, L_E+0.5L_R, REL_COST0.5, hai relation rounds, patch exponent 0.5/(0.5+0.1), node marginal exact, rho_local0.3. Không thêm conflict cost CERT.

Tất cả nhánh của một pair dùng common random numbers: stream ảnh/view/photo theo `(pair,step,view)` và không có arm trong seed. Không đưa thứ tự chunk/lane/session vào seed hoặc fingerprint khoa học. Diagnostic giảm tần suất được phép chỉ khi parity chứng minh không tác động update/RNG.

## 3. Mười nhánh bắt buộc ở mọi mốc

| ID | Thay đổi duy nhất so F | Đại lượng giữ nguyên để đọc được tác động |
|---|---|---|
| F_FULL | Không | Chuẩn ERT, công thức gốc |
| A_NO_LOCAL | rho_local=0; update chỉ gG+gO | 10 view và đích toàn cục như F; diagnostic local không tác động update |
| B_NO_OSR | Bỏ gO khỏi update base | Xem quy tắc norm bên dưới; không đổi target/crop/local teacher |
| C_NO_REL_COST | REL_COST=0, vẫn L_R hệ số0.5 | Cùng node/edge/marginal/solver; cùng số round solver để cân bằng compute |
| D_NO_REL_LOSS | LAMBDA_REL=0, vẫn relation cost trong T | Không xóa edge hay q, giữ T teacher |
| E_BALANCED | Patch exponent=1 thay0.833333… | Node marginal, cost, epsilon/iterations và local norm như F |
| F_UNIFORM_NODE_MASS | b_k=1/(E+4) cho mọi node | Giữ đúng E entity và4scene; thay riêng prior 60/40 |
| G_NO_GLOBAL | Bỏ gG khỏi base, giữ gO | Local norm dùng chuẩn||gG+gO|| như quy tắc bên dưới, không đổi node/target teacher |
| H_SHARED_CROP10 | Giữ10photo view nhưng cả10 dùng adv crop v0 | Target crop streams giữ nguyên; chỉ bỏ đa dạng crop phía ảnh attack, không giảm số forward |
| I_NO_REL_BOTH | REL_COST=0 và LAMBDA_REL=0 | Cùng entity/scene/marginal; cho biết gói relation và tương tác cost–loss khi đối chiếu C,D,F |

Các10nhánh trên đều phải chạy và đánh giá ở S100/S200/S500/S1000 theo yêu cầu. Nhánh F_UNIFORM_NODE_MASS có thể gần như không thay đổi nếu E=6, khi đó 60/40 đã bằng uniform; báo phân tầng theo E, không quy mọi pair là có treatment mạnh.

**Caution về norm khi bỏ G hoặc OSR:** F dùng `g=gG+gO+0.3||gG+gO||/||gL||·gL`. Nếu thay scale thành0.3||gG|| khi bỏO (hoặc0.3||gO|| khi bỏG), thì vừa bỏ thành phần vừa đổi norm local. Để cô lập lực bị xóa, B_NO_OSR và G_NO_GLOBAL giữ local scale0.3||gG+gO||/||gL|| (gradient bị bỏ vẫn tính làm chuẩn norm, không cộng vào update). Ghi rõ chuẩn đo này, không nói gradient đó hoàn toàn không được tính. Có thể bổ sung nhánh RENORM dùng remainingbase để trả lời hiệu quả cấu hình triển khai; không trộn hai câu hỏi. Zero norm dùng clamp/zero-local như F và log thực tế.

## 4. Các đối chứng bổ sung để bao phủ những thành phần còn lại

Nếu yêu cầu “mọi thành phần” theo nghĩa đầy đủ, khóa thêm các nhánh sau và áp dụng ở cả bốn mốc; không chỉ chạy trên sample được chọn sau khi nhìn score:

| ID | Toggle | Giới hạn diễn giải |
|---|---|---|
| J_ENTITY_ONLY | Loại4scene node, entity chia mass1 | Cùng entity heatmap/vector/q/edge; mass redistribution là hệ quả của component removal, không gọi mass-matched scene control |
| K_KMEANS_MATCHED | Thay entity nodes bằng E cụm k-means, vẫn4scene; mass60/40, semi-relaxed và normalization giữ nguyên; tắt cả hai relation | So với core I_NO_REL_BOTH, không so đơn giản trực tiếp F để gán riêng lợi ích entity. Giữ số node E+4 và mass; q/edges không dùng ở hai nhánh |

Tổng khi bật hai đối chứng này là **12 nhánh** (10core+2bổsung). Nếu cần tách photo augmentation, cân bằng local gradient hay target fusion thì phải mở rộng thêm arm riêng, không giả vờ bảng12 đã kiểm tra mọi hằng số:

- L_NO_PHOTO: mọi view identity photometric nhưng10crop giữ nguyên; không đổi target views cùng lúc.
- M_5V: dùng5view đầu; đây là thay cả stochastic estimator và compute, cần báo FLOP/time; equal-forward control10views lặp5crop hai lần nếu muốn phân biệt compute.
- N_FIXED_LOCAL_WEIGHT: lambda local khóa từ gradient norm của clean/step0 trên development0–99 trước khi test; không tune trên held-out/victim. Đây là ablation adaptive strength, không đồng nghĩa gradient-norm matched sau bước0.
- Target image/text fusion cần2×2 source/target riêng; đặt text weight0 thay vì lấy caption VLM đánh giá. Không trộn việc bỏ caption toàn cục với bỏ entity grounding.

Quan trọng: quan hệ hiện tại chỉ dùng adjacency + vị trí tương đối + vector hiệu feature; nhãn động từ như “cutting” không đi vào solver. Không viết claim ablation “relation verb semantics” nếu code chưa có thành phần đó.

## 5. Trình tự milestone và kế hoạch tính toán

Trong mỗi mốc: hoàn tất F ở phần tăng thêm → hoàn tất ablation core ở đúng phần tăng thêm → audit/held-out → caption bốn VLM và judge → khóa bảng milestone. Việc tăng S200 chỉ xử lý pair100–199 cho cả nhánh, không tính lại0–99. Nếu user muốn full1000 trước mọi ablation, có thể đảo lịch nhưng totals không đổi và không được tune ablation từ kết quả F1000.

| Mốc prefix | Cặp mới | Số attack tích lũy,10nhánh | Caption tích lũy,4VLM | Judge tích lũy | Attack giờ lịch ước tính,3lane |
|---|---:|---:|---:|---:|---:|
|100|100|1.000|4.400|4.000|67,1|
|200|100|2.000|8.800|8.000|134,3|
|500|300|5.000|22.000|20.000|335,7|
|1.000|500|10.000|44.000|40.000|671,4|

Đây là **ước tính thô** dùng tốc độ F lịch sử6,714giờ/100pair/3lane cho mọi arm, chưa gồm graph/preflight/evaluation/download/checkpoint; các ablation thực tế có thể nhanh hơn, cần pilot đo từng arm. Core10 ~28,0ngày GPU chạy liên tục; với cửa sổ an toàn9giờ compute/phiên cần khoảng75phiên, chưa cộng đánh giá. F riêng1000 ~67,1giờ (~8phiên9giờ). Full12nhánh:12.000attack,52.000caption,48.000judge,~805,7giờ (~33,6ngày,~90phiên9giờ). Không thể hoàn tất toàn bộ trong một phiên12giờ.

Công thức với A nhánh và Npair: attack=A·N; caption=4·(A·N+N)=4N(A+1), vì mỗi clean target chỉ caption một lần/model/settings/image hash và chia sẻ across arms; judge=4AN. Các con số tích lũy đã bao gồm prefix, không cộng100+200+500+1000 thành1800pair. Cache không làm mất tính độc lập của pair, nhưng score snapshot/revision phải khóa.

## 6. Đánh giá và giả thuyết

- Caption Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B và GPT-5.4 theo pinned protocol thực tế Exp28. Không tự thay model khi lỗi; preflight API trước batch và mở checkpoint trước ảnh đầu tiên. GPT-5.4 là model đã phục vụ ở Exp28, không dùng aliasGPT5 cũ.
- Main metric: AvgSim mỗi pair = mean4VLM; báo ASR>=0.5/>=0.7 và từng VLM. Judgegpt4omini so attack caption với clean-target caption của chính VLM. Invalid/error giữ missing, không score0; số4VLMđầy đủ mới là primary.
- Held-out3encoders đo margin sau ảnh frozen, không điều chỉnh optimizer, graph, rho hoặc chọn arm. Không dùng metric entity recovery bằng cùng graph teacher làm bằng chứng chính về transfer.
- Main contrast F−mỗi ablation, paired by pair, seed0, bootstrapcluster10.000; báo raw effect, CI95 và CI hiệu chỉnh simultaneous/Holm cho family core9 contrasts ở test100–999. Prefix100/200/500 báo interim descriptive; quyết định primary tại1000 hoặc dùng alpha spending đã khóa trước chạy, không lặp kiểm định rồi dừng khi pđẹp.
- Không bắt buộc mỗi thành phần đều “thắng”; zero/negative effect là kết quả. Đặt smallest worthwhile effect+0.01 AvgSim trước test; success claim riêng thành phần cần effect>=0.01 và adjustedCIpositive trên100–999, báo perVLM trái dấu. Primary Ftransfer soMPC nếu muốn cần đủMPC1000ảnh trên đúnghash: không có thì không tuyên bố full1000vượtMPC chỉ từ Exp28n100.
- Một seed chính cho fullmatrix; xác minh độ nhạy ít nhất3attackseeds trên cohort cố định100pair dev (không gọi là1000seedreplicates). Seed bổ sung tính riêng budget, không giả tất cảsample độc lập theoVLM.

## 7. Graph bank và dữ liệu1000 chưa sẵn sàng

Không dùng bốn VLM được đánh giá làm caption bank. Cần một LLaVA độc lập pinrevision trongMoLab để caption source/target900paircòn lại nếu chưacó; mọiweights ởMoLab. Captionbank+graphSHA khóa trướcattack/evaluationtest. Không tải pretrainedweights local.

Có thể tạo graph bằng parser text deterministic/offline từ caption LLaVA, giữ entity spans/attributes và relation nói rõ, schema indicesvalid, >=2entities vàedge khicaptionhỗtrợ. Không tự bịa entity/edge để ép đạt>=2/1; singleentity/noedge được flag và quy tắc lossrelation=0/fallback phải khóa, không loại pair khó sau khi xem outcome. Review toàn bộ exception/ambiguous graph, cùng một subset ngẫu nhiên có seed của graph bình thường; không tuyên bố1000graphđã được duyệt thủ công nếu chỉsample. Cần quyết định rõ parser mới có tạo domain shift so100graph cũ không; graph extraction là preprocessing được version hóa, không nâng cấp tùy kết quả.

## 8. Checkpoint12giờ: yêu cầu khoa học với scheduler/storage

Mỗi unit (arm,pair,seed) được xác định bởi inputRGBsha, captionbanksha, graphsha, toàn bộ method config/pins vàcodehash; hoàn tất chỉ khi PNG+receipt+trace đã kiểm tra và Drive xác nhậnSHA. Phiên/lane/chunk chỉ là orchestration, không đổi unitidentity. Receipt localserver không đủ an toàn vì sandbox có thể bị thu hồi.

Do Fmất~12phút/pair, nên save step100/200 và training-state mỗi25step(~1phút ở3lane), kèm delta/momentum(nếucó), step, RNG states/history để resume exact. Nếu không chứng minh exactresume thì chỉresume ở ranh giới pair và cho phép mất tối đa một pair (~12phút), không gọi partialstate là resumeexact. Không lưu modelweights lênDrive.

Upload ảnh+receipt+trace completedpair ngay, không chờ cả100pair/cảphiên. Gom shard5pair tối đa~1giờ chỉ như archive thứhai, không phải bản an toàn đầu tiên. Ràng buộc unitdone≠Drivesealed thì scheduler giữ pendingupload và không cho đóngphiên; checkpointkhônguploadđược phảipausecompute sau ngưỡngqueuebytes/time. Lưu cả ledger trênDrive sau mỗicommit; rootmanifest chỉ trỏ shard đãverified, không trỏ tạm.

Lập phiêncompute9giờ hoặc deadlinecòn>=90phút, không nhận pair mới khiETA pair+upload+margin vượtdeadline; dành thời gian đóngshard,audit,upload,readbackSHA vàexportnotebook. Khởiđộngphiênmới đọcDriveledger, restore đúnginputs/code/pins+pendingstate cầnthiết, chỉenqueue missing/corruptunits. Tách attack vàVLMcaption sessions vì cảhai~12h vàRAM khácnhau; cleanreference cache tái sửdụng bấtbiến. Phải chứng minh một vòng write/readback+resume trênMoLab/Drive trước300step dài.

Phần storage cụ thể (Drive API/serviceaccount/rclone hay connector, quota/auth/keyhandling) do main/ops lập riêng sau kiểm tra connection khả dụng. Không giả Drive đã mount: lần kiểm tra Exp28 UI ghi “No storage connected”. API từ agent ngoàiMoLab không tự tạo được checkpoint nền khi phiênagent kết thúc; cần cơ chếupload thực thi **bên trong MoLab** với quyền thư mục đích user chấp thuận. Inline dataURI có vai trò dự phòng cho metric/ledger nhỏ, không thay nơi lưuảnhcheckpoint tự động.
