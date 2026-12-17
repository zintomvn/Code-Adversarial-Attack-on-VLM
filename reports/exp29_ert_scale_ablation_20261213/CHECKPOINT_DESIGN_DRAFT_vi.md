# Exp29 — thiết kế lưu checkpoint, chia phiên MoLab và khôi phục

Ngày 13/12/2026. Đây là thiết kế hệ thống, chưa triển khai hoặc chạy lại model. Thiết kế khoa học chính hiện chốt `K=10` nhánh bắt buộc (full ERT +9 ablation); công thức ngân sách giữ dạng K để tránh nhầm khi thay đổi phạm vi.

**Thư mục Drive user chỉ định:** https://drive.google.com/drive/folders/1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2 — root ID `1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2`. User cho phép lưu checkpoint trong thư mục này cho các lượt sau; chưa xác minh connection/quyền ghi/readback. Không tự tạo root khác hoặc chuyển quyền chia sẻ.

**Mục tiêu nghiên cứu:** thu đủ ảnh và phép đo của full ERT cùng các ablation trên cohort lồng nhau 100/200/500/1.000 cặp, với cùng input/hash và quy tắc đánh giá. Mất sandbox không được làm mất ảnh đã hoàn tất, trả phí API lặp lại, hoặc làm dữ liệu khôi phục bị coi sai là cùng lượt cũ.

## 1. Ràng buộc đã xác minh

- MoLab cho phiên dài tối đa 12 giờ, và có thể dừng phiên idle quá 90 phút. Không thiết kế chương trình dựa vào việc agent còn mở tab. [MoLab guide](https://docs.marimo.io/guides/molab/).
- Tài liệu hiện tại nói chỉ file upload qua sidebar hoặc cache bằng `mo.persistent_cache` có mức lưu bền giới hạn. File được code tạo trong `/marimo` không tự trở thành bản sao bền. Chính Exp28 đã mất thư mục ảnh cuối sau reclamation. Vì vậy `/marimo` và notebook output chỉ là working copy. [Storage](https://docs.marimo.io/guides/molab/#storage).
- MoLab có Remote Storage cho Google Drive; marimo phát hiện connection `fsspec` và hướng dẫn Google Drive qua `gdrive-fsspec`. Không giả định `/content/drive` hoặc POSIX mount như Colab. [Remote storage guide](https://docs.marimo.io/guides/working_with_data/remote_storage/), [MoLab announcement](https://molab.marimo.io/blog/drive-storage).
- Lần kiểm tra gần nhất của repo ghi **No storage connected**. Thiết kế này không tuyên bố Drive đã kết nối, có quyền ghi, hay đã nhận ảnh.
- Chỉ artifact không chứa trọng số được xuất Drive/local. Model weights và cache pretrained ở MoLab; không đưa `.env`, token OAuth, private key hoặc HF cache vào ZIP.

## 2. Điều kiện bắt buộc trước phiên GPU dài

Kết nối Google Drive của chính user qua Files → Add remote storage. Dùng connection do UI sinh nếu nó có quyền ghi; nếu connection chỉ duyệt/đọc, cấu hình một adapter Drive API/fsspec có quyền ghi được xác minh. Cài package mới và OAuth là bước cấu hình riêng cần theo quyền đã có/approval; không đặt bí mật vào source hoặc notebook output.

Định nghĩa adapter tối thiểu: `put_blob(bytes, object_key) -> object_id`, `get_blob(object_id)`, `publish_commit(json)`, `list_commits(prefix)`. Luôn dùng ID trả về của provider, không tự dựng Drive ID, không tin tên file duy nhất hoặc suy Drive có atomic rename. Drive personal nên dùng user OAuth; service account chỉ dùng khi đã có Shared Drive/quota hợp lệ, không mặc định yêu cầu user tạo service account. Tính năng/quyền ghi cụ thể phải thử trên tài khoản thật; không coi tài liệu remote browsing là chứng minh upload hoạt động. [Upload API](https://developers.google.com/workspace/drive/api/guides/manage-uploads), [gdrive-fsspec](https://pypi.org/project/gdrive-fsspec/).

**Storage admission test**, trước model-backed work:

1. Tạo một ZIP nhỏ chứa ảnh giả, receipt, trace và hash.
2. Upload, đọc lại qua provider ID và kiểm tra SHA256 byte-to-byte; xác nhận không chỉ là một file cache local.
3. Từ process mới, khôi phục ZIP và kiểm tra manifest/CRC/hash.
4. Trong lần thiết lập đầu, kết thúc sandbox thử rồi relaunch, nạp lại connection và khôi phục cùng blob chỉ bằng Drive ID/manifest đã bảo toàn. Không dùng ảnh nghiên cứu cho thử nghiệm này.
5. Đăng nhập/OAuth lại phải do user thực hiện nếu provider yêu cầu; không in token. Quyền ghi chỉ giới hạn thư mục Exp29 nếu adapter hỗ trợ.

Không đạt một mục thì trạng thái `STORAGE_NOT_DURABLE`, **không launch batch dài**. Inline data URI đã chứng minh cứu được số liệu Exp27 nhưng không đủ thay Drive cho hàng nghìn PNG. Dùng nó như bản sao phụ cho manifest/summary nhỏ.

## 3. Cấu trúc Drive và danh tính bất biến

```text
<Drive root 1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2>/Exp29_ERT_scale_ablation/
  protocol/<experiment_fingerprint>/
    protocol.json, code_bundle_no_weights.zip, inputs_manifest.json
    graph_bank_manifest.json, environment.lock.json, cohort_order.json
  inputs/shards/                 # ảnh sạch/caption/graph, không weights
  objects/<sha256>.zip           # immutable byte objects
  commits/<artifact_key>/<generation>.json
  sessions/<session_id>/
    session_manifest.json, environment.json, event_log.jsonl
  milestones/n0100|n0200|n0500|n1000/
    manifest.json, comparison.json, RESULTS.md, figures/
```

`experiment_fingerprint` khóa source/target RGB hashes, caption bank độc lập, graph hash, arm toggle, loss weights, epsilon/steps/seed, surrogate full revision, decoder/processor, code bundle và phép đo. Pair/arm là thành phần của artifact key; lane/session/mốc N không đổi phép tính nên không làm một artifact phải chạy lại. Một kết quả chỉ được dùng cho cohort lớn hơn khi fingerprint khoa học và input/hash giống hệt. Input mapping phải dùng số ID nguyên và manifest explicit, không sort tên file lexicographic; đối chiếu prefix100 với inputExp28hash trước launch.

Hãy dùng `variant + pair_id + fingerprint` làm run key. `N=100` rồi `N=200` không có nghĩa tạo lại 100 cặp đầu. Các checkpoint từ lượt cũ có hash khác được đặt trong lineage khác, không ép receipt cũ thành thành công mới.

## 4. Giao thức commit ngay khi mỗi cặp xong

Với một cặp và nhánh, thứ tự:

1. Ghi `adv.png` bằng temp file → đóng → atomic replace **local**; kiểm tra RGB224, epsilon sau lượng tử hóa, finite và step=300.
2. Flush trace, tạo receipt `computed_complete` với image SHA, input SHA, graph/code/model IDs và thời gian.
3. Tạo ZIP `pair_<arm>_<id>_<fingerprint>.zip`: **bắt buộc có PNG cuối thật**, receipt, toàn bộ JSONL, checkpoint 100/200 nếu có, metadata đủ tái lập. Không chỉ ghi final metrics như summary Exp28.
4. Uploader ưu tiên cao gửi ZIP ngay, không chờ hết 5 hay 100 cặp. Upload dưới object key từ SHA256, đọc lại remote **toàn bộ** và so SHA. `appProperties.sha256` tự ghi hoặc MD5 trong metadata không thay thế phép đọc lại và tính SHA256; checksum trong metadata chỉ là chỉ dấu hỗ trợ.
5. Ghi immutable commit chứa object ID/hash/size/item list. Chỉ ghi `persisted_complete` sau khi đọc lại commit và object thành công. Provider listing có thể trễ; ID trực tiếp và hash là nguồn thật.
6. Scheduler chỉ tăng cột `Drive committed` sau ACK. `GPU computed` là cột riêng. File có receipt nhưng chưa có Drive ACK vẫn là `UNCOMMITTED`, không được dọn hoặc tính đã lưu an toàn.

Compaction ZIP 5 cặp chỉ là tối ưu quản lý về sau: upload và xác minh shard rồi mới thay manifest tham chiếu; không trì hoãn bản sao đầu tiên. Giữ object cũ ít nhất đến khi milestone audit và bản local mirror đã xác minh. Không xoá theo wildcard hoặc theo thời gian mà không kiểm manifest.

**Backpressure:** lỗi Drive thì retry có backoff và log không chứa token; backlog tối đa 3 cặp hoặc blob lâu nhất 5 phút chưa ACK. Chạm một trong hai ngưỡng: không nhận pair mới, hoàn tất/upload pair đang chạy hoặc lưu in-progress state, rồi pause. Không để GPU tạo hàng trăm ảnh chưa được bảo toàn. Đo upload p95 ngay trên pilot 5 cặp; nếu băng thông không theo kịp, giảm lane count trước batch, không bỏ checkpoint.

Mỗi 5 cặp `persisted_complete`, tải ZIP/shard tương ứng về local và kiểm SHA, lưu trong ignored outputs cùng manifest. Mirror local là bản thứ hai; Drive ACK phải do supervisor thực hiện độc lập với browser/agent. Không coi click download hoặc output có đường dẫn là đã có byte local.

## 5. Resume giữa một pair — đề xuất cần test trước áp dụng

ERT hiện tại chỉ skip pair hoàn tất; `attack_pair` khởi tạo delta=0, nên **chưa có step-level resume**. Bổ sung là thay đổi điều phối, phải có parity test liên tục-vs-resume, không tự tuyên bố đã hỗ trợ.

Sau mỗi 50 bước (~2 phút theo tốc độ cũ) và khi nhận tín hiệu drain, lưu checkpoint CPU nhỏ:

- `next_step`, delta float32 không lượng tử hóa; source/input/graph/protocol hashes.
- RNG Python, NumPy, Torch CPU và CUDA của từng device; seed dùng cho crop/photo; restore RNG **sau** model/context initialization.
- Previous total gradient và applied direction phục vụ log; deque `deltas` và `abs_steps` cho path-efficiency25, các hash ảnh s100/s200 đã lưu; số elapsed cộng dồn.
- Trace offset, last row key/hash, completed diagnostics/panels, checkpoint generation và hash. Truncate phần trace chưa commit sau crash; cấm duplicate hoặc mất step.
- Momentum hiện bằng0, không có optimizer state ngoài delta; nếu arm nào bổ sung optimizer, checkpoint phải đổi schema và chứa state tương ứng. Không lưu autograd graph hoặc model weights.

Không cần lưu target/context tensors nếu tái tạo xác định và parity test chứng minh; nếu có cache dẫn đến khác RNG hoặc tensor, phải lưu tối thiểu dữ liệu context cần thiết hoặc khởi tạo rồi khôi phục chính xác. Serialized tensors chỉ nạp từ checkpoint tin cậy, kiểm hash/schema, dùng safe format thay pickle tùy tiện.

Giữ hai generation in-progress mới nhất trên Drive, mỗi generation upload/readback ACK; mới ACK xong mới retire generation cũ. Worker chết thì resume từ generation mới nhất có SHA/trace hợp lệ. Nếu GPU/runtime khác làm ảnh không byte-identical, ghi lineage `reproduced` và re-evaluate ảnh mới; tuyệt đối không gán score/caption cũ cho PNG khác hash.

## 6. Cắt phiên dưới 12 giờ

Thời gian tính từ sandbox start, không từ lúc cell được run. Đồng hồ session phải ghi UTC do server lấy, deadline monotonic trong process và session ID duy nhất. Không phụ thuộc browser tiếp tục mở.

| Thời điểm | Hành vi |
|---|---|
| T0–T0+1h | Khôi phục manifests, xác minh storage, thư viện/cache; smoke đúng các arm sẽ chạy; 3-lane memory check |
| T0+1h–T0+10h30 | Attack hoặc một stage đánh giá đã định; scheduler chỉ nhận task có p95 hoàn tất + upload nằm trước drain; có thể dừng sớm hơn nếu dự đoán không đủ thời gian |
| T0+10h30 | Ngừng nhận task mới. Caption/judge ngừng cấp request mới khi không đủ retry budget; chỉ drain task đang chạy |
| T0+11h | Soft stop compute: save/ACK tất cả pair checkpoint, hoàn tất in-flight API có timeout; flush rows, audit remote manifest, mirror local, đóng worker và ghi resumable queue |
| T0+11h30 | Exit supervisor an toàn sau ACK; buffer30phút trước hard12h. Không restart kernel để kéo dài giới hạn |

Đây là policy an toàn, không bảo đảm MoLab không thu hồi sớm. Cần fault-injection kill process ở bất kỳ bước nào vì reclaim có thể đến trước deadline. Session plan nên nhận **60–90 pair–arm tasks** sau pilot, không mặc định nhồi N=200 hay cả1.000 vào một phiên. 100 full ERT trước đây ~6,714h attack với ba lane; tải weights và IO có thể làm một session dài hơn dự đoán.

Nếu Drive outage sát deadline: snapshot ảnh/partial state lên data URI dưới2MB theo nhiều shard và tải local ngay là emergency fallback; chỉ gọi restored sau decode/SHA/CRC. Không in một base64 payload hàng chục MB vào log bình thường. Không dọn working copy khi chưa có ít nhất một remote/local ACK hợp lệ.

## 7. Lịch stage theo các mốc lồng nhau

Đúng thứ tự user yêu cầu cho mỗi mốc N:

1. Chạy full ERT cho prefix mới tới N, upload từng pair ngay.
2. Chạy các ablation của prefix còn thiếu tới N, cũng upload từng pair. Scheduler có thể round-robin theo arm cho cùng một shard để tránh so sánh các arm giữa môi trường khác nhau; vẫn báo riêng full-ERT milestone trước.
3. Sau khi attack artifacts của mốc đã commit, chạy readout held-out và đánh giá bốn VLM, rồi judge, phân tích và xuất milestone result. Đây có thể là nhiều phiên đánh giá riêng, không buộc nhét cả attack và caption trong cùng 12h.
4. Chỉ chuyển mốc tiếp theo khi manifest của mốc trước đầy đủ hoặc có quyết định ghi rõ. Không dùng kết quả để tinh chỉnh loss giữa các mốc. Restore từ Drive rồi tiếp tục task thiếu; mốc tăng không làm chạy lại prefix.

Attack artifacts phải bền trước chờ stage caption; điều này sửa nguyên nhân mất PNG của Exp26/28. Các stage đánh giá đọc ảnh từ Drive vào cache local tạm rồi xác minh SHA. Có thể chạy API GPT-5.4/judge trên CPU session riêng sau khi ảnh đã commit để không giữ GPU đắt cho IO; vẫn là MoLab, không đưa weights về máy local.

Nên chạy VLM local theo model-major cho shard đã commit, một model trên GPU/lần, để ít load lại weights. Không đổi pin/quantization giữa shard. Clean-target reference caption của từng VLM/pair chỉ sinh **một lần** và dùng lại cho mọi arm/mốc khi model+prompt+imagehash khớp. Caption bank LLaVA xây attack là namespace riêng.

## 8. Caption/judge idempotency và Drive checkpoint

Caption key: `{model full revision, generation settings, prompt SHA, image PNG SHA}`; row giữ pair/arm/fingerprint mapping, actual resolved model, response status/token usage; cache không dựa vào tên file. Judge key thêm `{reference caption SHA, candidate caption SHA, rubric SHA, judge model+settings}`. Một clean target chung có thể có nhiều pair mapping nhưng chỉ dedup khi đúng byte/hash và policy đã khóa.

Mỗi response thành công flush row và upload commit nhỏ ngay hoặc tối đa30giây/10rows. Retry lỗi phải cache history nhưng không biến failed outcome thành score0. Khi restart, đọc commits/hash, bỏ qua đúng key đã thành công. Dùng một writer cho mỗi output namespace; không khởi chạy cùng API job từ hai tab. Drive không có file-name uniqueness, nên lock chỉ là lease hợp tác có owner/session ID và TTL; single-supervisor admission là bắt buộc, không giả định lock phân tán có atomic compare-and-swap.

Budget với K nhánh và1.000pair, không chạy lại prefix: `K×1000` ảnh attack; mỗi VLM `1000 clean refs + K×1000 candidates`; bốn VLM `4000(K+1)` caption; judge `4000K` điểm. VớiK10 là44.000caption,40.000judge. GPT-5.4 riêng11.000caption; gpt-4o-mini40.000judge. Đây là số outcome duy nhất, số API attempt có thể lớn hơn vì retry. Không ước phí bằng giá nhớ cũ; lấy pricing/token usage hiện hành khi lập admission chạy.

## 9. Ngân sách thời gian và dung lượng

Từ `ERT_RERUN_TIME_ESTIMATE.json`:100pair fullERT trên3lane có lane active tối đa24.170,27s =6,714h. Ngoại suy tuyến tính chỉ là baseline dự trù, không phải benchmark của ablation:

| Tổng unique pair trong full ERT | Attack-only gần đúng |
|---:|---:|
|100|6,7h|
|200|13,4h|
|500|33,6h|
|1.000|67,1h|

K10 nhánh nếu cùng chi phí full ERT:~671,4h attack-only, khoảng75phiên với9h hữu ích/phiên, **chưa tính evaluation, tải weights và IO**. Các ablation bỏ local có thể nhanh hơn; pilot đo p50/p95 từngarm và thay ngoại suy. Các mốc100+200+500+1000 là report từ prefixcache, không tổng1.800pair mỗiarm.

PNG224≈50–150KB chỉ là mức kế hoạch:K10×1000finalPNG khoảng0,5–1,5GB. Ba checkpoint PNG/pair~1,5–4,5GB; JSONL30.000step/100pair thường lớn hơn PNG, phải đo10pair đầu. Tính capacity `compressed_bytes_per_pair_p95 × K ×1000 ×1.3` cộng inputs, captions, traces và manifests; không cấp quota dựa vào summaryZIP<2MB. Giữ raw đầy đủ trên Drive, summary/figure nhỏ riêng cho notebook và local.

## 10. Acceptance tests trước launch Exp29

- Kill worker ở step49/50/51 và ở step299/300; resume trace phải đủ1..300 đúng một lần và parity PNG/loss với continuousrun trong cùng môi trường.
- Kill sau compute trước upload, giữa upload, sau blob trướccommit, saucommittrước localACK: khôi phục không mất PNG, không dùng blob thiếu và không tạo hai successfulrun identities.
- Ngắt Drive/expire OAuth/quota đầy; scheduler pause trướcbackloglimit, không tiếp tục đốt GPU không có durableACK.
- Recreate sandbox; restore từ Drive alone được finalPNG, rawtrace, graphs/config và queue; weights chỉ fetch lại trongMoLab.
- API transientfailure/timeout sauserverresponse: outcome/cacheidentity rõ, tối đa retry đúngpolicy, không rơi về0; sharedcleanref không bị sinh lại theoarm.
- Summary ZIP thật phải chứa image bytes hoặc trỏ tới objectID đã ACK; test không chấp nhận receipt/metrics thay PNG. Tải local5pairshard rồi SHA/CRC readback.
- Log20s hiện đồng thời `computed / persisted / evaluated`, Drive pending age, session deadline, currentarm/pair/step, caption/judgecounts và errors. UI phải báo nổi bật nếu `computed > persisted`.

**Điều kiện chạy:** verifier độc lập PASS khoa học+storage/faulttests, Drive ACK qua sandbox restart, đủ permission/quota và đã chốt input/graph bank1.000pair. Chỉ khi đó mới bắt đầu tái lập100pair cũ; không dùngoldASR cho PNGmới kháchash.
