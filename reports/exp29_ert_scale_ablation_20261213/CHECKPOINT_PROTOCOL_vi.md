# Exp29 — giao thức checkpoint và khôi phục qua Google Drive

Ngày 13/12/2026. Trạng thái: **thiết kế, chưa kết nối hay ghi thử lên Drive**. Tài liệu này cụ thể hóa phần lưu trữ của DESIGN_vi.md, IMPLEMENTATION_SPEC.md và STUDY_PLAN.json. Bản phân tích hệ thống dài hơn được giữ tại CHECKPOINT_DESIGN_DRAFT_vi.md.

**Mục tiêu:** mỗi ảnh attack đã hoàn tất phải có bản sao đã kiểm chứng bên ngoài sandbox trước khi được đánh dấu lưu an toàn. Hết phiên MoLab không được làm mất ảnh hoặc khiến chương trình dùng nhầm điểm của một ảnh khác.

## Thư mục và kết nối

Drive root do user cung cấp: https://drive.google.com/drive/folders/1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2 — ID `1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2`.

Ưu tiên **Google Drive Remote Storage của MoLab**, qua adapter fsspec do connection tạo. Không giả định có thư mục mount kiểu `/content/drive`, không tự dựng file ID hay tự đổi quyền chia sẻ. Nếu adapter chỉ đọc hoặc không đáp ứng upload/readback, phải ghi rõ và dùng adapter Drive API đã được xác minh quyền ghi. OAuth/login do user thực hiện khi được yêu cầu; không đưa token, `.env` hay credential vào output hoặc ZIP.

```text
<Drive root>/Exp29_ERT_scale_ablation/
  protocol/<fingerprint>/
    protocol.json, code_bundle_no_weights.zip
    inputs_manifest.json, graphs_manifest.json, environment.lock.json
  objects/<sha256>.zip
  commits/<arm>/<pair_id>/<generation>.json
  sessions/<session_id>/session_manifest.json
  milestones/n0100|n0200|n0500|n1000/
    manifest.json, comparison.json, RESULTS.md, figures/
```

MoLab công bố giới hạn phiên 12 giờ và chỉ bảo toàn có giới hạn cho file upload/cache; generated files trong sandbox không tự được bảo đảm. Remote Storage có hỗ trợ Google Drive, nhưng **thấy connection trong UI không đồng nghĩa đã thử quyền ghi và khôi phục**. [MoLab](https://docs.marimo.io/guides/molab/), [Remote Storage](https://docs.marimo.io/guides/working_with_data/remote_storage/).

## Gate bắt buộc trước production

1. Tạo ZIP thử chứa PNG thật, receipt và manifest SHA.
2. Upload vào đúng root; nhận provider object ID.
3. Đọc lại toàn bộ object qua ID, kiểm kích thước, SHA256 và CRC ZIP; kiểm PNG có byte thực sự bên trong.
4. Kết thúc sandbox thử, mở sandbox mới và khôi phục từ Drive chỉ bằng manifest/object ID; tính lại cùng SHA.
5. Lưu probe receipt. Chưa đạt thì `STORAGE_NOT_DURABLE`, không chạy batch dài.

Không dùng `appProperties.sha256` do client tự ghi làm chứng minh dữ liệu đúng. MD5/checksum do provider trả về là kiểm tra phụ; không thay remote readback SHA256. Không giả định Drive rename hay tên file trùng có tính atomic/unique như filesystem POSIX.

## Commit mỗi pair–arm

Run key là `(method_fingerprint, pair_id)`; fingerprint khóa input RGB/PNG, bank, graph, code, arm toggle, seed, model revision, preprocessing và thông số tối ưu. Lane, session và mốc N không đổi danh tính khoa học. Mapping ảnh dùng numeric ID tường minh, không ordinal của sort từ điển.

```text
GPU hoàn tất step 300
  → ghi/đóng PNG và trace local
  → kiểm PNG RGB224, hash và L∞ ≤ 16
  → ZIP ảnh + receipt + trace + protocol + member hashes
  → upload object bất biến theo SHA
  → đọc lại remote và kiểm SHA/CRC
  → publish commit chứa object ID + SHA + run key
  → đọc lại commit
  → COMPLETE_REMOTE
```

ZIP bắt buộc chứa `adv.png`, `adv_s100.png`, `adv_s200.png` nếu được sinh, receipt và **toàn bộ trajectory**, không chỉ summary. Receipt tính xong ở local là `COMPUTED_LOCAL`; chỉ remote ACK mới được tính `COMPLETE_REMOTE`. Không dọn bản local chưa ACK.

Upload ngay **sau từng pair**, không chờ đủ năm cặp. Có thể compact shard năm cặp sau khi từng artifact đã commit; shard mới cũng phải đọc lại và xác minh trước khi đổi manifest. Không xóa remote artifact đã commit trong thời gian thí nghiệm.

Backpressure: ngừng cấp task GPU mới nếu upload lỗi, quá ba final pair chưa ACK, hoặc artifact cũ nhất chưa ACK quá năm phút. Giữ dữ liệu local, retry có backoff và báo lỗi. Giảm số lane nếu uploader không theo kịp; không bỏ checkpoint để giữ tốc độ GPU.

## Checkpoint giữa một pair và resume

Mỗi 50 bước hoặc tối đa năm phút, và khi drain, lưu checkpoint CPU gồm delta float32 chưa lượng tử hóa, next step, RNG Python/NumPy/Torch CPU/CUDA, seed specification, previous gradient/direction, diagnostic deque/counters, trace offset/hash, thời gian tích lũy và fingerprint. Momentum bằng 0 phải được ghi trong schema. Không có module, model state_dict hay trọng số pretrained trong checkpoint.

Restore model/context trước, rồi restore RNG/state. Test liên tục so với stop/resume phải khớp update, PNG và log tại nhiều điểm cắt. Nếu runtime mới không hỗ trợ resume chính xác, chỉ khởi động lại pair chưa hoàn tất; không chạy lại các pair đã có remote commit hợp lệ. Hai generation checkpoint gần nhất được giữ đến khi generation mới ACK.

Trước khi dùng kết quả đã lưu, kiểm run key, ZIP/member SHA, ảnh cuối step300 và giới hạn nhiễu. Ảnh tái lập 100 cặp cũ chỉ được dùng caption/score cũ khi **exact PNG hash và protocol identity** khớp; nếu không thì là lượt tái lập mới.

## Chia phiên dưới 12 giờ

Đo thời gian từ lúc sandbox được cấp, không chỉ từ khi chạy cell. Khởi đầu tối đa **72 pair–arm task**, ba lane; nhận thêm task chỉ khi P95 thời gian còn lại cộng khởi tạo/upload/drain nằm trong ngân sách. Pilot đo riêng từng ablation; không mặc định chúng đều bằng full ERT.

| Mốc thời gian phiên | Hành vi |
|---|---|
| Trước production | Restore manifests, storage gate, model/input/graph checks, smoke các arm cần chạy |
| 10 giờ 30 | Dừng cấp task/request mới; không bắt đầu model lớn mới |
| 11 giờ | Dừng compute an toàn, ghi/upload partial state, flush caption/judge, drain upload |
| 11 giờ 30 | Audit ACK, ghi queue khôi phục, mirror local và exit; chừa 30 phút trước giới hạn 12 giờ |

Reclaim có thể xảy ra sớm hơn nên deadline không thay checkpoint thường xuyên. Uploader không phụ thuộc browser mở hay bảng output đang render. Mở tab lại chỉ attach job đã có, không tạo supervisor thứ hai. Dùng single writer theo namespace; lease có owner/session/TTL chỉ là khóa hợp tác, không tuyên bố Drive có distributed atomic lock.

## Caption, judge và các mốc N

Mỗi mốc 100/200/500/1.000 chỉ chạy phần prefix mới: Full trước, rồi đủ chín ablation, đánh giá phần còn thiếu và publish bảng khi đủ. Không sinh lại prefix chỉ vì N tăng. Reference clean target của mỗi VLM/pair chỉ sinh một lần theo model pin, prompt/settings, preprocessing và image hash; dùng chung cho mọi arm. Bank xây attack vẫn là LLaVA độc lập.

Attack-caption key có exact final PNG SHA. Judge key có reference/candidate caption SHA, rubric và model/settings. Flush từng API response; sync tối đa 20 rows hoặc 60 giây. Lỗi vẫn thiếu, không thành score 0. Trường hợp response chưa rõ sau crash phải reconcile trước retry; không cam kết phí API exactly-once trong tình huống này.

Chạy từng VLM local trong môi trường pin riêng, một model/job. Held-out và evaluation có thể dùng phiên MoLab riêng sau khi ảnh đã remote commit; không ép toàn bộ chuỗi vào một phiên. API GPT-5.4 và judge không cần giữ GPU nếu stage chỉ làm IO/API. Preflight thực tế trước batch, lỗi auth/quota dừng branch và checkpoint.

## Bản sao phụ và log

Sau mỗi phiên, tải về local các shard đã commit, kiểm SHA/CRC và lưu manifest. Summary data URI nhúng notebook là bản sao phụ, không thay PNG/trace trên Drive. Không đưa weights hoặc bí mật lên Drive hay máy local; weights chỉ ở MoLab và có thể phải tải lại sau reclaim.

Notebook cập nhật khoảng 20 giây: session age/deadline, milestone, arm/lane/pair/step, loss, **computed / remote committed / evaluated**, upload backlog và tuổi artifact chưa ACK, caption/judge counts và lỗi. Không dùng riêng global `complete` để suy toàn bộ study đủ dữ liệu.

**Acceptance:** test kill trước/sau upload và commit; lỗi SHA/partial upload/quota/OAuth; restore sandbox mới; kiểm PNG thật có trong ZIP; không task hoặc cache identity trùng khi resume. Verifier độc lập khóa bundle/hash trước launch. Tài liệu này không có nghĩa các cơ chế trên đã được triển khai hay Drive đã được kết nối.
