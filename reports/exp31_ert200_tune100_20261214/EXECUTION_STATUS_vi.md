# Exp31 — trạng thái ERT200 và tuning100 trên MoLab

Cập nhật 14/12/2026, 16:05 UTC (23:05 Bangkok). Mục tiêu: tái lập ERT gốc300bước trên FOA0–199 và khảo sát10biến thể OFAT trên0–99; dùng chung baseline mới cho tuning. Surrogate CLIP tối ưu; held-out/VLM chỉ đánh giá sau khi khóa cấu hình. Giao thức benchmark dùng caption đích sạch của chính từng VLM làm reference và gpt-4o-mini chấm; không có caption/judge API trong runner này.

**Đã chạy production shard đầu tiên**, không còn bị chặn ở setup. [Notebook v3 hiện có](https://molab.marimo.io/notebooks/nb_SE9dnUXnds8sPEC2PGsupG) được giữ nguyên; không sửa hoặc restart Exp30.

- PID1830, bắt đầu `2026-12-14T14:55:43.492490+00:00`.
- Cấu hình `baseline`, cặp0–49,300bước/cặp, một process, cache-only. Chỉ shard này được launch; baseline50–199 và10biến thể0–99 chưa tự khởi chạy.
- Root `/marimo/exp31_bundle_20261214`; output `run/`; log `baseline_shard00.log`; launch record `baseline_shard00_launch.json`.
- `--max-pairs 50 --export-every 1 --pair-eta-minutes 8 --deadline-utc 2026-12-14T23:30:00Z`. Runner ngừng nhận cặp mới nếu thời gian còn lại không đủ ETA+buffer30phút; tiếp tục theo fingerprint ở ranh giới cặp, cặp dở chạy lại từ đầu.
- Kiểm trực tiếp16:05:11UTC: **18cặp hoàn tất, ID0–17**,18PNG/18receipt complete/18ZIP checkpoint; cặp18 đang ở bước109/300. PID1830 vẫn chạy sau1giờ09phút; log gần nhất không có lỗi. Đây là endpoint300bước thực, tách biệt smoke.

**Đã lưu ngoài sandbox đủ18checkpoint production hoàn tất.** Toàn bộID0–16 đã tải local trong [ZIP tích lũy](../../outputs/exp31_ert200_tune100_20261214/checkpoints/production_completed_0017.zip),20.191.922byte,SHA256 `3760e10a580290f5945bbf68296fdd2c8ac1b4a4342c2c1e7b36b98e1389446d`;17ZIP con cũng được giữ riêng. [Audit17cặp](../../outputs/exp31_ert200_tune100_20261214/checkpoints/PRODUCTION_0017_LOCAL_AUDIT.json) đạt CRC ngoài/trong, mọi memberSHA, fingerprint,17PNG RGB224/L∞≤16 và5.100dòng trace hữu hạn, liên tiếp1–300.

Cặp17 hoàn tất trong lúc tải bản tích lũy cũng đã tải riêng và kiểm tương tự: `checkpoints/baseline_0017_0017_2026-12-14T160348Z.zip`,1.055.910byte,SHA256 `b88f3a2dbc064093a2511d85770402e41a0e78bff924c7f41f719c4701b400d2`; [audit cặp17](../../outputs/exp31_ert200_tune100_20261214/checkpoints/PRODUCTION_0017_SINGLE_LOCAL_AUDIT.json). Tổng bản sao ngoài sandbox đã kiểm là18PNG,18receipt và5.400bước production. Lần kiểm này không dừng process hoặc khởi chạy shard mới.

Khả năng tiếp tục hiện tại là **theo cặp hoàn tất**: receipt/fingerprint đúng và SHA PNG khớp thì bỏ qua cặp đó; export manifest kiểm hash các tệp khi restore. Không có checkpoint delta/optimizer giữa300bước; nếu mất phiên ở cặp18 chưa xong thì cặp18 chạy lại từ bước0. Tệp trace đang ghi không được gọi là checkpoint tiếp tục giữa cặp. Các cặp hoàn tất sau mốc kiểm này chỉ được coi đã lưu ngoài sandbox khi tải và xác minh tiếp.

Bundle đã upload vào notebook bằng18chunk2MiB rồi ghép lại, tránh POST upload35,98MB bị treo. Archive gốc35.975.424byte, SHA256 `4849ed1f5397cc17f4c13a8c3043d4c50e1109ed86d3b6c9e3c66837a54f0cc1`;415member hashes/CRC đạt. Bootstrap trong MoLab xác nhận200cặp,400PNG,1.200task và24shard, không nạp model ở bước dry-run.

Bank/graph không còn thiếu100–199. [Audit chuyển đổi](BANK_GRAPH_AUDIT.json) xác nhận1.000graph, caption parity và graph0–99 khớp Exp28. [Audit ảnh bank](BANK_IMAGE_AUDIT_100_999.json) kiểm1.800/1.800dòng100–999 không lỗi. Review900graph gồm893 `y` và7 `changed` đều khớp release. Không sinh lại caption hoặc bịa edge để qua gate.

**Smoke và bản lưu ngoài sandbox đã đạt.** Ba CLIP đúng revision đã tải và nạp thành công trực tiếp trong MoLab, cache `/marimo/exp31_model_cache`; không có trọng số trên local. Smoke PID1040 chạy baseline cặp0 và100,3bước, hoàn tất14:52:13UTC; thời gian mỗi cặp4,3/3,2giây chưa gồm tải/nạp model. Hai receipt complete,6dòng trace liên tiếp/hữu hạn,2PNG RGB224 đúngSHA và L∞=3 đều được tính lại trên local từ artifact tải thật.

Artifact local: `outputs/exp31_ert200_tune100_20261214/exp31_smoke_verified_export.zip`,3.561.009byte,SHA256 `0aa5e3054af3a40a3eb7831b4628e20e9deb6fe0f97c42be1fb8eb643d205c2d`; [audit local](../../outputs/exp31_ert200_tune100_20261214/SMOKE_LOCAL_AUDIT.json). ZIP probe PNG+manifest93.036byte cóSHA `5c06f96a9619de57c506fec4e3a5ddb545d724b49dd9bea04ae97afc85338f24`, đã tải local và kiểmCRC/hashPNG. Đường export dataURI giữ bytes trong output và tải về local đã hoạt động; link `@file` riêng không được coi là bản lưu bền vững.

Remote Storage hiện chưa kết nối; chưa ghi nhận Drive đã sẵn sàng. Runner hiện tại tạo ZIP thật sau mỗi cặp trong sandbox; ZIP chỉ trong `/marimo` chưa có trạng thái bền vững. Không đặt thêm yêu cầu phải hủy sandbox để thử restore.

**Thay đổi yêu cầu lưu trữ sau16:08UTC:** dừng mọi tải từng checkpoint/từng file về local. Giữ nguyên19checkpoint production ID0–18 đã được tải và kiểm; cặp18 cóZIP999.699byte,SHA256 `6dfe7a348c445e61be37545a012898916e18469fa44893fdcc3eb48fa3bbbcf5`, [audit](../../outputs/exp31_ert200_tune100_20261214/checkpoints/PRODUCTION_0018_SINGLE_LOCAL_AUDIT.json). Quan sát16:08:25UTC:19cặp hoàn tất, cặp19 bước67, PID1830 còn chạy. Các bản xuất mới ưu tiên Drive gồm checkpoint đầy đủ và ảnh adv; nếu cần tải local sau này thì chỉ ZIP tích lũy theo shard/range theo yêu cầu user. Không có tải mới sau thay đổi này.

Kết nối Drive được kiểm tra bằng giao diện và đọc SDK, **không xác thực hay ghi Drive**. UI báo `No storage connected`. Gói `gdrive-fsspec` cài trong MoLab là `0.4.2.dev97+gb9d22694a`; chữ ký thực hỗ trợ `root_file_id`, `token`, `access`, `auth_kwargs`. Đây là fsspec filesystem, không có bằng chứng mountPOSIX như `/content/drive`.

Mẫu kết nối đúng với thư mục user đã chỉ định, chạy trong MoLab sau khi xác thực sẵn sàng:

```python
from gdrive_fsspec import GoogleDriveFileSystem

fs = GoogleDriveFileSystem(
    root_file_id="1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2",
    token="cache",
    access="full_control",
    auth_kwargs={"use_local_webserver": False},
    use_listings_cache=False,
    skip_instance_cache=True,
)
```

`root_file_id` đặt thư mục đó làm root rỗng của `fs`; đường con là tương đối với root này. Nếu credential cache không dùng được, bước xác thực tương tác phải do user hoàn tất qua URL OAuth/console do SDK cung cấp. `token="browser"` là lựa chọn xác thực mới; tài liệu SDK đã cài ghi rõ nó thay token cache cũ, nên không tự ép chế độ này khi chưa cần. Không dùng credential từ máy local, không ghi token vào log/checkpoint. Chỉ sau khi đọc đúng root và ghi→đóng→đọc lại bytes kiểmSHA mới được xác nhận quyền ghi; khi sync thực nghiệm, cần hash/ACK cho object checkpoint/PNG thực, không chỉ một probe. New runner và các lệnh CLI sẽ được kiểm độc lập khi builder cung cấp, không thay thế code/output của PID1830.

Toàn kế hoạch gồm200baseline+1.000variant=1.200endpoint,360.000bước,24shard50cặp. Thứ tự còn lại: baseline50–199 rồi10biến thể trên0–99. Lịch dài phải qua nhiều phiên dưới12giờ; deadline hiện tại giữ phiên đầu dưới9giờ tính từ allocation mới. Tốc độ20bước đầu chỉ dùng theo dõi, chưa phải ETA toàn bộ200 hoặc toàn grid. Sau checkpoint shard đầu sẽ đo lại thời gian thực để lập lịch tiếp.

Tài liệu liên quan: [kế hoạch](PLAN_vi.md), [helper setup](SETUP_FILES_vi.md), runner `experiments/exp31_ert200_tune100_20261214/run_exp31.py`.
