# Exp31 — hướng dẫn runner một file và checkpoint Drive

**Bản nháp lệnh CLI, chờ đối chiếu runner mới.** Builder đang viết file độc lập. Các tên cờ trong mục lệnh bên dưới là hợp đồng đề xuất, chưa phải CLI đã kiểm. Khi có mã, phải thay bằng tên thật và đối chiếu `--help` trước khi dùng. Không áp dụng tài liệu này để sửa hoặc restart PID1830 đang chạy.

Mục tiêu nghiên cứu: chạy ERT gốc300bước trên FOA0–199 và đo độ nhạy10biến thể OFAT trên0–99, giữ nguyên augmentation và model revision của Exp28. Surrogate CLIP tối ưu; held-out/VLM đo sau khi khóa tham số. Caption bank LLaVA độc lập; reference benchmark là caption đích sạch của chính VLM được đánh giá, judge gpt-4o-mini. Runner này không gọi caption hoặc judge API.

## File, dữ liệu và danh tính lượt chạy

File dự kiến: `exp31_longrun.py`. Chỉ file điều khiển chạy phải độc lập; ảnh, caption bank và graph vẫn là input release có manifest/hash. Không gộp model weights vào file hoặc archive. Tất cả model và smoke/model sanity chạy trong MoLab, cache tại đường đã chỉ định trong MoLab.

Release hiện hành có200cặp0–199, SHA bundle `4849ed1f5397cc17f4c13a8c3043d4c50e1109ed86d3b6c9e3c66837a54f0cc1`. Trong notebook v3, release đã kiểm nằm tại `/marimo/exp31_bundle_20261214/exp31/release`. Không dùng release200 để tuyên bố đã chuẩn bị canonical1.000cặp. Bank/graph0–999 đã audit; canonical PNG/manifest cho200–999 vẫn phải được chuẩn bị và khóa trước mở rộng.

Range dùng quy ước **đầu gồm, cuối không gồm**: `[0,200)` là200cặp, `[0,100)` là100cặp. Tên range, số máy, lane và đường lưu không được làm thay đổi fingerprint khoa học của cùng pair/config. Fingerprint phải khóa ảnh/caption/graph/code/model revisions/seed/budget/tham số. Máy khác chỉ nhận range không giao nhau; không chạy hai process cùng ghi một pair/config.

## Kết nối Drive thật, không giả định mount

Thư mục Drive user đã chỉ định: [mở thư mục](https://drive.google.com/drive/folders/1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2). UI notebook hiện báo **No storage connected**. Chưa xác thực, chưa thử ghi/đọc lại; không coi Drive là sẵn sàng.

MoLab đang có `gdrive-fsspec==0.4.2.dev97+gb9d22694a`. Đã đọc chữ ký thực của SDK; đoạn sau dùng tham số được hỗ trợ:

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

Thao tác UI tương ứng: Files → Remote Storage → Add remote storage → Google Drive → để trống Service Account JSON → Add. MoLab chèn cell tạo `GoogleDriveFileSystem`; thêm `root_file_id` như trên để giới hạn root của filesystem vào đúng thư mục. Đây là fsspec, không tạo `/content/drive` hoặc thư mục POSIX.

Ưu tiên credential cache trong MoLab. Nếu cache không dùng được, user phải hoàn tất URL OAuth/console do SDK cung cấp với tài khoản có quyền ghi thư mục. `token="browser"` yêu cầu xác thực mới và theo tài liệu SDK sẽ thay cache token cũ; chỉ dùng khi cần. Không đọc credential từ máy local, không gửi token/code OAuth vào báo cáo, log hoặc checkpoint.

Sau xác thực, kiểm danh sách root bằng `fs.ls("", detail=True)`. Một đường con ví dụ là `Exp31_ERT200_OFAT100/`; nó tương đối với `root_file_id` ở trên. Phải tạo object kiểm chứa PNG thật và manifest, đóng handle, mở lại toàn bộ bytes, soSHA256/CRC trước batch dài. Kiểm local `/marimo` không thay cho remote readback. Không cần hủy phiên đang dùng để thử kết nối.

## Yêu cầu checkpoint và log

Runner mới cần log mỗi20giây, kể cả trong bước lâu hoặc đang sync: thời gian/ID máy, config/pair, bước đã commit, loss gần nhất, ảnh adv/checkpoint, trạng thái upload/readback và lỗi. Không báo chỉ PID như đã hoàn tất.

Checkpoint giữa cặp cần lưu delta và chỉ số bước tiếp theo, fingerprint, trạng thái RNG Python/NumPy/TorchCPU/CUDA, cùng trạng thái cần cho trace liên tục: gradient/direction trước, deque hiệu suất đường đi và context/measurement đúng cấu hình. Ảnh adv lượng tử hóa là bản xem; không thay delta chính xác để tiếp tục tối ưu.

Ghi mỗi generation bất biến vào tệp tạm → flush/fsync → thay thế nguyên tử trong filesystem local; chỉ cập nhật `latest` sau khi generation đã kiểm hash. Có generation trước làm fallback. Khi Drive sync, upload object đầy đủ → đóng → đọc lạiSHA → ghi commit/ACK; mất kết nối giữa các bước không được đánh dấu đã lưu an toàn. Trace sau checkpoint cần được cắt về đúng bước đã commit trước khi nối tiếp, không lặp hoặc mất bước. Các API Drive không được giả định rename atomic như POSIX.

Không tự tải từng checkpoint hoặc ảnh về local. Drive là đích cho checkpoint đầy đủ và ảnh adv. Nếu user yêu cầu tải sau này, chỉ xuất ZIP tích lũy theo shard/range, không kèm model cache hoặc credential.

## Lệnh dự kiến — sẽ thay bằng CLI thật của builder

Các lệnh sau mô tả đúng workload cần hỗ trợ; **chưa chạy cho đến khi tên file/cờ đã được đối chiếu mã**. Chúng không phải lệnh của runner PID1830 đang hoạt động.

```bash
python exp31_longrun.py --help

# Chỉ kiểm input/fingerprint/storage; không chạy model.
python exp31_longrun.py --mode preflight --release /marimo/exp31_bundle_20261214/exp31/release --drive-folder-id 1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2

# ERT gốc200cặp,0..199; baseline0..99 dùng chung cho tuning.
python exp31_longrun.py --mode run --release /marimo/exp31_bundle_20261214/exp31/release --config baseline --start 0 --end 200 --steps 300 --resume --log-seconds 20 --drive-folder-id 1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2

# Tuning100cặp: chỉ10biến thể OFAT,không chạy lại baseline đã khớp fingerprint.
python exp31_longrun.py --mode tune --release /marimo/exp31_bundle_20261214/exp31/release --start 0 --end 100 --steps 300 --resume --log-seconds 20 --drive-folder-id 1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2

# Ví dụ chia ERT200 lên hai máy; cùng release/config/seed,các range không giao nhau.
python exp31_longrun.py --mode run --release RELEASE --config baseline --start 0 --end 100 --steps 300 --resume --log-seconds 20 --drive-folder-id 1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2
python exp31_longrun.py --mode run --release RELEASE --config baseline --start 100 --end 200 --steps 300 --resume --log-seconds 20 --drive-folder-id 1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2

# Mở rộng1.000cặp chỉ sau khi input release1000 đã khóa và kiểm đủ.
python exp31_longrun.py --mode run --release RELEASE1000 --config baseline --start 0 --end 1000 --steps 300 --resume --log-seconds 20 --drive-folder-id 1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2
```

Trong CLI thật, bắt buộc bổ sung deadline/thời gian tối đa của phiên và khoảng lưu checkpoint cụ thể. Không chạy nguyênrange200/1.000 như cam kết sẽ xong trong12giờ. Scheduler ngừng dispatch trước deadline đủ thời gian checkpoint/upload/readback và thoát; phiên sau tiếp tục đúng config/range từ commit hợp lệ. Baseline và10biến thể trên100cặp tạo1.200endpoint tổng khi baselineERT200 được dùng chung, tương ứng360.000bước.

## Kiểm chứng cần được báo rõ

Module lưu trữ đã viết tại `experiments/exp31_ert200_tune100_20261214/longrun_checkpoint.py`, SHA256 `f6d125367594be68d3f74231a0de0a4ebf5d922eb3d9908e9ac801057053a236`. Nó chỉ dùng thư viện chuẩn, không nạp hoặc deserialize state/model. API nhận `state_bytes`, trace prefix, PNGadv và artifactPNG/JSON/text tùy chọn; checkpoint trả lại các bytes đã kiểmSHA cho caller.

Đã chạy `python -B -m unittest discover -s tests -p test_exp31_checkpoint_store.py -v`: **12/12 đạt**, không model/mạng. Kiểm gồm lỗi upload tại từng giai đoạn, readback hỏng không được tạoCOMPLETE, crash trước rename, generation mới hỏng fallback về bản cũ, mấtLATEST không mất bản hợp lệ, outage không bị hiểu nhầm là chưa cócheckpoint, tracegap/nonfinite và đường thoátroot/tệpweights bị từ chối. Đây là kiểm local/mocks; chưa kiểmGoogleDrive thật hoặc resumeGPU, chưa thay cho kiểm bản runner một file sau khi nhúng.

Kiểm CPU có thể xác minh parser/range/fingerprint, serialization, tệp generation hỏng/fallback, crash giữa write vàACK, hash/trace alignment và mô phỏng Drive. Nó không chứng minh CUDA/RNG resume parity hoặc quyền ghi Drive thật.

Model sanity chạy riêng trong MoLab sau review: cùng pair/config/budget ngắn, một lượt chạy liền và một lượt ngắt tại bước đã checkpoint rồi restart ở process mới. So delta/RNG/PNG và trace từng bước, bỏ trường thời gian khi so trace. Phải giữ cả diagnostics ở bước ngắt và lịch crop/photo. Ghi rõ strict pixel equality hay sai số được dùng; không gọi PASS khi chỉ cùng số bước. Không dừng, restart hoặc chuyển đổi code/output của PID1830 để làm bài kiểm này. GPU đủ bộ nhớ và deadline mới được chạy song song; nếu chưa đủ bằng chứng tài nguyên thì chỉ hoàn tất reviewCPU trước.

Trạng thái và artifact thực tế: [EXECUTION_STATUS_vi.md](EXECUTION_STATUS_vi.md). Bản hướng dẫn sẽ được chốt bằng SHA file, output `--help`, kết quả CPU và giới hạn kiểm MoLab/Drive sau khi builder cung cấp mã.
