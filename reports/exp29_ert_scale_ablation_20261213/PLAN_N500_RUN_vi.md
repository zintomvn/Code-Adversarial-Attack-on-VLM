# Exp29 giai đoạn N500 (Full ERT, cặp 200–499) trên MoLab: kế hoạch chạy

Ngày 19/12/2026. Người lập: Opus (planner). Trạng thái: **kế hoạch, chưa triển khai, chưa chạy gì trên MoLab/GPU/API**.
Nhãn bằng chứng: **MEASURED** (đo, có file), **READ** (đọc trong repo/docs), **INFERRED** (suy luận), **UNVERIFIED** (chưa kiểm, có probe).

## 0. Quy tắc không thương lượng

1. Trọng số và mọi lần chạy có model (kể cả smoke) **chỉ trên MoLab**. Không tải trọng số về máy local.
2. Tài khoản MoLab: **minhducc2kg@gmail.com**, Chrome **"Browser 2"** (deviceId `4f341c68-00bd-4520-a213-d37aee2e180c`, user xác nhận 19/12). Operator đọc tên tài khoản trên trang MoLab trước mọi thao tác; không phải minhducc2kg thì dừng và báo cáo.
3. Không mở, sửa, chạy hay dừng notebook/tiến trình mà ta không tạo. Notebook cũ thời Exp28/29 trên minhducc2kg chỉ được **liệt kê ở chế độ đọc**; muốn dừng cái nào phải hỏi user. Không đặt `ERT_ALLOW_NON_MOLAB`.
4. **Không agent nào được gõ, in, upload, dán hay đọc OpenAI key**, kể cả `.env` ở local. User tự đặt key trong MoLab (mục 5) và tự đăng nhập Google/OAuth Drive. Agent không nhập mật khẩu hay token.
5. Không commit/push, không sửa `src/ORERT_Attack`. Lớp Drive, log và điều phối nằm trong notebook, gọi CLI của package như cũ (đề xuất sửa package: mục 10).
6. Chỉ upload ảnh của user (cặp 200–499) và mã repo public. Kết quả chính nằm trên Google Drive; local chỉ nhận file summary nhỏ (<1 MB).
7. `ERT_API_CAPTION_APPROVED=1` và `E27_JUDGE_APPROVED=1` chỉ đặt **trong env của tiến trình eval**, sau khi user bật công tắc "Start eval". User đã cho phép bằng chính yêu cầu chạy GPT-5.4 và judge (GPT-5.4 gửi ảnh ra dịch vụ ngoài). Lỗi API **không bao giờ thành điểm 0**.
8. Judge là **gpt-4o-mini** (rubric eval_protocol_v32, như cặp 0–199), không phải gpt-4o (user chốt).

## 1. Mục tiêu nghiên cứu và phạm vi

**Mục tiêu:** đo khả năng tổng quát của Full ERT (arm `E27C_10V_ERT`, tham số đã khóa từ 0–199, không tinh chỉnh thêm) trên cohort mới **200..499** (300 cặp FOA, `pair_start=200`, `pair_end=500`), nối tiếp ngay sau 0..199 (Exp27/28/31 ERT200). Surrogate CLIP (B16, B32, Laion g-14) tối ưu; bốn VLM held-out (Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B, GPT-5.4) đo. Mỗi VLM caption ảnh đích sạch làm tham chiếu của chính nó; gpt-4o-mini so tham chiếu đó với caption của cùng VLM trên ảnh adv. Bank LLaVA độc lập chỉ là anchor của attack.

**So sánh sau đó:** 200..499 với 0..199 (`outputs/exp31_eval_run/summary.md` và `per_pair_scores.csv`, READ):

| VLM (Ours-ERT, 0..199) | Mean | ASR@0.5 |
|---|---|---|
| Qwen3-VL | 0.7050 | 0.93 |
| InternVL3 | 0.7175 | 0.94 |
| Gemma-4 | 0.6555 | 0.86 |
| GPT-5.4 | 0.5905 | 0.79 |

AvgSim của 0..199 là 0.6671. So bằng cùng judge, ngưỡng 0.5/0.7; chênh lệch không ghép cặp, bootstrap CI95 (10.000 lần, seed 0), kèm bảng gộp N=500.

**Output kỳ vọng:** 300 PNG (224×224, L∞≤16); 4×(300 ref + 300 adv) caption JSONL; 4×300 điểm judge; `SUMMARY.json`/`RESULTS_N500_vi.md`; một dòng tóm tắt thêm vào **`reports/README.md`** (file tóm tắt giả thuyết của repo, mục mới nhất ở đầu).

**Ánh xạ vào thiết kế Exp29 cũ** (`DESIGN_vi.md`, `STUDY_PLAN.json`, chưa từng chạy): đây là phần **Full (F_FULL) của mốc n0500**, new_pair_range [200,499]. Bỏ khỏi giai đoạn này: 9 nhánh ablation; held-out encoder readout và diagnostics panels; ZIP từng pair có trajectory/receipt (CLI ORERT chỉ log mỗi 10 bước); resume chính xác giữa một pair (pair dở chạy lại từ đầu, mất tối đa ~226 s); tái lập 0..99; mốc n1000.

Không trùng thí nghiệm nào: chưa có run cho 200+. Notebook `ORERT pairs 200-249` (`reports/orert_refactor_20261217/molab_run/`) chỉ mới được dựng, chưa chạy (READ: không có output). Giai đoạn này **thay thế** nó.

## 2. Bằng chứng về thời gian và tài nguyên

- **Một process: 226 s/cặp** (1,40 it/s, cặp 0 và 1, RTX PRO 6000 Blackwell 97,9 GB, torch 2.11.0+cu130, Python 3.13.11, transformers 5.20.1). MEASURED: `outputs/orert_molab_control_20261220/results_20261218T065111Z/` (receipt 226,3 s và 225,9 s; `env_report.json`).
- **Ba lane cùng GPU: ~240 s/cặp gộp** (720 s/cặp/lane, Exp28 `ERT_RERUN_TIME_ESTIMATE.json`); Exp31 đo 2,43 s/bước/lane ≈ 250 s/cặp, VRAM 67 GB (MEASURED, `TUNING_RUN_STATUS_vi.md`). **Nhiều lane không tăng throughput**, nên chạy **1 process/GPU** (~22 GB, INFERRED từ 67/3).
- **Tổng compute:** 300 × 226 s = **18,8 h**, cộng nạp lại CLIP mỗi chunk (~1–2 phút × 12–14, UNVERIFIED) và setup mỗi phiên 0,5–0,8 h (tải ~7 GB CLIP, UNVERIFIED): ~20–21 h, **lớn hơn một phiên 12 h**. Thời gian từng cặp có thể lệch ±10% theo graph (INFERRED).
- **Giới hạn MoLab** (READ docs.marimo.io/guides/molab): phiên tối đa 12 h; **idle quá 90 phút bị tắt**; chỉ file upload qua sidebar hoặc `mo.persistent_cache` được giữ. Exp31 mất toàn bộ `/marimo` khi sandbox khởi động lại (MEASURED, `TUNING_RUN_STATUS_vi.md`); Exp28 mất PNG.
- **Lịch mặc định (tuần tự):** S1: setup, G1–G5a, attack đến mốc 10h30, được ~150 cặp (200..349). S2: khôi phục, attack 350..499 (~9,4 h, sát giới hạn; cặp dư sang S3). S3: cặp dư (nếu có), rồi eval 4 VLM và judge (ước 2,5–4 h, UNVERIFIED). Tổng khoảng 3 phiên, wall-clock ~24–30 h nếu mở phiên liền nhau.
- **Tùy chọn P (song song, cần user đồng ý):** hai notebook, mỗi notebook một sandbox/GPU, dải rời nhau (200..349 và 350..499), chunk khác nhau nên không ghi đè; rút còn ~1 phiên attack và 1 phiên eval. Probe: mở notebook thứ hai, `nvidia-smi` phải thấy GPU riêng còn ~97 GB trống và 0 MiB đã dùng. MoLab có cho chạy song song không: UNVERIFIED. Mặc định: **tuần tự**.
- **Kết quả từng cặp độc lập với lane/chunk/phiên:** mọi ngẫu nhiên đi qua `step_seed(pair, step, ...)`, seed toàn cục chỉ đặt lúc khởi động (READ: `ERTAttack.py`, `utils.py`). Chỉ còn nhiễu số của GPU (TF32).

## 3. Môi trường

**Attack:** dùng **stack có sẵn của MoLab** (torch 2.11.0+cu130, transformers 5.20.1, numpy 2.4.6), không pip install gì. Đây là stack của Exp27/28/31 và của lần control ORERT 300 bước, nên so được với 0–199. Không dùng env ghim torch 2.6.0 cu124 của README: nhiều khả năng không có kernel sm_120 cho Blackwell (README "Known risk") và sẽ làm số liệu lệch khỏi 0–199.

Parity đã đo (`long_pairs01.json`, MEASURED): control 300 bước cặp 0/1 cho tier **BORDERLINE/PASS**; D cuối cặp 0 là 0,1542 so với khoảng lưu trữ [0,1606; 0,1751] (mạnh hơn ~4%); step 1 bằng nhau (0,484797). Đây là nhiễu GPU, không bitwise; báo cáo cuối phải ghi caveat này.

**Eval:** cùng stack. Thiếu thì cài **trong MoLab** theo receipt Exp27 (`MOLAB_PACKAGE_INSTALL_RECEIPT.json`, user đã duyệt lần trước, READ): `pip install --no-deps bitsandbytes==0.51.0 accelerate==1.16.0 sentencepiece==0.2.3`. `PyYAML` chỉ cần nếu import lỗi (dùng cho `api_keys.yaml`, ta không dùng). `openai 3.35.0` có sẵn. Ghi `pip freeze` trước và sau; torch/transformers/numpy đổi version thì dừng.

**Drive:** `gdrive_fsspec` có trong MoLab (0.4.2.dev97, READ `EXECUTION_STATUS_vi.md`; MoLab duy trì fork riêng, READ blog drive-storage). Không cài bản upstream đè lên.

## 4. Kiến trúc: một file marimo `exp29_n500_run.py`

**Local:** `reports/exp29_ert_scale_ablation_20261213/molab_n500/`, kèm `build_exp29_inputs.py` và test `tests/test_exp29_n500_run_prep.py`.

**MoLab:** mọi thứ dưới `/marimo/exp29/` (`code`, `out`, `eval_in`, `logs`, `state`, `ckpt`, `model_cache`); `HF_HOME=/marimo/exp29/model_cache`; helper `safe()` từ chối mọi đường ngoài `/marimo/exp29`. Tái dùng nguyên các helper đã test của `orert_molab_run.py`: guard, job state (pid + /proc starttime), clone/verify 24 sha, PNG check, `rgb_sha256`.

| Cell | Nội dung | Gate |
|---|---|---|
| N0 | Quy tắc, nhắc tài khoản, sandbox check (`/marimo/exp29` có từ trước thì hiện "RESUME MODE") | — |
| N1 | Báo cáo môi trường: GPU, driver, VRAM trống, đĩa, version gói, có `gdrive_fsspec`/`bitsandbytes`; sandbox age = `/proc/uptime` và starttime của `/proc/1` (lấy giá trị sớm nhất làm T0) | GPU khác RTX PRO 6000 hoặc trống <24 GB thì dừng |
| N2 | Drive: user làm OAuth (mục 5). Probe G1 | `DRIVE_OK` bắt buộc trước N7 |
| N3 | `git clone --depth 1 --filter=blob:none --sparse -b research/exp-history-20261212` repo public; `sparse-checkout set src/ORERT_Attack`; HEAD phải đúng `32fdcfd4…` (fetch commit nếu nhánh đã đi tiếp); 24 sha256 khớp hằng số | Lệch thì dừng, không có đường lùi âm thầm |
| N4 | Data (mục 4.1), rồi T0: loader của mã attack trên 300 cặp, so `rgb_sha256` với `caption_bank.json`, kiểm graph | `bad=[]` |
| N5 | Restore từ Drive (mục 6): tập cặp đã ACK, PNG verify, đặt vào `out/img/nips17/` | — |
| N6 | G3 test 3 bước cặp 200 (output `out_test`) và G5a (API preflight) | Mục 8 |
| N7 | Công tắc user "Start attack", rồi khởi chạy **supervisor tách rời** (`setsid nohup python supervisor.py`, file do notebook ghi ra từ chuỗi nhúng) | `DRIVE_OK`, T0, G3 |
| N8 | Bảng tiến độ, `mo.ui.refresh` 30 s (mục 7) | — |
| N9 | Công tắc "Start eval" (user), rồi supervisor eval tách rời | 300 cặp đã ACK |
| N10/N11 | Tiến độ eval; summary cuối lên Drive và nút tải summary nhỏ | — |

**4.1 Data.** Ảnh 200..499 có đủ ở local: 600 file, **73.544.649 byte** (MEASURED, `datasets/resources/images/...`).
- **Option D (khuyến nghị):** `build_exp29_inputs.py` tạo `exp29_pairs200_499.zip` (stored, thứ tự cố định) và `.sha256`. User tự kéo zip vào Drive `Exp29_N500/inputs/`. Mỗi phiên notebook tải về bằng fs, so sha, giải nén vào `code/src/ORERT_Attack/resources/images/{bigscale/nips17,target_images/1}`. Drive vốn là gate bắt buộc, nên D không thêm phụ thuộc; user chỉ làm 1 lần.
- **Option W (dự phòng):** cơ chế đã chạy được (parts ≤2 MiB, `PARTS_MANIFEST.json`, upload bằng widget/DataTransfer; `build_run_images.py` mở rộng PAIRS cho 200..499): ~**36 part**, upload 3 đợt × 12 file. Phải làm lại ở mỗi phiên mới nếu `/marimo` bị thu hồi.

## 5. Kết nối Google Drive

**Việc của user:** Files → Remote Storage → Add remote storage → Google Drive → hoàn tất OAuth bằng tài khoản Google **có quyền ghi** vào thư mục `1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2`.

**Đã đọc được (READ):** docs: Drive qua `gdrive_fsspec.GoogleDriveFileSystem(use_listings_cache=False, skip_instance_cache=True)`. Blog: "a browser window opens to complete OAuth. Your token is cached locally"; chi tiết connection lưu vào `.env` của notebook; `.env` không theo khi fork. Chữ ký thật có `root_file_id`, `token="cache"`, `access="full_control"` (`LONGRUN_vi.md`).

**Key OpenAI:** user mở `.env` của notebook trong Files panel của MoLab và tự thêm `OPENAI_API_KEY=...`. Tiền lệ: Exp27 judge nạp key từ `.env` của MoLab (`exp27.../RESULTS_vi.md`, READ); docs MoLab không có mục secrets riêng (UNVERIFIED). Notebook chỉ parse `.env` bên trong launcher eval, đưa biến vào env của tiến trình con, và chỉ hiện `OPENAI_API_KEY present: yes/no` (không độ dài, không tiền tố).

**Chưa kiểm chứng** (chưa repo nào ghi/đọc Drive thành công; Exp31 UI báo "No storage connected"): quyền ghi; token sống qua lần thu hồi sandbox; **tiến trình con tách rời có xác thực được không**; tên trùng hay ghi đè (Drive cho phép nhiều file cùng tên).

**Probe G1 (hard gate, mỗi phiên),** chạy trong kernel **và** trong một subprocess tách rời: (1) tạo `Exp29_N500/probe/<session_id>/probe_<n>.zip` (một PNG thật 224×224 và manifest json); (2) ghi bằng `fs.pipe`/`open('wb')`; (3) đóng handle, đọc lại toàn bộ, so SHA256 và CRC zip; (4) `fs.ls` thấy đúng 1 file; (5) ghi `probe_<n>.ack.json`, đọc lại. Lần đầu kiểm thêm khôi phục từ phiên mới: S2 phải đọc lại được probe của S1.

**Kết quả:** đạt cả hai đường là `DRIVE_OK(mode=detached)`. Chỉ kernel đạt: uploader chạy dạng thread trong kernel, `DRIVE_OK(mode=kernel)`, kernel phải sống (tab mở), báo user. Trượt: `STORAGE_NOT_DURABLE`, **không chạy attack dài**, không âm thầm thay cách khác; đường duy nhất được phép là export zip ≤8 MB qua `mo.download` mỗi 25 cặp (đã chứng minh ở `orert_molab_run.py`), và chỉ khi user đồng ý rõ ràng.

## 6. Checkpoint, layout Drive và resume

```text
<root 1kT8…>/Exp29_N500/
  inputs/exp29_pairs200_499.zip(.sha256)          # user upload (Option D)
  protocol/protocol_<session>.json                 # commit, 24 sha, CLI, versions, GPU, T0
  attack/ckpt_<kk>_p<a>-<b>[_part<n>].zip          # kk = 01..12, chunk = 25 cặp: 200-224, 225-249, …
  attack/ckpt_<kk>…ack.json                         # ghi SAU readback: sha, bytes, file id, utc, pairs
  attack/pair/<i>.png + <i>.ack.json               # bản sao từng cặp (mặc định BẬT, ~110 KB)
  sessions/<session>/heartbeat_<nnn>.json, supervisor_<nnn>.log   # mỗi 30 phút, không ghi đè
  eval/<model>/ckpt_<nnn>.zip + .ack.json          # jsonl captions/scores
  final/SUMMARY.json, RESULTS.md, per_pair_scores.csv, adv_png_200_499.zip
```

**Checkpoint (đơn vị = chunk 25 cặp, như user yêu cầu):** (1) đủ 25 PNG hợp lệ của chunk (thêm `_part<n>` gồm các cặp đã xong khi gặp deadline hoặc SIGTERM); (2) zip gồm PNG, log slice của chunk, `manifest.json` (mỗi file: sha256, bytes; mỗi cặp: `rgb_sha256` của PNG, D bước 1/cuối, `quantized_linf`, thời gian, session, lệnh, env); (3) upload, đọc lại toàn bộ, so SHA và CRC, rồi mới ghi `ack.json` và đọc lại; (4) chỉ khi đó status `acked += 25`.

Không bao giờ xoá local trước ACK, không xoá object Drive, không ghi đè: mỗi lần một tên mới, resume lấy bản có ACK. **Backpressure:** không khởi chạy chunk k+2 khi chunk k chưa ACK; upload lỗi thì retry backoff 1, 2, 4… tối đa 10 phút; hết hạn thì `PAUSED_STORAGE` và báo đỏ.

**Supervisor** chạy CLI theo chunk: `cd code/src/ORERT_Attack && python -u generate_adversarial_examples_ERT.py --pair_start a --pair_end b --allow_downloads --output /marimo/exp29/out` (tham số khác mặc định: 300 bước, ε16, ρ0,3, seed 2023); CLI tự bỏ qua cặp đã có PNG. **Admission:** chỉ khởi chạy khi `now + n_pairs × 250 s + 15 phút ≤ T0 + 10h30`; không đủ thì thu nhỏ `pair_end`; không vừa 1 cặp thì drain.

**Deadline theo `CHECKPOINT_PROTOCOL_vi.md`:** 10h30 ngừng nhận chunk mới; 11h00 SIGTERM chỉ process của ta (pid lưu trong state), checkpoint `_part`, upload; 11h30 audit ACK, heartbeat cuối, thoát.

**Resume (mỗi phiên, N5):** (1) liệt kê `attack/*ack.json`, tải zip, so SHA, giải nén; (2) kiểm từng PNG: IEND, 224 RGB8, sha khớp manifest; (3) thêm `pair/<i>.png` có ack và sha khớp; (4) PNG local hỏng/cụt (ghi không atomic) chuyển sang `out.invalid/` để chạy lại; (5) done = hợp các nguồn trên, còn lại chia chunk.

## 7. Log cho user kiểm tra

**Bảng N8 (30 s):** trạng thái supervisor (running/draining/paused/done/failed); cặp xong local, cặp **ACK Drive**, tiến độ /300; cặp và bước hiện tại (parse tqdm); s/cặp (median 5 cặp gần nhất), ETA dải cặp, **sandbox age và deadline kế tiếp**; D bước 1 và D cuối của cặp vừa xong, `quantized_linf`; `nvidia-smi` (util, memory của process ta); backlog upload và tuổi mục chưa ACK; lỗi cuối; 20 dòng log cuối.

Log ở `/marimo/exp29/logs/{supervisor,chunk_<kk>}.log`; `state/status.json` cập nhật mỗi 20 s và sau mỗi cặp; bản sao log lên Drive theo checkpoint và heartbeat.

**Sanity (supervisor tự áp dụng):**

| Mức | Điều kiện | Hành động |
|---|---|---|
| ABORT | Traceback hoặc rc≠0 (retry chunk 1 lần, lần 2 dừng); G/O/L_E/L_R/D không hữu hạn; `quantized_linf>16`; L∞ PNG so với nguồn (loader attack) >16; PNG không phải 224×224 RGB8 sau rerun; hash nguồn/đích lệch bank | Dừng |
| ALERT | D cuối ≥ D bước 1; D cuối >0,30; s/cặp >400 trong 3 cặp liền; process của ta dùng VRAM >60 GB; Drive backlog >1 chunk | Báo, không dừng |

**Khỏe trông như sau:** D bước 1 khoảng 0,45–0,65 (cặp 0: 0,4848; cặp 1: 0,6155); D cuối khoảng 0,15–0,19 (cặp 0/1: 0,154–0,183); `linf=16`; ~1,4 it/s; ~226 s/cặp; ~22 GB VRAM.

Haiku operator kiểm tra chỉ đọc mỗi ~60 phút và chụp bảng. Tab Browser 2 **giữ mở** để tránh bị tắt vì idle 90 phút. Tab mở với refresh có tính là hoạt động không: UNVERIFIED; Exp27 chạy liên tục 7,6 h với refresh 20 s.

## 8. Thang kiểm thử trước khi chạy dài

| Gate | Nội dung | Tiêu chí đạt | Cần user? |
|---|---|---|---|
| G0 | Haiku xhigh kiểm tĩnh notebook và chạy test CPU | Không in key hay `.env`; không `ERT_ALLOW_NON_MOLAB`; chỉ ghi dưới `/marimo/exp29`; hằng số commit, 24 sha, zip sha khớp; deadline 10h30/11h/11h30; admission; Drive gate chặn N7; resume, ACK sau readback; không kill pid lạ; lệnh CLI parse bằng `get_args` thật; test pass | Không |
| G1 | Drive probe (mục 5), kernel và tách rời | `DRIVE_OK` | **OAuth** |
| G2 | HEAD, 24 sha, zip input sha, T0 300 cặp | `bad=[]` | Không (Option D: user upload zip trước) |
| G3 | `--pair_start 200 --pair_end 201 --steps 3 --log_every 1 --allow_downloads --output /marimo/exp29/out_test` | rc 0; 3 dòng bước hữu hạn; D1 trong (0,3; 0,8); PNG 224 RGB; L∞≤16. Cặp 200 chưa có tham chiếu cũ: chỉ kiểm khoảng, không so bitwise | Không |
| G4 | Vòng checkpoint thu nhỏ: supervisor `--test --pairs 200-203 --steps 3 --ckpt_every 2`, namespace `Exp29_N500/_g4test/`. Sau ACK đầu, kill **supervisor của ta**, xoá `/marimo/exp29/g4_out`, chạy restore và supervisor lại | PNG khôi phục cùng sha; cặp đã ACK không chạy lại; ACK thứ hai đạt; không file trùng | Không |
| G5a (S1) | Preflight API: `gpt54` caption và judge trên **PNG test** của G3 (namespace `out_test`, 2 caption + 1 judge) | Không 404/401; exit 0; key không có trong log (grep `sk-`) | **Key trong `.env`**, công tắc API |
| G5 (S3) | Eval thật trên staging chỉ có `200.png` cuối, cả 4 VLM và judge | Đủ record, exit 0. Sau đó thêm 299 PNG, chạy lại cùng lệnh (bỏ qua cặp đã xong, không lãng phí) | Công tắc "Start eval" |
| G6 (tùy chọn, mặc định BẬT) | Bridge judge: chấm lại 20 cặp caption (ref, adv) đã lưu của Exp31 0..199 bằng `gpt_evaluate.py` | Trung bình lệch ≤0,05 so với điểm cũ, chứng minh judge/rubric khớp 0..199 | Không (chỉ upload JSONL text) |

## 9. Giai đoạn eval (S3)

**Staging:** `/marimo/exp29/eval_in/img/nips17/` chỉ chứa PNG đã ACK và verify sha; không bao giờ trỏ eval vào `out/` đang được ghi. Chung cho mọi lệnh: `--output /marimo/exp29/eval_in --des_path_src_tgt /marimo/exp29/eval_in/descriptions_src_tgt`, cwd `src/ORERT_Attack`.

```bash
python -u blackbox_text_generation.py <chung> --model_name qwen3_vl   --allow_downloads   # rồi internvl, gemma4_e4b (tuần tự trên GPU)
ERT_API_CAPTION_APPROVED=1 python -u blackbox_text_generation.py <chung> --model_name gpt54   # chạy song song với các VLM local (chỉ IO)
E27_JUDGE_APPROVED=1 python -u gpt_evaluate.py <chung> --model_name <m>   # chạy ngay khi caption của <m> đủ 300+300
```

**Exit code:** caption 0 = OK; 5 = còn lỗi, chạy lại 1 lần (bỏ qua record đã có), lần 2 vẫn lỗi thì dừng. 3/4 (thiếu approve/key), 6 (lỗi file/pixel), `GPT54_PREFLIGHT_FAILED`: dừng và báo user, không đổi model. Judge: lỗi bị loại khỏi danh sách (không thành 0) và trả exit 5; **chỉ chấp nhận** khi exit 0 và đủ 300 điểm mỗi model. 429: tôn trọng `Retry-After`; caption gpt54 tối đa 5 lần thử (READ `IMPLEMENTATION_REPORT.md`).

**Checkpoint eval:** sau mỗi 25 record mới hoặc 10 phút, và khi model xong: zip JSONL (`target_*`, `adversarial_*`, `scores_*.jsonl`) cộng log, upload, readback, ACK. Resume: tải bản ACK mới nhất về đúng chỗ; CLI tự bỏ qua record đã có, judge cache theo key.

**Ước tính (UNVERIFIED trừ chỗ ghi khác):** tải Qwen3-VL-8B ~17 GB, InternVL3-8B ~16 GB, Gemma-4-E4B ~16 GB (Exp27 ghi "~35 GB" cho 2 VLM, READ). VRAM: nf4 8B khoảng 7–10 GB, Gemma bf16 khoảng 10–16 GB. Thời gian: 600 caption/model ở 1–3 s cộng 5–10 phút nạp, khoảng 20–40 phút/model; gpt54 600 call khoảng 30–100 phút; judge 1.200 call khoảng 20–40 phút.

**Chi phí API:** GPT-5.4 600 call, khoảng 1/3 phần GPT-5.4 Exp31 đã chạy (1.800 call, MEASURED từ log `outputs/exp31_eval_run/logs`). Judge 1.200 call, khoảng 1/5 Exp31 (5.600). Token mỗi call: ảnh 224 px `detail=high` cộng prompt ~60 token; output ≤2.048 (gpt54 không truyền tham số reasoning, nên có thể tốn reasoning token). Bảng giá hiện hành UNVERIFIED: user xem usage dashboard sau G5a.

## 10. Đề xuất sửa package (gửi user, KHÔNG tự sửa)

Notebook đã đi vòng được tất cả. (1) `utils.save_image`: ghi tmp rồi `os.replace` (hiện PNG có thể cụt khi kill; notebook kiểm và quarantine). (2) `run_attack`: khi resume, kiểm PNG giải mã được, không chỉ `os.path.exists`. (3) In elapsed từng cặp ở dòng cuối. (4) README eval: thêm `--allow_downloads` và `--des_path_src_tgt` vào ví dụ. (5) `gpt_evaluate`: ghi summary JSON (n, failed, ASR, mean); tỷ lệ hiện tại dùng mẫu số chỉ gồm cặp chấm thành công. (6) `blackbox_text_generation`: thêm `--pair_start/--pair_end` (hiện notebook dùng staging dir thay thế).

## 11. Vai trò và work order

| WO | Model | Input | Output | Acceptance | Song song |
|---|---|---|---|---|---|
| WO1 | Sonnet (Haiku chạy) | Ảnh 200..499, bank | `build_exp29_inputs.py`; `outputs/exp29_n500_20261219/{exp29_pairs200_499.zip,.sha256,parts/,BUILD_REPORT.json}` | 600 file, 300 cặp khớp `rgb_sha256` bằng loader attack, zip sha ghi vào hằng số notebook | Song song WO2 |
| WO2 | Sonnet | Mục 4–9, `orert_molab_run.py` | `molab_n500/exp29_n500_run.py` (supervisor nhúng) và `RUN_STEPS_n500_vi.md` | Compile; chỉ chạy được trên MoLab; có cờ `--test` cho G4 | — |
| WO3 | Sonnet | WO2 | `tests/test_exp29_n500_run_prep.py` (fsspec `memory://` giả Drive, CLI attack giả ghi PNG và log) | Chunk/admission/deadline, ACK sau readback, resume, PNG cụt, lỗi upload thì PAUSED, mã thoát eval, không lộ key | Cùng WO2 |
| WO4 | Haiku 5.5 xhigh | WO1–3 | Báo cáo G0 | Checklist G0 PASS, test OK | — |
| WO5 | Opus | WO4 | Review ngắn | Không vi phạm mục 0 | — |
| WO6 | **User** | — | Zip trên Drive, `.env` có key, OAuth, duyệt cài gói eval | — | Song song WO2–5 |
| WO7 | Haiku operator (Browser 2) | WO5 PASS | S1: liệt kê notebook (chỉ đọc), Import, đặt tên `Exp29 N500 ERT 200-499`, GPU RTX Pro 6000, chạy N0–N6 (G1–G5a, G4) | Mọi gate PASS, chụp màn hình | — |
| WO8 | User bấm Start; Haiku | WO7 | Supervisor chạy; check-in mỗi 60 phút (chỉ đọc) | Có ACK chunk 1 trong ~1,7 h | — |
| WO9 | Haiku operator | Phiên mới | S2: N1–N5 (OAuth lại nếu cần), Start | Resume đúng tập ACK | — |
| WO10 | Haiku operator | 300 ACK | S3: cặp dư, G5, eval đầy đủ | 4×300 điểm, exit 0 | — |
| WO11 | Sonnet, Opus review | Summary nhỏ từ Drive | `RESULTS_N500_vi.md`, thêm dòng vào `reports/README.md` | Số liệu tính lại từ `per_pair_scores.csv` | — |

**User phải tự làm:** (1) đăng nhập minhducc2kg ở Browser 2; (2) upload zip input lên Drive (Option D); (3) OAuth Drive mỗi khi MoLab yêu cầu; (4) thêm `OPENAI_API_KEY` vào `.env` của notebook trên MoLab; (5) duyệt cài `bitsandbytes/accelerate/sentencepiece` (`--no-deps`) trong MoLab; (6) bấm "Start attack" (S1, S2) và "Start eval" (S3); (7) quyết định Option P và G6.

## 12. Rủi ro và câu hỏi mở (có mặc định)

| Rủi ro / câu hỏi | Mặc định |
|---|---|
| 18,8 h > 12 h | 2 phiên attack + 1 phiên eval, resume từ Drive; Option P chỉ khi user đồng ý và probe đạt |
| Nhiều lane trên 1 GPU | Không dùng (không tăng throughput, MEASURED) |
| Drive không ghi được, hoặc subprocess không xác thực được | Mode kernel; cả hai trượt thì dừng và hỏi user |
| Token không sống qua lần thu hồi sandbox | User OAuth lại mỗi phiên (G1 mỗi phiên) |
| MoLab thu hồi `/marimo` sớm | Mất tối đa phần chưa ACK (≤1 cặp nhờ bản sao từng cặp; ≤25 cặp nếu tắt bản sao); CLIP tải lại trong MoLab |
| Idle 90 phút | Tab mở, refresh 30 s, check-in 60 phút |
| Phiên cũ còn chạy trên minhducc2kg chiếm GPU | N1 thấy VRAM trống <24 GB thì dừng và hỏi user; không kill |
| Tài khoản không có GPU hoặc khác loại GPU | Dừng và hỏi (đổi GPU làm thời gian và nhiễu số khác) |
| Thời gian cặp lệch, admission sai | Dùng 250 s (có biên) và đo lại liên tục |
| Drive cho phép file trùng tên | Tên duy nhất theo chunk/seq; resume theo ack |
| GPT-5.4 404 hoặc đổi tên | Preflight G5a dừng; không thay model |
| ORERT khác Exp31 ở mức nhiễu GPU | Ghi caveat; báo bridge G6; không trộn PNG cũ |
| Quota Drive | ~33 MB PNG, cộng inputs 74 MB, cộng log: nhỏ |

**Nguồn đã dùng:** `reports/exp29_ert_scale_ablation_20261213/{CHECKPOINT_PROTOCOL_vi,CHECKPOINT_DESIGN_DRAFT_vi,README}.md`, `STUDY_PLAN.json`; `reports/orert_refactor_20261217/{IMPLEMENTATION_REPORT.md,molab_run/*}`; `reports/exp31_ert200_tune100_20261214/{TUNING_RUN_STATUS_vi,LONGRUN_vi,EXECUTION_STATUS_vi}.md`; `reports/exp28_head2head_20261212/ERT_RERUN_TIME_ESTIMATE.json`; `reports/exp27_ert_transfer_20261212/{RESULTS_vi.md,MOLAB_PACKAGE_INSTALL_RECEIPT.json}`; `outputs/orert_molab_control_20261220/results_20261218T065111Z/`, `outputs/exp31_eval_run/`; `src/ORERT_Attack/*` @32fdcfd; docs.marimo.io/guides/molab, docs.marimo.io/guides/working_with_data/remote_storage, molab.marimo.io/blog/drive-storage.
