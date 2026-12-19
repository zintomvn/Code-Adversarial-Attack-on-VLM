# ORERT cặp ảnh 200-249 trên MoLab — các bước cho browser agent (21/12/2026)

## Mục tiêu nghiên cứu

Lấy đúng mã `src/ORERT_Attack` đã push lên GitHub (commit ghim bên dưới), chạy lệnh python của README trong một môi trường ảo (virtual environment) trên MoLab để kiểm tra mã chạy được; nếu chạy được thì sinh ảnh đối kháng ORERT (cấu hình ERT200 của Exp27, tham số mặc định, 300 bước) cho **50 cặp ảnh FOA 200..249**. Surrogate CLIP (B16, B32, Laion g-14) chỉ tối ưu; D là khoảng cách trên surrogate, không phải điểm VLM. Việc đo nằm ở bước sau và **ngoài notebook này**: mỗi VLM caption ảnh đích sạch làm tham chiếu của chính nó, judge gpt-4o-mini so tham chiếu với caption của cùng VLM trên ảnh đối kháng; bank caption LLaVA chỉ là anchor của đòn tấn công. **Không caption, không judge, không API key trong notebook này.**

## Giá trị dựng sẵn (do `build_run_images.py` ghi, không sửa tay)

<!-- BEGIN build-values -->
| Giá trị | Nội dung |
|---|---|
| commit pinned | `32fdcfd42f340623fa472af4a0dc6d778b39f018` |
| run_images.zip bytes | `12.826.029` |
| run_images.zip sha256 | `f25db9230f782847fafd2260736f712988248c3f82cddd976365cca593fe581e` |
| run_images parts | `run_images.part00 (2097152), run_images.part01 (2097152), run_images.part02 (2097152), run_images.part03 (2097152), run_images.part04 (2097152), run_images.part05 (2097152), run_images.part06 (243117)` |
| code_fallback.zip bytes | `288.500` |
| code_fallback.zip sha256 | `fa90e4314332b6fa973b7ca15ee225555f6da0c84e34ed0adb95dfdd9ce72247` |
| notebook sha256 (orert_molab_run.py) | `74db0785bdf05b3328d8f2f9bfbe6fc4a2109ee7e9e45fb47e7114ee1110bef2` |
<!-- END build-values -->

Notebook import vào MoLab: `reports/orert_refactor_20261217/molab_run/orert_molab_run.py` (file marimo). Các hằng số trong notebook (commit ghim, sha256 của 24 file mã, sha256 của zip ảnh và của zip mã dự phòng) do `build_run_images.py` sinh cùng lần với các parts; luôn dùng đúng cặp notebook và parts này.

## Quy tắc cứng

1. **Tài khoản.** Tài khoản MoLab: `lmduc23@clc.fitus.edu.vn`, trên trình duyệt Chrome "Browser 1" có `deviceId` `de695534-b544-43c3-a568-72e75de5cf4e`. **Không bao giờ** dùng trình duyệt khác. Trước mọi việc khác, đọc tên tài khoản hiển thị trong giao diện MoLab và chụp lại; **khác tài khoản này thì dừng ngay và báo cáo** (không tạo notebook, không upload gì).
2. **Notebook MỚI**, tạo bằng **Import** từ file `.py` (không dán nội dung vào ô), đặt tên đúng **`ORERT pairs 200-249`**, chọn GPU **RTX Pro 6000**. Không mở, không sửa, không chạy lại, không dừng bất kỳ notebook hay tiến trình nào khác trong tài khoản (đặc biệt notebook Exp31 và các notebook ORERT cũ). Không `kill`, không xoá file ngoài `/marimo/orert_*`, không đọc/ghi `/marimo/exp31*`.
3. Trọng số chỉ tải **trong MoLab** (`HF_HOME=/marimo/orert_model_cache`, notebook tự đặt). Không tải trọng số về máy local. File được phép tải về local: các zip của stage E (xem bên dưới).
4. Không nhập API key, không bật judge hay caption. Không đặt biến `ERT_ALLOW_NON_MOLAB` (mã tấn công có guard MoLab: linux + CUDA; notebook không bỏ guard).
5. **Quy tắc dừng:** một stage lỗi **hai lần** thì dừng và báo cáo toàn văn 30 dòng log cuối, không tự sửa mã, không đổi tham số, không bấm "chạy lại" khi tiến trình còn sống. Ngoại lệ có chủ ý của bậc thang môi trường: A lỗi thì sang B (xem mục A và B), không tính là lỗi hai lần. Mỗi lúc chỉ chạy một job; notebook cũng chặn bằng state json (pid + thời điểm khởi động của tiến trình) và job lỗi chỉ retry tối đa 2 lần.
6. **Mọi kết quả phải ghi kèm nhãn môi trường** notebook hiển thị: `readme-venv` (môi trường README) hoặc `venv-system-site-packages` (stack dự phòng; README ghi rõ kết quả từ stack này kiểm tra mã, không kiểm tra stack ghim).
7. Thứ tự cố định: R0, R1, R2, A (A1 rồi A2), B (chỉ khi A lỗi), T0, T (rồi T-check), P (công tắc), tiến độ, E. Không đảo thứ tự.

## Chuẩn bị (máy local, agent điều phối làm)

Các file ở `outputs/orert_molab_run_20261221/`:

| File | Vai trò |
|---|---|
| `parts/run_images.part00` ... `part06` | zip ảnh của đúng 50 cặp (50 PNG nguồn + 50 JPG đích), chia phần tối đa 2 MiB |
| `parts/PARTS_MANIFEST.json` | sha256 và kích thước từng phần; **bắt buộc upload cùng** (tổng cộng 8 file) |
| `code_fallback_parts/code_zip.part00`, `CODE_PARTS_MANIFEST.json` | **chỉ dùng nếu người dùng cho phép** sau khi R1 (git) lỗi: `git archive` của commit ghim |
| `BUILD_REPORT.json`, `run_images.zip(.sha256)` | báo cáo dựng và bản gốc (không upload) |

Mọi ảnh đã được kiểm ở local: sha256 từng file, và hash pixel 224x224 RGB (dùng đúng loader của mã tấn công) của cả 100 ảnh bằng `rgb_sha256` trong `caption_bank.json`. Bundle không có trọng số, không có khoá.

## Các bước

### 0. Tạo notebook
1. Mở `https://molab.marimo.io`, xác nhận tài khoản (quy tắc 1). **Import Notebook** từ `orert_molab_run.py`, đổi tên thành `ORERT pairs 200-249`, chọn GPU RTX Pro 6000 và ghi lại loại GPU hiển thị.
2. Ô "Sandbox check" ngay dưới phần mở đầu phải báo `/marimo/orert_run` **chưa tồn tại**. Nếu đã tồn tại và đây là notebook vừa import thì **dừng và báo cáo** (không bấm gì, không xoá thư mục). (Khi tiếp tục một lần chạy cũ trong chính notebook này thì thư mục tồn tại là bình thường: đi thẳng tới ô tiến độ và E.)
3. Không có ô báo "multiple definitions", và ô thiết lập không ném `RuntimeError` (lỗi này chỉ xảy ra khi không phải MoLab).
4. File marimo `.py` **không lưu output của ô**: lưu notebook không bảo vệ kết quả; chỉ các zip tải về ở stage E là bản bền vững. **Sandbox MoLab có thể bị thu hồi** (Exp31 từng mất `/marimo`), vì vậy **phải export (stage E) sau mỗi 10 cặp xong (khoảng mỗi 30-40 phút, ước tính từ 226 giây/cặp) và khi kết thúc**; ô tiến độ báo "EXPORT NOW" khi đủ 10 cặp chưa export.

### R0. Báo cáo môi trường (khoảng 1 phút)
Bấm **R0**. Ghi lại: tên GPU, driver, compute capability, bộ nhớ GPU còn trống, đĩa trống, phiên bản python/torch của python của notebook, và **có `git`, `conda`, `uv` hay không** (kèm phiên bản).
- **Dừng và báo cáo** nếu GPU trống dưới 24000 MiB, đĩa trống dưới 20 GB, hoặc không có git (R1 sẽ lỗi), hoặc không có cả conda lẫn uv (A không tạo được môi trường).

### R1. Lấy mã (git, chỉ `src/ORERT_Attack`) (1-2 phút, ước tính)
Bấm **R1**. Notebook chạy: `git clone --depth 1 --branch research/exp-history-20261212 --filter=blob:none --sparse https://github.com/zintomvn/Code-Adversarial-Attack-on-VLM.git /marimo/orert_run/code`, rồi `git sparse-checkout set src/ORERT_Attack`, rồi kiểm `HEAD` bằng đúng commit ghim `32fdcfd42f340623fa472af4a0dc6d778b39f018` (nếu nhánh đã đi tiếp, notebook `git fetch --depth 1 origin <commit ghim>` rồi checkout đúng commit đó và báo phương thức đã dùng) và kiểm sha256 của **24 file** với manifest. Kỳ vọng: `R1 OK`, `head` = commit ghim.
- Git thiếu, clone lỗi, HEAD sai hoặc lệch sha256: **dừng và báo cáo nguyên văn** (không có đường lùi âm thầm). Bản zip mã dự phòng (khung "OPTIONAL fallback", công tắc **tắt** mặc định) chỉ dùng khi người dùng cho phép: bật công tắc, upload `code_zip.part00` và `CODE_PARTS_MANIFEST.json`, bấm R1z-a rồi R1z-b; kết quả vẫn phải khớp 24 sha256.

### R2. Upload và giải nén ảnh (2-4 phút)
1. Widget upload nằm trong **shadow DOM**: nếu công cụ `file_upload` không thấy `input[type=file]`, điều hướng tab tới URL iframe marimo và nạp file bằng `DataTransfer` như lần smoke trước (tạo `File` cho từng file, gán `input.files`, phát `change`). Upload **cả tám file**: `run_images.part00` ... `part06` và `PARTS_MANIFEST.json`; mỗi file ≤ 2 MiB.
2. Bấm **R2a**: phải liệt kê tám file và `Refused: []`.
3. Bấm **R2b** (ghép, so sha256 với hằng số của notebook, giải nén). Kỳ vọng: `Images OK`, `files: 100`, `written: 100`, `check.ok = true`, `classes = {bigscale: [nips17], target_images: [1]}`. Ảnh nằm ở `resources/images/bigscale/nips17/<i>.png` và `resources/images/target_images/1/<i>.jpg` (hai gốc ImageFolder mặc định của mã tấn công).
- Sai sha256 hay `FileExistsError`: dừng và báo cáo (không chỉnh hằng số). Widget treo quá 2 phút: tải lại trang, upload từng file; vẫn treo thì dừng và báo cáo.

### A. Môi trường README `readme-venv`
README: `conda create -n ORERTAttack python=3.10`, rồi `pip install -r requirements.txt` (ghim `torch==2.6.0`, `torchvision==0.21.0`, `numpy==1.26.4`, `transformers==4.49.0`...).
1. **A1** (job nền, ước tính 5-25 phút, chưa đo): nếu có conda thì `conda create -y -p /marimo/orert_run/venv_readme python=3.10` rồi `pip install -r requirements.txt` bằng python của env đó; nếu không có conda thì `uv venv --python 3.10 /marimo/orert_run/venv_readme` rồi `uv pip install --python <env>/bin/python -r requirements.txt` (uv tự tải python 3.10 nếu cần; **chưa kiểm chứng** MoLab cho phép việc này). Timeout cài 2700 giây; log đầy đủ ở khung `env_a`, kèm `pip freeze` cuối. Cần khoảng 5 GB đĩa (ước tính). Không bấm lại khi trạng thái `running`.
2. Khi `env_a` là `done`, bấm **A2**: probe CUDA **bên trong venv** (matmul, conv2d, scaled_dot_product_attention, `resized_crop` có backward trên GPU; chạy CPU không tính là qua; python phải là 3.10; `sys.prefix` phải là venv). Báo lại nguyên văn: `python`, `torch`, `torch_cuda`, `device`, `capability`, `arch_list`, `kernels_ok`, `kernel_error`, `inside_env`.
3. **Rủi ro đã biết (không phải dự đoán):** `torch==2.6.0` cu124 có thể không có kernel cho GPU Blackwell sm_120 (lỗi dạng "no kernel image"). Probe quyết định; không đoán trước.
4. A qua khi cả cài đặt lẫn probe qua. **Nút B chỉ mở khi có một trong ba điều kiện** (notebook tự kiểm, nêu rõ quy tắc nào được áp dụng): (a) A2 đã chạy và probe không qua (xác định, **không retry**; báo cáo `kernel_error`); (b) A1 đã lỗi **hai lần**; (c) A1 lỗi lần đầu và log có lỗi giải quyết gói của pip/uv mà retry không sửa được (`No matching distribution`, `No solution found when resolving`, `Could not find a version that satisfies`, không có wheel khớp, ...). Lỗi khác ở A1 (mạng, timeout): retry **một lần** trước.
5. Lệnh `conda create` / `uv venv` có `timeout 900`; lệnh cài có timeout 2700 giây. Cache pip, uv và conda nằm dưới `/marimo/orert_run` (`pip_cache`, `uv_cache`, `uv_python`, `conda_pkgs`).
6. **Khoá môi trường:** khi job `test` hoặc `prod` đã khởi động, A1 và A2 bị chặn (một kết quả phải ở lại với môi trường đã tạo ra nó; cài lại A dưới kết quả đã gắn nhãn là không được). Nếu cần cài lại A thì dừng và báo cáo.

### B. Chỉ khi A lỗi: `venv-system-site-packages`
Nút B chỉ chạy khi A đã lỗi (job cài lỗi hoặc probe không qua); notebook từ chối nếu A còn ổn. Tạo `python -m venv --system-site-packages` để stack torch cài sẵn của MoLab (torch 2.11, theo báo cáo cũ) hiện trong venv cô lập; vì python của notebook có thể là một venv, notebook thêm file `.pth` trỏ vào site-packages của nó (**chưa kiểm chứng** trên MoLab). Chỉ cài thêm gói nhỏ còn thiếu bằng `uv pip install --no-deps` (tqdm, pillow, accelerate, safetensors, huggingface-hub, tokenizers; không bao giờ torch, torchvision, numpy, transformers). Sau đó probe CUDA như A2. In thông báo: **kết quả từ stack này kiểm tra mã, không kiểm tra stack ghim** (câu này cũng hiện kèm kết quả T, thông báo khởi động P, ô tiến độ và `manifest.json` của export khi môi trường là B). B lỗi: dừng và báo cáo.
Ô "Selected environment" hiện nhãn đã chọn: A nếu qua, nếu không B.

### T0. Preflight pixel (CPU, khoảng 1 phút)
Bấm **T0**: chạy loader của chính mã tấn công trong môi trường đã chọn trên 50 cặp và so hash pixel với `caption_bank.json` (và kiểm đồ thị). Kỳ vọng `T0 passed`, `pairs: 50`, `bad: []`. Lỗi: dừng và báo cáo danh sách `bad`.

### T. Kiểm thử lệnh README trên cặp 200
Bấm **T** (job nền): `python -u generate_adversarial_examples_ERT.py --pair_start 200 --pair_end 201 --steps 3 --log_every 1 --allow_downloads --output /marimo/orert_run/out_test`, chạy từ thư mục `src/ORERT_Attack` trong môi trường đã chọn. **Lần đầu tải 3 checkpoint CLIP đã ghim vào `/marimo/orert_model_cache`** (B16 và B32 khoảng 0,6 GB mỗi cái, Laion g-14 khoảng 5,5 GB: **ước tính, chưa đo**; ước tính 10-25 phút gồm tải và nạp). Khi `done` hoặc `failed`, bấm **T-check**. Qua khi: rc 0; có `out_test/img/nips17/200.png` hợp lệ 224x224 RGB; Linf so với ảnh nguồn ≤ 16; không có `Traceback`; các dòng log bước 1, 2, 3 đọc được với G, O, L_E, L_R, D hữu hạn; dòng cuối có `quantized_linf` ≤ 16. Báo lại các `checks`, `final`, `png` và 25 dòng log cuối. T lỗi: retry một lần (nút retry); lần hai lỗi thì dừng và báo cáo. **T qua là cổng bắt buộc của P.** Môi trường (nhãn và đường dẫn python) được ghi vào state json của job `test` lúc khởi động; T-check đọc môi trường từ đó, không từ môi trường đang được chọn lúc bấm. **P chỉ chạy trong đúng môi trường đã ghi ở job T qua**; nếu khác thì P từ chối.

### P. Chạy thật cặp 200..249
1. Chỉ khi T qua và **người dùng đã cho phép**: bật công tắc xác nhận rồi bấm **P**. Lệnh: `python -u generate_adversarial_examples_ERT.py --pair_start 200 --pair_end 250 --allow_downloads --output /marimo/orert_run/out_200_249` (mọi tham số khác mặc định: 300 bước, `log_every` 10, epsilon 16, rho 0,3...), job nền, state json có pid và thời điểm khởi động, log `logs/prod.log`, file exit. Cổng: một job tại một thời điểm, GPU trống ≥ 24000 MiB, đĩa trống ≥ 10 GB.
2. **Thời gian ước tính (không đo trên stack này):** lần đo trước trên cùng loại GPU là khoảng 226 giây/cặp cho 300 bước (stack torch 2.11), tức khoảng 3,1 giờ cho 50 cặp. Môi trường A (torch 2.6.0) có thể khác; ô tiến độ tính lại ETA từ khoảng cách đo thực giữa các cặp đã xong của lần chạy này.
3. **Resume:** mã tấn công bỏ qua cặp đã có PNG. Nếu job `died` hoặc `failed` (kể cả sau khi sandbox khởi động lại mà `/marimo` còn): bấm **retry P** (tối đa 2 lần chạy tổng cộng). Trước khi chạy lại, notebook chuyển PNG hỏng hoặc cụt sang `out_200_249.invalid/` để cặp đó được tính lại, giữ nguyên các PNG đã xong, và lưu log lần trước thành `prod.attempt1.log`. Lỗi hai lần: dừng và báo cáo.
4. Đừng bấm P khi job đang `running` (notebook chặn).

### Theo dõi tiến độ
Ô "Progress of P" tự refresh. Báo định kỳ (ví dụ mỗi 15-30 phút): trạng thái, nhãn môi trường (đọc từ job `prod`), số cặp xong trên 50, dòng log cuối (cặp, bước), thời gian đã chạy, ETA (ước tính) và cơ sở tính, cùng cờ "EXPORT NOW". Không bấm gì khi job đang chạy trừ E và các ô chỉ đọc.

### E. Export (bất kỳ lúc nào: một phần hoặc cuối)
Bấm **E**: gói các PNG đã xong và hợp lệ (đủ IEND, 224x224 RGB 8-bit), `manifest.json` (mỗi file: tên, sha256, kích thước; mỗi PNG thêm pair id và `rgb_sha256` của pixel PNG đã lưu; `pending_pairs`; `invalid_pngs`; nhãn môi trường; lệnh đã chạy), và (trong zip đầu) log và state json. Mỗi zip dưới 8 MB (giới hạn nhúng); nếu không vừa, tự chia thành `..._zip01of02.zip`, `..._zip02of02.zip`... (chia theo kích thước, kiểm trên byte zip thật). Mỗi zip có nút tải và sha256 in ra; **tải xuống ngay, so `Get-FileHash -Algorithm SHA256` với sha256 in trên trang trước khi làm việc khác**. Bản sao cũng lưu ở `/marimo/orert_run/export/`. **Export sau mỗi 10 cặp xong và khi kết thúc.** Mỗi lần export lại đóng toàn bộ PNG đã xong (bản sau chứa bản trước).
**Ước tính kích thước (chưa đo trên 50 cặp thật):** PNG 300 bước của cặp 0 và 1 đã đo là 107.821, 115.658 byte (bản mã cũ) và 107.939, 115.584 byte (bản mã mới nhất); lấy trung bình khoảng 111,8 KB, 50 PNG khoảng 5,6 MB (cận trên 50 x 115,7 KB = 5,8 MB); PNG không nén thêm được. Log tqdm nén tốt (ước tính vài trăm KB, chưa đo). Tổng một zip khoảng 6 MB, dưới 8 MB; một zip chứa tối đa khoảng 68 PNG ở cỡ lớn nhất đã đo. Nếu vượt, notebook tự chia nhiều zip.

## Báo cáo của operator tại mỗi điểm
R0: GPU, đĩa, có git/conda/uv. R1: `head`, `method`, kết quả sha256. R2: `Images OK` và các số đếm. A1: trạng thái, `rc`, 15 dòng cuối log. A2: các trường probe ở trên. B (nếu có): bước đã chạy và probe. T0: `ok`, `bad`. T: `checks`, `final`, `png`, 25 dòng log cuối. P: lệnh, nhãn môi trường, số cặp xong/50, dòng log cuối, ETA (ước tính). E: tên, kích thước, sha256 từng zip và sha256 tính ở local.

## Đã kiểm chứng và chưa kiểm chứng

**Đã kiểm chứng (local, CPU, bằng `tests/test_orert_molab_run_prep.py`):** notebook compile được và không có đường bỏ guard hay chuỗi khoá API; hằng số commit và manifest 24 file khớp `git cat-file` của commit ghim, hằng số zip ảnh/zip mã khớp file và `BUILD_REPORT.json`; cả 100 ảnh khớp `rgb_sha256` của bank bằng đúng loader tấn công; lệnh T và P parse đúng bằng `get_args` thật của mã tấn công và chỉ chứa các cờ đã nêu; các bước clone với git giả (lệnh chính xác, HEAD sai, git thiếu, lệch hash); ghép/xác minh/giải nén parts thật và parts tổng hợp, từ chối khi sai; bậc thang A, B, probe và chọn môi trường với runner giả; cổng của A1, B, T, P (gọi trực tiếp các ô với marimo giả); đánh giá T với log tổng hợp (mọi nhánh lỗi); preflight pixel và kiểm PNG trên ảnh thật; máy job (khoá nối tiếp, cổng GPU/đĩa, lưu trữ lần thử, giới hạn hai lần, chạy nền thật nếu có linux); ETA, vệ sinh resume, export (trần 8 MB, chia zip, manifest, hash pixel).
**Chưa kiểm chứng (không khẳng định gì về MoLab):** MoLab có git, conda, uv hay không; uv tải được python 3.10 hay không; wheel `torch==2.6.0` chạy được trên GPU Blackwell hay không; mẹo `.pth` của stage B; thời gian cài, tải checkpoint và tốc độ giây/cặp; notebook chưa được nạp bởi marimo thật (chỉ kiểm tĩnh bằng AST và marimo giả); widget upload và `mo.download` nhiều zip trên trình duyệt thật; hành vi sandbox khi bị thu hồi.
