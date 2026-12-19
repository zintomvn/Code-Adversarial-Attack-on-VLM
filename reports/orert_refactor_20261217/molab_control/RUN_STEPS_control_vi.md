# ORERT control trên MoLab — các bước cho browser agent (18/12/2026)

## Mục tiêu nghiên cứu

Smoke ngày 17/12 của `src/ORERT_Attack` lệch số Exp31 đã lưu (bước 1: G lệch tương đối 4,5e-5, D lệch 1,6e-3; tăng tới 6,6e-3 ở bước 3). G của bước 1 được tính trước mọi cập nhật nên độ lệch nằm ở forward pass. Lần chạy này là **đối chứng quyết định**: trên **một** sandbox mới, **một** GPU, **cùng** đầu vào, so (A) mã gốc Exp28/Exp27 ERT không đổi, (B) `src/ORERT_Attack` chạy hai lần, (C) giá trị tham chiếu đã lưu. Kết luận tự động (trung lập) cho biết giải thích nào được số liệu ủng hộ: nondeterminism GPU, khác biệt mã cũ/mới, hay tham chiếu không tái lập được trong phiên mới. Surrogate CLIP chỉ tối ưu; D là khoảng cách trên surrogate, không phải điểm VLM. **Không caption, không judge, không API key.**

**Cập nhật vòng 6 (20/12): S6 chạy đầu tiên (sau S2).** Một review chỉ-đọc kèm bằng chứng GPU từ S6 trước đó cho thấy nguồn lệch số bước 1: loader Exp27 tạo tensor nguồn/đích bằng `torch.from_numpy(rgb).permute(2, 0, 1).float()[None]` (strides `(3, 1, 672, 3)`, giá trị theo thứ tự H, W, C), còn DataLoader của `src/ORERT_Attack` trả tensor liền khối NCHW (strides `(150528, 50176, 224, 1)`). Layout chọn kernel cuDNN (TF32) của conv patch của CLIP B16 và LAION g-14, nên làm bước 1 lệch 1e-4 đến 1e-3; ép `channels_last` thì quá tay với các crop của đích (crop của đích ở mã cũ là NCHW vì `resized_crop` của tensor `(3, 1, 672, 3)` trả NCHW). Bản sửa: hàm `exp27_layout` trong `generate_adversarial_examples_ERT.py` dựng lại đúng layout của mã cũ sau khi DataLoader trả batch (giá trị, dtype và hash pixel không đổi; không có cờ CLI mới). Lần chạy này **kiểm tra bản sửa trên GPU**: S6 so mã cũ, mã cũ lần hai (nhiễu của chính mã cũ) và mã mới.

**Phần mở rộng (19/12, tuỳ chọn S3d, S4d, S5c).** Câu hỏi: chạy đủ **300 bước** cho cặp 0 và 1 thì mã mới (`src/ORERT_Attack`) có cho đầu ra cùng mức với mã gốc Exp28/Exp27 không? Đo D cuối (bước 300) của mã cũ và mã mới, so với D cuối của các lần chạy đã lưu của cùng cặp, kèm so sánh PNG (không ngưỡng). Verdict ba bậc được **đăng ký trước khi chạy** (xem mục S5c); D là khoảng cách trên surrogate, không phải điểm tấn công qua VLM held-out, và stage này không có caption hay judge.

## Quy tắc cứng

1. **Tài khoản.** Tài khoản MoLab kỳ vọng (người dùng đã chọn): `lmduc23@clc.fitus.edu.vn`. Dùng đúng trình duyệt Chrome của người dùng có `deviceId` `de695534-b544-43c3-a568-72e75de5cf4e` (tên hiển thị "Browser 1"); **không bao giờ** dùng trình duyệt khác. Trước khi làm gì khác, đọc tên tài khoản hiển thị trong giao diện MoLab (góc trên/menu người dùng) và chụp lại. **Nếu khác tài khoản kỳ vọng thì dừng ngay và báo cáo**, không tạo notebook, không upload gì.
2. Notebook mới tên đúng **`ORERT control 20261218`**. Không mở, không sửa, không chạy lại bất kỳ notebook hay tiến trình nào khác trong tài khoản (đặc biệt notebook Exp31 nếu có). Không `kill`, không xoá file ngoài `/marimo/orert_*`. Không đọc/ghi `/marimo/exp31*`.
3. Trọng số chỉ tải **trong MoLab** (`HF_HOME=/marimo/orert_model_cache`, notebook tự đặt). Không tải trọng số về máy local. File được phép tải về local duy nhất: `orert_control_results.zip` (ước tính khoảng 3,6 MB khi có các dump S6, và khoảng 5-5,5 MB khi bật mọi stage tuỳ chọn; đều là ước tính, chưa đo trên MoLab; S3d+S4d thêm khoảng 1 MB, ước tính từ trajectory đã lưu nén còn khoảng 140 KB và PNG khoảng 108 KB mỗi cặp; notebook từ chối nhúng zip lớn hơn 8 MB).
4. Không nhập API key, không bật judge/caption.
5. **Quy tắc dừng:** một stage lỗi **hai lần** thì dừng và báo cáo toàn văn log (30 dòng cuối), không tự sửa mã, không đổi tham số, không bấm "chạy lại" khi tiến trình còn sống. Notebook cũng chặn: mỗi lúc chỉ một tiến trình GPU, job lỗi chỉ retry tối đa 2 lần.
6. Chạy **tuần tự đúng thứ tự** S0, S1 (+ kiểm tra sandbox), S2, **S6 (đứng đầu, bản mặc định mới)**, rồi S3a, S4a, S4b (3 bước), S5. Các bước tuỳ chọn (S3b, S3c, S4c, S5b, S3d, S4d, S5c, công tắc `dump_contiguous` của S6, phải bật TRƯỚC lần bấm S6 đầu tiên) chỉ làm khi người dùng đã cho phép; S3d, S4d, S5c (300 bước, cặp 0 và 1) chỉ khi người dùng yêu cầu.
7. Môi trường là python cài sẵn của MoLab (không tạo venv, không pip install): đây chủ ý để giống stack của smoke 17/12 (torch 2.11.0+cu130, transformers 5.20.1, numpy 2.4.6, RTX PRO 6000 theo báo cáo cũ). Ghi lại đúng phiên bản và GPU hiển thị.

## Chuẩn bị (máy local, agent điều phối làm)

Các file nằm ở `outputs/orert_molab_control_20261220/parts/` (bundle mới có `exp27_layout`; các thư mục `..._20261218` và `..._20261219` là bundle cũ, không dùng cho lần này):

| File | Vai trò |
|---|---|
| `control_bundle.part00`, `control_bundle.part01` | bundle chia mỗi phần tối đa 2 MiB (2.188.323 byte cho toàn bộ zip) |
| `PARTS_MANIFEST.json` | sha256 và kích thước từng phần; bắt buộc upload cùng |

Hằng số `BUNDLE_SHA256` trong notebook là sha256 của `control_bundle.zip`: `bbcc8cbd7da1dc480cad07bef311ccfaf45c2afdf9cd164f291eb3b95806598d`. Notebook là `reports/orert_refactor_20261217/molab_control/orert_molab_control.py` (marimo). Dùng đúng bản notebook và bản parts sinh cùng lần (`build_control_bundle.py` tự cập nhật hằng số).

## Các bước

### 0. Tạo notebook (kỹ thuật đã dùng được lần trước)
Theo báo cáo operator lần smoke 17/12 (các thao tác chi tiết không được lưu trong repo; chỉ các sự kiện sau được ghi nhận: notebook tạo bằng Import Notebook từ file `.py`; widget upload nằm trong shadow DOM; operator đã điều hướng tab tới URL iframe marimo và dùng DataTransfer):
1. Mở `https://molab.marimo.io`, xác nhận tên tài khoản (quy tắc 1). Tạo notebook bằng **Import Notebook** từ file `.py` (`orert_molab_control.py`), rồi đổi tên thành `ORERT control 20261218`. Không dán nội dung vào ô. Chọn GPU RTX Pro 6000 nếu có lựa chọn; ghi lại loại GPU.
2. Kiểm tra ô "sandbox check" (ngay dưới phần mở đầu) báo `/marimo/orert_control` **chưa tồn tại**; nếu đã tồn tại thì dừng và báo cáo (xem S1, mục 0). Kiểm tra không có ô báo lỗi "multiple definitions", và ô thiết lập (ô đầu sau phần mở đầu) không ném `RuntimeError` (lỗi này chỉ xuất hiện khi không phải MoLab).
3. File marimo `.py` **không lưu output của ô**: lưu notebook không bảo vệ kết quả; chỉ bản tải về ở S7 là bền vững.

### S0. Báo cáo môi trường (1 phút)
Bấm **S0**. Ghi lại: tên GPU, driver, compute capability, bộ nhớ GPU còn trống, dung lượng đĩa trống, phiên bản python/torch/transformers/numpy.
- **Dừng và báo cáo** nếu GPU còn trống dưới 24000 MiB hoặc đĩa trống dưới 10 GB.

### S1. Upload bundle (2 MiB mỗi phần) (2-3 phút)
0. **Notebook phải MỚI và sandbox phải sạch.** Tạo notebook mới bằng **Import** (mục 0 ở trên); **không** dùng lại notebook ngày 18/12 hay sandbox của nó. Ngay khi mở notebook mới (trước khi bấm S0), ô kiểm tra nằm ngay dưới phần mở đầu của notebook tự báo `/marimo/orert_control` có tồn tại hay không (chỉ đọc, không xoá gì). **Nếu đã tồn tại thì dừng và báo cáo** (không bấm S0, S1; không xoá thư mục), vì S0 và S1b ghi vào thư mục này nên kiểm tra phải xảy ra trước.
1. Widget upload của notebook nằm trong **shadow DOM** nên công cụ chọn phần tử thông thường không thấy `input[type=file]`. Cách đã dùng được lần trước: **điều hướng chính tab đó tới URL của iframe marimo** (iframe chứa notebook; lấy `src` của iframe trong trang MoLab) để widget nằm trong tài liệu cấp cao nhất, rồi nạp file bằng **`DataTransfer`**: tạo `new DataTransfer()`, `dt.items.add(new File([bytes], tên_file))` cho từng file, gán `input.files = dt.files` trên `input[type=file]` (tìm đệ quy trong mọi `shadowRoot`; tên phần tử bọc ngoài không được ghi lại trong repo, đừng giả định) và phát `new Event('change', {bubbles: true})`. Nếu công cụ `file_upload` của Chrome hoạt động được trực tiếp trên `input[type=file]` thì dùng cách đó (đơn giản hơn). Dù cách nào, **upload cả ba file**: `control_bundle.part00`, `control_bundle.part01`, `PARTS_MANIFEST.json`; mỗi file nhỏ hơn hoặc bằng 2 MiB (không POST file lớn hơn trong một lần).
2. Bấm **S1a**. Kết quả phải liệt kê ba file, `Refused: []`.
3. Bấm **S1b** (ghép, so sha256 với hằng số, giải nén vào `/marimo/orert_control`). Kỳ vọng: `Bundle OK`. Sai sha256 hoặc `FileExistsError`: dừng và báo cáo (không chỉnh hằng số).
- Widget treo quá 2 phút: tải lại trang, upload từng file một. Vẫn treo: dừng và báo cáo (không dán base64 dài vào ô).

### S2. Kiểm CUDA của python cài sẵn (1-2 phút)
Bấm **S2**. Báo lại nguyên văn: `torch`, `torch_cuda`, `cudnn_version`, `cudnn_allow_tf32`, `matmul_allow_tf32`, `transformers`, `numpy`, `device`, `capability`, `kernels_ok`. Nếu `ok` là `false`: dừng và báo cáo. Mọi job sau từ chối chạy khi S2 chưa qua.

### S6. Chẩn đoán tensor bước 1 (chạy ngay sau S2)
**Mục đích.** Kiểm trên GPU rằng mã mới với layout Exp27 cho đúng các tensor của bước 1 như mã cũ. Công tắc xác nhận phải bật rồi bấm **S6**; công tắc thứ hai (`dump_contiguous`) chỉ bật khi người dùng yêu cầu, và **phải bật TRƯỚC lần bấm S6 đầu tiên**: job `diag` đã `done` thì không bao giờ chạy lại, nên bật công tắc sau đó không thêm dump nào. Nếu S6 lỗi, dùng nút **retry S6** (tối đa 2 lần chạy, cùng các cổng như S3a). Cổng: S2 đã qua và bundle đã giải nén (S1b); **không** cần S5 (khác bản trước). Lệnh gồm các dump (script `diagnose_step1.py`, cặp 0, `--allow-downloads`):
1. `dump_old`: mã cũ (`--code old`).
2. `dump_old_repeat`: chính mã cũ chạy lần hai (nhiễu giữa hai lần chạy của mã cũ trên GPU này).
3. `dump_orert`: mã mới (`--code new`, mặc định `--layout exp27`: gọi hàm thật `exp27_layout` trên batch của DataLoader, đúng như `run_attack`).
4. (tuỳ chọn) `dump_contiguous`: mã mới với layout thô của DataLoader (`--layout contiguous`), chỉ để so layout.
Sau đó các so sánh: `cmp_old_vs_orert` (kỳ vọng giống hệt), `cmp_old_vs_old` (mức nhiễu), (tuỳ chọn) `cmp_old_vs_contiguous`. Mỗi dump ghi trong `meta` các strides của nguồn, đích, `target_views`, `views`, `delta` và cờ TF32; bước 1 có thêm `step1.grad_x_g`, `grad_x_o`, `grad_x_l` (gradient tại các view) để tách conv backward khỏi pull-back về pixel.

**Kết quả kỳ vọng (giả thuyết cần kiểm, chưa được đo trên GPU sau bản sửa).** `cmp_old_vs_orert` giống hệt (sha256) ở: `input.*`, `text.*`, `ctx.*`, `step1.target_views`, `tbar.*`, `obar.*`, `views`, `features.*`, `G`, `O`, `grad_x_g`, `grad_x_o`, `grad_x_l`, `plan.*`, `L_E`, `L_R`. Các mục cuối `pixel_*`, `direction`, `delta_after`, `D` hoặc giống hệt, hoặc chỉ khác ở mức nhiễu của `cmp_old_vs_old`. Strides trong `meta` phải là: nguồn và đích `[3, 1, 672, 3]`, `views` `[150528, 1, 672, 3]`, `target_views` `[150528, 50176, 224, 1]`, cả mã cũ lẫn mã mới.

**Quy tắc quyết định.** (Thứ tự kiểm: E trước, rồi A-D.)
- **A.** Mọi mục giống hệt: chấp nhận bản sửa, sang S3a, S4a, S4b (3 bước, S5), rồi các stage 300 bước nếu người dùng yêu cầu.
- **B.** Chỉ các mục `pixel_*` (và `direction`, `delta_after`, `D` kéo theo) lệch cỡ 1e-8: nghi cộng nguyên tử (atomics) ở bước pull-back; chấp nhận nếu `cmp_old_vs_old` cũng lệch đúng ở các mục đó, cùng bậc độ lớn.
- **C.** Chỉ `tbar.*` (và các mục phụ thuộc) lệch: kiểm `target_views_strides` trong `meta`; phải là NCHW `[150528, 50176, 224, 1]`.
- **D.** `ctx.*` hoặc `features.*` lệch: nếu strides trong `meta` của hai bên khác nhau thì chỗ gọi `exp27_layout` sai; nếu strides đã giống thì giả thuyết layout là sai và cần dump riêng của normalizer và patch_embedding cho từng model (việc của vòng sau, báo cáo toàn văn `first_divergent` và `divergent_groups`).
- **E.** Lệch ở `input.*`, `text.*` hoặc `ctx.*` **trước** các mục nhạy layout (`step1.target_views`, `step1.views` và sau đó): **dừng và báo cáo**, không chạy thêm stage nào (S3a, S4a, S4b, các stage tuỳ chọn). Đây là lệch ở dữ liệu vào hoặc ở dựng ngữ cảnh, không phải ở layout; kể cả khi các mục sau cũng lệch, báo `first_divergent` và `divergent_groups` nguyên văn. Một mục có ở bên này mà thiếu ở bên kia (`missing in A`/`missing in B` trong `rows`) cũng tính là lệch.

Sau S6 hãy báo: `first_divergent` và `divergent_groups` của từng so sánh, các strides trong `meta`, `cudnn_allow_tf32`, `matmul_allow_tf32`. Không diễn giải thêm.

**Thời gian (ước tính, chưa đo).** Mỗi dump nạp lại ba CLIP từ cache (khoảng 6,7 GB đọc mỗi lần; dump đầu tiên tải về) rồi chạy một bước, nên con số "4-6 phút" là lạc quan: ước tính, tối đa 10 phút cho toàn S6 khi checkpoint đã có trong cache; thêm một lần nạp nữa nếu bật `dump_contiguous`. Lệnh S6 nối các bước bằng `;` và mỗi so sánh chỉ chạy khi cả hai file dump của nó tồn tại, nên một dump lỗi không chặn `cmp_old_vs_old`; job vẫn báo `failed` (rc 1) nếu có bất kỳ dump hoặc so sánh nào lỗi. Vì S6 chạy trước S3a nên **dump đầu tiên tải ba checkpoint CLIP vào `/marimo/orert_model_cache`** (ước tính 3-12 phút, chưa đo); các stage sau dùng lại cache.

### S3a. Mã CŨ (Exp28 ERT, không đổi) — cặp 0 và 1, 3 bước
Bấm **S3a**. Lệnh thực chạy (cwd `/marimo/orert_control/control/old_code`):
`python -u ert_launch.py --input-dir /marimo/orert_control/control/inputs --output-dir /marimo/orert_control/out_old --pairs 0 1 --arms E27C_10V_ERT --steps 3 --lane control --allow-downloads`
Nguồn mã cũ: bundle lấy từ `src/exp/exp28_head2head` (`ert_launch.py` là của Exp28); các module lõi `attack.py`, `core.py`, `models.py`, `transport.py`, `surrogates26.py` giống hệt byte với `src/exp/exp27_ert_transfer` (đã so sha256), nên **không** phải cả bundle là bản sao byte của Exp27. Lần đầu tải 3 checkpoint CLIP vào `/marimo/orert_model_cache` (ước tính 3-12 phút, chưa đo), nạp model 1-2 phút, rồi 2 cặp x 3 bước. Mã gốc chỉ nhận `--steps` 3 hoặc 300 và viết cờ là `--allow-downloads` (gạch nối), khác mã mới (`--allow_downloads`). Việc phải kiểm đầu tiên sau khi bấm: trong vài giây phải có `state/old.job.json` và `logs/old.log` bắt đầu bằng `=== old start ...`; nếu tiến trình chết ngay, `state/old.exit` có mã khác 0. Theo dõi các dòng `{"event": ...}` ở khung "old state". Khi `done` (rc 0) mới sang bước sau. `Traceback` hay `RuntimeError` về `/marimo` hoặc `cuda`: ghi lại, dừng (quy tắc 5).

### S4a, S4b. Mã MỚI hai lần (cùng sandbox, cùng GPU)
1. Bấm **S4a** sau khi S3a `done`. Lệnh: `python -u generate_adversarial_examples_ERT.py --pair_start 0 --pair_end 2 --steps 3 --log_every 1 --output /marimo/orert_control/out_new_run1 --allow_downloads` (cwd `/marimo/orert_control/src/ORERT_Attack`). Dùng lại cache model nên khoảng 2-3 phút.
2. Khi `done`, bấm **S4b** (lệnh y hệt, `--output .../out_new_run2`). Notebook không cho chạy khi một job khác còn sống.
3. `SnapshotMismatch` (thông báo `expected sha256 ... actual ...`) sau khi tải xong là điều kiện dừng thật: ghi chính xác file lệch, dừng báo cáo.

### S5. So sánh và kết luận trung lập
Bấm **S5** (CPU). Ghi lại nguyên văn: `Control verdict` (một trong `NO_MATERIAL_DEVIATION`, `E1_gpu_run_to_run_nondeterminism`, `E2_code_difference_old_vs_new`, `E3_stored_reference_not_reproducible`, `AMBIGUOUS`, `NONE_SUPPORTED`, `INCOMPLETE`), bảng độ lệch tương đối lớn nhất cho mỗi cặp so sánh (new1-new2, old-new1, old-new2, old-ref, new1-ref, new2-ref) theo G, O, L_E, L_R, D, khối `numbers`, khối `explanations`, khối `png` (sha256 byte và số pixel khác của `adv.png` cũ/mới), và `checks` (traceback, dòng trùng). Không diễn giải thêm; không đổi ngưỡng.

### Bước tuỳ chọn (chỉ khi người dùng cho phép; mỗi bước vài phút)
- **S3b**: bật công tắc "OPTIONAL runs", bấm **S3b** (chạy lại mã cũ, đo nhiễu của chính mã cũ). Nếu dùng thì bấm **S5 lần nữa** để verdict có thêm `old_old2`.
- **S3c** rồi **S4c** (cặp 49, 300 bước, mã cũ rồi mã mới, khoảng 5-12 phút mỗi lần), sau đó **S5b** (chỉ đo, không có verdict).
- **S3d, S4d, S5c (cặp 0 và 1, 300 bước; tuỳ chọn mới 19/12)**, theo đúng thứ tự **S3d rồi S4d rồi S5c**, sau khi S3a, S4a, S4b đã `done` và công tắc "OPTIONAL runs" đã bật:
  1. **S3d** (mã cũ): job `old300_p01`, lệnh `python -u ert_launch.py --input-dir /marimo/orert_control/control/inputs --output-dir /marimo/orert_control/out_old300_p01 --pairs 0 1 --arms E27C_10V_ERT --steps 300 --lane control --allow-downloads` (cwd `control/old_code`; cờ gạch nối như S3a).
  2. **S4d** (mã mới): job `new300_p01`, lệnh `python -u generate_adversarial_examples_ERT.py --pair_start 0 --pair_end 2 --steps 300 --log_every 10 --output /marimo/orert_control/out_new300_p01 --allow_downloads` (cwd `src/ORERT_Attack`; cờ gạch dưới). Chỉ bấm khi S3d đã `done` (khoá một tiến trình GPU mỗi lúc).
  3. **S5c** (CPU): so sánh, ghi `long_pairs01.json`, in bảng và verdict.
  Thời gian dự kiến: khoảng 2 cặp x 300 bước, **ước tính 10-25 phút mỗi mã, chưa đo trên MoLab** (tham khảo: receipt Exp31 của cặp 1 ghi 226 giây cho 300 bước, receipt Exp28 của cặp 0 ghi 726 giây; môi trường khác nhau). Cache model đã có từ S3a nên không tải lại.
  **Ngưỡng verdict, đăng ký trước khi chạy** (cũng nằm trong `compare_control.py` và `reference_long_pairs01.json`): với mỗi cặp, `[lo, hi]` là min/max của D cuối đã lưu của cặp đó (Exp28 và Exp31 cho cặp 0 và 1; Exp27 chỉ có cặp 20-59 nên không có). **PASS** nếu D cuối nằm trong `[lo*(1-0,0185), hi*(1+0,0185)]`; **BORDERLINE** nếu nằm trong `[lo*(1-0,058), hi*(1+0,058)]`; còn lại **FAIL**. Cùng phép thử cũng được báo cho mã cũ (mã cũ có tái lập các lần chạy đã lưu trong sandbox mới không). Tổng: **PASS** chỉ khi cả hai cặp PASS cho mã mới và các kiểm tra hợp lệ đều đạt (đủ 300 bước, Linf <= 16, miền 0..255); có FAIL (hoặc kiểm tra hợp lệ hỏng) thì FAIL; còn lại BORDERLINE; thiếu dữ liệu thì INCOMPLETE. 0,0185 và 0,058 là median và p90 của độ lệch tương đối giữa Exp28 và Exp31 trên các cặp 0-99; median chỉ **xấp xỉ** 0,0185 (khoảng 0,0180 đến 0,0185 tuỳ mẫu số dùng để tính độ lệch tương đối) và được dùng **đúng như đã đăng ký** (0,0185), không tính lại. Số PNG (max_abs, số pixel khác, số pixel lệch > 2, mean abs, RMS, Linf so với ảnh nguồn, identical_bytes) và độ lệch bước 1..3 chỉ được **báo, không có ngưỡng**; log mã mới ghi bước 1, mỗi 10 bước và bước 300 nên bước 2, 3 báo "not logged".
  Khi báo cáo, chép nguyên văn khối verdict, `per_pair` (final D, tier, PNG, `dev_steps_1_to_3_old_new`) và `validity`; không diễn giải nguyên nhân.
- **S6** đã chuyển lên ngay sau S2 (xem mục S6 ở trên); không còn là bước tuỳ chọn sau S5.

### S7. Export (bắt buộc làm trước khi rời notebook)
Sandbox có thể bị thu hồi và `/marimo` khi đó rỗng. Bấm **S7**: notebook tạo zip nhỏ (log, state, verdict, `trajectory.jsonl`, PNG, so sánh dump; **không** có cache HF), in kích thước, sha256 và **danh sách tên các thành viên của zip** (chỉ tên, không nội dung). Nếu đã chạy S3d, S4d, S5c thì zip **phải** có `out_old300_p01/` (mã cũ: `adv.png`, `trajectory.jsonl`, `receipt.json` cho mỗi cặp) và `out_new300_p01/` (mã mới: chỉ PNG `img/nips17/0.png`, `1.png`; mã mới **không ghi `receipt.json` và không ghi `trajectory.jsonl`**, đường đi chỉ nằm trong `logs/new300_p01.log`), `logs/old300_p01.log`, `logs/new300_p01.log` và `long_pairs01.json`; kiểm danh sách tên in ra ngay dưới sha256 (ô S7) trước khi rời notebook. Làm ngay, theo thứ tự, trước mọi việc khác:
1. **Bấm link tải `orert_control_results.zip` ngay lập tức** và lưu về máy local.
2. Tính sha256 trên máy local (`Get-FileHash -Algorithm SHA256 orert_control_results.zip`) và **so với sha256 notebook đã in**. Khác nhau: bấm S7 lần nữa, tải lại, báo cáo.
3. Giải nén vào **một thư mục mới, trống** (không giải nén chung với thư mục khác); không chạy file nào trong zip.

## Phải trả về

1. Tên tài khoản MoLab đã đọc được và xác nhận trùng tài khoản kỳ vọng; loại GPU, compute capability, driver; phiên bản python/torch/cuDNN/transformers/numpy và cờ TF32.
2. Với từng stage: trạng thái, rc, thời gian bắt đầu/kết thúc, lỗi nếu có (30 dòng cuối log).
3. Toàn văn kết quả S6 (các so sánh, `first_divergent`, `divergent_groups`, `meta` với strides và TF32), toàn văn kết quả S5 (verdict, bảng, `numbers`, `explanations`, `png`, `checks`) và, nếu có, S5b, S5c (verdict ba bậc, final D cũ/mới/đã lưu, PNG, validity).
4. Dung lượng cache model, thời gian tải model.
5. `orert_control_results.zip`: kích thước và sha256 (trong MoLab và sau khi tải), đường dẫn thư mục đã giải nén.
6. Xác nhận: không đụng tới notebook/tiến trình khác, không tải trọng số về local, không nhập key.

## Mốc thời gian dự kiến (không tính chờ giao diện)

| Việc | Ước tính |
|---|---|
| S0, S1, S2 | 5 phút |
| S6 (ba dump, hai so sánh; dump đầu tải checkpoint ở sandbox mới) | ước tính tối đa 10 phút khi cache sẵn (mỗi dump nạp lại 3 CLIP), cộng 3-12 phút tải (chưa đo) |
| S3a (tải 3 CLIP + nạp + 2 cặp x 3 bước) | 6-15 phút |
| S4a, S4b (cache có sẵn) | 2-3 phút mỗi lần |
| S5, S7 | 2 phút |
| Tuỳ chọn S3b, S3c+S4c, S3d+S4d+S5c, `dump_contiguous` | 2-3, 10-25, 20-50 (ước tính, chưa đo), 1 phút |
| Tổng (không tuỳ chọn, gồm S6) | khoảng 30-40 phút (ước tính) |
