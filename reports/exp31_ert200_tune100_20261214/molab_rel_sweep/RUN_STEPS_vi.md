# Exp31 quét `lambda_rel` / `rel_cost` — các bước chạy trên MoLab

Kế hoạch: [PLAN_rel_sweep_vi.md](../PLAN_rel_sweep_vi.md). Trọng số model chỉ tải trong MoLab.

## File

| File | Vai trò |
|---|---|
| `exp31_rel_sweep.py` | notebook marimo để Import (sinh bởi `build.py`, không sửa tay) |
| `outputs/exp31_rel_sweep_20261221/parts/inputs.part00..08` | 100 ảnh nguồn + 100 ảnh đích (PNG 224, đã khớp hash pixel trong caption bank) |
| `rs_core.py`, `rs_run.py`, `notebook.template.py`, `build.py` | mã nguồn của notebook |

Sửa mã thì chạy lại `python reports/exp31_ert200_tune100_20261214/molab_rel_sweep/build.py` rồi `python -m unittest discover -s tests -p "test_exp31_rel_sweep.py"`.

## Mỗi lane một notebook, một GPU RTX Pro 6000

**Giới hạn sandbox (quan sát ngày 21/12, suy luận từ thời gian, chưa kiểm chứng với tài liệu MoLab):**
- Hai lane **chạy được đồng thời** (hai sandbox GPU, danh sách notebook báo "Running 2"). Lần đầu lane A chết khi mở lane B: nguyên nhân chưa rõ (có thể do sandbox mới của lane A chưa ổn định chứ không phải giới hạn một GPU).
- Sandbox **sống khoảng 3 giờ, không phải 12 giờ**: lane A và B cùng bắt đầu khoảng 02:58Z và cùng dừng khoảng 05:59Z, log không có lỗi (A dừng ở 55/250, B ở 50/250, ~215.7 s/endpoint). Sandbox mới không giữ file trong `/marimo`.
- Vì vậy mỗi lane cần **Resume nhiều lần** (250 endpoint ≈ 15 giờ ≈ 5–6 phiên), và **mỗi lần Resume phải đăng nhập Drive lại** (người dùng dán mã, nên cần có người ở máy mỗi ~3 giờ).
- Chỉ kết quả đã lên Drive (có `pNNNN.ack.json`) là bền. Pair đang chạy dở khi sandbox dừng bị mất, tối đa 5 endpoint (~18 phút) mỗi lần.
- Mở notebook sau khi sandbox chết sẽ tạo sandbox GPU mới trống; log hiển thị là bản cache cũ (so pid và `updated_utc` với giờ hiện tại).

| Lane | Cặp | Cấu hình |
|---|---|---|
| A | 0–49 | cả 5 (baseline chạy lại, `lambda_low/high`, `rel_cost_low/high`), xen kẽ theo cặp |
| B | 50–99 | cả 5, như trên |

1. Import `exp31_rel_sweep.py`, đặt tên `Exp31 rel sweep lane A` (hoặc `B`), gắn GPU **trước** khi làm gì khác (đổi CPU sang GPU tạo sandbox mới).
2. Ô đầu tiên sau phần mô tả phải báo tên GPU và `ORERT_Attack code: OK, commit 28b64294dd verified`.
3. Mục 1: thả cả 9 file `inputs.part*`. Phải thấy `Inputs ready`. Widget treo thì thả từng file, các phần đã nhận được giữ lại.
4. Mục 2: **người dùng** bấm `Sign in to Google Drive`. Ô ngay dưới nút in URL và hiện ô nhập: mở URL, cho phép, dán mã, Enter. Phải thấy `write and read-back ... OK`. Mã dùng một lần, có hiện trong console của ô đó; log và zip export không lưu nó. Chưa đăng nhập thì vẫn Start được, nhưng kết quả chỉ nằm trong sandbox.
5. Mục 3: chọn lane, bấm `Start / Resume the attack`. Đóng trình duyệt không dừng tiến trình.
6. Theo dõi mục 4 (log `attack_laneA.log` / `attack_laneB.log`). Log phải có `G0 VERDICT: PASS`. Dòng `G1 (report only)` chỉ ghi độ lệch giữa baseline mới và ảnh Exp31 đã lưu, không chặn gì. Lần đầu tải 3 CLIP (vài GB). Mục `Drive problems` liệt kê lỗi upload/khôi phục.

Tốc độ đo được: ~215.7 s/endpoint (1.39 it/s, 300 bước). 250 endpoint mỗi lane ≈ 15 giờ, tức khoảng 5–6 phiên sandbox ~3 giờ mỗi lane (mỗi phiên ~50 endpoint).

## Resume khi sandbox dừng (làm ngay khi thấy dừng, mỗi lane một lần)

1. Mở notebook của lane (A: `nb_f5Cf5xZJUFxxDJcY9hUJtq`, B: `nb_3g27TeoftumLfAEP3v9QvB`), chờ ô setup báo GPU và `commit 28b64294dd verified`. Nếu mục 4 hiện pid cũ và `updated_utc` cũ thì đó chỉ là log cache của sandbox đã chết.
2. **Người dùng** bấm `Sign in to Google Drive`, mở URL, dán mã, Enter, thấy `write and read-back ... OK` (không để Claude đọc/gõ mã). Đăng nhập **trước** khi Start.
3. Mục 1: thả 9 phần `inputs.part00..08`; thả theo từng nhóm (00–03, 04–07, 08) và chờ mỗi nhóm báo xong. Phải thấy `Inputs ready (all 100 pairs)`. Nếu báo thiếu phần (`N / 9 parts received`) thì thả lại đúng các phần thiếu. Nếu ô vẫn hiện kết quả cũ, bấm "Run stale cells" (nút play góc dưới phải) rồi thả lại.
4. Mục 3: chọn đúng lane (A hoặc B), bấm `Start / Resume the attack`. Phải thấy `Lane X: started (pid N)`.
5. Kiểm tra mục 4 sau 1–2 phút: `state RUNNING`, `G0 PASS`, `drive CONNECTED`, `tasks_done` bằng số kết quả đã có trên Drive (A: 55, B: 50 ở lần resume đầu), không có `Drive problems`. Sau ~4 phút phải có thêm 1 endpoint mới (~215 s) và cột `on Drive` tăng.
6. Ghi lại giờ bắt đầu: sandbox dự kiến hết sau ~3 giờ. Khi dừng, lặp lại từ bước 1. Start khi chưa đăng nhập Drive sẽ tính lại từ đầu và kết quả không bền.

## Eval (sau khi cả hai lane xong, một notebook)

1. Trong notebook đó (hoặc sandbox mới của nó): ảnh đã thả, Drive đã đăng nhập.
2. **Người dùng** tự thêm `OPENAI_API_KEY=...` vào `.env` của notebook.
3. Mục 5: bấm `Start eval`. Bấm nút là đồng ý gửi ảnh adversarial (GPT-5.4) và caption (judge) sang OpenAI.
4. Eval từ chối nếu chưa đủ 500 kết quả (cấu hình × cặp) và liệt kê phần thiếu. Ô nào có dưới 100 cặp được chấm thì ghi `INCOMPLETE` trong summary và không ra quyết định; bấm lại để chạy bù.
5. Quyết định: mean I ≥ 0.001 và p bootstrap hai phía đã hiệu chỉnh Holm < 0.05; nhiều cấu hình đạt thì lấy mean I lớn nhất (D thấp nhất). Kết quả ở ô dưới nút và Drive `Exp31_rel_sweep/final/`.

## Lưu trữ trên Drive (`Exp31_rel_sweep/`)

`<config>/pNNNN.zip` (adv.png, receipt.json, trace.jsonl) kèm `pNNNN.ack.json` sau khi đọc lại khớp SHA256; `gates/`, `eval/`, `final/`, `probe/`. Mục 6 của notebook tạo zip tải về (không có trọng số).
