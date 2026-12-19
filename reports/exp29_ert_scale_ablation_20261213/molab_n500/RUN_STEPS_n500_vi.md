# Exp29 N500: chạy ERT cặp 200–499 trên MoLab (hướng dẫn ngắn)

Mục tiêu: sinh ảnh adversarial ERT cho 300 cặp FOA 200..499 (nối sau 0..199), checkpoint lên Google Drive sau mỗi 25 cặp, rồi caption bằng Qwen3-VL, InternVL3, Gemma-4, GPT-5.4 và chấm bằng gpt-4o-mini. Tài khoản MoLab: minhducc2kg (Chrome Browser 2). Chi tiết thiết kế: `PLAN_N500_RUN_vi.md`.

## Việc của bạn (agent không làm thay)
1. Upload `outputs/exp29_n500_20261219/exp29_pairs200_499.zip` (73,7 MB, sha256 `ebaf5820…c5f`) lên Drive, thư mục `Exp29_N500/inputs/` trong folder `1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2`.
2. Trong notebook trên MoLab: Files → Remote storage → thêm Google Drive → đăng nhập tài khoản có quyền ghi vào folder đó (mỗi phiên mới có thể phải đăng nhập lại).
3. Thêm `OPENAI_API_KEY=...` vào file `.env` của notebook (panel Files). Notebook chỉ hiện "present: yes/no".
4. Bấm các nút Start: **N6** (attack) và **N8** (eval). Bấm N8 nghĩa là bạn đồng ý gửi ảnh cho GPT-5.4 và caption cho judge.

## Thứ tự trong notebook (mỗi phiên mới làm lại N1–N4)
Chọn LANE trước (A = cặp 200–349, B = 350–499, SINGLE = 200–499). Hai lane chạy song song cần hai notebook, mỗi cái một sandbox/GPU riêng.
N1 môi trường → N2 (G1) probe Drive → N3 clone code (commit `32fdcfd`, kiểm 24 sha256) → N4 tải zip ảnh từ Drive → N5 test G3+G4 (3 bước, 4 cặp, checkpoint, xóa, khôi phục; 10–25 phút) → N6 Start attack → N7 theo dõi → (khi cả hai lane xong) N8: G5a preflight API rồi Start eval → N9 theo dõi eval.

## Sức khỏe bình thường (N7)
D bước 1 khoảng 0,45–0,65; D cuối khoảng 0,15–0,19; linf 16; khoảng 226 giây mỗi cặp; khoảng 22 GB VRAM; "pairs ACKed on Drive" tăng 25 sau mỗi chunk (~1,6 giờ). Supervisor tự dừng cấp cặp mới ở 10h30, dừng attack ở 11h00, thoát ở 11h30 của tuổi sandbox. Hết phiên: mở phiên mới, làm lại N1–N4 rồi N6; nó khôi phục các cặp đã ACK từ Drive và chỉ chạy phần còn thiếu.

## Quy tắc
Không đặt `ERT_ALLOW_NON_MOLAB`. Không dừng notebook không phải của ta. N1 thấy GPU đang bị dùng thì dừng và hỏi, không kill. Một cặp lỗi dừng chunk sau 1 lần thử lại. Lỗi API không bao giờ thành điểm 0. Chưa kiểm chứng đến khi chạy thật: ghi Drive từ MoLab, đăng nhập Drive từ tiến trình tách rời, tải trọng số CLIP/VLM trong MoLab, thời gian eval.
