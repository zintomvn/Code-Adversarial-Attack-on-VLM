# Exp27 — kế hoạch kiểm tra và chạy MoLab

Ngày 12/12/2026. User yêu cầu kiểm tra và chạy Exp27 trên MoLab. Thiết kế khoa học giữ nguyên DESIGN_vi.md; sửa lỗi ghi tiến độ caption trong spec: 160 ảnh mỗi VLM, 320 tổng hai VLM.

**Sửa cấu hình trước chạy:** prefix SO400M `dd658faa` không tồn tại trong repo đã chỉ định. Giữ nguyên encoder `google/siglip-so400m-patch14-384` (SigLIP gốc, không đổi sang SigLIP2); khóa full revision hợp lệ `9fdffc58afc957d1a03a25b10dba0329ab15c2a3` từ metadata tra trực tiếp trong MoLab, xác minh config/processor trước tải. Đây là sửa pin không hợp lệ trước khi có kết quả Exp27; ghi lại bằng chứng trong preflight. Không thay ngưỡng hay số encoder của M.

**Mục tiêu:** kiểm chứng transfer của ERT trên 40 cặp FOA 20–59, độc lập với 20 cặp đã dùng chọn ERT ở Exp26. So ERT với 10V và OT bằng ba encoder held-out. Không kết luận hiệu quả caption chỉ từ surrogate hoặc held-out margin.

- A/B/C dùng đúng công thức Exp26, bỏ D; 120 lượt × 300 bước, epsilon 16, alpha 1, momentum 0. Ba lane chia cohort đúng một lần; smoke cặp 20, ba bước, cả ba nhánh.
- Đồ thị khóa từ caption LLaVA độc lập; xác minh ảnh RGB/caption/hash/graph/cohort trước build. Không dùng caption victim xây attack. Các file khoa học được yêu cầu sao chép phải khớp byte; fake-model parity kiểm tra update A/B/C.
- Main phụ trách nghiên cứu và phạm vi. Builder sửa lỗi code cụ thể, không đổi giả thuyết. Verifier độc lập chạy CPU fake/tiny random-model checks, hash và receipt; executor chỉ chạy đúng hash PASS. Haiku không có trong phiên trước; ghi rõ model verifier thực tế, không gán nhãn Haiku sai.
- Executor dùng tài khoản của user đang đăng nhập Chrome. Kiểm tra trạng thái/file/process Exp27 trước upload để tránh chạy trùng; không rerun Exp26. Không restart sandbox có công việc đang chạy.
- Mọi pretrained checkpoint và lượt chạy model đều ở MoLab. Tái dùng cache trước; fetch checkpoint pin còn thiếu trực tiếp ở MoLab. Dependency thiếu phải báo, không tự pip install. Không đọc/ghi key hoặc tải weights local.
- Sau attack: CLIP-L/14-336, SigLIP2-base, SigLIP-SO400M chỉ đo ảnh PNG, ghi revision/processor; không quay lại tối ưu hoặc chọn tham số. Encoder lỗi được ghi rõ, phép đo thiếu ba encoder không được coi là kết luận đầy đủ.
- Caption ngay trong supervisor: Qwen3-VL-8B và InternVL3-8B pin revision, NF4, greedy, max 64 token, batch 1. Mỗi VLM 40 clean target làm reference và 120 ảnh attack. Không judge, GPT-5 hoặc API trong lượt này. Nếu sau này được duyệt chấm, gpt-4o-mini so caption attack với caption clean target của chính VLM.
- Log mỗi bước được flush vào trajectory.jsonl; notebook hiện stage, lane/pair/arm/step, loss, tiến độ /120, held-out/caption progress, lỗi và heartbeat, cập nhật khoảng 20 giây. Xác minh render thực tế trước bàn giao.
- Lưu artifact không có weights; ZIP summary ≤2 MB với dữ liệu bytes eager trong output notebook, hash và nút tải phải được kiểm tra. Snapshot output tóm tắt không thay cho audit raw logs/ảnh. Nếu raw chưa khôi phục được, báo đúng giới hạn, không ghi audit PASS.
- H4/H5 dùng ba held-out, bootstrap ghép cặp 10.000 lần seed 0, CI và 24/40 wins; H6 dùng 32/40, missing phải ghi rõ. H7 chưa được chấm. Khi hoàn tất xác minh 120 receipt, 36.000 dòng và checkpoint PNG, xuất summary ngay và bổ sung tóm tắt giả thuyết vào reports/README.md.
