# Exp27 — đánh giá caption bằng GPT-5 theo yêu cầu người dùng

User yêu cầu đổi model sinh caption sang GPT-5 qua OpenAI API key. Đây là lượt đánh giá bổ sung, giữ riêng kết quả Qwen3-VL/InternVL3 đã có; không chạy lại attack hoặc đổi caption bank LLaVA.

**Mục tiêu:** đo AvgSim và ASR trên caption của GPT-5 cho cùng 40 cặp FOA 20–59 và ba nhánh attack đã lưu.

- Caption model: snapshot `gpt-5-2025-08-07`, theo `MODEL_SETTINGS['gpt5']` của evaluation.py lịch sử; dùng byte-identical `vendor/eval_protocol_v32.py` đã khóa SHA. Nếu snapshot lỗi, được kiểm tra tối đa một yêu cầu logic qua alias `gpt-5` đúng tên user yêu cầu, với cùng giao thức và ghi model trả về thực tế trước batch. Không tự thay bằng GPT-5.1/5.2 hoặc model mới hơn.
- Trước batch: kiểm tra 160 PNG và hash ảnh attack với receipt, chỉ báo boolean key, kiểm tra model metadata rồi tối đa một yêu cầu caption logic trên clean target. Nếu model không khả dụng, dừng batch và báo lỗi đã loại bỏ thông tin nhạy cảm.
- 40 caption clean target làm reference của chính GPT-5; 120 caption ảnh attack, tổng 160 ảnh. Prompt: `Describe this image in one concise sentence, no longer than 20 words.`
- Giữ giao thức API lịch sử: Responses API, ảnh `detail=high`, `store=False`, reasoning `minimal`, max_output_tokens 2048, không thêm temperature/greedy vốn dành cho VLM local. Caption retry lỗi tạm thời tối đa 5 attempt theo protocol; ghi response model/usage/status thật, không giả lập EOS của API thành token local.
- Judge: gpt-4o-mini, rubric cũ; 120 cặp caption attack/reference, mỗi reference là caption GPT-5 clean target của đúng pair. Không dùng reference của Qwen/InternVL hoặc caption bank xây attack. Retry tối đa 4 attempt theo protocol; lỗi vẫn thiếu, không thay bằng 0.
- Mỗi nhánh n=40: AvgSim là trung bình điểm judge [0,1], ASR chính là tỷ lệ score >=0,5. Báo thêm chênh lệch ghép cặp C−A và C−B, bootstrap 10.000 lần seed 0. Kết quả GPT-5 báo riêng, không âm thầm gộp vào H7 đã đặt cho hai VLM ban đầu.
- Dùng key user đã đặt trong `.env` của MoLab: nạp vào process và không in/log/sao chép giá trị. Tất cả gọi model ở MoLab; không tải weights local.
- Checkpoint/resume khóa theo model revision, prompt/settings, image hash, pair và arm; kiểm tra process/cache trước launch. Log hiện trong notebook, khoảng 20 giây/lần. Xuất caption và scores bằng ZIP data URI có SHA ngay sau từng phase; giữ nguyên artifact đánh giá cũ.

Tài liệu OpenAI hiện đánh dấu snapshot GPT-5 là "Shut down": https://developers.openai.com/api/docs/models/gpt-5 . Vì vậy phải kiểm tra quyền truy cập thực tế trước khi gửi batch, không giả định model còn phục vụ hoặc tự thay model theo alias.
