# Exp27 — kiểm tra caption GPT-5 theo yêu cầu người dùng

**Chưa chạy được batch GPT-5:** cả snapshot `gpt-5-2025-08-07` và alias `gpt-5` đều trả HTTP **404** khi gọi caption qua Responses API chính thức. Alias báo `model_not_found`, `invalid_request_error`. Không tự đổi sang GPT-5.1, GPT-5.2 hoặc model khác.

Kiểm tra trên MoLab ngày 12/12/2026: snapshot lúc 20:15:25 (+07), alias lúc 20:16:48 (+07). API key có trong môi trường tiến trình; endpoint là OpenAI chính thức, không phải proxy tùy chỉnh. Metadata `models.retrieve` vẫn trả được cả hai ID, nhưng điều đó không bảo đảm model dùng được với yêu cầu caption thực tế. Không ghi giá trị key vào log, file export hoặc chat.

Đã kiểm tra đủ **160 ảnh**: 40 clean target và 120 ảnh attack, hash khớp inputs/receipt. Mỗi model ID chỉ thử một yêu cầu caption logic trên clean target cặp 20, dùng `CaptionGenerator` byte-identical của protocol cũ: prompt một câu tối đa 20 từ, image detail high, reasoning minimal, max_output_tokens 2048, store false. GPT-5 không truyền temperature. Protocol có tối đa 5 retry cho lỗi kết nối/rate limit/server; HTTP 404 không retry. Không có caption thành công.

**Không khởi chạy 160 caption bulk hoặc 120 điểm judge mới.** ASR/AvgSim GPT-5 vẫn chưa có, không phải bằng 0. Kết quả Qwen3-VL/InternVL3 và 240 điểm judge đã hoàn tất trước đó được giữ nguyên; không trộn với phép đánh giá GPT-5 chưa chạy. Không rerun attack hoặc model local.

Cần người dùng chọn model caption khả dụng khác hoặc khôi phục quyền truy cập trước khi tiếp tục. [Trạng thái](GPT5_EVALUATION_STATUS.json) · [Snapshot preflight](GPT5_PREFLIGHT_STATUS.json) · [Alias preflight](GPT5_ALIAS_PREFLIGHT_STATUS.json).
