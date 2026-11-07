# Molab notebook · My-Attack-V3

Import **my_attack_v3_molab.py** vào Molab. Upload/giải nén toàn bộ thư mục
`My-Attack-V3` và dataset, chọn GPU, sửa `CODE_DIR`, `ENV_DIR` và `CONFIG`
trong cell tham số. Cấu trúc dataset phải là ImageFolder:

```text
/marimo/My-Attack-V3/generate_adversarial_examples_MPCAttack.py
/marimo/My-Attack-V3/molab/evaluation.py
/marimo/datasets/resources/images/bigscale/<class>/<id>.png
/marimo/datasets/resources/images/target_images/<class>/<id>.png
```

Source/target có cùng tập ID; tên ID không được trùng giữa các class.
Các đường dẫn chỉ là mặc định, có thể sửa hoàn toàn. Không cần folder MPCAttack
hay các notebook baseline để chạy gói này.

1. Sửa `num_samples`, `start_index`, output và tham số attack. Mặc định N=200,
   seed=2023, epsilon=16 pixel, 300 steps, 10 negatives, caption_attempts=80.
2. Bấm **Cài môi trường**: Python 3.11 riêng, torch 2.8 / CUDA 12.8.
3. Bấm **Attack**. File attack và negatives.py được giữ nguyên. Lệnh đầy đủ
   hiển thị trong notebook; không có lệnh ngầm chạy attack khi import.
4. Nhập API key bằng ô password hoặc Molab Secret `OPENAI_API_KEY`.
5. Bấm **Description** rồi **Đánh giá**. Có thể xóa model khỏi CONFIG trước khi
   bắt đầu nếu không muốn chạy đủ bốn model. Mỗi model dùng subprocess riêng.
6. Tải `OUTPUT/evaluation/asr_comparison.csv`, các `per_sample.csv`,
   `captions.json`, `scores.json`, `summary.json` và checkpoint cần lưu.
   Notebook không tự upload Drive hay ghi Sheets.

LLaVA ASR = LLaVA-1.5-7B; InternVL ASR = InternVL3-8B; hai model còn lại là
Qwen3-VL-8B-Instruct và GPT-5 mini (snapshot 2025-08-07). Local caption dùng NF4,
greedy decoding, tối đa 64 token; source/target/adversarial dùng cùng prompt.
`caption_judge_protocol.py` được sao nguyên từ protocol evaluation v3.2 trong
repository, giữ rubric và adapter để so kết quả cùng protocol. Không sao chép
hay thay đổi implementation attack từ `src/MPCAttack`.

Targeted ASR = tỷ lệ caption adversarial có similarity với caption target
**>= 0.3**, chấm bằng GPT-4o, temperature=0, max_tokens=100. Có thể chỉnh judge
và threshold trước khi chạy; khi so với phương pháp khác phải dùng cùng protocol.
GPT-5 mini là model caption, không phải judge chung. API sử dụng tài khoản của bạn.

Chưa đủ N completion markers hoặc sai hash/config: không sinh caption/đánh giá.
Chấm lỗi: ASR để trống/PENDING, không coi là attack thất bại. Chạy lại
caption/judge dùng cache thành công và thử lại lỗi. Đổi config phải dùng output
directory mới; không xóa checkpoint để vượt điều kiện dừng của attack gốc.
Attack thiếu negative sau 80 lần sẽ dừng, không tăng cap hoặc bỏ mẫu tự động.

Offline checks (không GPU/API):

```bash
python -m unittest discover -s molab -p test_workflow.py -v
```

## Historical implementation

`legacy_v1/` preserves the previous pipeline/recovery code, configuration, surrogate dependencies and synthetic tests. `PRESERVED_FILES.json` records pre-migration byte hashes. Original experiment ZIPs and Drive snapshots remain unchanged.

The editable implementation now lives in the four MPC-named scripts at the parent directory. Those scripts do not import this legacy package.

Historical launch instructions and source locks refer to the original packaged layout. Reproduce historical runs from their original verified source ZIP, rather than treating this moved folder as a new approved launch package.

Offline historical checks:

```bash
python -X utf8 -m unittest discover -s src/My-Attack-V3/molab/legacy_v1 -p "test_*.py" -v
```
