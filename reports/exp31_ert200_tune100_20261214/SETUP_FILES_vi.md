# Exp31: cập nhật stage chuẩn bị dữ liệu

## Đã bổ sung

- `exp31_preflight_v3.py`: notebook tự chứa, import trên MoLab được; mount inventory read-only mặc định; canonical prep, durable readback probe và blank graph template chỉ chạy khi cờ opt-in/path rõ ràng. Không chứa cell model/caption/attack.
- `experiments/exp31_ert200_tune100_20261214/exp31_preflight.py`: notebook MoLab import được, chỉ ghi hướng dẫn/checklist; không nạp model hay chạy attack.
- `prepare_inputs.py`: ghép theo numeric stem `i→i`, RGB, Resize short side 224 BICUBIC antialias rồi CenterCrop224; ghi raw, PNG và decoded RGB SHA256 cho mỗi role.
- `storage_probe.py`: chỉ chạy khi đã chỉ định mount persistent bằng `EXP31_DURABLE_ROOT`; ghi, đóng, mở lại, so SHA256; mount thiếu/lỗi là BLOCKED.
- `graph_review_template.py`: buộc đúng một caption LLaVA target mỗi ID 100–199 và tạo bản ghi `pending` rỗng. Không suy ra entity/relation tự động.

## Kiểm tra hiện có

- Python syntax compilation cho các helper và `protocol.py`: PASS.
- v3 đã `py_compile`; kiểm tra inline JSON round-trip và path normalization: PASS. Default read-only inventory trên MoLab chạy được, chỉ thấy `/marimo`; các biến source/target/release chưa đặt.
- Inventory chỉ đọc ở repo: có 1.000 ảnh stem số cho source và 1.000 cho target; ID 100–199 tồn tại ở cả hai. Chưa tạo ảnh canonical trên máy local.
- Chưa chạy MoLab preflight trong lượt này: quyền truy cập trang MoLab qua Chrome tool bị treo. Notebook Exp31 mới đã được parent xác nhận đã import trước đó; cần import lại bản cập nhật và upload helper scripts để chạy commands trong sandbox.

## Lệnh theo thứ tự trong MoLab

```bash
python /marimo/exp31/prepare_inputs.py --source "$EXP31_SOURCE_DIR" --target "$EXP31_TARGET_DIR" --out "$EXP31_RELEASE/inputs"
python /marimo/exp31/storage_probe.py --root "$EXP31_DURABLE_ROOT"
# Chỉ sau khi hai bước trên PASS: chạy generator LLaVA độc lập đã được audit trong MoLab.
python /marimo/exp31/graph_review_template.py --bank "$EXP31_RELEASE/llava_bank.json" --out "$EXP31_RELEASE/graphs_review.json"
```

Đường dẫn, bank generator, mounted storage, reviewer và graph review cho 100–199 vẫn cần cung cấp/xác nhận. Không chạy model hoặc attack cho tới khi các release và hash đã được audit.
