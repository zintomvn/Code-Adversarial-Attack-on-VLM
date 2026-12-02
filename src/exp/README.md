# Mã nguồn thí nghiệm OSRT

Đây là bản sao nguyên byte của các snapshot mã nguồn đã dùng. Giữ bản gốc ngoài repo để đối chiếu provenance. Không sao chép trọng số, ảnh, caption, kết quả, checkpoint, ZIP hay bytecode.

| Thí nghiệm / config | Thư mục |
|---|---|
| Exp1: OSRT bỏ Local OT | [exp1_osrt_no_ot](exp1_osrt_no_ot/) |
| Exp2: OSRT + visual anchor | [exp2_osrt_visual_anchor](exp2_osrt_visual_anchor/) |
| Exp3: `E3_OSRT_text_centroid` | [exp3_6_osrt](exp3_6_osrt/) |
| Exp4: `E4_OSRT_multi_resolution` | [exp3_6_osrt](exp3_6_osrt/) |
| Exp5: `E5_OSRT_identity` | [exp3_6_osrt](exp3_6_osrt/) |
| Exp6: `E6_OSRT_uniform_coverage` | [exp3_6_osrt](exp3_6_osrt/) |
| Exp4R: `E4R_OSRT_multi_resolution_random_adv_crop` | [exp4r_random_crop](exp4r_random_crop/) |

Exp3–6 dùng chung runner, chọn arm bằng `--config-id`; giữ cấu trúc gốc để bảo toàn code đã chạy. Các snapshot giữ `vendor/`, `tests/`, cấu hình, README và script build. `historical_base.py` được giữ nguyên.

Script triển khai và theo dõi nằm trong `orchestration/` từng nhóm. Lần chạy lại Exp4 hai mẫu nằm tại `exp3_6_osrt/orchestration/exp4_rerun2/`, dùng chung code Exp3–6. Cell persistence/progress và resume-evaluation ở Exp1 phục vụ workflow ablation dùng chung với Exp2. Inventory chỉ là metadata surrogate.

Orchestration giữ đường dẫn tuyệt đối `/marimo/...` và tên thư mục triển khai lịch sử; không tự chuyển thành đường dẫn repo. Pipeline Exp4R cần `frozen_helpers.py` và `preflight.py` ở thư mục MoLab đích; bản nguồn đã xuất từ deployment được lưu nguyên byte trong `exp4r_random_crop/orchestration/`. Các script này không được coi là có thể chạy ngay từ local.

`build_bundle.py` dùng `Path(__file__).parent`, không cần sửa đường dẫn local. Khi chạy tại vị trí mới, ZIP sẽ được tạo ở thư mục cha `src/exp/`; allowlist bundle gốc không bao gồm `orchestration/`. Lần di chuyển này không chạy build hay tạo ZIP.

Chỉ kiểm tra SHA256 và parse AST Python; không import module, chạy test, tải model hoặc chạy attack. Test arithmetic CPU không cần pretrained có thể chạy riêng theo README từng snapshot. Mọi tác vụ có model/trọng số, kể cả smoke test, phải chạy trong MoLab và ưu tiên checkpoint đã có. Reference benchmark là caption clean target do chính VLM được đánh giá sinh; judge gpt-4o-mini, caption bank độc lập.

[migration_manifest.json](migration_manifest.json) ghi đường dẫn gốc, đích, SHA256, kích thước, thời điểm sao chép và kết quả kiểm tra. Code phương pháp được giữ nguyên byte, bản gốc ngoài repo không bị xóa.

## Thí nghiệm mới sau khi đưa source vào repo

[exp7_exp41_osrt](exp7_exp41_osrt/README.md) chứa hai ablation từ Exp1: Exp7 lấy gradient trên toàn khung ảnh adv; Exp4.1 giữ brightness/RGB và crop, thêm resolution 56/112/168/196/224 trên năm gradient views. Target crop và loss giữ nguyên Exp1. Script triển khai MoLab ở `orchestration/`. Đây là code mới, không thuộc manifest sao chép lịch sử phía trên; bundle của nhóm này xuất vào `outputs/` hoặc đường dẫn chỉ định.
