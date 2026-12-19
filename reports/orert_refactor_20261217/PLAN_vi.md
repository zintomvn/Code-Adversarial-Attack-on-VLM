# Plan tổ chức lại code ERT thành `src/ORERT_Attack` (17/12/2026)

**Mục tiêu nghiên cứu.** Đưa phương pháp ERT (nhánh `E27C_10V_ERT` của Exp27, cấu hình gốc ρ0,30 / λ_R0,50 / rel_cost0,50 / τ0,50 / entity_mass0,60) vào một repo có bố cục giống FOA-Attack và MPCAttack, với bộ tham số truyền qua dòng lệnh, và chứng minh bản mới cho cùng kết quả attack với bản Exp27 trên MoLab. Đây là refactor, không đổi thuật toán. Benchmark vẫn dùng reference là caption của chính VLM trên ảnh đích sạch, judge gpt-4o-mini, surrogate chỉ để tối ưu, held-out chỉ để đo.

Cập nhật vòng 2 (17/12/2026): tên đã đổi từ dạng có dấu gạch dưới giữa OR và ERT sang `ORERT` (`src/ORERT_Attack`, `tests/test_orert_attack.py`, `reports/orert_refactor_20261217`); bank JSON `graph_bank.json` và `caption_bank.json` (0..999) thay cho hai file 200 mẫu; thêm `tools/build_banks.py`, `requirements_eval.txt`, Gemma-4 và GPT-5.4. Chi tiết: mục Round 2 của `IMPLEMENTATION_REPORT.md`.

Trạng thái: **chờ duyệt**. Chưa tạo file nào trong `src/ORERT_Attack/`.

## 1. Nguồn và khuôn mẫu

| | Nội dung |
|---|---|
| Code ERT hiện tại | `src/exp/exp27_ert_transfer/` (`attack.py` 661 dòng, `transport.py` 269, `core.py`, `models.py`, `surrogates26.py`, `vendor/`, `graphs.json`). `exp28_head2head/{attack,transport,core,models,surrogates26}.py` giống hệt byte với Exp27, nên ERT200 và Exp31 dùng đúng thân code này. |
| MPCAttack (khuôn chính) | `generate_adversarial_examples_MPCAttack.py` (entry, `argparse`), `surrogates/FeatureExtractors/Clip*.py`, `utils.py`, `kmeans_pytorch/` (gói riêng của phương pháp), `blackbox_text_generation.py`, `gpt_evaluate.py`, `requirements.txt`, `README.md` |
| FOA-Attack (khuôn phụ) | `FOAttack.py` (hàm attack), `generate_adversarial_samples_foa_attack.py`, `config_schema.py` + `config/*.yaml` (Hydra), `surrogates/`, `utils.py` |

Quan sát từ hai repo mẫu mà bản mới sẽ **không** sao chép vì là lỗi:
- MPC: `--steps` được parse nhưng vòng lặp cứng `range(300)`; `--ensemble` không có `type` nên chuỗi nào cũng truy thành True; tên file ra `name[:-4] + "png"` thiếu dấu chấm.
- FOA: `CUDA_VISIBLE_DEVICES` gán cứng trong file; `config_name` mặc định trỏ tới yaml không có trong repo.

## 2. Cây thư mục đề xuất

```
src/ORERT_Attack/
├── README.md                                  # Requirements / Quick Start / Evaluation, như MPC
├── requirements.txt
├── generate_adversarial_examples_ERT.py       # entry: set_seed, to_tensor, ImageFolderWithPaths,
│                                              #   build_clip_models, run_attack, get_args, main (như MPC)
├── ERTAttack.py                               # hàm attack theo cặp: build_views, target_directions,
│                                              #   local_mix, project_update, attack_pair (như FOAttack.py)
├── utils.py                                   # ensure_dir, step_seed, crop_rectangle, photo, crop,
│                                              #   unit, orthogonal_source, save_image
├── surrogates/
│   ├── __init__.py
│   └── FeatureExtractors/
│       ├── __init__.py
│       ├── Base.py                            # BaseFeatureExtractor + encode/dense/text dùng chung
│       ├── ClipB16.py  ClipB32.py  ClipLaion.py   # snapshot + revision đã khóa, chỉ tải trong MoLab
│       └── Ensemble.py                        # EnsembleFeatureExtractorORERT (ba CLIP, fusion lam)
├── ert_transport/                             # gói riêng của phương pháp, như kmeans_pytorch/ của MPC
│   ├── __init__.py
│   ├── structure.py                           # patch_positions, view_positions, build_structure
│   ├── solver.py                              # feature_cost, sinkhorn, relation_cost, solve_plan
│   └── losses.py                              # local_energy, relation_loss
├── resources/                                 # git-ignore ảnh; giữ graphs và caption bank
│   ├── images/bigscale/nips17/…  images/target_images/1/…
│   └── graphs/foa_graphs.json                 # thay cho graphs.json 20–59 + 0–99 + 100–199
├── blackbox_text_generation.py                # CHỈ nếu bạn duyệt (mục 6, câu 1)
└── gpt_evaluate.py                            # CHỈ nếu bạn duyệt
```

## 3. Đối chiếu từng phần code cũ sang chỗ mới

| Code Exp27 | Chỗ mới | Ghi chú |
|---|---|---|
| `attack.main`, `argparse`, `COHORT_PAIRS` | `generate_adversarial_examples_ERT.py` `get_args()`, `main()` | bỏ guard MoLab cứng khỏi entry, chuyển thành kiểm tra thiết bị trong `build_clip_models` |
| `attack.attack_pair`, `build_views`, `photo_gains`, `local_mix`, `project_update`, `target_directions` | `ERTAttack.py` | giữ nguyên công thức và thứ tự RNG |
| `vendor/historical_ladder.step_seed`, `crop_rectangle` | `utils.py` | trích đúng hai hàm (khoảng 40 dòng), không kéo cả file 616 dòng |
| `vendor/ladder.CLIP_SNAPSHOTS` | hằng số trong từng `Clip*.py` | revision và sha giữ nguyên |
| `models.Surrogate`, `surrogates26.Surrogate26` | `FeatureExtractors/Base.py` + `Clip*.py` | hook lớp −2, MaskCLIP dense, `single_text`, `phrases` |
| `core.unit`, `orthogonal_source` (`gradient_cosine` bị bỏ ở vòng 2) | `utils.py` | |
| `transport.py` | `ert_transport/{structure,solver,losses}.py` | các hằng số cứng thành đối số hàm, giá trị mặc định lấy từ `get_args()` |
| `graphs.json` (20–59), graph 0–99 (Exp28), 100–199 (Exp31) | `resources/graphs/graph_bank.json` | gộp, kiểm hash caption với bank |

## 4. Bộ tham số (kiểu MPC, đổi bằng cờ dòng lệnh)

Giá trị mặc định = giá trị đã dùng trong Exp27 / ERT200.

| Nhóm | Cờ | Mặc định |
|---|---|---|
| Data | `--cle_data_path`, `--tgt_data_path`, `--graph_path`, `--caption_path`, `--output`, `--pair_start`, `--pair_end` | `resources/images/bigscale`, `resources/images/target_images`, `resources/graphs/graph_bank.json`, bank LLaVA, `./ERT`, 0, 200 |
| Model | `--input_res`, `--device`, `--clip_backbone` | 224, `cuda:0`, `B16 B32 Laion` |
| Optim | `--alpha`, `--epsilon`, `--steps`, `--seed` | 1,0 · 16 · 300 · 2023 (các cờ đều được dùng thật) |
| View | `--n_views`, `--scales`, `--gain_range`, `--crop_scale` | 10 · `0.25 0.5 1 2 4 ×2` · `0.5 1.5` · giá trị `CROP_SCALE` của ladder |
| Fusion | `--lam` | 0,6 (ảnh) và 0,4 (text), cùng tên với MPC |
| ERT local | `--rho`, `--lambda_rel`, `--rel_cost`, `--rel_rounds`, `--heat_tau`, `--entity_mass` | 0,30 · 0,50 · 0,50 · 2 · 0,50 · 0,60 (scene mass = 1 − entity_mass) |
| Solver | `--sinkhorn_eps`, `--sinkhorn_iters`, `--adv_relax` | 0,1 · 30 · 0,5 |

Ví dụ lệnh: `python generate_adversarial_examples_ERT.py --output ./ERT --rho 0.45 --steps 300`.

Lưu ý khoa học: Exp31 ghi rằng thay `sinkhorn_eps` cần hợp đồng riêng vì default argument bị bind lúc import. Bản mới truyền tường minh nên không còn lỗi đó, nhưng chỉ giá trị mặc định đã được kiểm.

## 5. Kiểm tra (không đổi thuật toán, chứng minh bằng số)

1. **CPU, cục bộ (không tải trọng số):** `py_compile`, `--help`, test đơn vị đã mang sang từ `exp27/tests/test_exp27.py` (transport, Sinkhorn biên, relation loss, projection, RNG `step_seed`/`crop_rectangle` bằng giá trị Exp27 đã lưu), test mặc định của `get_args()` bằng hằng số Exp27, script so cây thư mục với danh sách khuôn.
2. **MoLab smoke:** 2 cặp × 3 bước. Tiêu chí: G, O, L_E, L_R, D của bước 1–3 khớp `trajectory.jsonl` của Exp27 (nhánh E27C) trong sai số float32 ≤1e-5 tương đối.
3. **MoLab parity:** 1 cặp × 300 bước. Sửa theo rà soát Opus 17/12: không đòi `adv.png` trùng byte, vì backward của `TF.resized_crop` trên CUDA dùng atomicAdd và Exp27 không bật `use_deterministic_algorithms`, nên chính Exp27 cũng không lặp lại bit-exact; dấu update có thể lật ở pixel có gradient gần 0 rồi lệch dần. Tiêu chí: bước 1–3 khớp G, O, L_E, L_R, D với sai số tương đối ≤1e-4 (thay cho ≤1e-5 ở mục 2); sau 300 bước L∞ ≤ 16, đúng miền ảnh, và D cuối nằm trong dải biến động khi chạy lại Exp27 cùng loại GPU. Báo mức lệch pixel như số đo, không như điều kiện đạt.
4. **Opus 5.5 high:** rà bố cục so với danh sách khuôn FOA/MPC (mục 2), kiểm không có công thức nào bị đổi, trả báo cáo khớp/khác.
5. Theo `AGENTS.md`: subagent haiku 5.5 xhigh kiểm notebook/lệnh MoLab trước khi chạy; agent chính không tự chạy hay theo dõi notebook.

Ràng buộc MoLab: Exp31 đang chạy 8 biến thể tuning khoảng 55 giờ GPU (`TUNING_RUN_STATUS_vi.md`). Smoke/parity dùng session riêng, không đụng lane, không chạy lại baseline, `rho_low`, `rho_high`. Không tải trọng số về máy cục bộ.

## 6. Việc chờ bạn quyết (hỏi theo yêu cầu "nếu muốn đổi hay bỏ thì hỏi")

1. Giữ hay bỏ hai nhánh đối chứng `10V` (không local) và `OT` k-means.
2. Giữ hay bỏ các phần dư mà `PIPELINE_REVIEW_20261217_vi.md` đã liệt kê (log chẩn đoán, panel E/R, gradient token chỉ để log conflict, hằng số Exp26/CERT, k-means luôn được dựng, receipt/fingerprint/resume, supervisor, held-out, judge).
3. Kiểu cấu hình: argparse như MPC hay Hydra như FOA.
4. Có đưa script đánh giá (`blackbox_text_generation.py`, `gpt_evaluate.py`) vào repo mới không.

## 6b. Quyết định của người dùng (17/12/2026)

1. Chỉ ERT. Bỏ nhánh `10V` và `OT` k-means.
2. Bỏ hết phần dư (diagnostic, panel E/R, gradient token chỉ để log conflict, hằng số Exp26/CERT, k-means, receipt/fingerprint, supervisor, held-out, judge cũ, tên Surrogate26). Thêm `--log_every` kiểu MPC. Resume đơn giản: bỏ qua ảnh đã có file ra.
3. argparse như MPC, không Hydra, không `config_schema.py`.
4. Thêm hai script đánh giá `blackbox_text_generation.py` và `gpt_evaluate.py`; judge chỉ chạy khi có biến `E27_JUDGE_APPROVED=1`.

Test đặt ở `tests/test_orert_attack.py` (thư mục tests gốc của repo) để cây `src/ORERT_Attack` giống FOA/MPC, không có thư mục test.

## 7. Phân công mô hình

| Việc | Mô hình |
|---|---|
| Lập plan, đối chiếu bố cục, quyết định thiết kế | Opus 5.5 high (review cuối) |
| Viết, chuyển, sửa code | Sonnet |
| Kiểm notebook và smoke trước khi chạy dài | Haiku 5.5 xhigh (theo AGENTS.md) |
| Chạy MoLab và theo dõi | subagent, không phải agent chính |
