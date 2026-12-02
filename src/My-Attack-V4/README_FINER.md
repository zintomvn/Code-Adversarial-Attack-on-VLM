# FINER object, attribute, relation và concept replacement

Mode mới là **opt-in**. Thêm `--concept_extractor finer_oar` để dùng; bỏ cờ này sẽ giữ nhánh semantic cũ. Default chỉ được chuyển sau khi pilot thật đạt gate trong plan.

## Luồng xử lý

1. Qwen tạo K source captions và K target captions như trước.
2. Mỗi target caption đi qua ba task độc lập: object, attribute và relation.
3. Python kiểm tra literal evidence, gán entity ID và vị trí unit. Attribute/relation head không bị buộc nằm trong main-object shortlist.
4. Mỗi editable unit được đề xuất replacement bằng prompt indexed của FINER. Model không trả negative caption hoàn chỉnh.
5. Python thay đúng một span trong original positive. Ký tự ngoài span giữ nguyên.
6. Frozen CLIP encoders chấm cosine giữa candidate và parent positive, lấy trung bình scalar qua backbones, rồi chọn global top K.
7. Ở runner V4, caption nguồn/đích tạo CLIP anchors cho InfoNCE của MPCAttack. Mỗi caption trong negative bank thêm một logit vào cùng mẫu số với anchor nguồn. Mặc định mỗi bước dùng một crop ngẫu nhiên, theo lịch crop của MPC.

Grounding có bước sửa định dạng trước validator: khôi phục chữ hoa/thường khi chỉ có một literal token khớp trong caption, hoặc bỏ head bị đưa nhầm vào biên source span. Không tự chọn giữa các mention lặp lại, không sửa số ít/số nhiều và không tạo evidence mới. Raw response được giữ nguyên; mọi thay đổi nằm trong `grounding_repairs` ở checkpoint và graph diagnostics. Validator vẫn kiểm tra source cuối cùng đúng từng ký tự và không chứa preserved head.

Với danh sách dùng chung động từ như `Shelf holds bowls, plates`, clause canonical `holds plates` không phải literal span. Khi xác minh được chuỗi noun-list liền kề, extractor lưu hai evidence có thật (`holds`, `plates`) và giữ unit đó `editable=false`. Nó không sửa span qua một predicate hoặc mệnh đề khác. `source:null` thiếu lý do sẽ được bổ sung lời giải thích đúng với việc model chưa cung cấp span. Checkpoint schema thất bại trước đó có thể được kiểm tra lại bằng các sửa định dạng này mà không gọi lại model; lỗi và raw response cũ vẫn được giữ.

Nếu không thể tách preserved head an toàn khỏi source, unit được giữ với `source:null`, `editable=false` và audit `uneditable_overlap`; evidence/head/targets vẫn phải qua validator. Trường hợp model ghi `ok` nhưng trả danh sách rỗng được chuẩn hóa thành `not_applicable`, với lý do chỉ nêu rằng model không trả unit được hỗ trợ. Không thêm fact hoặc giả định rằng toàn bộ ảnh không có thuộc tính đó.

Replacement nhận toàn bộ K target captions làm context để tránh chọn một thuộc tính đã được mô tả đúng trong caption khác của cùng ảnh. Source-image captions không đi vào context này. Prompt ưu tiên thuộc tính loại trừ nhau; điều này không thay thế kiểm tra ảnh để phát hiện false negatives.

Một FINER unit có thể là object slot, cả adjective group hoặc relation clause, không nhất thiết một từ hay một fact nguyên tử. Canonical phrase được rephrase; source span dùng để edit phải có vị trí thật. Unit không ánh xạ chắc chắn thì lưu `editable=false`.

Các file nguồn FINER được pin theo commit trong `finer_prompt_sources/manifest.json`. Bộ few-shot extraction 2/2/1 và negative 5/4/3 được đưa vào chat history, có metadata original/adapted. `ATTRIBUTION.md` mô tả các bất nhất của upstream được ghi nhận khi chuyển format.

Các số trên là few-shot gốc của FINER. Ví dụ grounding bổ sung dạy capitalization, sở hữu cách và head-free spans; chúng không thay thế các ví dụ gốc. Pilot MoLab dùng thêm bundle `molab_finer_prompts.json`, được truyền qua `--finer_prompt_bundle` và lưu fingerprint cùng bank.

## Cách chạy

`--crop_views 1` là mặc định. Mỗi bước lấy một crop ngẫu nhiên, tính
gradient và cập nhật momentum một lần. Dùng `--crop_views 2` để chạy
lại thí nghiệm lấy trung bình gradient trên hai crop. Mỗi crop gọi
`info_nce_loss` với target làm positive,
source và K negative captions làm negatives, dùng `--tau 0.2 --omega 2` mặc định.
Mỗi negative anchor dùng đặc trưng ảnh đích và thay embedding caption đích
bằng embedding của negative caption ở các nhánh CLIP. InternVL và DINOv2
dùng cùng đặc trưng đích cho các anchor này. Với `--lam 0.6`, mỗi nhánh
CLIP trộn 60% đặc trưng ảnh đích và 40% embedding negative caption.
Dùng `--no-infonce_caption_negatives` để đo riêng tác động của bank trên
cùng số crop. Với cấu hình một crop mặc định, cờ này cho mốc InfoNCE
hai logits với caption anchors của V4.
Các cờ loss text và `--gradient_fusion` thuộc các thí nghiệm V4 trước đó.

Từ thư mục này, dùng môi trường Torch/Torchvision CUDA và Transformers >=4.57,<5 đã cài dependencies của V4. Hai thư mục ảnh phải theo ImageFolder, ghép cùng thứ tự tên file:

```bash
python -u generate_adversarial_examples_MPCAttack.py \
  --cle_data_path /marimo/v4-inputs-20/source \
  --tgt_data_path /marimo/v4-inputs-20/target \
  --output /marimo/v4-finer-concepts \
  --concept_extractor finer_oar --concepts_only
```

Thay `--concepts_only` bằng `--negative_bank_only` để kiểm tra pool/top K. Bỏ cả hai cờ để chạy attack. Hai chế độ diagnostic bỏ qua InternVL/DINO và image optimizer; runner hiện vẫn khởi tạo CLIP trước pipeline, nên đây không phải chế độ chỉ load Qwen.

Các budget mặc định:

| Cờ | Giá trị | Ý nghĩa |
|---|---:|---|
| `--caption_k` | 5 | Số captions/positives và final negatives |
| `--extraction_max_attempts` | 3 | Số lần thử schema cho mỗi task |
| `--extraction_max_new_tokens` | 1024 | Token limit của task extraction/replacement |
| `--extraction_temperature` | 0 | Extraction greedy |
| `--negative_temperature` | 0.7 | Sampling replacement |
| `--negative_pool_multiplier` | 3 | Mục tiêu unique pool bằng 3K |
| `--negative_max_rounds` | 3 | Tối đa ba complete rounds |

Một round xử lý hết các unit trước khi xét dừng. Pool có K đến 3K-1 candidates vẫn lấy K; ít hơn K thì báo lỗi, không padding. Final top K không có quota theo loại hoặc parent. Candidate trùng normalized caption được giữ provenance có parent-relative score cao nhất.

`--concept_limit`, `--concept_candidates`, `--concept_prompt` và parent-balanced selection thuộc nhánh cũ. Khi cần sửa prompt mới, dùng `--finer_prompt_bundle path.json`; file JSON nhận `templates`, `replacement_templates`, `few_shots`. Few-shot nguồn luôn được giữ lại, override được validate và ghi fingerprint.

## Class và artifact

- `PromptBundle`: nguồn pinned, JSON contracts, few-shot messages và fingerprint.
- `FinerConceptExtractor`: validation, entity/anchor normalization, task retry và checkpoint.
- `FinerNegativeSampler`: proposal history, splice, candidate filtering và CLIP mining.
- `FinerStage12Pipeline`: nối các bước, lưu checkpoint và trả interface bank cho runner.
- `FinerStage12Result`: schema 2 với graph, pool/ranks và metadata; tensor banks vẫn cùng shape với V4.

Trong output, `stage12_checkpoints/` lưu captions trước extraction, từng task với raw response/error và pool khi generation thất bại. `caption_banks/` chứa bank hoàn chỉnh hoặc diagnostic result có `bank_status=concepts_only`. Diagnostic snapshot không được replay như bank đủ K.

Resume bằng checkpoint chỉ tái sử dụng captions/task thành công có cùng identity; image optimization chưa có resume từng step. Runtime/GPU errors được lưu rồi phát lại exception, không bị biến thành empty result hợp lệ.

Replay bank hoàn chỉnh bằng `--caption_replay_dir <bank-dir> --concept_extractor finer_oar`, với đúng input paths và output khác thư mục bank gốc. Replay xác minh schema/mode, parent, splice, rank/score/top-K provenance trước khi re-embed; không gọi lại Qwen hoặc sampler. Có thể chủ đích đổi text-layer config để làm ablation trên frozen text.

## Kiểm tra

```bash
python -B -m unittest discover -s ../../tests -p 'test_v4_finer_*.py' -v
python -B generate_adversarial_examples_MPCAttack.py --help
```

Test dùng model thay thế nhỏ, không tải trọng số hoặc gọi API. Pilot thật nằm ở `experiments/v4_finer_extraction_20/pilot.py`; script có các phase extraction, bank và attack với frozen captions từ audit trước. Attack phase replay đúng bank đã kiểm tra, không mining lại một bank stochastic khác.

CLIP hardness cao không chứng minh contradiction, grammar hoặc ASR. Literal splice cũng có thể tạo câu yếu/sai ngữ pháp; cần kiểm tra thủ công negative samples. Cùng một Qwen không còn tự review bốn boolean trong mode này.

## Trích xuất concept từ caption đã lưu

`caption.py` kiểm tra đủ 10 caption mỗi ảnh và đối chiếu hash với ảnh gốc. `concept.py` ghi caption sang Parquet và chạy ba script FINER có sẵn trong `vendor/finer`. `UPSTREAM.json` ghi commit và SHA-256 của bản copy. Đầu ra gồm ba sidecar Parquet và hai tệp JSONL với caption cùng cụm từ đã parse.

```bash
python src/My-Attack-V4/caption.py --limit 10
python src/My-Attack-V4/concept.py \
    --limit 2 --output datasets/concept_banks/my-attack-v4/finer-pilot
python src/My-Attack-V4/negative_samples.py \
    datasets/concept_banks/my-attack-v4/finer-pilot/target.jsonl \
    datasets/concept_banks/my-attack-v4/finer-pilot/distractors.jsonl
```

Chạy `concept.py` trong môi trường Linux có GPU, vLLM và PyArrow. Model và tham số lấy từ `vendor/finer/params.py`. Bỏ `--limit` để chạy toàn bộ caption bank. Dùng `--selection` với JSONL có `role`, `image`, `image_sha256`, `caption_index` và `caption` để chạy lại đúng một tập caption.

