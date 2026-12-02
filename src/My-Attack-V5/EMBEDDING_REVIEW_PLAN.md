# Plan V5 cho CLIP middle + late và concat ảnh–text

Plan này cập nhật [bản review trước](../../docs/superpowers/plans/2026-11-19-clip-embedding-benchmark.md). Mục tiêu là kiểm tra chất lượng embedding trên dữ liệu sạch và tái lập phép đo ASR ở các lần chạy đã lưu. Các thay đổi đề xuất nằm trong một công cụ đánh giá offline của V5.

## Những điểm đã có trong code

| Nguồn | Hành vi hiện tại | Hệ quả cho V5 |
|---|---|---|
| O-Attack | `encode_text` với nhiều lớp lấy EOS, chạy final layer norm và projection cho **từng lớp**, rồi trả `[N,L,D]`. `_mean_pool_feature_layers` mới lấy trung bình theo lớp và chuẩn hóa lại. Config chung lấy hai lớp cuối cho text, với override theo backbone. Caption bank có thể đi qua bước trộn caption trước khi encode. | Dùng làm đối chứng **pool sau head**. Phân biệt số lớp `L` với số caption `K`. [Extractor](../O-Attack/oattack/models/clip_extractors.py#L194) · [Pooling](../O-Attack/oattack/attacks.py#L263) · [Config](../O-Attack/configs/attack/default.yaml#L82) |
| V4 layer ablation | `middle_last_mean` đã có. `LayerMixer` lấy `ceil(depth/2)` và block cuối, trung bình hidden states thô rồi để native head chạy một lần. Semantic pipeline tái sử dụng đúng đường này. | Giữ một arm **pool trước head** theo V4. So với **pool sau head** ở cùng hai lớp để xác định ảnh hưởng của thứ tự xử lý. [LayerMixer](../My-Attack-V4/layer_embedding_ablation.py#L69) · [MiddleLastTextEncoder](../My-Attack-V4/semantic_caption_pipeline.py#L204) |
| V4 Stage 1–2 | `SurrogateTextEncoder` trả một tensor `[K,D_m]` cho mỗi CLIP, chuẩn hóa mỗi caption. `prepare_stage12_batch` đã có mean theo `K`. Snapshot chứa caption và provenance, kèm shape tensor. `CaptionReplay` nạp lại text từ snapshot và re-encode, đồng thời kiểm tra đường dẫn và hash ảnh nếu có. | Tái sử dụng format snapshot khi đánh giá sạch. Giá trị cần đo là thay đổi khi có nhiều caption, với đúng cùng bank đã lưu cho các arm. [Encoder](../My-Attack-V4/caption_pipeline.py#L323) · [Snapshot](../My-Attack-V4/caption_pipeline.py#L648) · [Replay](../My-Attack-V4/caption_replay.py#L22) |
| V4 concat | `fuse_image_surrogates` concat các vector **ảnh** của CLIP, InternVL và DINO theo các chế độ raw hoặc chuẩn hóa. Caption mean nằm trong nhánh riêng. | Concat **ảnh–text trong cùng một CLIP** là một phép đo mới. Kiểm tra chuẩn hóa và thứ tự hai block bằng fixture nhỏ. [Image fusion](../My-Attack-V4/feature_fusion.py#L17) · [Caption mean](../My-Attack-V4/caption_anchors.py#L15) |
| V5 hiện tại | Config ensemble và hai entrypoint đều chọn B/16, B/32 và LAION G/14. Cả hai runner hiện lấy mô tả từ InternVL, kể cả Flickr30K. Trường `caption` của Flickr30K có trong dữ liệu và được scorer Flickr dùng làm tham chiếu. Ba CLIP wrapper trả embedding cuối và có preprocessing ảnh riêng. | Giữ nguyên định danh ba CLIP. Benchmark sạch đọc caption có sẵn từ manifest hoặc V4 snapshot, nên bộ encoder chỉ cần ba CLIP. [Config V5](config_schema.py#L95) · [Runner thường](generate_adversarial_examples_MPCAttack.py#L114) · [Runner Flickr](generate_adversarial_examples_MPCAttack_flickr30k.py#L103) · [Scorer Flickr](gpt_evaluate_flickr.py#L113) |

O-Attack khảo sát CKA của năm lớp cuối. Kết quả đó là cơ sở chọn `late_post_head` làm đối chứng cho `middle_last_post_head`. V4 đã có một báo cáo layer ablation trên 20 cặp để audit protocol. MPCAttack sử dụng ba kiểu pretraining. Ensemble ba CLIP ở đây kiểm tra ba checkpoint trong cùng một họ model. [Báo cáo V4](../../outputs/v4_layer_ablation/REPORT.md) · [O-Attack §3](../../papers/O-Attack.md#3-insights-into-the-cross-modal-alignment) · [MPCAttack §4.1](../../papers/MPCAttack.md#41-experimental-setting)

## 1. Nạp caption sạch với danh tính mẫu cố định

File dự kiến `embedding_benchmark/data.py`.

- [ ] Nạp manifest Flickr30K với trường `image` và danh sách `caption`, hoặc đọc `source_captions` và `target_captions` từ snapshot V4. Chuyển từng ảnh sang record `{sample_id, image_path, captions, caption_origin, image_sha256}`. Với ảnh được dời từ Colab hoặc MoLab, xác định lại qua manifest và kiểm tra SHA-256 nếu snapshot có hash. Caption của source và target thuộc hai ảnh riêng, mỗi ảnh có ID riêng.
- [ ] Tái sử dụng ý tưởng replay provenance của V4 qua adapter JSON đọc độc lập. `CaptionReplay.load` hiện dựng cả object của Stage 1–2 và re-encode các bank. Nếu snapshot cũ thiếu hash, yêu cầu manifest ánh xạ ảnh rõ ràng và ghi `legacy_unverified` cho nguồn đó. Báo riêng tập thiếu ảnh, thiếu caption, ID trùng và hash sai. [Replay contract](../My-Attack-V4/caption_replay.py#L51) · [Fixture V4 đã lưu](../../outputs/v4_stage12_molab_2026-11-08/results_initial/caption_banks/1_cf5017770a2f1620.json)
- [ ] Giữ thứ tự caption sau khi bỏ chuỗi rỗng và bản trùng theo chuẩn hóa khoảng trắng. So `K=1` với `K=5` trên cùng tập ảnh có đủ năm caption hợp lệ. Chọn một caption cho `K=1` theo quy tắc cố định trước khi chạy, lưu caption index và kiểm tra độ nhạy theo vị trí caption trong báo cáo.
- [ ] Lưu `image_sha256`, cách dựng view và nguồn caption. V4 tạo bank từ tensor ảnh đã qua transform, nên điểm retrieval từ ảnh gốc cần ghi rõ khi view lúc tạo caption chưa được khôi phục. Với dữ liệu O-Attack, giữ `image` trong phạm vi manifest/thư mục gốc để tránh đụng tên file khi hợp nhất. [V4 dựng caption views](../My-Attack-V4/caption_pipeline.py#L771) · [O-Attack caption loader](../O-Attack/oattack/run.py#L215)

## 2. Cố định backbone và kiểm tra thứ tự pooling

File dự kiến `embedding_benchmark/clip_embeddings.py`.

- [ ] Registry đánh giá dùng `B16`, `B32`, `Laion` theo V5. Ghi checkpoint, revision, tokenizer, dtype và preprocessing từng model. Benchmark dùng RGB `[0,255]` cho đường preprocessing tương ứng V5. O-Attack resize cạnh ngắn rồi center-crop, còn ba wrapper V5 resize thẳng về `(224,224)`. Cố định đường ảnh V5 cho mọi arm. [V5 B/16](surrogates/FeatureExtractors/ClipB16.py#L13) · [V5 B/32](surrogates/FeatureExtractors/ClipB32.py#L10) · [V5 LAION](surrogates/FeatureExtractors/ClipLaion.py#L12) · [O-Attack preprocess](../O-Attack/oattack/models/clip_extractors.py#L27)
- [ ] Giữ `transformers==4.49.0` theo V5 làm môi trường chuẩn. Export metadata phiên bản và kiểm tra kiểu trả về ở adapter. V4 có logic xử lý cả tensor và output object; O-Attack dùng pin `4.57.0`. Xác nhận đường projection native bằng test parity trên môi trường V5 trước khi so các arm. [V5 dependencies](requirements.txt#L243) · [V4 encoder adapter](../My-Attack-V4/caption_pipeline.py#L333) · [O-Attack dependencies](../O-Attack/requirements.txt#L4)

| Arm | Block text | Thứ tự pooling | So sánh chính |
|---|---|---|---|
| `last_native` | Cuối | Native projected embedding | Mốc parity cho V5 |
| `late_post_head` | Hai block cuối | Qua head từng block, rồi mean | Đối chứng late cùng số block |
| `middle_last_pre_head` | `ceil(depth/2)` và cuối | Mean raw states trước native head | Tái tạo quy ước V4 trên dữ liệu sạch |
| `middle_last_post_head` | `ceil(depth/2)` và cuối | Qua head từng block, rồi mean | So vị trí lớp với `late_post_head` và thứ tự pooling với `middle_last_pre_head` |

- [ ] Lấy block index từ depth thực của text tower và ghi index theo quy ước bắt đầu từ 1, bỏ embedding state. Các arm đều trả `[K,D_m]` với từng caption được chuẩn hóa L2. Mean đều theo trục `K` trong float32, rồi chuẩn hóa prototype `[D_m]`. Lưu norm trước bước chuẩn hóa cuối để thấy trường hợp caption phân tán hoặc triệt tiêu nhau. Mọi arm cùng dùng image embedding cuối.
- [ ] Test với encoder giả lập cho shape, trục mean, block order và thứ tự head. Dùng native CLIP nhỏ ở local để kiểm tra `last_native` và pooling chỉ một block cuối có cùng hướng embedding trong tolerance đã ghi. Test padding, EOS, truncation, caption thiếu và vector zero/non-finite. Benchmark chạy `eval()` và inference mode.

## 3. Đo concat và báo kết quả có thể đối chiếu

File dự kiến `embedding_benchmark/evaluate.py`.

- [ ] Trong mỗi CLIP, xây vector `[image_unit; text_unit]`. Chấm cosine với query và gallery có cùng cấu trúc, rồi lấy trung bình ba score CLIP. Chuẩn hóa riêng hai block trước khi concat giúp mỗi modality có cùng norm mà không cần hệ số `lambda`. Các CLIP giữ chiều `D_m` riêng và thứ tự tên nhất quán.
- [ ] Test đồng nhất thức `cos(concat(a,b), concat(c,d)) = (cos(a,c) + cos(b,d))/2` với các block có norm 1. Baseline trung bình cosine là test parity. Đóng góp của modality đo bằng concat, `image_only` và `text_only` trên cùng query/gallery.
- [ ] Chạy bốn text arm ở `K=1` và `K=5`. Flickr30K và V4 snapshot dùng được cho caption-bank → image retrieval nếu ảnh và danh tính mẫu đối chiếu được. Concat cần tập có query và gallery là hai quan sát ảnh–text độc lập của cùng đối tượng/cảnh. V4 source/target là cặp vai trò của thí nghiệm cũ và một ảnh Flickr30K có nhiều caption vẫn chỉ là một quan sát ảnh. Ghi `data_required` cho bài concat nếu chưa có tập đủ điều kiện. Fixture tensor vẫn kiểm tra được phép tính.
- [ ] Báo Recall@1/5/10, median rank, số mẫu chung, chênh lệch paired CI 95% theo ảnh hoặc nhóm cảnh, và kết quả riêng từng checkpoint. Lưu manifest hash, layer picks, caption indices, quy tắc tự khớp và tie-break. Với bank có annotation đáng tin cậy, báo coverage theo object/attribute/relation để kiểm tra liệu mean `K` caption có giữ được chi tiết hiếm.

## 4. Audit ASR từ artifact đã lưu

File dự kiến `embedding_benchmark/audit_saved_scores.py`.

- [ ] Đọc O-Attack pairwise JSON, V4 CSV `id,arm,status,similarity,success` và V5 score file nếu có. Lưu metadata `protocol_id`, `model_id`, `judge_id`, `threshold`, `comparison`, `denominator_rule` và `unit`. Ưu tiên raw score đã lưu để đối chiếu ngưỡng. File V5 làm tròn bốn chữ số, nên score in ra đúng ngưỡng có thể không đủ để tái tạo quyết định trước làm tròn. Ghi giới hạn đó vào báo cáo. [O-Attack pairwise writer](../O-Attack/oscore/run_similarity.py#L281) · [V4 CSV](../../outputs/v4_layer_ablation/per_pair.csv) · [V5 score writer](gpt_evaluate.py#L77)
- [ ] Tái hiện quy tắc của từng báo cáo. O-Attack `asr_gt_0_5` dùng `> 0.5`, còn bảng `ratio_ge` dùng `>=`, cả hai chia theo số row đã ghép và giữ row lỗi trong mẫu số. V5 targeted dùng `>=` và untargeted dùng `<`, với mẫu số là số score ghi được. Scorer Flickr ghi một score trên mỗi caption tham chiếu, do đó khóa tối thiểu là `(image_id, reference_caption_index, direction)`. [O-Attack summary](../O-Attack/oscore/run_similarity.py#L251) · [O-Attack ratio](../O-Attack/oscore/run_similarity.py#L310) · [V5 scoring](gpt_evaluate.py#L111) · [V5 Flickr scoring](gpt_evaluate_flickr.py#L121)
- [ ] Tái lập mỗi báo cáo theo protocol gốc và ghi coverage theo sample manifest. Chỉ tính chênh lệch paired trên đơn vị, ID mẫu, judge và rubric khớp nhau. Test score đúng ngưỡng, row lỗi, caption tham chiếu lặp và ID thiếu. Lưu một bảng ASR audit với provenance, một bảng metric retrieval theo manifest sạch.

## Tiêu chí duyệt plan

- Bộ ba CLIP và `K=1/5` là mặc định đề xuất cho benchmark. Text arm mới phải được đối chiếu với **cả** thứ tự pooling V4 lẫn vùng lớp cuối của O-Attack.
- Sau khi triển khai, unit test chạy được với fixture local và smoke test xác thực parity `last_native`. Một lần chạy benchmark xuất manifest, layer metadata, coverage và bảng retrieval. Một lần audit xuất quy tắc mẫu số, mức thiếu dữ liệu và các trường hợp điểm nằm sát ngưỡng.
