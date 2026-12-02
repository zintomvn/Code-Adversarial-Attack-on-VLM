# Kế hoạch V5 kiểm định độ tin cậy của CLIP đa tầng

**Giả thuyết chính.** EOT lớp giữa có thể bổ sung tín hiệu về đối tượng, thuộc tính hoặc quan hệ mà EOT lớp cuối bỏ sót. Phép thử chính giữ CLS ảnh ở lớp cuối, rồi so mean EOT giữa–cuối với mean EOT của hai lớp cuối. Hai bên dùng cùng số block, cùng caption và cùng ảnh. Sau đó mới thêm CLS lớp giữa để đo tương tác ảnh × text. Đóng góp đề xuất là một bộ kiểm tra độ tin cậy dựa trên sự đồng thuận giữa hai nhánh CLIP và phép đo xem đồng thuận đó hữu ích đến đâu trên ảnh sạch và các ảnh O-Attack, MPCAttack đã lưu.

## 1. Kết luận từ paper và mã nguồn

| Thành phần | Bằng chứng và quyết định cho V5 |
|---|---|
| **CSA của O-Attack** | §3 dùng linear CKA trên 1.000 cặp COCO và giới hạn khảo sát ở **năm block cuối**. Một số cặp CLS–EOT gần cuối có CKA cao hơn cặp cuối–cuối. Extractor lấy CLS và EOS theo từng block rồi áp dụng LayerNorm cuối, projection và L2 riêng từng block. Đây là cơ sở cho đối chứng hai lớp gần cuối. CKA đo hình học tương đối của tập mẫu, nên độ chính xác khi phân biệt caption đúng với caption sai vẫn cần đo trực tiếp. [Paper O-Attack §3](../../papers/O-Attack.md#3-insights-into-the-cross-modal-alignment) · [Extractor](../O-Attack/oattack/models/clip_extractors.py#L161) · [Kornblith và cộng sự](https://proceedings.mlr.press/v97/kornblith19a.html) |
| **Text và caption bank** | Khi bỏ tín hiệu text khỏi cấu hình đầy đủ, ASR trung bình sáu model của O-Attack giảm từ 81,4% xuống 64,2%. Ablation đó ủng hộ vai trò của tín hiệu text chung. Số caption, vị trí block và thứ tự pooling cần đối chứng riêng. O-Attack đã có loader caption bank theo đường dẫn nguồn, thay được phụ thuộc sinh caption trong pipeline đánh giá V5. [Paper O-Attack §5.4](../../papers/O-Attack.md#54-ablation-studies) · [Loader](../O-Attack/oattack/run.py#L215) |
| **PSS và SCO của O-Attack** | Bỏ PSS đưa ASR từ 81,4% xuống 71,2% trong cùng ablation. SCO xét cả mức điểm và độ phân tán dưới các điều kiện quan sát. Ứng dụng vào V5 là đo độ ổn định của xếp hạng qua các view và báo mức bất đồng cạnh điểm trung bình. Tách riêng ảnh hưởng của số view khỏi ảnh hưởng của tầng. [PSS](../../papers/O-Attack.md#43-progressive-semantic-space-sampling-pss) · [SCO](../../papers/O-Attack.md#44-semantic-consensus-optimization-sco) · [Paper O-Attack §5.4](../../papers/O-Attack.md#54-ablation-studies) |
| **MPCAttack và V5** | MPC lấy đa dạng từ ba kiểu pretraining. Paper báo mức suy giảm lớn nhất khi bỏ nhánh cross-modal alignment. Hai runner V5 hiện lấy CLIP cuối, trộn ảnh–text bằng `lam` theo checkpoint, rồi concat với InternVL và DINO. InternVL đồng thời sinh caption. Trong pipeline V5 đề xuất, caption bank thay nguồn sinh caption. Ba checkpoint CLIP và đặc trưng theo tầng cung cấp các phép đo đa dạng trong cùng họ CLIP. So điểm theo checkpoint trước khi tổng hợp để giữ được đơn vị chẩn đoán khi hai nhánh bất đồng. [Paper MPC §4.3](../../papers/MPCAttack.md#43-ablation-study) · [Runner thư mục](generate_adversarial_examples_MPCAttack.py#L114) · [Runner Flickr](generate_adversarial_examples_MPCAttack_flickr30k.py#L93) |

Trong phép so sáu model được O-Attack báo cáo ở cùng ngân sách ảnh, O-Attack ba CLIP đạt 81,4% ASR và MPCAttack đạt 69,7%. Đây là kết quả của hai hệ thống hoàn chỉnh. Ở pilot V4, mean giữa–cuối bên text đổi từ 19/20 lên 20/20 thành công, còn đổi bên ảnh đưa kết quả xuống 17/20. V4 mean trước head, chỉ đổi depth ở text target và đổi đồng thời nhiều vision tower ở ablation ảnh. Do đó V5 kiểm định text trước, rồi chạy thiết kế nhân tố với CLIP. [Paper O-Attack §5](../../papers/O-Attack.md#5-experiments) · [Báo cáo V4](../../outputs/v4_layer_ablation/REPORT.md)

Trong cấu hình mặc định của O-Attack, text được mean-pool thành một vector trong mỗi checkpoint, còn CLS ảnh giữ riêng theo tầng để tính điểm. V5 giữ cả hai trục trong cache để có thể đối chiếu pooling trước và giữ điểm từng tầng cho phân tích. Như vậy phép đo nhóm nào hưởng lợi từ EOT giữa dùng lại cùng lần trích xuất và có thể truy ngược về từng tầng. [Cấu hình mặc định](../O-Attack/configs/attack/default.yaml#L120) · [Aggregation](../O-Attack/oattack/attacks.py#L353)

## 2. Pipeline đề xuất

```text
Ảnh sạch + caption bank đã lưu + các bộ ảnh O-Attack/MPC cố định
  → chuẩn hóa manifest và ghép source/target theo hash ảnh sạch
  → chia development, calibration và test theo nhóm ảnh
  → mã hóa một lượt mỗi ảnh/view và caption bằng CLIP B/16, B/32, LAION G/14
  → cache CLS và EOT đã chiếu, giữ riêng checkpoint, block, caption và view
  → tạo các đối chứng last / hai lớp cuối / giữa–cuối từ cùng cache
  → xếp hạng caption trong cùng gallery · giữ điểm từng nhánh
  → hiệu chuẩn margin trên ảnh sạch · thêm quyết định chấp nhận hoặc chuyển duyệt
  → đo retrieval, phân biệt caption gần nghĩa và đường cong risk–coverage
  → chạy cùng phép đo trên artifact đã đóng băng · xuất báo cáo từng bộ và 21 cặp chung
```

### Dữ liệu và biểu diễn

1. Chuẩn hóa mỗi ảnh thành `sample_id`, `group_id`, SHA-256, `caption_origin` và caption bank có thứ tự. Mỗi record đánh giá artifact tham chiếu `source_sha256`, `target_sha256` và hash của ảnh đầu vào. Mọi caption, view và biến thể của cùng một ảnh vào cùng split. Nếu hai record chia sẻ ảnh nguồn hoặc ảnh đích, gộp cụm trước khi chia. Tập ảnh sạch trùng với hai bộ artifact dành cho test. Hiệu chuẩn trên các nhóm ảnh sạch độc lập. [Định dạng dữ liệu O-Attack](../O-Attack/data/README.md)
2. Giữ ba checkpoint CLIP cố định và lưu model revision, tokenizer, preprocessing, dtype, phiên bản Transformers. Trích xuất ở chế độ inference. Gọi `L` là số transformer block thực của từng tower, bỏ embedding đầu vào khỏi tập block. `last` dùng block `L`, `late_2` dùng `[L−1, L]` và `middle_last_2` dùng `[ceil(L/2), L]`. Dùng preprocessing resize vuông 224 của V5 cho phép đo chính. Kiểm tra độ nhạy với resize cạnh ngắn và center-crop trong một phép đo riêng, áp cùng pipeline cho ảnh sạch và artifact trong từng lượt. [Wrapper V5](surrogates/FeatureExtractors/ClipB16.py#L13) · [Extractor O-Attack](../O-Attack/oattack/models/clip_extractors.py#L161)
3. Lấy EOT theo quy ước tokenizer và model, đối chiếu với native path để kiểm tra padding, truncation và checkpoint dùng quy ước EOS legacy. Lấy CLS ở vị trí 0 của vision tower. Qua head tương ứng và L2-normalize từng block, lấy mean FP32 trong từng nhánh rồi chuẩn hóa lại. Giữ `middle_last_pre_head` bên text như một đối chứng cho thứ tự pooling kiểu V4. Kiểm tra parity `last` so với native API trước khi dùng kết quả các block khác. [CLIP gốc](https://arxiv.org/abs/2103.00020) · [Hugging Face CLIP 4.49.0](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/clip/modeling_clip.py)
4. Pool theo block trước, theo caption sau. Với retrieval nhiều caption, chuẩn hóa mean caption thành prototype cho mỗi mục trong gallery. Với bài phân biệt ngữ nghĩa, giữ caption đúng và caption sai như các ứng viên riêng. Lưu norm trước lượt chuẩn hóa cuối để phát hiện vector triệt tiêu. Khi đổi `K=1` sang `K=5`, đánh giá trên đúng cùng tập ảnh đủ năm caption, khóa trước quy tắc chọn một caption và báo độ nhạy theo thứ tự caption.

### Quyết định dựa trên đồng thuận giữa các tầng

- **Nhánh chuẩn** dùng ảnh last × text last. **Nhánh bổ sung** dùng ảnh last × text mean giữa–cuối. Mỗi nhánh chấm cosine trong từng checkpoint và lấy trung bình điểm của ba checkpoint. Hai nhánh chấm trên cùng gallery, cùng ảnh và cùng view. Các phép kiểm tra nhiều view chỉ dùng biến đổi ảnh cố định, có kiểm tra giữ được các nhãn ngữ nghĩa cần đo.
- Mỗi nhánh trả ứng viên đứng đầu và margin so với ứng viên thứ hai. Chuẩn hóa margin theo phân vị riêng của từng nhánh trên calibration sạch. Dùng gallery độc lập giữa calibration và test, cùng cỡ và cùng quy tắc lấy ứng viên trong mỗi protocol. Chấp nhận khi hai nhánh cùng chọn một ứng viên và margin chuẩn hóa thấp hơn trong hai nhánh đạt ngưỡng. Nếu thiếu đồng thuận hoặc độ tin cậy thấp, chuyển mẫu sang diện cần duyệt. Lập baseline cuối–cuối dùng riêng margin và baseline đồng thuận thay nhánh giữa–cuối bằng `late_2`.
- Trước khi dùng cơ chế duyệt, so xếp hạng ở coverage 100% để biết mean giữa–cuối tự nó có giá trị hay chỉ cung cấp tín hiệu bất đồng. Sau đó so lỗi giữa các arm ở cùng coverage và báo coverage thực tế khi chuyển ngưỡng đã khóa sang ảnh test. Tính cả kết quả của nhánh đồng thuận trên ảnh sạch để đo chi phí do chuyển duyệt.

## 3. Ablation và tiêu chí kết luận

| Câu hỏi | Đối chứng | Phép đo chính |
|---|---|---|
| Vị trí EOT giữa có ích hay hiệu ứng chỉ đến từ việc lấy mean hai block? | Cố định ảnh last. So text `last`, `late_2`, `middle_last_2` ở cùng `K`, cùng gallery. | Độ chính xác chọn caption đúng đối với nhóm đổi đối tượng, thuộc tính và quan hệ. Báo thêm R@1/R@5 trên ảnh sạch với gallery cố định. Có thể dùng SugarCrepe làm tập giữ lại cho phép đo ngữ nghĩa, sau khi kiểm tra ảnh trùng với split hiệu chuẩn. [SugarCrepe](https://proceedings.neurips.cc/paper_files/paper/2023/hash/63461de0b4cb760fc498e85b18a7fe81-Abstract-Datasets_and_Benchmarks.html) |
| CLS giữa có bổ sung tín hiệu cho EOT giữa? | Thiết kế 2×2 với `last` và `middle_last_2` cho mỗi tower. Bổ sung `late_2 × late_2` để đối chiếu cùng số block. | Chênh lệch kép `[cả hai − chỉ text] − [chỉ ảnh − last/last]` và khoảng tin cậy ghép theo nhóm ảnh. |
| Layer mean và caption mean đóng góp thế nào? | `K=1` và `K=5` trên cùng ảnh cho đối chứng text. So pre-head với post-head ở cùng block và `K`. | Điểm retrieval, margin caption đúng–sai, norm trước tái chuẩn hóa và kết quả riêng từng checkpoint. |
| Bất đồng tầng có nhận diện được dự đoán sai? | Last-only, đồng thuận last/late và đồng thuận last/middle–last. Tách chạy một view và nhiều view cố định. | Risk–coverage, lỗi trên mẫu được chấp nhận, tỷ lệ chuyển duyệt trên ảnh sạch, và tỷ lệ chấp nhận nhầm nhóm caption đích trên toàn cohort artifact. |

Khóa trước contrast chính `middle_last_2 − late_2` bên text. Báo chênh lệch tuyệt đối cùng CI 95% bootstrap ghép theo nhóm ảnh và kết quả từng checkpoint. Với cơ chế đồng thuận, báo cả lỗi trên các mẫu đã chấp nhận và tỷ lệ chấp nhận sai trên toàn cohort, kèm coverage. Nếu một arm chỉ đạt mức coverage thấp hơn mốc chung, ghi rõ vùng coverage có thể so trực tiếp. Dùng ảnh sạch cùng source làm đối chứng của từng artifact. Nếu EOT giữa chỉ giảm lỗi trong một nhóm ngữ nghĩa, nêu đúng nhóm đó. Nếu CLS giữa thiếu lợi ích nhất quán, cấu hình chính giữ ảnh last và báo kết quả factorial.

## 4. Hai bộ artifact có thể kiểm định ngay

- **O-Attack** có 100 ảnh G3. Cả 100 SHA-256 PNG đều khớp manifest và có ảnh sạch nguồn–đích tương ứng. Dùng ảnh và caption bank của release làm đầu vào và ghi kết quả chấm mới bằng CLIP. [Manifest G3](../O-Attack/examples/oattack_best_g3/manifest.json) · [README G3](../O-Attack/examples/oattack_best_g3/README.md)
- **MPCAttack** có 200 PNG trong `mpc_original/img/` của archive. Cả 200 ID khớp `pairs_200.json` và cả 200 hash source lẫn 200 hash target khớp ảnh sạch trong `cohort/`. Ghép theo SHA-256 hai phía với caption bank của release O-Attack 100/1.000 tìm được bản ghi caption cho đủ 200 cặp. Chọn cùng một phiên bản caption bank cho cùng hash ảnh trong mọi arm, lưu phiên bản được chọn trong manifest. [Archive MPC](../../outputs/mpc_negative_n200_20261104_r2_final.zip) · [Manifest 1.000 cặp](../O-Attack/data/full_manifest.json)
- **Giao hai bộ** là 21 cặp trùng đồng thời SHA-256 nguồn và đích. Dùng giao này cho chênh lệch ghép cặp và báo từng cohort 100/200 riêng. Cùng dùng một gallery cho phần giao, giữ annotation thật thuộc ảnh nguồn. Nếu ảnh được gán caption đích thì tính là lỗi về ngữ nghĩa nguồn. Kiểm tra riêng trường hợp caption nguồn và caption đích cùng đúng hoặc không phân biệt được. Mốc ASR paper sử dụng đầu ra MLLM và giám khảo khác với chỉ số retrieval offline này. [Protocol O-Attack §5.1](../../papers/O-Attack.md#51-settings) · [Protocol MPC §4.1](../../papers/MPCAttack.md#41-experimental-setting)

## 5. Thiết kế code và thứ tự triển khai

| Đường dẫn đề xuất | Trách nhiệm | Điều kiện qua bước |
|---|---|---|
| `robustness_benchmark/data.py` | Đọc manifest hàng loạt, caption JSON và các PNG đã lưu. Trả một schema chung và cố định gallery, split, các nhóm ảnh. | Khớp 100/200 artifact, 21 cặp chung và có bảng những mẫu thiếu hoặc trùng. |
| `robustness_benchmark/clip_embeddings.py` | Một adapter CLIP dùng chung cho B/16, B/32, LAION G/14. Trả CLS/EOT theo block, cache từng view và caption. | Native parity trên cả ba checkpoint. EOT đúng khi padding hoặc truncation. Kết quả giữa các batch ổn định trong dung sai dtype đã ghi. |
| `robustness_benchmark/evaluate.py` | Dựng các arm từ cùng cache, tính retrieval, margin, ablation và selective evaluation. CLI đọc ảnh, manifest và gallery. | Mọi arm dùng cùng mẫu, caption index và gallery. Các ngưỡng đã lưu có thể áp dụng lại trên test. Entry point chỉ nạp CLIP và chạy inference. |
| `robustness_benchmark/report.py` | Xuất các dòng theo mẫu, metric theo checkpoint và theo nhóm ngữ nghĩa, đường cong risk–coverage, thời gian và VRAM. | Có kết quả riêng ảnh sạch, O-Attack, MPC và phần giao. Có phiên bản dependency, hash manifest, cutoff và seed. |

Tái sử dụng hợp đồng dữ liệu và quy ước embedding trong [plan benchmark layer V5](V5_CLIP_LAYER_BENCHMARK_PLAN.md). Smoke test bằng B/16 để duyệt adapter và gallery, chạy contrast text trên ba checkpoint, sau đó chạy factorial ảnh × text, khóa cơ chế đồng thuận trên calibration sạch và chấm hai bộ artifact. Mục tiêu khóa luận là định lượng lớp giữa giúp ở đâu, ảnh hưởng ra sao khi thêm CLS giữa, và liệu bất đồng giữa tầng có giảm số quyết định sai ở cùng mức coverage.
