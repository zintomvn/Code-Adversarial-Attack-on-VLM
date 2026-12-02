# Plan V5 đánh giá middle–last của CLIP trên ảnh và text

## Phép thử đầu tiên đã triển khai trong V5

[clip_caption_probe.py](clip_caption_probe.py) là entry point CLIP độc lập, chạy trên ảnh sạch và caption có sẵn. Câu hỏi chính là liệu EOT giữa + cuối có giữ được chi tiết dùng để tìm đúng ảnh **qua từng cách diễn đạt** hay chỉ làm điểm của caption trung bình đẹp hơn. Đây là phép đo biểu diễn. ASR trong các bảng của hai paper là kết quả của một phép thử khác.

**Căn cứ từ code.** MPC trộn ảnh và text theo từng CLIP, nối với mean token của InternVL và vector DINO, rồi tính một độ tương đồng trên vector nối. Trên đường chạy đó điểm chung phụ thuộc cả vào norm của từng nhánh. O-Attack dùng head riêng của từng CLIP trước khi chấm điểm. Ở cấu hình mặc định, nhánh ảnh lấy mean **cosine theo từng cặp tầng tương ứng**. Nhánh text lấy mean các EOT đã chiếu, chuẩn hóa lại, rồi chấm riêng với từng CLS trước khi lấy mean điểm. Hai phép gộp có mẫu số khác nhau. Đặc biệt, code trộn caption của O-Attack bằng cách nối tiền tố của một câu với hậu tố câu khác theo số từ. Cách ghép này có thể làm đổi chủ thể của một thuộc tính. Phép đo V5 giữ nguyên từng caption để kiểm tra chính thuộc tính đó. [MPC runner](../MPCAttack/generate_adversarial_examples_MPCAttack.py#L143) · [O-Attack trộn caption và gộp điểm](../O-Attack/oattack/attacks.py#L225)

**Kiểm tra lại pilot.** Tính chênh lệch trên cùng ID trong CSV V4 cho kết quả dưới đây. Hai cột giữa đếm số cặp đổi trạng thái so với last. Với text giữa + cuối, kiểm định McNemar chính xác hai phía trên một cặp bất đồng cho p = 1. Đáng chú ý, thứ tự theo AvgSim khác thứ tự theo ASR. [CSV gốc](../../outputs/v4_layer_ablation/per_pair.csv)

| Biến thể | Trượt → đạt | Đạt → trượt | Δ AvgSim |
|---|---:|---:|---:|
| Text giữa | 1 | 1 | +0,050 |
| Text giữa + cuối | 1 | 0 | +0,015 |
| Text 25/50/75% + cuối | 0 | 1 | −0,025 |
| Ảnh giữa + cuối | 0 | 2 | −0,015 |

**Pipeline chạy được**

1. Đọc JSON có hai trường `image`, `caption` và một thư mục ảnh. Mỗi ID có ít nhất một caption. Dùng cùng danh sách ảnh cho toàn bộ phép so.
2. Mỗi ảnh đi qua vision tower một lần, các caption của ảnh đi qua text tower trong một batch. Đối chiếu vector block cuối tự trích với pooled output gốc sau projection ở cả hai tower, kể cả khi padding và truncation.
3. Từ cùng hidden states, dựng bốn cách đọc cho mỗi tower gồm last, hai block cuối, giữa + cuối sau projection và giữa + cuối trước head. Chấm đủ 16 tổ hợp trên mỗi checkpoint. Xem trước hai dòng text `late_2` và `middle_last` khi ảnh là `last`. Chạy riêng B/32, B/16 và LAION rồi báo riêng theo checkpoint.
4. Với từng caption, tính cosine với ảnh đúng trừ cosine lớn nhất trong các ảnh còn lại. Ghi tỷ lệ margin dương và margin thấp nhất của mỗi ảnh. Báo macro top-1 với trọng số đều cho từng ảnh và tỷ lệ ảnh mà **mọi caption** đều tìm đúng. Dùng cùng số caption mỗi ảnh khi so tỷ lệ thứ hai giữa hai dataset. JSON giữ kết quả từng ảnh để bootstrap ghép cặp trên cùng gallery.
5. Trên holdout, nếu middle tăng top-1 nhưng làm giảm tỷ lệ đúng qua mọi caption, kết luận phải ghi rõ sự đánh đổi. Để kiểm tra phân biệt quan hệ như “chó đuổi người” và “người đuổi chó”, bước tiếp theo dùng các cặp ảnh và caption hoán đổi vai, báo group score riêng. Phép thử này cần nhãn cặp đã được kiểm tra. [Winoground, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.html)

Chạy từ thư mục gốc của repo với checkpoint B/32 ở revision của O-Attack. Gallery 20 ảnh chỉ dùng để kiểm tra luồng dữ liệu. Bỏ `--limit` để dùng toàn bộ manifest.

```powershell
python src/My-Attack-V5/clip_caption_probe.py src/O-Attack/data/images/target_images/1 src/O-Attack/data/text/target_images/1/caption.json --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 --limit 20 --output clip_b32_probe.json
```

Các bước chia holdout theo hash, so nhiều view, gộp checkpoint và bootstrap ở các mục dưới là kế hoạch thực nghiệm tiếp theo. Runner trên sử dụng preprocessing native của checkpoint. Khi so trực tiếp với kết quả dùng resize vuông của V5 cũ cần kiểm soát riêng biến này.

Thứ tự đề xuất là **kiểm chứng middle–last ở text với ảnh last cố định**, sau đó chạy thiết kế 2×2 để đo tác động riêng của middle layers bên ảnh và tương tác giữa hai nhánh. Đối chứng quan trọng nhất là `late_2`, vì cả `late_2` và `middle_last_2` đều dùng hai block. So hai arm này tại cùng số caption sẽ trả lời liệu vị trí block giữa có bổ sung thông tin hữu ích hay không.

Plan thiết kế một benchmark CLIP offline cho retrieval ảnh–text trên ảnh sạch và kiểm toán điểm đã lưu. Phép đo dùng ba checkpoint CLIP B/16, B/32 và LAION G/14. Phần kiểm toán lịch sử đọc artifact độc lập với phép đo embedding. Bản [review V5 trước](EMBEDDING_REVIEW_PLAN.md) là căn cứ cho ablation thứ tự pooling và nguồn caption.

## 1. O-Attack và MPCAttack hỗ trợ quyết định nào

| Thành phần | Kết quả đọc paper và code | Quyết định cho V5 |
|---|---|---|
| Đặc trưng đa tầng của O-Attack | §3 dùng linear CKA trên **năm block cuối** và thấy một số cặp late–late có CKA cao hơn last–last. Extractor lấy CLS bên ảnh và EOS bên text, qua normalization và projection của tower rồi L2-normalize từng block. Config của hai backbone B dùng số block khác G/14. | Dùng cách trích xuất theo từng block và giữ `late_2` làm đối chứng chính. Kiểm tra cả last-native và nhiều block. Middle là giả thuyết của V5, nằm ngoài vùng khảo sát CKA của paper. [Paper §3](../../papers/O-Attack.md#3-insights-into-the-cross-modal-alignment) · [Extractor](../O-Attack/oattack/models/clip_extractors.py#L161) |
| CSA và caption bank | O-Attack có nhiều mô tả cho mỗi ảnh và ablation §5.4 báo ASR giảm từ 81,4% xuống 64,2% khi bỏ tín hiệu text trên sáu model. Loader đọc caption bank có sẵn theo đường dẫn ảnh. | Dùng caption đã lưu để loại phụ thuộc vào model sinh mô tả trong benchmark. Đo riêng ảnh hưởng của số caption và số tầng. Ablation gốc đo đóng góp của tín hiệu text trong toàn hệ thống, nên chưa cô lập middle layers hay riêng số caption. [Paper §5.4](../../papers/O-Attack.md#54-ablation-studies) · [Loader](../O-Attack/oattack/run.py#L215) |
| PSS và SCO | PSS khảo sát độ nhạy theo điều kiện quan sát. SCO cho thấy cần nhìn cả mức điểm và độ phân tán giữa các điều kiện. Khi bỏ PSS, paper báo ASR giảm từ 81,4% xuống 71,2%. Phụ lục A lưu ý nhiều quan sát có thể dùng chung ảnh và caption. | Dùng các view lành tính cố định để đo độ ổn định retrieval, báo điểm riêng từng checkpoint và bootstrap theo nhóm ảnh. Dùng chung view và gallery giữa các arm. [Paper §5.4](../../papers/O-Attack.md#54-ablation-studies) · [Phụ lục A](../../papers/O-Attack.md#appendix-a-analysis-of-semantic-consensus-optimization) |
| Đa dạng pretraining của MPCAttack | MPCAttack kết hợp cross-modal alignment, multimodal understanding và visual self-supervision, với đặc trưng CLIP gộp ảnh–text. §4.3 báo mức giảm lớn nhất khi bỏ nhánh cross-modal alignment. Trong phép so ở §5.4 của O-Attack, O-Attack ba CLIP báo 81,4% và MPC báo 69,7% trên sáu model được chọn. | Có bằng chứng cho việc lấy CLIP làm trọng tâm. Ba checkpoint của V5 cho phép kiểm tra độ nhất quán *trong họ CLIP*. Các số paper phản ánh hiệu quả của hai hệ thống hoàn chỉnh trong protocol đó. [MPC §3.2](../../papers/MPCAttack.md#32-multi-paradigm-collaborative-attack) · [MPC §4.3](../../papers/MPCAttack.md#43-ablation-study) · [O-Attack §5.4](../../papers/O-Attack.md#54-ablation-studies) |

Hai runner V5 đã có registry cho ba CLIP, đồng thời khởi tạo InternVL để sinh caption và dùng thêm đặc trưng ảnh từ InternVL và DINO. Runner Flickr cũng sinh caption dù manifest có trường `caption` mà scorer đang đọc. Đường import chung `surrogates` nạp các wrapper ngoài CLIP. Vì vậy điểm thay thế trong benchmark nằm ở **nguồn caption, registry backbone và adapter embedding**. Benchmark có entry point riêng và chỉ import CLIP. [Runner thư mục](generate_adversarial_examples_MPCAttack.py#L114) · [Runner Flickr](generate_adversarial_examples_MPCAttack_flickr30k.py#L93) · [Registry cũ](surrogates/FeatureExtractors/__init__.py#L19) · [Scorer Flickr](gpt_evaluate_flickr.py#L119)

CSV V4 cho thấy middle–last text cải thiện đúng **1/20** cặp so với last, từ 19 lên 20 thành công. Middle–last ảnh làm đảo chiều **2/20** cặp theo hướng giảm, từ 19 xuống 17. V4 trộn raw states trước head và ablation ảnh áp dụng cho các vision tower ngoài CLIP. Đây là pilot cho thứ tự thí nghiệm. Tác động riêng trên CLIP và tương tác text × ảnh còn chưa được đo. [Báo cáo V4](../../outputs/v4_layer_ablation/REPORT.md) · [CSV từng cặp](../../outputs/v4_layer_ablation/per_pair.csv)

## 2. Pipeline đề xuất

```text
Manifest ảnh sạch + caption bank đã lưu
  → kiểm tra ID, hash ảnh, thứ tự caption và chia tập theo nhóm ảnh
  → chạy từng checkpoint CLIP ở inference mode
  → text lấy EOS theo block · ảnh lấy CLS theo block
  → chiếu và chuẩn hóa từng block · tách trục block khỏi trục caption
  → dựng các arm last, late và middle–last từ cùng cache
  → xếp hạng ảnh ↔ caption trong từng checkpoint
  → tổng hợp score, đo tương tác text × ảnh và độ ổn định theo view
  → xuất manifest, chỉ số theo nhóm ngữ nghĩa, độ bất định và chi phí
```

### Dữ liệu và cấu hình

- Adapter nhận Flickr30K `image` và `caption`, hoặc manifest và caption JSON của O-Attack. Mỗi record có `sample_id`, `group_id`, đường dẫn ảnh, hash ảnh, nguồn caption và danh sách caption theo thứ tự gốc. Kiểm tra basename theo namespace thư mục, ID trùng, ảnh thiếu và caption rỗng. Bỏ bản caption trùng sau khi chuẩn hóa khoảng trắng. Lưu caption index gốc đã dùng.
- Workspace có đủ ảnh và caption O-Attack để dựng manifest. Đã kiểm tra cả hai bộ 100/1.000 cặp, mỗi ảnh đều có đường dẫn tương ứng và năm caption khác nhau sau chuẩn hóa khoảng trắng. 100 ID trùng giữa hai bộ ở mỗi phía có caption bank khác nhau. Dùng bộ 100 cho smoke test. Tập holdout lấy từ bộ đầy đủ sau khi loại các nhóm chứa hash từ bộ pilot. Báo số mẫu còn lại và kết quả riêng theo nguồn ảnh. Chưa tìm thấy `flickr30k_test.json` dưới `datasets` nên lượt Flickr30K cần manifest tương ứng. [Định dạng và dữ liệu O-Attack](../O-Attack/data/README.md)
- Cố định model ID và revision cho `B16`, `B32`, `Laion`, ghi cả tokenizer, dtype và backend. Giữ preprocessing resize vuông 224 của V5 cho ma trận chính để so với baseline V5. Resize cạnh ngắn rồi center-crop của O-Attack là phép kiểm tra độ nhạy riêng. Nhận RGB một lần, chuẩn hóa đúng một lần. Môi trường chuẩn dự kiến theo pin Transformers 4.49.0 của V5. O-Attack pin 4.57.0, nên cần xác nhận parity theo phiên bản đang chạy. [Preprocess V5](surrogates/FeatureExtractors/ClipB16.py#L13) · [Preprocess và revision O-Attack](../O-Attack/oattack/models/clip_extractors.py#L27) · [Transformers 4.49.0 CLIP](https://huggingface.co/docs/transformers/v4.49.0/en/model_doc/clip)

### Quy ước embedding

1. Gọi số transformer block thực là `L` riêng từng tower. `hidden_states[0]` là embedding đầu vào, block `i` dùng `hidden_states[i]`. `native` dùng block cuối qua API chuẩn. `late_2` dùng `[L−1, L]`. `middle_last_2` dùng `[ceil(L/2), L]`. Lưu danh sách index cho từng checkpoint và tower.
2. Với mỗi caption, lấy EOT/EOS tại cùng vị trí token cho mọi block. Dựa vào tokenizer và mask để phát hiện EOS hợp lệ và khớp quy ước native của checkpoint. Có checkpoint Transformers dùng nhánh legacy `argmax` theo ID, còn nhánh EOS tường minh lấy lần xuất hiện đầu tiên. Kiểm tra EOT khi padding dùng EOS, truncation hoặc thiếu EOS. Với ảnh ViT, lấy CLS ở vị trí 0. [Nguồn Hugging Face 4.49.0](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/clip/modeling_clip.py) · [Nguồn OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/model.py)
3. Mỗi token được đưa qua LayerNorm cuối và projection tương ứng của tower, rồi L2-normalize. Lấy mean FP32 đều theo block rồi chuẩn hóa lại. Text có một vector trên mỗi caption, sau đó lấy mean đều của `K` caption và chuẩn hóa lại để có một vector trên mỗi ảnh. Giữ norm trước lần chuẩn hóa cuối ở cả hai bước để đo mức agreement và phát hiện vector triệt tiêu. Việc áp head cuối lên block giữa là phép chiếu dùng để kiểm chứng bằng retrieval sạch.
4. Giữ `middle_last_pre_head` cho nhánh text làm đối chứng V4. Dùng đúng hai block, mean raw EOS trước khi chạy head một lần. Đối chứng bổ sung `late_4 = [L−3, L−2, L−1, L]` so với `middle_late_4 = [ceil(L/2)−1, ceil(L/2), L−1, L]` để kiểm tra phiên bản mean nhiều middle và late blocks. Chỉ chạy so sánh bốn lớp khi cả bốn index hợp lệ và phân biệt. Chạy từng tower riêng trước để giữ rõ nguồn thay đổi.
5. Chấm cosine giữa ảnh và caption trong cùng checkpoint. Tổng hợp bằng mean đều ba ma trận score, đồng thời giữ kết quả của từng checkpoint. CKA trên cùng tập ID có thể mô tả hình học của raw token và projected token giữa các block dù chiều ẩn khác nhau. Dùng Recall@1 và các cặp đối chiếu ngữ nghĩa để kiểm tra khả năng xếp đúng cặp ảnh–text. [Kornblith et al., ICML 2019](https://proceedings.mlr.press/v97/kornblith19a.html)

### Ablation và đóng góp mới

| Chạy theo thứ tự | Arm | Câu hỏi cần trả lời |
|---|---|---|
| 1 | `native` trên cả hai tower, `K=1` và `K=5` | Nhiều caption tự nó đã thay đổi retrieval bao nhiêu? |
| 2 | Ảnh `native`, text `late_2`, `middle_last_2`, `middle_last_pre_head`, mỗi arm ở `K=1/5` | Block giữa thêm giá trị so với cùng hai block cuối bao nhiêu? Vị trí block và thứ tự pooling đóng góp riêng ra sao? |
| 3 | Text `late_2` hoặc `middle_last_2` × ảnh `late_2` hoặc `middle_last_2`, trên cùng `K=1/5` | Middle ở ảnh có tác động độc lập hay chỉ hữu ích khi text cũng lấy middle? |
| 4 | So `late_4` và `middle_late_4` với tower còn lại cố định ở `native` | Mean một dải middle và late có lợi thêm khi giữ số block bằng nhau không? |

Đóng góp đề xuất là **đo sự tương tác về độ sâu giữa text và ảnh, kèm độ ổn định của quyết định retrieval**. Với bước 3, gọi `R(T,I)` là Recall@1 khi dùng mode text `T` và mode ảnh `I`. Đặt `M = middle_last_2`, `B = late_2`. Báo `R(M,M) − R(M,B) − R(B,M) + R(B,B)` với paired bootstrap theo nhóm ảnh. Báo cả bốn giá trị gốc. Số hạng này kiểm tra lợi ích của middle bên ảnh có thay đổi khi text đã dùng middle hay không.

- Thực hiện retrieval hai chiều với một ảnh và một caption-bank prototype cho mỗi ID trên cùng query/gallery. Chọn `K=1` bằng caption hợp lệ đầu tiên, rồi kiểm tra độ nhạy theo các vị trí caption khác. Dùng chung tập có đủ năm caption cho cả `K=1` và `K=5`. Báo Recall@1/5/10, median rank và paired CI 95% theo nhóm. Tie-break theo ID ổn định. Giữ ID trùng nội dung trong cùng nhóm để bootstrap và tránh trùng gallery.
- Đo phần **ngữ nghĩa** bằng một tập cặp caption được kiểm tra thủ công. Mỗi cặp phải cùng cấu trúc và khác đúng một thuộc tính quan sát được, chẳng hạn màu, vật thể, số lượng hoặc quan hệ không gian. Báo tỷ lệ caption đúng đứng trên caption đối chiếu và chênh lệch điểm theo loại. Điều này giúp phân biệt cải thiện ngữ nghĩa với thay đổi top-1 do dữ liệu gần trùng. Nếu thiếu annotation, báo coverage và giữ kết luận ở mức retrieval.
- Với view chuẩn và các view lành tính cố định như JPEG và resize, báo tỷ lệ top-1 đổi, Recall@1 trên từng view và độ phân tán điểm từng checkpoint. Kiểm tra thêm tỷ lệ lỗi retrieval khi chỉ nhận các query có đồng thuận giữa checkpoint. Đối chứng là độ chênh điểm giữa top-1 và top-2 của CLIP last-native ở cùng mức coverage. Chọn mọi ngưỡng trên pilot, khóa cấu hình trước holdout. Đồng thuận và accuracy đều phải được báo để nhận diện trường hợp các checkpoint cùng sai.
- Ưu tiên `middle_last_2` bên text nếu chênh lệch Recall@1 text→image so với `late_2` có CI 95% nằm trên 0 ở holdout và phép đo ngữ nghĩa cùng chiều khi đủ mẫu. Chỉ ưu tiên thêm middle bên ảnh nếu chênh lệch giữa `R(M,M)` và `R(M,B)` có CI 95% nằm trên 0 và lợi ích còn thấy trên các view đã cố định. Giữ last-native và `late_2` trong báo cáo để kiểm tra lợi ích thực của mọi cấu hình đa tầng. Ghi runtime, peak VRAM và số forward để đối chiếu chi phí thực.

## 3. Thiết kế file và thứ tự triển khai

| File dự kiến trong V5 | Trách nhiệm | Điều kiện nghiệm thu |
|---|---|---|
| `embedding_benchmark/data.py` | Chuyển nguồn Flickr và O-Attack thành record chung, chia pilot/holdout bằng nhóm và xuất manifest. | Cùng input tạo cùng ID, split và caption index. Fixture bắt được trùng tên giữa thư mục, hash sai và thiếu caption. |
| `embedding_benchmark/clip_embeddings.py` | Registry CLIP và adapter chung, trả `[K,L_T,D]` cho text và `[V,L_I,D]` cho ảnh, với `V` số view và `L_T`, `L_I` số block đã chọn. | Parity `native` và đường tự lấy block cuối cho cả ảnh và text ở từng model trong tolerance được ghi. Test EOT, index, trục mean, padding, truncation và vector không hữu hạn. |
| `embedding_benchmark/evaluate.py` | Dựng arm từ cache, tính hai chiều retrieval, đo tương tác và đánh giá theo view. | Fixture cho kết quả xếp hạng và tương tác tính tay. Mọi arm có cùng gallery, query và cặp caption. Xuất `metrics.csv` theo arm, checkpoint, nguồn và view. |
| `embedding_benchmark/__main__.py` | Entry point gọi pipeline offline. Chạy từng CLIP theo thứ tự, theo batch và cache vector token đã chiếu. | Smoke test xác thực import CLIP độc lập, version và preprocessing. Chạy lại đọc đúng cache và xuất cùng bảng metric. |
| `embedding_benchmark/audit_saved_scores.py` | Đọc điểm O-Attack, MPC và V4/V5 đã lưu khi có, tái lập rubric của từng artifact. | Fixture đúng ngưỡng và row lỗi. Báo rule, mẫu số, độ phủ, judge và đơn vị ảnh hay caption tham chiếu. |

Cache trên CPU chỉ giữ vector token cần cho các arm, thêm raw EOS cho đối chứng pre-head. Khóa cache gồm revision, phiên bản adapter, dtype, hash ảnh hoặc nội dung caption, preprocessing, view và block indices. Tái sử dụng forward giữa các arm. Sau parity từng model, chạy pilot, khóa cấu hình rồi xuất báo cáo holdout có manifest và kết quả paired. Concat ảnh–text hai phía từ plan cũ cần gallery/query có hai quan sát ảnh–text độc lập của cùng thực thể. Retrieval giữa ảnh gốc và caption bank chạy được với dữ liệu hiện có. [Review V5 trước](EMBEDDING_REVIEW_PLAN.md#3-đo-concat-và-báo-kết-quả-có-thể-đối-chiếu)

## 4. Đối chiếu kết quả đã lưu

- O-Attack có hai nhóm dữ liệu riêng cho 100 và 1.000 cặp, nên lưu fingerprint caption bank cùng ID. `asr_gt_0_5` so `> 0.5` trên tất cả row đã ghép, còn bảng `ratio_ge` so `>=` và cũng dùng số row đã ghép. Trường `num_success` trong summary là số điểm hợp lệ. [Release audit](../O-Attack/docs/RELEASE_AUDIT.zh-CN.md#数据与示例) · [Summary](../O-Attack/oscore/run_similarity.py#L251) · [Threshold ratios](../O-Attack/oscore/run_similarity.py#L310)
- Scorer Flickr của V5 đếm theo từng caption tham chiếu, targeted dùng `>=`, untargeted dùng `<`. Score text đã làm tròn bốn chữ số. Đối chiếu giữa các báo cáo trên cùng ID, judge, rubric và đơn vị chấm. Nếu chỉ còn điểm đã làm tròn sát ngưỡng, báo số trường hợp mơ hồ. [Scorer Flickr V5](gpt_evaluate_flickr.py#L77)
- Report đầu ra gồm bảng retrieval sạch và bảng kiểm toán lịch sử. Mỗi bảng có đơn vị mẫu và điều kiện đo riêng. Số liệu pilot V4 và paper là căn cứ phân tích. Hiệu quả của các arm V5 trong plan còn cần được đo trên holdout.
