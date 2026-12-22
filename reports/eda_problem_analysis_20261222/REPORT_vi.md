# Bằng chứng cho Section III "Problem Analysis"

Ngày 22/12/2026. Báo cáo tính lại mọi số trong [Section III của bài IJCNN](../../papers/paper-latex/ijcnn_conference_latex_template/problem_analysis/problem_analysis.tex) và kiểm tra các phản biện có thể gặp khi review. Không chạy thêm model nào.

## Kết luận

| # | Nhận định trong bài | Bằng chứng | Độ chắc |
|---|---|---|---|
| 1a | Caption giữ vật thể chính nhưng mất phần nội dung còn lại | Vật thể chính 97%; phần còn lại 86% → 55%, giảm 31 điểm, CI95 [20; 41] | Mạnh |
| 1b | Thuộc tính giảm nhiều nhất | 80% → 41%; vẫn giảm rõ khi dùng captioner độc lập | Khá: chưa chứng minh được hơn hẳn các loại khác |
| 1c | Local loss dựa trên cụm chưa khắc phục được | FOA local loss +2,5 điểm [−3,5; 8,7]; prototype loss 0,0 [−6,5; 6,4] | Khá: chưa thấy cải thiện, không phải "vô ích" |
| 2 | Prototype loss xung đột nhẹ với repulsion | Cosine −0,16, âm ở 20/20 cặp; với toàn bộ global chỉ −0,04 | Hẹp: chỉ đúng cho loss này |

**Không nên viết** "local loss dựa trên cụm nói chung gây xung đột gradient". Exp26 không lặp lại điều đó (mục 3).

## 1. Dữ liệu và cách đo

- **Ảnh:** FOA 0–19 (20 cặp), 300 bước, ε = 16/255, seed 2023, ba CLIP surrogate. Mọi attack đều có trước Exp26.
- **Caption:** Qwen3-VL-8B, InternVL3-8B và GPT-5. Có 12 cấu hình × 20 cặp × 3 VLM = 720 caption.
- **Kiểm tra độc lập:** 40 caption ảnh đích sạch của Gemma-4-E4B và GPT-5.4. Hai model này không được dùng để lập danh sách concept.
- **Concept:** mỗi ảnh đích có một danh sách lập thủ công, gồm vật thể chính, thuộc tính, hành động, vật thể khác và bối cảnh ([concepts.py](scripts/concepts.py)).
- **Quy tắc tính:** một VLM chỉ được kiểm tra trên concept mà *cả hai VLM còn lại* nêu với ảnh đích sạch. Cùng một VLM mô tả ảnh sạch và ảnh tấn công, nên khác biệt giữa các captioner không tạo ra mức giảm.
- **Khoảng tin cậy:** bootstrap theo cặp ảnh, 10.000 lượt.

## 2. Vấn đề 1: object bias và compositional drift

![Hình trong bài](figures/fig1_paper_figure.png)

*Hình 1. Hình dùng trong bài. (a) Global objective, tức Exp1. (b) Exp22 A2.*

| Loại concept | Số kiểm tra | Ảnh sạch, cùng VLM | Ảnh tấn công | Mức giảm [CI95] | Ảnh sạch, 2 VLM độc lập | Chênh so với VLM độc lập [CI95] |
|---|---:|---:|---:|---:|---:|---:|
| Vật thể chính | 60 | 100,0% | 96,7% | 3,3 [0,0; 8,3] | 90,0% | −6,7 [−18,3; 3,3] |
| Thuộc tính | 83 | 79,5% | 41,0% | **38,6 [21,9; 53,6]** | 72,9% | **31,9 [18,7; 44,7]** |
| Hành động | 49 | 91,8% | 65,3% | **26,5 [8,0; 46,7]** | 66,3% | 1,0 [−24,5; 30,0] |
| Vật thể khác | 100 | 90,0% | 60,0% | **30,0 [15,2; 43,7]** | 66,5% | 6,5 [−6,2; 20,1] |
| Bối cảnh | 45 | 80,0% | 57,8% | 22,2 [−2,9; 41,3] | 85,6% | **27,8 [10,3; 40,0]** |
| **Tất cả trừ vật thể chính** | 277 | 85,6% | 54,9% | **30,7 [20,1; 40,5]** | 71,5% | **16,6 [6,6; 26,5]** |

In đậm: khoảng tin cậy của mức giảm không chứa 0.

![Kiểm tra độ bền](figures/fig2_concept_robustness.png)

*Hình 2. (a) So với hai VLM độc lập. (b) Từng VLM. (c) Cả 12 attack trước Exp26.*

- **Không do một VLM:** phần còn lại giảm 31,9 điểm ở Qwen3-VL, 30,5 ở InternVL3 và 29,5 ở GPT-5. Cả ba khoảng tin cậy đều trên 0.
- **Không do một attack:** ở cả 12 cấu hình, vật thể chính đạt 88–98% còn phần còn lại chỉ 43–57%.
- **Không do cách chọn vật thể chính:** vật thể chính được cả ba VLM nêu, nên mốc 100% đúng theo định nghĩa. Khi cũng chỉ lấy các concept khác mà cả ba VLM nêu (237 kiểm tra), tỷ lệ còn 59,9% [50,2; 70,7], vẫn thấp hơn nhiều so với 96,7%.

![Theo từng ảnh đích](figures/fig3_concepts_per_target.png)

*Hình 3. Tỷ lệ theo từng ảnh đích. Mỗi ô chỉ có vài kiểm tra, nên dùng để xem phân bố, không để kết luận cho từng ảnh.*

![Ví dụ](figures/fig5_examples.png)

*Hình 5. Ba cặp giảm nhiều nhất (7, 10, 13) và cặp giảm ít nhất (2), chọn theo quy tắc cố định. Cặp 2 là phản ví dụ: gần như mọi nội dung được giữ. Ví dụ chiếc bánh trong bài là caption của InternVL3 ở cặp 13.*

![Toàn bộ 20 cặp](figures/fig6_all_pairs.png)

*Hình 6. Toàn bộ 20 cặp của Exp1. SHA-256 của 20 ảnh tấn công và 20 ảnh đích khớp với hash lưu cùng caption ([image_manifest.csv](data/image_manifest.csv)).*

## 3. Vấn đề 2: xung đột gradient

![Chi tiết gradient](figures/fig4_gradient_details.png)

*Hình 4. (a) Cosine trung bình theo cặp, bước 151–300. (b) Tỷ lệ chuẩn gradient local/global.*

| Đại lượng (Exp22 A2) | Bước 1–25 | Bước 151–300 [CI95] | Số cặp âm, 151–300 | Số bước âm, 151–300 |
|---|---:|---:|---:|---:|
| cos(attraction, local) | 0,174 | 0,044 [0,022; 0,068] | 3/20 | 40% |
| cos(repulsion, local) | −0,028 | **−0,156 [−0,178; −0,134]** | **20/20** | 75% |
| cos(global, local) | 0,141 | −0,038 [−0,060; −0,017] | 15/20 | 56% |
| Chuẩn local / global | 0,526 | 0,686 [0,609; 0,767] | – | – |

**Bằng chứng trái chiều, lấy từ các thí nghiệm sau:**

| Thí nghiệm | Local loss | Số đo | Nguồn |
|---|---|---:|---|
| Exp22 A2 | Prototype k-means, ghép theo ảnh *nguồn sạch* | cos(repulsion, local) = −0,156 | báo cáo này |
| Exp26 B | OT với nút k-means | cos(repulsion, local) = +0,004 | [Exp26](../exp26_cert_20261212/ANALYSIS_DECISION_vi.md) |
| Exp26 C | OR-ERT | cos(repulsion, local) = +0,036 | [Exp26](../exp26_cert_20261212/ANALYSIS_DECISION_vi.md) |
| Exp27 (40 cặp khác, bước 300) | OT / OR-ERT | cos(global, local) = +0,089 / +0,171 | [Exp28](../exp28_head2head_20261212/analysis/ANALYSIS_vi.md) |

- **Cách hiểu hợp lý:** xung đột phụ thuộc cách ghép patch. Đây vẫn là giả thuyết, vì Exp26 còn đổi số view, cách trừ tâm token và tỷ lệ loss. Trajectory gốc của Exp26 đã mất nên không tính lại được.
- **Vai trò của việc cố định tỷ lệ chuẩn:** nó giới hạn ảnh hưởng của gradient local, không loại bỏ xung đột về hướng.
- **Còn thiếu:** chưa có log gradient cho local loss của FOA-Attack.

## 4. Trả lời phản biện

| Phản biện | Trả lời |
|---|---|
| Caption khác nhau tự nhiên, không phải do attack | Đúng một phần. Với hai VLM độc lập, mức chênh giảm từ 30,7 xuống 16,6 điểm nhưng CI95 vẫn trên 0. Bài đã nêu mốc 71%. |
| Danh sách từ khóa thiên vị ảnh sạch | Danh sách lập từ caption ảnh sạch nên mốc 86% hơi lạc quan. Phép so với VLM độc lập xử lý điểm này. |
| 20 cặp là ít | Đúng. Vì vậy mọi khoảng tin cậy đều lấy mẫu lại theo cặp ảnh. |
| Đo từ khóa không đo được quan hệ | Đúng. Phép đo chỉ cho biết nội dung có được nhắc hay không; bài chỉ nói quan hệ "may also contribute". |
| Xung đột gradient có tổng quát không? | Không. Bài chỉ khẳng định cho prototype loss và gọi là "mild". |
| Local loss của FOA vô ích? | Bài không nói vậy, chỉ nói chưa giải quyết được drift. |

## 5. Chạy lại

```bash
python scripts/analyze.py             # hình 2–4, results.json; đối chiếu 23 số với bài
python scripts/make_image_evidence.py # hình 5–6; cần kho ảnh gốc trên máy tác giả
python scripts/extract_data.py        # tạo lại CSV; cần kho raw trên máy tác giả
```

`analyze.py` chỉ cần các file trong thư mục này cùng `numpy` và `matplotlib`. Lần chạy ngày 22/12/2026 khớp 23/23 giá trị.

| Thư mục | Nội dung |
|---|---|
| [data/](data/) | Caption, gradient, từng kiểm tra concept ([concept_tests.csv](data/concept_tests.csv)) và kết quả ([results.json](data/results.json)) |
| [scripts/](scripts/) | Code trích dữ liệu, tính số và vẽ hình |
| [figures/](figures/) | Hình 1–6 |
| [paper_snapshot/](paper_snapshot/) | Bản lưu nội dung, số liệu và script vẽ hình của bài; script này chạy từ thư mục của bài |
