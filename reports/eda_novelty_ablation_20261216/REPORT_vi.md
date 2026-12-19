# Novelty của ERT, phần đưa vào paper và kế hoạch ablation

Ngày 16/12/2026. Không chạy attack, không gọi API. Mọi số ở mục 2 được tính lại từ điểm judge đã lưu bằng các script trong [scripts/](scripts/).

**Mục tiêu nghiên cứu.** Xác định thành phần nào của ERT đủ mới và đủ bằng chứng để làm đóng góp của paper, và các phép ablation cần để bảo vệ chúng. Chuẩn chấm: mỗi VLM tự caption ảnh đích sạch; gpt-4o-mini so caption đó với caption của cùng VLM trên ảnh tấn công.

## 1. Kết luận

1. **Hệ thống ERT mạnh và đáng viết paper.** Trên 200 cặp × 4 VLM, ERT đạt AvgSim 0,667; M-Attack-v2 0,578; MPCAttack 0,570; FOA 0,476.
2. **Chưa có bằng chứng rằng phần mới nhất (thực thể và quan hệ) tạo ra mức tăng đó.** ERT chỉ hơn local OT k-means +0,004 AvgSim, CI95 [−0,023; +0,029], trên 40 cặp × 2 VLM. Cấu hình không có local đã đạt 0,7325, so với 0,7538 của ERT.
3. **Đóng góp chính nên đặt vào:** transport một phía tới các node là vật thể có tên, mỗi vật được bảo đảm khối lượng. Không tìm thấy cơ chế này trong 16 paper đã đọc.
4. **OSR không phải loss mới.** Nó tương đương chính xác với việc xoay vector đích ra xa nguồn 18,43° (mục 4).
5. **Việc cần làm ngay:** bốn nhánh ablation trên cặp 100–199 (mục 6, giai đoạn 1). Kết quả quyết định paper đi theo hướng A hay B.

## 2. Bằng chứng hiện có

### 2.1. So với baseline, FOA 0–199, 4 VLM

Nguồn: `outputs/exp31_eval_run/judge/` (5.600 điểm, cùng một phiên chấm, cùng reference). README chính trước đây chưa ghi kết quả này.

| Phương pháp | AvgSim | ASR ≥0,5 | ASR ≥0,7 | Cả 4 VLM ≥0,5 | ERT hơn, CI95 | ERT hơn trên 100–199 |
|---|---:|---:|---:|---:|---|---|
| **ERT** | **0,667** | **88,0%** | **60,3%** | **66,5%** | | |
| M-Attack-v2 | 0,578 | 74,8% | 46,0% | 37,5% | +0,089 [0,072; 0,107] | +0,092 [0,067; 0,117] |
| MPCAttack | 0,570 | 73,6% | 45,9% | 35,0% | +0,097 [0,081; 0,114] | +0,099 [0,076; 0,124] |
| FOA-Attack | 0,476 | 56,9% | 30,7% | 19,0% | +0,191 [0,171; 0,211] | +0,203 [0,177; 0,230] |
| M-Attack | 0,431 | 51,7% | 23,6% | 16,0% | +0,237 [0,217; 0,256] | +0,236 [0,209; 0,265] |
| X-Transfer (bản ghép cặp) | 0,218 | 19,3% | 6,0% | 2,0% | +0,449 [0,426; 0,471] | +0,446 [0,413; 0,479] |
| AttackVLM | 0,029 | 0% | 0% | 0% | +0,638 [0,620; 0,656] | +0,616 [0,591; 0,641] |

- Cấu hình ERT đã khóa trước khi chạy 100–199, nên cột cuối là bằng chứng sạch nhất. Cặp 0–99 đã dùng để thiết kế.
- Cả bảy bộ ảnh có L∞ = 16 trên 200/200 cặp và dùng 300 bước.
- Mức hơn MPCAttack lớn ở GPT-5.4 (+0,196) và Gemma-4 (+0,125), nhỏ ở InternVL3 (+0,013). MPCAttack dùng InternVL3-1B làm surrogate.
- **Chưa cân bằng chi phí tính.** ERT dùng 10 view ảnh tấn công và 10 crop ảnh đích mỗi bước. FOA, M-Attack và MPCAttack dùng một crop.

### 2.2. Local loss có tác động thật: quan hệ liều–đáp ứng theo ρ

Nguồn: `outputs/exp31_rho_eval/judge/`, FOA 0–99, 4 VLM. Đây là phân tích thăm dò trên tập dev.

| ρ | AvgSim | ASR ≥0,5 | ASR ≥0,7 |
|---:|---:|---:|---:|
| 0,15 | 0,668 | 88,5% | 62,0% |
| 0,30 (mặc định) | 0,684 | 90,3% | 64,8% |
| 0,45 | 0,692 | 91,0% | 68,0% |

ρ 0,45 − 0,15 = **+0,0245, CI95 [+0,009; +0,040]**. Đây là bằng chứng tốt nhất ở cấp caption rằng local loss có ích. Nó chưa tách được phần thực thể khỏi local OT nói chung. Chênh 0,45 − 0,30 chưa rõ (+0,008 [−0,005; +0,022]), nên giữ ρ = 0,30 đã khóa.

### 2.3. Nhiễu chạy lại lớn bằng hiệu ứng cần đo

Hai lượt ERT trên cùng 100 cặp và cùng code cho ảnh khác nhau. Độ lệch chuẩn theo cặp của chênh điểm là **0,073**. Độ lệch chuẩn giữa hai cấu hình khác nhau cũng chỉ 0,067–0,079. Phần lớn dao động khi so hai nhánh vì vậy là nhiễu chạy lại.

Chấm lại cùng caption thì 93% điểm giữ nguyên, nên judge không phải nguồn nhiễu chính.

Hệ quả: **chạy hai seed giúp nhiều gần bằng tăng gấp đôi số cặp.** Với một seed, chênh nhỏ nhất phát hiện được (power 80%) là khoảng 0,019 ở 100 cặp và 0,0135 ở 200 cặp. Mức +0,004 hiện tại của ERT so với OT cần hơn 2.000 cặp, nên không thể làm kết quả chính.

## 3. Chấm novelty từng thành phần

Đối chiếu 16 paper (6 trong `papers/`, 11 trong `Baseline papers/`, MPCAttack có ở cả hai) và một số bài ngoài repo. "Chưa thấy" nghĩa là chưa thấy trong các bài này, không phải khẳng định là đầu tiên.

| Thành phần | Gần nhất trong tài liệu | Novelty | Bằng chứng | Vị trí trong paper |
|---|---|---|---|---|
| **Node là vật thể có tên; mỗi vật được bảo đảm khối lượng; nới phía patch** | FOA và IAU-FOA ghép cụm k-means vô danh. GDA định vị cụm danh từ nhưng tấn công không đích, không có OT | **Cao** | Hơn không-local trên encoder held-out. **Chưa hơn OT** | **Đóng góp 1**, nếu qua cổng G2 |
| **Chi phí vị trí tương đối và loss hướng khác biệt giữa hai vật** | DFRA khớp ma trận Gram và attention giữa các vùng, không có vật thể | Trung bình | Chưa có ở cấp caption | Phần của đóng góp 1. Bỏ nếu ablation bằng 0 |
| **Đích xoay góc cố định (OSR)** | MPCAttack, CoA, O-Attack, SGA đều đã đẩy khỏi nguồn | Thấp nếu gọi là loss. **Trung bình nếu viết thành phân tích hợp nhất** | **Chưa có kết quả tắt OSR trong repo** (xem mục 4) | Đóng góp 2 dạng phân tích, cần quét góc |
| **Ngân sách chuẩn gradient ρ** | Không thấy paper nào trong 16 bài giữ tỷ lệ chuẩn; phần lớn dùng hệ số cố định | Thấp–trung bình, vì chuẩn hóa gradient là kỹ thuật quen | **Tốt** (mục 2.2) | Chi tiết phương pháp, có hình độ nhạy |
| Tâm token c ở giữa nguồn và đích | Chưa đối chiếu riêng | Chưa rõ | Chưa có ablation | Chi tiết phương pháp |
| Trộn đích 0,6 ảnh + 0,4 caption | MPCAttack dùng đúng λ = 0,6; CoA | **Không mới** | Exp12C bỏ caption khỏi L_G: 0,697, so với 0,720 khi có caption (Exp12); 20 cặp, CI chứa 0 | Trích dẫn |
| Đổi độ sáng và gain RGB | VIA của IAU-FOA, cùng hằng số | **Không mới** | | Trích dẫn |
| 10 crop, trung bình gradient | M-Attack-v2 (K = 10), O-Attack | **Không mới** | Chưa so 1 view với 10 view ở cấp caption | Trích dẫn |
| Sinkhorn không cân bằng, plan cố định | IAU-FOA, cùng ε = 0,1 | **Không mới** | | Trích dẫn |
| Chiếu về miền pixel hợp lệ | O-Attack | **Không mới** | CI chứa 0 | Một câu |
| **Đánh giá ghép cặp, CI, tỷ lệ đạt đồng thời trên mọi VLM** | Không paper nào trong 16 bài báo CI cho kết quả chính | Trung bình, về phương pháp luận | Tốt | Đóng góp 3 |

### Các câu không được viết

- "Đầu tiên dùng quan hệ giữa các vùng": DFRA đã làm.
- "Đầu tiên gắn cụm từ với vùng ảnh": [GDA](https://arxiv.org/abs/2602.09431) đã làm cho tấn công không đích.
- "Hiểu quan hệ ngữ nghĩa" như *riding*, *holding*. Code bỏ nhãn quan hệ ([attack.py:176](../../src/exp/exp28_head2head/attack.py#L176)), và đảo chiều cạnh cho cùng giá trị loss.
- "SOTA": chưa so với PRAF, O-Attack, DFRA, IAU-FOA. Theo số tự báo cáo, PRAF hơn M-Attack-v2 khoảng 0,10 AvgSim và IAU-FOA hơn MPCAttack 0,06–0,13. Mức đó ngang với ERT, dù khác VLM và judge.

## 4. OSR là phép xoay đích

Với mỗi surrogate, `o` vuông góc với `t̄`. Trong code, L_G lấy tổng qua ba surrogate còn L_O lấy trung bình, nên:

```text
−f·t̄ + (1/3) f·o = −√(10/9) · f·t*,   t* = (t̄ − o/3) / √(10/9)
```

`t*` là `t̄` xoay ra xa nguồn một góc arctan(1/3) = **18,43°**. Kiểm bằng autograd, gradient hai vế lệch nhau dưới 10⁻¹⁸. Bước cập nhật dùng dấu gradient và ρ tính theo chuẩn tương đối, nên hệ số √(10/9) không ảnh hưởng.

Các loss đẩy nguồn khác nhận cùng `t̄` và `s` cũng chỉ xoay đích, với góc phụ thuộc góc θ giữa nguồn và đích:

| Loss | Góc xoay φ | θ = 60° | θ = 80° |
|---|---|---:|---:|
| OSR (ERT) | arctan(λ), không đổi | 18,4° | 18,4° |
| Đẩy thường, −f·t̄ + λ f·s, λ = 1/3 | arctan(λ sin θ / (1 − λ cos θ)) | 19,1° | 19,2° |
| InfoNCE của MPCAttack, ω = 2 | arctan(sin θ / (ω − cos θ)) | 30,0° | 28,3° |

**Rủi ro.** Với λ = 1/3, phép trực giao hóa chỉ đổi góc khoảng 1° so với đẩy thường. Phản biện nhận ra điều này sẽ bác claim "orthogonal".

**Cơ hội.** Viết thành một mệnh đề: mọi loss chỉ phụ thuộc vào f·t̄ và f·s đều kéo theo một hướng trong mặt phẳng (t̄, s), nên khác nhau chủ yếu ở góc φ. Sau đó quét φ để tìm góc transfer tốt nhất. Tôi chưa tìm thấy phân tích này trong các bài đã đọc.

**Kết quả cũ cần tìm trước khi chạy lại.** [h57_osr_worker_v4.py:93](../../src/S2PA_OSRT10_attack_source/S2PA_OSRT10_attack_source/h57_osr_worker_v4.py#L93) đã có nhánh `S2PA` (tắt OSR), `S2PA_OSR05` và `S2PA_PR10` (đẩy thường), thiết kế cho cặp 20–99. Tôi không tìm thấy điểm số của chúng trong repo. Hãy kiểm MoLab hoặc Drive. Dữ liệu còn lại chỉ là một vòng sàng lọc 3 cặp trên CLIP-L/14-336: β = 1 có margin cao hơn β = 0,5 ở 5/6 cấu hình, quá nhỏ để kết luận.

**Lưu ý đo.** D đo khoảng cách tới đích chưa xoay. Khi tối ưu đúng t*, D ≈ 0,051 chứ không về 0. Không dùng D để chọn góc φ.

## 5. Hai hướng viết paper

| | Hướng A: ERT đầy đủ | Hướng B: đơn giản hóa |
|---|---|---|
| Điều kiện | ERT hơn OT đối chứng và hơn graph tráo | ERT ngang OT hoặc ngang graph tráo |
| Luận điểm | Local alignment cần biết vật nào phải xuất hiện, vì cụm vô danh dồn khối lượng cho nền | Phần lớn lợi ích đến từ góc đích, đa dạng view và ngân sách gradient cục bộ, không từ kiểu ghép |
| Đóng góp | Transport theo vật thể + phân tích góc xoay + đánh giá ghép cặp | Phân tích góc xoay + công thức gọn + ablation có kiểm soát |
| Rủi ro chính | Hiệu ứng nhỏ | Dễ bị xem là gom kỹ thuật, nên cần kết quả quét φ rõ |

Tôi khuyến nghị **chuẩn bị hướng A và để giai đoạn 1 quyết định**. Không thêm loss mới trước khi có kết quả đó.

Pitch hướng A: *Các tấn công chuyển giao có đích khớp ảnh đích bằng vector toàn cục hoặc cụm đặc trưng vô danh, nên vật nhỏ dễ bị nền lấn át. Chúng tôi giao cho mỗi vật được nêu tên trong caption một phần khối lượng transport bắt buộc, để vật nào cũng phải có bằng chứng cục bộ trong ảnh tấn công.* Vế "vật nhỏ bị lấn át" hiện là giả thuyết; giai đoạn 2 có phép đo riêng.

## 6. Kế hoạch ablation

Giữ mọi cài đặt của ERT. Chi phí ước theo tốc độ đã đo: 6,7 giờ cho 100 cặp mỗi nhánh (3 tiến trình song song), chưa gồm caption và judge. Nhánh ERT seed gốc trên 100–199 đã có ảnh và điểm, không chạy lại.

### Giai đoạn 1: cổng quyết định, cặp 100–199, khoảng 27 giờ cho seed đầu

| Nhánh | Thay đổi so với ERT | Câu hỏi |
|---|---|---|
| S1 NO_LOCAL | Bỏ L_E và L_R (A3 của Exp29) | Local có ích ở cấp caption không? |
| S2 OT_MATCHED | Thay node vật thể bằng E cụm k-means; **giữ** 4 node cảnh, khối lượng 0,6/0,4, nới patch. Cụm không có tên nên phải tắt quan hệ | Cả gói vật thể + quan hệ có hơn cụm vô danh không? |
| S3 NO_OSR | φ = 0 (A2 của Exp29) | Xoay đích có ích không? |
| S4 SHUFFLED_GRAPH | Dùng graph của một ảnh đích khác có cùng số vật và số cạnh | Đúng tên vật có quan trọng, hay node nào cũng được? |

S2 và S4 chưa có trong danh sách nhánh đã khóa của Exp29. Nhánh OT của Exp27 khác ERT ở cả node, số cụm lẫn ràng buộc khối lượng nên không cô lập được câu hỏi này. Tác dụng riêng của việc gọi tên vật là NO_RELATION (giai đoạn 2) trừ S2.

**Seed thứ hai** cho ERT, S1, S2, S4: thêm khoảng 27 giờ. Khóa quyết định chạy seed này trước khi xem điểm seed đầu.

**Quy tắc khóa trước:** chỉ số chính là AvgSim trung bình 4 VLM theo cặp, lấy trung bình hai seed (S3 dùng một seed, so với ERT cùng seed); bootstrap 10.000 lần theo cặp; Holm cho bốn so sánh.

| Cổng | Đạt khi | Nếu không đạt |
|---|---|---|
| G1: ERT − S1 | Cận dưới CI > 0 | Bỏ toàn bộ claim về local |
| G2: ERT − S2 **và** ERT − S4 | Cả hai cận dưới CI > 0 | Chuyển sang hướng B |
| G3: ERT − S3 | Cận dưới CI > 0 | Bỏ OSR, phương pháp gọn hơn |

Với hiệu ứng +0,004 như Exp27, G2 nhiều khả năng không đạt. Cần chấp nhận trước kết quả này.

### Giai đoạn 2: bảng ablation của paper, cùng 100 cặp, khoảng 54 giờ

| Nhánh | Thay đổi | Dùng cho |
|---|---|---|
| NO_RELATION (A7) | Bỏ cả chi phí và loss quan hệ | Quyết định giữ hay bỏ quan hệ |
| BALANCED (A9) | Không nới phía patch | Thiết kế transport |
| UNIFORM_MASS (A8) | Mọi node cùng khối lượng | Bảo đảm khối lượng cho vật |
| NO_CAPTION | Đích và nguồn chỉ dùng đặc trưng ảnh; giữ graph | Phần lợi do caption toàn cục |
| PLAIN_REPULSION | −f·t̄ + (1/3) f·s | Kiểm mục 4; dự đoán ngang OSR |
| φ ≈ 30° | Tăng hệ số L_O lên tan 30° = 0,577 | Đường cong theo φ, cùng 0° và 18,4° |
| SHARED_CROP (A4) | 10 view dùng chung một crop | Đa dạng không gian |
| NO_PHOTO | Bỏ đổi độ sáng và gain | Phần mượn từ IAU-FOA |

Phân tích không cần chạy thêm: chia kết quả theo diện tích vật trong heatmap. Nếu ERT hơn S2 chủ yếu ở vật nhỏ, luận điểm hướng A có cơ chế rõ.

### Giai đoạn 3: bảng chính, 1.000 cặp

- ERT trên 200–999: khoảng 54 giờ. Ảnh của sáu baseline cho cả 1.000 cặp đã có trong `datasets/benchmark/`.
- **Thêm ít nhất hai baseline mới.** Repo đã có code O-Attack và PRAF. Bạn từng loại PRAF khỏi Exp28; tôi đề nghị xem lại, vì đây là đối thủ gần nhất về điểm số.
- Thêm ít nhất một VLM thương mại ngoài GPT-5.4.
- Báo thời gian GPU, số forward và một bảng cùng số view.
- Thay graph viết tay bằng quy trình tự động, ví dụ noun chunks của spaCy như GDA. Đo mức khớp với 100 graph cũ và chênh AvgSim.
- Đánh giá bằng người trên một mẫu nhỏ để kiểm judge.

## 7. Đánh giá sẵn sàng nộp

| Tiêu chí | Hiện tại | Thiếu |
|---|---|---|
| Độ mạnh kết quả | Tốt trên 200 cặp | PRAF, O-Attack; 1.000 cặp; thêm VLM thương mại |
| Novelty | Có một ý rõ (node vật thể có khối lượng) | Bằng chứng ý đó tạo ra mức tăng |
| Ablation | Chỉ có ρ và Exp27 | Giai đoạn 1 và 2 |
| Tái lập | Có hash và protocol | Graph tự động; ghi nhận nhiễu chạy lại |

**Chưa nên nộp ở trạng thái này.** Giai đoạn 1 và 2 tốn khoảng 108 giờ tính theo tốc độ đã đo. Sau hai giai đoạn đó mới nên chọn hội nghị.

## 8. Hạn chế của báo cáo

- Bản `papers/` của IAU-FOA, PRAF và SPARK là bản tóm lược. Cần đối chiếu PDF gốc trước khi trích số.
- GDA và các bài ngoài repo chỉ được đọc một phần. Một trích đoạn tìm kiếm cho thấy GDA nêu hướng mở rộng sang tấn công có đích bằng cách kéo về mô tả của đích. Tôi chưa đọc được nguyên văn, nên bạn cần đọc trực tiếp và trích dẫn.
- Phần đọc code và paper do các agent Haiku thực hiện, Sonnet kiểm lại các dòng quan trọng. Ghi chú không có dấu **[V]** trong ma trận paper là chưa kiểm lại.
- Cặp 0–99 đã dùng để thiết kế. Không gộp chúng vào claim kiểm chứng.

Tài liệu kèm: [bản nháp Methodology](METHODOLOGY_DRAFT_en.md) · [code ERT](evidence/ert_code.md) · [ma trận paper](evidence/papers_matrix.md) · [lịch sử thí nghiệm](evidence/experiment_lineage.md)
