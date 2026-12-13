# MPC Exp1 / Exp16 --- phân tích chuyên sâu N=100

**Ngày phân tích:** 10/12/2026\
**Model:** GPT-6.2\
**Phạm vi:** baseline Local OT, Exp1 (no OT), Exp16 (feasible-pixel
projection), 100 cặp ảnh, 3 VLM đánh giá.

**Drive evidence root:** [MPC experiment
folder](https://drive.google.com/drive/u/4/folders/1BVEL9rGQv8RzFz7iGRmYP60Ckr0F6kEZ)

> **Giới hạn về research skill:** Tôi đã kiểm tra danh mục skill hiện có
> và nội dung Drive nhưng không tìm thấy một file/skill `research` riêng
> mà bạn nói đã gửi. Vì vậy, báo cáo này không khẳng định đã chạy đúng
> skill đó. Phần literature review được đối chiếu với paper gốc và trang
> proceedings/arXiv chính thức. Nếu bạn gửi lại skill cụ thể, có thể
> chạy lại theo đúng workflow của skill đó.
>
> **Giới hạn về tái lập gradient:** Source archive không chứa model
> weights. Do đó, tôi phân tích gradient đã được ghi trong
> `trajectory.jsonl` và đối chiếu với source code; không giả vờ đã
> forward/backward lại model để tái tạo gradient độc lập.

---

## 0. Kết luận điều hành

1.  **Local OT đang có đóng góp thực sự.** Khi bỏ local OT ở Exp1,
    AvgSim giảm từ **0.6637 xuống 0.6443**, ASR giảm từ **89.00% xuống
    86.67%**. Mức giảm tập trung rõ nhất ở Qwen3-VL.
2.  **Exp16 không phải spatial-alignment experiment.** Exp16 chủ yếu
    thay đổi phép chiếu delta để giữ ảnh adversarial trong miền pixel
    hợp lệ. Cả 5 gradient views vẫn dùng cùng một crop; chỉ photometric
    scale thay đổi. Không nên diễn giải kết quả Exp16 như bằng chứng cho
    spatial diversity.
3.  **Loss đạt operational plateau khoảng step 150--200.** Sau đó global
    loss cải thiện chậm, trong khi gradient norm vẫn khác zero. Đây là
    plateau của sign-PGD với bước cập nhật cố định, không phải
    stationary convergence.
4.  **Orthogonal regularizer có ảnh hưởng lớn hơn scalar loss gợi ý.** Ở
    step cuối, norm gradient O xấp xỉ 59--60% norm gradient G; cosine
    G/O âm ở 51--56% samples. Bỏ O có thể làm thay đổi khoảng 11.2% tọa
    độ update.
5.  **Local OT đang mất thông tin vị trí.** K-means gom patch tokens
    thành 10 cluster rồi OT giữa các cluster không có spatial
    coordinate. Cùng K=10 nhưng ba surrogate có 49, 196 và 256 patch
    tokens, nên mức nén không đồng đều.
6.  **Có một vấn đề cần audit ngay trong local feature normalization.**
    Tensor local có dạng `[B, N, D]`, nhưng code normalize theo `dim=1`
    --- trục token --- thay vì trục hidden dimension `dim=-1`. Đây là
    nghi vấn axis mismatch cần ablation, không nên tự động kết luận là
    bug trước khi kiểm chứng.
7.  **Failure caption thường giữ được một vài object noun nhưng làm sai
    layout, quan hệ và ngữ cảnh.** Các ví dụ mạnh nhất là traffic signs
    bị biến thành cảnh fisheye/mirror, street clock thành collage, và
    truck thật thành mural/toy. Đây là evidence ủng hộ cải tiến visual
    local/spatial features, không phải cải tiến caption.

**Hướng nghiên cứu ưu tiên:** giữ global alignment và OSR làm baseline;
thay local cluster OT không có vị trí bằng **transform-canonical,
multi-scale, partial spatial patch alignment** trong frozen CLIP
encoders. Không thay caption, không dùng graph, không dùng grounding/ROI
proposals.

---

## 1. Data integrity, protocol và cách đọc kết quả

### 1.1. Phạm vi dữ liệu

- Pair IDs: `0000–0099`.
- Mỗi arm có 100 trajectory; mỗi trajectory có 300 optimization steps.
- Tổng số optimization records đã đọc: 90,000.
- Evaluation: GPT-5, InternVL, Qwen3-VL; mỗi VLM đánh giá 100 cặp.
- Attack surrogate: CLIP ViT-B/16, CLIP ViT-B/32, LAION CLIP ViT-G/14.
- Epsilon: (L\_`\infty=16`{=tex}); step size: 1; số bước: 300.
- Ngưỡng fail đang dùng trong report: `score < 0.5`; success/ASR:
  `score >= 0.5`.

### 1.2. Kiểm tra cùng input giữa ba arm

Manifest có SHA256 file khác nhau giữa `cohort/images` và
`attacks/exp1/clean`, nhưng đó là khác biệt encoding PNG. Tôi đã so sánh
decoded RGB pixel arrays của toàn bộ 200 ảnh source/target trong 100
pairs giữa Local OT và Exp1:

- Pixel mismatches: **0/200**.
- Exp16 dùng cùng input SHA/protocol với Exp1.

Do đó, paired comparison giữa ba arm trên 100 pairs là hợp lệ ở cấp
pixel content; không dùng raw PNG byte hash làm bằng chứng ảnh khác
nhau.

### 1.3. Trạng thái evaluation

Ba arm được yêu cầu đều có 100 rows cho mỗi evaluator trong
`provisional/n100`. Tuy nhiên, `provisional/n100/comparison.json` ghi
trạng thái toàn bộ comparison là `incomplete` vì một arm khác (`CG1_A`)
mới có 60/300 scores. Vì vậy:

- Các kết quả Local OT / Exp1 / Exp16 dưới đây là n=100 theo từng arm.
- Không suy diễn từ bảng so sánh toàn bộ các arm khác.
- Dùng `provisional/n100` làm nguồn kết quả chính; không dùng trạng
  thái global comparison chưa hoàn tất để tuyên bố kết quả của ba arm
  này đã được khóa trong một benchmark nhiều arm hoàn chỉnh.

**Drive evidence** - `provisional/n100/comparison.json` -
`provisional/n100/COMPARISON.md` -
`provisional/n100/local_ot_attack_index.json` -
`provisional/n100/exp1_attack_index.json` -
`provisional/n100/exp16_attack_index.json` -
`provisional/n100/{local_ot,exp1,exp16}/{gpt5,internvl,qwen3_vl}/rows.json` -
`provisional/n100/{local_ot,exp1,exp16}/{gpt5,internvl,qwen3_vl}/summary.json`

---

## 2. Kết quả ASR và mẫu fail

### 2.1. Tổng quan

---

Arm GPT-5 AvgSim InternVL Qwen3-VL Overall Overall ASR
/ ASR AvgSim / ASR AvgSim / ASR AvgSim

---

Local OT 0.660 / 89% 0.666 / 92% 0.665 / 86% **0.6637** **89.00%
(267/300)**

Exp1 --- 0.643 / 87% 0.663 / 91% 0.627 / 82% **0.6443** **86.67%
no OT (260/300)**

Exp16 --- 0.646 / 89% 0.661 / 90% 0.666 / 89% **0.6577** **89.33%
feasible (268/300)**
pixels

---

**Insight 2.1 --- Bỏ local OT làm giảm transferability.**\
Exp1 thấp hơn Local OT 0.0193 AvgSim và 2.33 percentage points ASR. Mức
giảm mạnh nhất ở Qwen3-VL: 0.665 xuống 0.627, tức -0.038. Vì vậy, kết
quả không ủng hộ việc bỏ local alignment hoàn toàn.

**Insight 2.2 --- Feasible-pixel projection chỉ phục hồi một phần.**\
Exp16 tăng 0.0133 AvgSim và 2.67pp ASR so với Exp1, nhưng vẫn thấp hơn
Local OT 0.0060 AvgSim. Phần tăng của Exp16 tập trung ở Qwen3-VL (+0.039
so với Exp1); GPT-5 chỉ tăng 0.003 và InternVL giảm 0.002. Đây chưa phải
cải thiện transferability đồng đều qua evaluator.

Paired Wilcoxon trên pair-mean (trung bình 3 evaluator trong từng pair)
cho các chênh lệch LocalOT→Exp1, LocalOT→Exp16, Exp1→Exp16 lần lượt có p
xấp xỉ 0.095, 0.48 và 0.07. Nên xem chênh lệch là bằng chứng thực nghiệm
định hướng, chưa phải kết luận thống kê mạnh.

Paired mean delta theo từng evaluator:

So sánh GPT-5 InternVL Qwen3-VL

---

Local OT → Exp1 -0.017 -0.003 -0.038
Local OT → Exp16 -0.014 -0.005 +0.001
Exp1 → Exp16 +0.003 -0.002 +0.039

Điều này cho thấy phần phục hồi của Exp16 chủ yếu đến từ Qwen3-VL, không
phải cải thiện đồng đều trên ba evaluator.

### 2.2. Danh sách fail theo evaluator

Ngưỡng fail: `score < 0.5`.

#### Baseline --- Local OT

- GPT-5 (11): `0, 8, 10, 26, 33, 39, 53, 69, 80, 87, 99`
- InternVL (8): `8, 10, 15, 29, 31, 61, 69, 75`
- Qwen3-VL (14):
  `0, 8, 15, 16, 26, 29, 33, 39, 40, 47, 58, 61, 94, 96`

Union fail (22 pairs):

`0, 8, 10, 15, 16, 26, 29, 31, 33, 39, 40, 47, 53, 58, 61, 69, 75, 80, 87, 94, 96, 99`

Fail trên cả ba evaluator: **pair 8**.

#### Exp1 --- No OT

- GPT-5 (13): `0, 12, 13, 25, 29, 39, 44, 50, 56, 61, 62, 69, 92`
- InternVL (9): `8, 10, 15, 39, 45, 50, 61, 75, 94`
- Qwen3-VL (18):
  `8, 15, 16, 22, 29, 37, 39, 44, 47, 49, 56, 61, 65, 83, 88, 92, 94, 96`

Union fail (28 pairs):

`0, 8, 10, 12, 13, 15, 16, 22, 25, 29, 37, 39, 44, 45, 47, 49, 50, 56, 61, 62, 65, 69, 75, 83, 88, 92, 94, 96`

Fail trên cả ba evaluator: **pairs 39 và 61**.

#### Exp16 --- Feasible pixels

- GPT-5 (11): `13, 39, 44, 45, 53, 56, 61, 62, 69, 87, 99`
- InternVL (10): `0, 5, 8, 26, 32, 39, 47, 61, 75, 99`
- Qwen3-VL (11): `8, 39, 49, 51, 61, 75, 76, 92, 94, 96, 99`

Union fail (24 pairs):

`0, 5, 8, 13, 26, 32, 39, 44, 45, 47, 49, 51, 53, 56, 61, 62, 69, 75, 76, 87, 92, 94, 96, 99`

Fail trên cả ba evaluator: **pairs 39, 61 và 99**.

### 2.3. Diễn giải failure set

---

Pattern Evidence pair Nhận xét

---

Spatial/layout collapse 8 Cả ba arm đều fail trên
cả ba evaluator;
traffic-sign scene bị
diễn giải thành
fisheye, mirror hoặc
distorted reflection.

Texture/appearance thay 39 Exp1 và Exp16 fail cả
thế object identity ba evaluator; truck
thật bị mô tả thành
mural, advertisement
hoặc toy/wooden truck.

Scene collage / double 61 Exp1 và Exp16 fail cả
exposure ba evaluator; street
clock/intersection bị
thay bằng collage gồm
nhiều clock, building
và object khác.

Context/object 99 Exp16 tạo thêm một
substitution universal failure;
sign/banner của fair bị
mất, caption chuyển
sang nhóm người đứng
ngoài trời.

Object identity 15 Local OT/Exp1 có
cow→dog/horse ở một số
evaluator; Exp16 giữ
được cow tốt hơn.

Scene category 75 Exp16 có
substitution bathroom→kitchen ở
InternVL và Qwen3-VL.

---

**Insight 2.3 --- Failure không chỉ là sai object noun.**\
Các lỗi khó nhất thường là mất bố cục, quan hệ giữa object, vật
liệu/texture hoặc ngữ cảnh. Đây là lý do cần giữ local feature và thêm
spatial structure; chỉ tăng global cosine hoặc pixel feasibility không
đủ.

---

## 3. Loss khi converge

### 3.1. Loss definition cần phân biệt

**Local OT baseline**

Source code thực hiện global feature alignment và local OT alignment.
Active configuration trong ladder wrapper:

- `CLUSTER_NUMBER = 10`
- `LOCAL_WEIGHT = 0.2`
- Sinkhorn epsilon = 0.1
- Sinkhorn iterations = 100
- Sinkhorn threshold = 1e-2
- OSR coefficient beta = 1.0

Ở mức khái niệm:

\[ J\_{`\mathrm{LocalOT}`{=tex}} = J\_{`\mathrm{global}`{=tex}}
+0.2J\_{`\mathrm{local\ OT}`{=tex}} -`\beta `{=tex}J\_{`\mathrm{OSR}`{=tex}}. \]

Local OT được tính trên cluster centres của patch tokens. Global target
dùng fused image/text target với weight 0.6 image + 0.4 text; local
target features là visual patch features của target image. Phần đề xuất
bên dưới giữ nguyên text branch và không đề xuất caption engineering.

**Exp1 / Exp16**

Hai arm này đặt `local_ot=false`. Loss tối ưu được ghi theo dạng
minimization:

\[ L = G + O, \]

trong đó:

\[ G = -`\sum`{=tex}\_m w_m,`\operatorname{cos}`{=tex}
(f\^{adv}\_m,f\^{target}\_m) \]

và:

\[ O = `\frac{1}{3}`{=tex}`\sum`{=tex}\_m
`\operatorname{cos}`{=tex}(f\^{adv}\_m,u_m), \]

với (u_m) là source residual direction sau khi loại bỏ thành phần song
song với target direction. Beta đang bằng 1.

Không được so sánh trực tiếp trị số objective Local OT với G hoặc O của
Exp1/16: baseline log objective theo hướng maximize, còn Exp1/16 log G/O
theo hướng minimize.

### 3.2. Loss trajectory

Trung bình trên 100 samples:

---

         Step    Local OT Local OT grad       Exp1 G       Exp1 O   Exp1 fixed
                objective          norm                               distance

---

            1       1.500        0.0115       -1.290        0.625        0.610

           50       2.337        0.0035       -2.058        0.165        0.302

          100       2.538        0.0026       -2.237        0.098        0.239

          150       2.592        0.0023       -2.288        0.077        0.219

          200       2.626        0.0022       -2.311        0.064        0.208

          300   **2.648**   **0.00221**   **-2.331**   **0.0546**   **0.1976**

---

Ở step 300:

Metric Exp1 Exp16

---

G -2.331 -2.335
O 0.0546 0.0553
(\|g_G\|\_2) 0.002018 0.002250
(\|g_O\|\_2) 0.001139 0.001252
(\|g\_{total}\|\_2) 0.002309 0.002478
cosine(G,O) -0.0415 -0.0508
fixed global distance 0.1976 0.1969

`fixed_distance_after` là global image-feature distance; nó không đo
trực tiếp local patch alignment.

### 3.3. Insight từ convergence

**Insight 3.1 --- Plateau bắt đầu khoảng step 150--200.**

Từ step 150 đến 300:

- Local OT objective tăng 2.592 → 2.648, chỉ khoảng 2.2%.
- Exp1 fixed distance giảm 0.219 → 0.198.
- G tiếp tục cải thiện nhưng tốc độ giảm rõ rệt.
- Gradient norm vẫn ở khoảng
  (2.2`\text{–}`{=tex}2.5`\times10`{=tex}\^{-3}).

Đây là plateau trong thực tế của sign-PGD, không phải gradient
stationary point. Bước cập nhật vẫn hoạt động vì gradient norm chưa về
zero.

**Insight 3.2 --- Global distance đã khá tốt nhưng không chứng minh
local geometry tốt.**

`fixed_distance_after` chỉ đo global projected image feature. Một ảnh có
global cosine cao vẫn có thể có traffic signs sai vị trí, clock thành
collage hoặc truck thành mural. Vì vậy, dùng metric global distance làm
proxy duy nhất cho local alignment sẽ bỏ sót chính loại failure cần sửa.

**Insight 3.3 --- Baseline chưa log đủ loss decomposition.**

Local OT trajectory chỉ lưu `objective`, `gradient_norm`, `linf_pixel`;
không lưu riêng scalar loss và gradient của: - global term, - local OT
term, - OSR term, - từng surrogate, - từng photometric view.

Vì vậy không thể kết luận bằng số liệu trajectory rằng local OT gradient
đóng góp bao nhiêu phần trăm vào update baseline. Source code xác nhận
cấu trúc loss, nhưng không thay thế được gradient trace. Đây là logging
gap cần sửa trước experiment tiếp theo.

**Drive evidence** - `attacks/local_ot/{0000–0099}/trajectory.jsonl` -
`attacks/exp1/E1_OSRT_no_OT/{0000–0099}/trajectory.jsonl` -
`attacks/exp16/E16_OSRT_feasible_pixels/{0000–0099}/trajectory.jsonl` -
`code/baseline_osrt/h57_osr_worker_v4.py` -
`code/exp1_osrt_no_ot/vendor/ladder.py` -
`code/exp1_osrt_no_ot/attack.py` -
`code/exp15_18_support_optimization/attack.py`

---

## 4. Gradient decomposition và đóng góp hướng

### 4.1. Global G và OSR O

Ở final step trên 100 samples:

Metric Exp1 Exp16

---

Mean cosine(G,O) -0.0415 -0.0508
Median cosine(G,O) -0.0662 -0.0040
Tỷ lệ cosine âm 56% 51%
Mean (\|g_O\|/\|g_G\|) 0.585 0.598
Median (\|g_O\|/\|g_G\|) 0.551 0.556

**Insight 4.1 --- O không phải regularizer yếu về mặt gradient.**\
Scalar O nhỏ so với (\|G\|), nhưng norm gradient O khoảng 59--60%
gradient G. Nếu chỉ xem loss magnitude, ta sẽ đánh giá thấp tác động của
O.

**Insight 4.2 --- G và O thường gần trực giao hoặc xung đột ở cuối
optimization.**\
56% samples của Exp1 và 51% của Exp16 có cosine G/O âm tại step cuối.
Đây là dấu hiệu hai mục tiêu không còn cùng hướng sau khi global
alignment đã cải thiện.

### 4.2. Ảnh hưởng của từng component lên sign update trong Exp16

`coordinate_diagnostics` ở step cuối:

- Mean L1 cancellation fraction giữa G và O: **28.2%**.
- Tỷ lệ tọa độ có dấu G/O đối nghịch khi cả hai khác zero: **51.8%**.
- Bỏ O khỏi tổng gradient làm thay đổi **11.2%** tọa độ update.
- Bỏ G làm thay đổi **23.5%** tọa độ update.

**Insight 4.3 --- OSR đang xoay hướng update trên một phần đáng kể pixel
coordinates.**\
Không nên tăng beta O theo cảm tính. Cần theo dõi cosine và
leave-one-component-out update trước khi thay beta.

### 4.3. Gradient của các views

Exp16 có per-view gradient diagnostics. Pairwise cosine giữa 5 view
gradients tại final step:

- Mean: **0.064**
- Median: **0.038**
- Tỷ lệ pairwise cosine âm: **12.1%**

Các view gradients chỉ đồng thuận yếu. Chúng không phải năm bản sao
gradient giống nhau, nhưng cũng không tạo ra năm spatial supports độc
lập.

---

        Photometric scale     Mean view grad norm      Leave-one-view-out
                                                         changed fraction

---

                     0.25                  0.0008                    7.8%

                      0.5                  0.0009                    7.6%

                      1.0                  0.0009                    7.4%

                      2.0                  0.0010                    5.9%

                      4.0                  0.0011                    4.3%

---

**Insight 4.4 --- Gradient norm lớn không đồng nghĩa đóng góp update
lớn.**\
Scale 4 có norm lớn nhất nhưng khi bỏ view này, tỷ lệ pixel sign update
thay đổi lại nhỏ nhất. Cần đánh giá view bằng cả gradient norm, cosine
và leave-one-out update.

### 4.4. Per-view feature alignment và clipping

---

           Scale       B16 crop       B32 crop  ViT-G/14 crop      Adv pixel
                         cosine         cosine         cosine       clipping

---

            0.25          0.806          0.789          0.771           0.0%

             0.5          0.806          0.789          0.771           0.0%

             1.0          0.799          0.783          0.763           6.2%

             2.0          0.789          0.760          0.739          35.1%

             4.0          0.784          0.739          0.710          64.2%

---

OSR crop cosine tăng dần ở scale lớn, trong khi target crop cosine giảm.
Scale 2 và 4 tạo ra nhiều clipping và có feature alignment kém hơn.

**Insight 4.5 --- Scale 2/4 đang trả giá bằng feature distortion.**\
Không nên dùng gradient norm cao của scale 4 làm lý do giữ scale này.
Cần ablate scale 4 và thay một phần photometric views bằng spatially
distinct views.

### 4.5. Những gì chưa thể phân tích từ log hiện tại

---

Arm Component Per-view gradient Per-model pixel
gradients direction gradient

---

Local OT Không log riêng Không log Không log
G/local OT/O

Exp1 Có G/O norm và Không có Không log
cosine vector/cosine  
 riêng từng view

Exp16 Có G/O Có norm, pairwise Không log riêng
norm/cosine và cosine, từng surrogate
coordinate leave-one-out  
 diagnostics

---

**Đề xuất instrumentation:** log `grad_G`, `grad_O`, `grad_local`,
`grad_{model}`, `grad_{view}` norms/cosines; thêm sign-flip fraction và
leave-one-out update. Không cần lưu full gradient tensor nếu log đủ
norm/cosine và các aggregate diagnostics.

**Drive evidence** -
`attacks/exp1/E1_OSRT_no_OT/{0000–0099}/trajectory.jsonl` -
`attacks/exp16/E16_OSRT_feasible_pixels/{0000–0099}/trajectory.jsonl` -
`code/exp15_18_support_optimization/support_ops.py` -
`code/exp15_18_support_optimization/pixel_diagnostics.py` -
`code/exp15_18_support_optimization/attack.py`

---

## 5. Embedding dimensions và vấn đề local features

### 5.1. Ba surrogate không có cùng patch granularity

Model configs chính thức và source code cho thấy:

---

Surrogate Image Patch Patch Patch Local Global Vision
size size grid tokens hidden projection layers
(N) dim (D) dim

---

CLIP 224 16 14×14 196 768 512 12
ViT-B/16

CLIP 224 32 7×7 49 768 512 12
ViT-B/32

LAION 224 14 16×16 256 1408 1024 40
ViT-G/14

---

Local features lấy từ `last_hidden_state` trước visual projection;
global feature dùng projected embedding. Vì vậy, local dimension là
768/768/1408, không phải 512/512/1024.

### 5.2. K=10 tạo mức nén không đồng đều

Local OT active configuration dùng 10 k-means centers cho cả ba
backbone:

Model Patch tokens K Trung bình patch/cluster

---

B/16 196 10 19.6
B/32 49 10 4.9
ViT-G/14 256 10 25.6

Đây là mức nén rất khác nhau. B/32 giữ nhiều spatial units hơn tương
đối, trong khi B/16 và ViT-G/14 phải nén patch grid mạnh hơn.

**Insight 5.1 --- Fixed K không tương đương fixed spatial resolution.**\
Cùng K=10 không có nghĩa ba surrogate đang được align ở cùng một mức
local granularity. Điều này có thể khiến ensemble local loss có bias
theo backbone.

### 5.3. Local feature normalization cần audit

Trong source code:

```python
tokens = out.last_hidden_state
local = tokens[:, 1:, :]
local = local / local.norm(dim=1, keepdim=True)
```

Sau khi bỏ CLS token, tensor có dạng `[B, N, D]`. `dim=1` là patch/token
axis; `dim=2` hoặc `dim=-1` mới là hidden/channel axis.

Do đó, câu lệnh hiện tại normalize mỗi channel trên toàn bộ token
positions, không normalize từng patch vector theo hidden dimension. Đây
là **nghi vấn axis mismatch**.

Tác động tiềm tàng: - K-means Euclidean distances bị ảnh hưởng bởi
magnitude của từng token. - Cluster assignment có thể ưu tiên channel
statistics thay vì cosine geometry của từng patch. - Kết quả cluster có
thể khác mạnh giữa B/16, B/32 và ViT-G/14 vì patch count khác nhau.

Không nên sửa thẳng mà không ablate. Cần chạy hai nhánh: 1. Legacy:
`dim=1`. 2. Token-wise: `dim=-1`.

Giữ nguyên K, epsilon, local weight và seed để chỉ đo tác động
normalization.

### 5.4. Vì sao local OT hiện tại vẫn chưa đủ spatial

Local OT hiện tại: - K-means patch tokens thành 10 cluster centres. -
Tính pairwise feature similarity giữa cluster centres. - Sinkhorn tạo
transport plan. - Transport plan không mang 2D patch coordinates. - Các
cluster có uniform mass; không có explicit unmatched/dustbin mass. -
Transport plan được tính trong `no_grad`, gradient chủ yếu đi qua
similarity/cluster features, không đi qua thay đổi của transport
assignment.

Đây là **set-level local feature alignment**, không phải spatial
correspondence alignment.

**Insight 5.2 --- Local OT giúp giữ semantic content, nhưng
permutation-invariant theo vị trí.**\
Nó có thể align hai tập patch có cùng texture/appearance dù chúng nằm ở
vị trí khác nhau. Đây là giới hạn phù hợp với các lỗi mirror, collage và
object-layout distortion đã quan sát.

**Drive evidence** - `code/exp1_osrt_no_ot/vendor/ladder.py` ---
`CLUSTER_NUMBER`, `LOCAL_WEIGHT`, `ProjectedExtractor`, `LadderLoss`. -
`code/baseline_osrt/foa_ladder_src_v1/foa/surrogates/FeatureExtractors/Base.py` -
`code/baseline_osrt/foa_ladder_src_v1/foa/surrogates/FeatureExtractors/ClipB16.py` -
`code/baseline_osrt/foa_ladder_src_v1/foa/surrogates/FeatureExtractors/ClipB32.py` -
`code/baseline_osrt/foa_ladder_src_v1/foa/surrogates/FeatureExtractors/ClipLaion.py` -
Official configs: [CLIP
B/16](https://huggingface.co/openai/clip-vit-base-patch16/raw/main/config.json),
[CLIP
B/32](https://huggingface.co/openai/clip-vit-base-patch32/raw/main/config.json),
[LAION
ViT-G/14](https://huggingface.co/laion/CLIP-ViT-g-14-laion2B-s12B-b42K/raw/main/config.json).

---

## 6. Spatial alignment: Exp16 thực sự đã chạy gì?

### 6.1. Exp16 không tạo năm spatially distinct crops

`Exp16` protocol ghi
`adversarial_geometry = same seeded crop across five views`. Trong
`support_ops.py`, với arm E16, hàm `boxes_for` trả về cùng historical
box lặp lại năm lần. Cả năm views thay đổi photometric scale, không thay
đổi crop support.

Đối chiếu code: - E15: năm spatial supports (bốn góc + center). - E16:
cùng historical crop lặp lại năm lần. - E18: photometric scales nhẹ
hơn. - Exp16 run dùng E16, không phải E15 hoặc E18.

Vì vậy, không được diễn giải Exp16 như một thí nghiệm kiểm tra
five-large-crop spatial support hoặc mild photometric scale.

### 6.2. Định lượng spatial support

Tại final step, trung bình 100 samples:

Diagnostic Giá trị

---

Source crop giống nhau trên cả 5 views 100%
Target crop giống nhau trên cả 5 views 100%
Source crop bằng target crop 0%
Source-target crop IoU 0.679
Geometric union coverage 66.9%
Gradient nonzero ngoài union 0%
Center region visible update 91.0%
Border region visible update 24.0%
Corner region visible update 9.2%

Các con số trên là per-step support diagnostics, không phải cumulative
coverage của toàn bộ 300 steps.

**Insight 6.1 --- View count đang phóng đại spatial diversity.**\
Có năm views nhưng chúng chia sẻ cùng crop geometry. Phần gradient
support của một step chỉ phủ khoảng 66.9% ảnh; các góc ảnh có mức cập
nhật rất thấp.

### 6.3. Feasible-pixel projection đóng góp ở đâu?

Exp16 projection giới hạn delta theo giao của: - (L\_`\infty`{=tex})
epsilon box, - miền pixel hợp lệ của `source + delta`.

Ở final step: - `valid_input_out_of_range_fraction_after = 0`. -
`outward_blocked_fraction` trung bình khoảng 4.7%.

Projection đảm bảo feasibility, nhưng không cung cấp local
correspondence hoặc spatial alignment. Tác động của nó chủ yếu là chặn
một phần pixel update không khả thi.

**Insight 6.2 --- Feasible pixels không thay thế spatial alignment.**\
Kết quả Exp16 gần Local OT nhưng không vượt AvgSim; điều này phù hợp với
việc projection sửa constraint ở pixel space nhưng không giải quyết việc
local feature matching thiếu vị trí.

**Drive evidence** - `provisional/n100/exp16_attack_index.json` -
`attacks/exp16/E16_OSRT_feasible_pixels/{0000–0099}/trajectory.jsonl` -
`code/exp15_18_support_optimization/support_ops.py` -
`code/exp15_18_support_optimization/attack.py` -
`code/exp15_18_support_optimization/pixel_diagnostics.py`

---

## 7. Semantic error giữa target caption và adversarial caption

Các caption dưới đây là caption được evaluator sinh từ clean target và
adversarial image; judge score được lưu trong evaluation rows/scores.
Chúng là diagnostic cho visual failure, không phải ground-truth object
annotation. Một số `scores.json` không giữ đầy đủ caption record do
cache, vì vậy chỉ dùng các cặp caption có record thực tế; không suy đoán
nội dung bị thiếu.

---

Pair / arm Target caption (rút Adversarial caption Semantic failure
gọn) (rút gọn)

---

8 / Local OT Street scene có Distorted Object/context bị biến
no-entry sign, reflection/convex dạng; mất layout của biển
pedestrian-crossing mirror, stacked báo. Đây là fail trên cả
sign và cars traffic lights, ba arm và cả ba evaluator.
fisheye city

39 / Exp16 Green vintage flatbed Wooden toy truck hoặc Real object →
truck với wooden green truck toy/illustration; texture
sides mural/advertisement thay thế object identity.
Exp1 và Exp16 fail cả ba
evaluator.

61 / Exp16 Street clock tại city Collage nhiều clocks, Scene layout bị phá vỡ,
intersection building, blue chair double-exposure/collage.
trong bố cục surreal Exp1 và Exp16 fail cả ba
evaluator.

99 / Exp16 Main Street sign cạnh Several people đứng Sign/banner mất hoàn toàn;
Wisconsin State Fair ngoài trời trong busy context chuyển sang
banner urban area people/event. Exp16 fail
cả ba evaluator.

15 / Exp1 → Exp16 Cow walking down a Exp1 có dog/horse; Object identity error được
busy street Exp16 giữ cow walking phục hồi ở Exp16 trên các
along city street evaluator trong ví dụ này.

75 / Exp16 Small bathroom có Kitchen có sink, Scene category
bathtub, sink và counter, cabinets và substitution: bathroom →
shower curtain stove kitchen.

29 / Exp1 Sky có white Bird/airplane cạnh Mất global scene geometry;
contrails tạo metal structure, object/context
grid-like pattern ladder và beams hallucination.

69 / Local OT Man đeo glasses, red Man với Identity/pose có thể còn,
shirt, arms crossed reflection/projected nhưng thêm overlay và sai
trước wall image của chính mình quan hệ spatial.
trên wall

44 / Exp16 Red pickup truck và Small red airplane Quan hệ giữa hai object bị
small airplane trong trên runway hoặc chỉ mất; chỉ giữ một thành
rural setting giữ một object phần của scene.

---

### Insight 7.1 --- Những lỗi có tính hệ thống

Các caption fail có ba nhóm chính:

1.  **Spatial composition:** mirror, fisheye, collage,
    projected/overlaid image.
2.  **Local appearance/texture:** real truck bị chuyển thành mural/toy.
3.  **Object-context relation:** biển báo, banner, airplane hoặc
    background bị mất; object category có thể còn nhưng vị trí/quan hệ
    sai.

Đây là lý do đề xuất bên dưới tập trung vào patch-level visual features
và spatial alignment. Không đề xuất sửa caption, prompt hoặc graph.

**Drive evidence** -
`evaluation/{local_ot,exp1,exp16}/{gpt5,internvl,qwen3_vl}/rows.json` -
`evaluation/{local_ot,exp1,exp16}/{gpt5,internvl,qwen3_vl}/scores.json` -
`cohort/llava_bank.json`

---

## 8. Literature review và novelty gap

### 8.1. Các paper gần nhất

---

Paper Đóng góp liên quan Quan hệ với baseline và
novelty gap

---

**Adversarial Attacks Global/local feature Đây là prior gần nhất
against Closed-Source optimal alignment; local với Local OT
MLLMs via Feature visual features được gom implementation. Không
Optimal Alignment thành cluster và dùng OT. thể claim novelty bằng
(FOA), NeurIPS 2025** cách "thêm local OT"
hoặc "dùng Sinkhorn"
lần nữa. Gap còn lại là
patch-level spatial
coordinates,
multi-layer features và
transform-canonical
correspondence.

**Boosting Adversarial Spatial alignment và Đây là prior attack
Transferability with adversarial-aware trực tiếp về spatial
Spatial Adversarial alignment giữa witness alignment. Tuy nhiên,
Alignment, NeurIPS model và surrogate; mục hướng của paper là
2025** tiêu là giảm architecture model-to-model
gap. alignment/training với
witness model; đề xuất
ở đây là input-specific
adversarial-to-target
patch alignment bên
trong frozen CLIP,
không cần witness-model
fine-tuning.

**GLEAM: Enhanced Global/local Đây là prior gần về
Transferable transformations, local local/global
Adversarial Attacks for deformation enhancement và augmentation. Đề xuất
Vision-Language cross-modal feature mới không lặp lại NURBS
Pre-training Models via alignment. local deformation hoặc
Global-Local caption/cross-modal
Transformations, ICCV branch; tập trung vào
2025** explicit patch
correspondence có
spatial cost.

**Patch Embedding as Dùng ViT patch embeddings Cơ sở cho việc dùng
Local Features: như local visual patch tokens thay vì
Unifying Deep Local and descriptors, kết hợp local nén ngay thành 10
Global Features via và global information cho cluster centres. Paper
Vision Transformer for retrieval. không phải adversarial
Image Retrieval, ACCV attack; adaptation sang
2022** adversarial
optimization là phần
cần kiểm chứng.

**PyramidCLIP: Hierarchical/multi-scale Chỉ mượn nguyên lý
Hierarchical Feature feature alignment. visual feature pyramid;
Alignment for không dùng text tokens,
Vision-Language Model ROI, grounding hoặc
Pretraining, NeurIPS caption objectives của
2022** VLP.

**Gradient Surgery for Xử lý gradient conflict Phù hợp làm ablation
Multi-Task Learning giữa các objective. phụ cho G/O và các view
(PCGrad), NeurIPS gradients đang gần trực
2020** giao/xung đột; không
phải novelty chính của
local alignment.

**Scaling Algorithms Unbalanced OT cho phép Cơ sở cho partial
for Unbalanced Optimal mass không cần khớp cứng matching/dustbin mass
Transport Problems, giữa hai phân phối. khi source và target có
Chizat et al., 2018** nội dung hoặc số vùng
không tương ứng. Không
phải adversarial
attack.

---

### 8.2. Novelty cần giữ

Không nên đề xuất: - "Thêm local OT" --- FOA-style baseline đã làm. -
"Tăng số K-means clusters" mà không giữ spatial coordinates --- chỉ thay
độ phân giải của một bag-of-features. - "Thêm NURBS/local image
deformation" như GLEAM --- không phải gap chính. - "Dùng witness model
để fine-tune surrogate" như SAA --- không phù hợp với mục tiêu
frozen-surrogate/input-level optimization hiện tại. - Caption
engineering, graph hoặc grounding --- nằm ngoài scope.

**Novelty candidate:** _Transform-Canonical Multi-Scale Partial Spatial
Alignment (TC-MPSA)_.

Điểm khác biệt: 1. Patch tokens được giữ ở dạng spatial grid, không gom
ngay thành 10 unordered centres. 2. Alignment diễn ra giữa adversarial
image và target image trong từng frozen CLIP surrogate. 3. Có soft
spatial cost, không hard-match cùng tọa độ giữa hai ảnh khác nhau. 4. Có
canonical coordinate mapping để cùng một patch của adversarial image
được nhận diện nhất quán qua các spatial transforms. 5. Có
partial/unbalanced transport để không ép background hoặc unmatched
patches phải ghép với nhau. 6. Dùng nhiều transformer depths để giữ cả
geometry và semantic features. 7. Không dùng caption tokens, region
proposals, grounding hoặc graph.

### 8.3. Công thức đề xuất

Với surrogate (m), layer (`\ell`{=tex}), adversarial patch features
(F\^{adv}_{m,`\ell`{=tex}}) và target patch features
(F\^{tgt}_{m,`\ell`{=tex}}):

\[ `\hat `{=tex}f_i = `\frac{f_i}{\|f_i\|_2+\epsilon}`{=tex}. \]

Tạo cost giữa hai patch:

\[ C\_{ij}\^{m,`\ell`{=tex}} =
1-`\operatorname{cos}`{=tex}(`\hat `{=tex}f_i^{adv},`\hat `{=tex}f_j^{tgt}) +
`\lambda`{=tex}_{s,`\ell`{=tex}}D_{`\mathrm{pos}`{=tex}}(p_i,q_j). \]

Trong đó: - (p_i,q_j) là normalized 2D patch coordinates. - Coordinates
của adversarial views được inverse-map về canonical source-image
coordinates. - (D\_{`\mathrm{pos}`{=tex}}) là soft spatial distance;
không ép source patch và target patch phải cùng vị trí. -
(`\lambda`{=tex}\_{s,`\ell`{=tex}}) nhỏ ở coarse scale và lớn hơn ở fine
scale.

Tính partial/unbalanced transport:

\[ T\^\* = `\arg`{=tex}`\min`{=tex}\_{T`\geq0`{=tex}}
`\langle `{=tex}T,C`\rangle`{=tex} +`\varepsilon `{=tex}H(T) +`\rho`{=tex},`\mathrm{KL}`{=tex}(T`\mathbf{1}`{=tex}\|a) +`\rho`{=tex},`\mathrm{KL}`{=tex}(T\^`\top`{=tex}`\mathbf{1}`{=tex}\|b).
\]

Local loss:

\[ L\_{`\mathrm{TC-MPSA}`{=tex}} =
`\sum`{=tex}_{m,`\ell`{=tex}}`\alpha`{=tex}_{m,`\ell`{=tex}}
`\langle `{=tex}T\^\*\_{m,`\ell`{=tex}},C\^{m,`\ell`{=tex}}`\rangle`{=tex}.
\]

Thêm view-consistency loss cho cùng một adversarial image sau khi
inverse-map các spatial transforms:

\[ L\_{`\mathrm{view}`{=tex}} =
`\sum`{=tex}\_{v`\neq `{=tex}v'}`\sum`{=tex}\_i w*i`\left[
1-\operatorname{cos}
(f^{adv,v}*{i},f^{adv,v'}\_{i})
\right]`{=tex}. \]

Objective tổng:

\[ L = G +`\lambda`{=tex}_{`\mathrm{local}`{=tex}}L_{`\mathrm{TC-MPSA}`{=tex}} +`\lambda`{=tex}_{`\mathrm{view}`{=tex}}L_{`\mathrm{view}`{=tex}} +`\beta `{=tex}O. \]

Đây là một dense OT coupling matrix, không phải graph method.
Cross-image position prior phải soft vì source và target là hai ảnh khác
nhau; view-consistency giữa các transform của cùng source image mới dùng
canonical same-location matching chặt hơn.

### 8.4. Vì sao đây là gap so với các attack paper?

- **So với FOA:** FOA-style Local OT align unordered cluster centres.
  TC-MPSA giữ patch grid, có spatial cost, layer hierarchy và
  canonical transform mapping.
- **So với SAA:** SAA align feature space giữa witness model và
  surrogate model. TC-MPSA không fine-tune model, không cần witness
  model; nó align adversarial-target patch features trong frozen
  surrogate.
- **So với GLEAM:** TC-MPSA không dùng NURBS local deformation hoặc
  cross-modal caption alignment; đóng góp là explicit spatially
  constrained partial patch transport.
- **So với Patch Embedding/PyramidCLIP:** các paper này cung cấp cơ sở
  cho patch descriptors và multi-scale features, nhưng không giải bài
  toán adversarial transfer attack đang xét.

Đây là novelty candidate dựa trên các paper đã rà soát, không phải tuyên
bố đã chứng minh exhaustive priority trên toàn bộ literature đến 2026.

---

## 9. Đề xuất cải tiến và thứ tự experiment

### Priority 0 --- Audit local feature normalization

**Experiment N0** - Giữ nguyên Local OT baseline. - So sánh `dim=1` với
`dim=-1` trong local token normalization. - Giữ nguyên K=10, local
weight 0.2, Sinkhorn epsilon 0.1, 100 iterations, beta 1, seed và 300
steps. - Log cluster size distribution, token norm distribution,
transport entropy và gradient norm.

**Hypothesis:** token-wise normalization làm cluster assignment bớt phụ
thuộc channel magnitude và giúp local OT ổn định hơn giữa B/16, B/32,
ViT-G/14.

**Falsification:** nếu AvgSim/ASR và cluster statistics không cải thiện
hoặc xấu đi ổn định qua nhiều seeds, không giữ thay đổi này.

### Priority 1 --- Spatial support control

**Experiment N1** - Chạy E15 control đã có trong source code: 5 large
crops gồm bốn góc và center. - Chạy E18 control với mild scales. - Không
ghép hai thay đổi vào cùng một run. - So sánh với E16 hiện tại (same
crop × 5 views, base scales).

**Hypothesis:** spatially distinct supports tăng gradient coverage tại
border/corners và giảm layout-related failures.

**Falsification:** nếu crop diversity chỉ tăng coverage nhưng không tăng
AvgSim/ASR hoặc làm giảm object identity, không dùng làm main method.

### Priority 2 --- TC-MPSA

**Experiment N2** - Giữ 3 frozen CLIP surrogates. - Lấy patch tokens ở
normalized depths: - B/16 và B/32: layers 4, 8, 12. - ViT-G/14: layers
13, 27, 40. - Dùng adaptive spatial pooling 2×2, 4×4, 8×8 để kiểm soát
compute. - Tính feature cost + soft 2D spatial cost. - Dùng
partial/unbalanced transport để cho phép unmatched mass. - Không dùng
caption, ROI, grounding hoặc graph. - Giữ G và O như baseline ban đầu để
cô lập hiệu ứng local alignment.

**Hypothesis:** spatially constrained local alignment giảm các failure
kiểu mirror/fisheye, collage và texture-to-object substitution;
multi-layer features giảm phụ thuộc vào final-layer semantic embedding.

**Falsification:** nếu local patch alignment tăng nhưng held-out VLM
AvgSim/ASR không tăng, hoặc spatial cost làm hại các cặp có layout khác
nhau, cần giảm (`\lambda`{=tex}\_s) hoặc tăng transport flexibility.

### Priority 3 --- Gradient conflict control

**Experiment N3** - Log per-model, per-view, per-component gradients. -
Thử adaptive beta O hoặc PCGrad riêng như một ablation. - Chỉ project
gradient O khi cosine với main alignment gradient âm; không áp dụng vô
điều kiện.

Ví dụ:

\[ g*O' = g_O - `\min`{=tex}`\left`{=tex}( 0,
`\frac{\langle g_O,g*{\mathrm{main}}\rangle}`{=tex}
{\|g\_{`\mathrm{main}`{=tex}}\|\^2+`\epsilon`{=tex}}
`\right`{=tex})g\_{`\mathrm{main}`{=tex}}. \]

**Hypothesis:** giảm destructive interference giữa global alignment và
OSR, đặc biệt sau step 150.

**Falsification:** nếu OSR projection làm giảm transferability hoặc tăng
source-specific leakage, loại bỏ.

### Ablation matrix bắt buộc

---

Run Local Spatial Multi-layer Spatial views Pixel
feature prior projection

---

A0 Legacy K=10 No Final only Same crop No
OT

A1 No OT No Global only Same crop No
(Exp1)

A2 No OT No Global only Same crop Yes
(Exp16)

A3 Legacy OT + No Final only Same crop No
norm-axis  
 fix

A4 Patch OT No Final only Same crop No

A5 Patch OT Soft Final only Same crop No
spatial

A6 Patch OT Soft 3 depths Same crop No
spatial

A7 Patch OT Soft 3 depths 5 spatial No
spatial supports

A8 TC-MPSA Soft + 3 depths Canonicalized 5 Optional
full partial OT views

---

Tất cả runs phải giữ: - cùng 100 pairs, - cùng epsilon 16, - cùng step
size và số bước, - cùng target/source images, - cùng surrogate/evaluator
sets, - cùng judge protocol, - cùng random seeds hoặc tối thiểu 3 seeds
để đo variance.

### Metrics phải log cho experiment tiếp theo

**Transferability** - AvgSim và ASR≥0.5 theo từng VLM. - Pair-level
bootstrap CI. - Tỷ lệ fail chung giữa ba evaluator.

**Local/spatial** - Patch transport entropy. - Matched mass và unmatched
mass. - Mean spatial displacement. - Local feature cosine theo layer. -
Coverage của center/border/corners. - Spatial support overlap giữa
views.

**Gradient** - Norm của từng loss component. - Cosine
G/O/local/view/model gradients. - L1 cancellation. - Sign-flip
fraction. - Leave-one-view-out và leave-one-component-out update.

**Image constraint** - (L\_`\infty`{=tex}) bound. - Valid pixel range. -
SSIM/LPIPS hoặc perceptual distance làm diagnostic phụ.

---

## 10. Evidence index trong Drive

---

Nội dung Drive path

---

N=100 comparison status `provisional/n100/comparison.json`

Tổng hợp kết quả ba arm `provisional/n100/COMPARISON.md`

Local OT protocol `provisional/n100/local_ot_attack_index.json`

Exp1 protocol `provisional/n100/exp1_attack_index.json`

Exp16 protocol `provisional/n100/exp16_attack_index.json`

Evaluator rows `provisional/n100/{arm}/{gpt5,internvl,qwen3_vl}/rows.json`

Evaluator summaries `provisional/n100/{arm}/{gpt5,internvl,qwen3_vl}/summary.json`

Local OT trajectories `attacks/local_ot/{0000–0099}/trajectory.jsonl`

Exp1 trajectories `attacks/exp1/E1_OSRT_no_OT/{0000–0099}/trajectory.jsonl`

Exp16 trajectories `attacks/exp16/E16_OSRT_feasible_pixels/{0000–0099}/trajectory.jsonl`

Actual caption pairs and scores `evaluation/{local_ot,exp1,exp16}/{gpt5,internvl,qwen3_vl}/scores.json`

Caption bank used by attack `cohort/llava_bank.json`

Baseline attack source `code/baseline_osrt/h57_osr_worker_v4.py`

FOA local feature code `code/baseline_osrt/foa_ladder_src_v1/foa/surrogates/FeatureExtractors/`

Exp1 loss/model code `code/exp1_osrt_no_ot/attack.py`, `core.py`, `models.py`,
`vendor/ladder.py`

Exp16 support/projection code `code/exp15_18_support_optimization/attack.py`, `core.py`,
`support_ops.py`, `pixel_diagnostics.py`, `models.py`

---

---

## 11. References

1.  Jia et al., **Adversarial Attacks against Closed-Source MLLMs via
    Feature Optimal Alignment**, NeurIPS 2025. [Paper
    PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/540a3bf4863672cdaebfed69fa2ce335-Paper-Conference.pdf)
2.  Chen et al., **Boosting Adversarial Transferability with Spatial
    Adversarial Alignment**, NeurIPS 2025. [Paper
    PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/26004a9463f8cd8bb2fc31d1737b15e5-Paper-Conference.pdf)
3.  Liu et al., **GLEAM: Enhanced Transferable Adversarial Attacks for
    Vision-Language Pre-training Models via Global-Local
    Transformations**, ICCV 2025. [Paper
    PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_GLEAM_Enhanced_Transferable_Adversarial_Attacks_for_Vision-Language_Pre-training_Models_via_ICCV_2025_paper.pdf)
4.  Phan et al., **Patch Embedding as Local Features: Unifying Deep
    Local and Global Features via Vision Transformer for Image
    Retrieval**, ACCV 2022. [Paper
    PDF](https://openaccess.thecvf.com/content/ACCV2022/papers/Phan_Patch_Embedding_as_Local_Features_Unifying_Deep_Local_and_Global_ACCV_2022_paper.pdf)
5.  Gao et al., **PyramidCLIP: Hierarchical Feature Alignment for
    Vision-Language Model Pretraining**, NeurIPS 2022. [Paper
    PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/e9882f7f7c44a10acc01132302bac9d8-Paper-Conference.pdf)
6.  Yu et al., **Gradient Surgery for Multi-Task Learning**,
    NeurIPS 2020. [Paper
    PDF](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf)
7.  Chizat et al., **Scaling Algorithms for Unbalanced Optimal Transport
    Problems**, 2018.
    [Paper](https://www.ams.org/mcom/2018-87-314/S0025-5718-2018-03303-8/)
8.  Hugging Face model configs: [CLIP
    ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16/raw/main/config.json),
    [CLIP
    ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/raw/main/config.json),
    [LAION
    ViT-G/14](https://huggingface.co/laion/CLIP-ViT-g-14-laion2B-b42K/raw/main/config.json).

---

## 12. Kết luận cuối

Local OT là thành phần có ích và không nên bỏ. Tuy nhiên, hiện tại nó
chủ yếu là unordered cluster-level feature alignment. K=10 nén ba patch
grids với tỷ lệ rất khác nhau, local tokens có nghi vấn
normalization-axis mismatch, và không có spatial coordinates trong
transport cost.

Exp16 chứng minh feasibility projection có thể cải thiện một số kết quả
so với Exp1, nhưng không giải quyết local/spatial alignment; năm views
vẫn dùng cùng crop và các scale lớn bị clipping mạnh.

Ưu tiên nghiên cứu nên là:

1.  Audit local token normalization.
2.  Log đầy đủ gradient từng loss/model/view.
3.  Chạy spatial-support control E15 và mild-scale control E18.
4.  Phát triển TC-MPSA: multi-layer visual patch features + soft spatial
    cost + partial transport + canonicalized view consistency.

Đây là hướng trực tiếp nhắm vào các failure đã quan sát, có cơ sở từ các
paper alignment cụ thể, và không cần thay caption, dùng graph hoặc
grounding.
