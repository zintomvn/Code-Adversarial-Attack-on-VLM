# ERT-Attack — Ví dụ tính toán từng bước (v1)

## 1. Bài toán minh họa

Xét FOA pair `0004` trong Exp32: ảnh nguồn là con vẹt, ảnh đích là con mèo ngồi trên ghế cạnh bàn.

![Ví dụ ERT so với local OT](ert_method_example.png)

Ảnh, caption và điểm judge trong hình là artifact thực của Exp32. Trong ví dụ toán học dưới đây, các vector 2 chiều, bốn patch và ma trận grounding được giả lập để minh họa chính xác các phép tính. Các số embedding minh họa không phải feature CLIP đã trích xuất từ ảnh thực. Các giá trị làm tròn ở bốn chữ số thập phân.

## 2. Global alignment: fusion ảnh–text

Giả sử feature ảnh đích và feature caption đích đã chuẩn hóa:

$$i=(1,0),\qquad h=(0.6,0.8).$$

Với trọng số ảnh $\lambda_f=0.6$, ERT tạo fused target:

$$t=\operatorname{normalize}(0.6i+0.4h)=\operatorname{normalize}(0.84,0.32)=(0.9345,0.3560).$$

Ví dụ đơn giản này biểu diễn một target view. Trong phương pháp thực tế, ERT tính fusion trên 10 target crops rồi lấy trung bình và chuẩn hóa để tạo hướng target dùng chung. Global branch cũng sử dụng orthogonal source repulsion. Chi tiết xem [novelty_analysis_method_v1.md](novelty_analysis_method_v1.md).

## 3. Entity grounding

Caption target từ bank LLaVA độc lập:

> A cat sitting on a chair in front of a table.

Ba entity: Cat, Chair và Table. Hai cạnh nối Cat–Chair và Chair–Table. Nhãn quan hệ được lưu trong graph, trong khi implementation ERT dùng endpoint của các cạnh để xây adjacency.

```mermaid
graph LR
    C[Cat] ---|sitting on| H[Chair]
    H ---|in front of| T[Table]
```

Giả sử target có lưới $2\times2$ patch. Tọa độ $(y,x)$ được chuẩn hóa theo ảnh đầy đủ.

| Patch | Nội dung minh họa | Vị trí $(y,x)$ | Visual token $H_i$ |
|---|---|---|---|
| P1 | Background | (0.25, 0.25) | (0, −1) |
| P2 | Chair | (0.25, 0.75) | (0, 1) |
| P3 | Table | (0.75, 0.25) | (−1, 0) |
| P4 | Cat | (0.75, 0.75) | (1, 0) |

ERT tính score của mỗi dense target descriptor $d_i$ với text feature của entity $h_e$, trừ background similarity:

$$\gamma_{ie}=d_i^\top h_e-d_i^\top h_{bg}.$$

Một ma trận score minh họa có dạng:

| Patch | Cat | Chair | Table |
|---|---:|---:|---:|
| P1 | −1 | −1 | −1 |
| P2 | 0 | 1 | 0 |
| P3 | 0 | 0 | 1 |
| P4 | 1 | 0 | 0 |

Chuẩn hóa z-score theo từng cột và softmax theo patch với $\tau_h=0.5$:

$$w_{ie}=\operatorname{softmax}_i\left(\frac{\operatorname{zscore}_i(\gamma_{ie})}{0.5}\right).$$

Ví dụ Cat có score $(-1,0,0,1)$, mean bằng 0 và population standard deviation bằng $\sqrt{0.5}$. Vì thế logit sau chia temperature xấp xỉ $(-2.8284,0,0,2.8284)$. Sau softmax:

| Patch | Cat | Chair | Table |
|---|---:|---:|---:|
| P1 | 0.0031 | 0.0031 | 0.0031 |
| P2 | 0.0527 | **0.8915** | 0.0527 |
| P3 | 0.0527 | 0.0527 | **0.8915** |
| P4 | **0.8915** | 0.0527 | 0.0527 |

Mỗi cột có tổng bằng 1 trước khi làm tròn. Entity Cat được grounding chủ yếu từ P4.

## 4. Xây dựng entity prototype và vị trí

Global centering vector $\mu$ là trung bình của mean patch tokens của source và target. Giả sử $\mu=(0,0)$ trong ví dụ.

Với Cat:

$$z_C=\operatorname{normalize}\left(\sum_iw_{iC}H_i-\mu\right).$$

Thay số:

$$\begin{aligned}
z_C&=\operatorname{normalize}\big(0.0031(0,-1)\\
&\quad+0.0527(0,1)+0.0527(-1,0)+0.8915(1,0)\big)\\
&=\operatorname{normalize}(0.8388,0.0496)\\
&\approx(0.9983,0.0590).
\end{aligned}$$

Vị trí entity được lấy qua weighted average của tọa độ target patches:

$$q_e=\sum_iw_{ie}p_i^t.$$

Kết quả cho ba entity:

| Entity | Target prototype $z_e$ | Vị trí $q_e$ |
|---|---|---|
| Cat | (0.9983, 0.0590) | (0.7221, 0.7221) |
| Chair | (0, 1) | (0.3027, 0.7221) |
| Table | (−0.9983, 0.0590) | (0.7221, 0.3027) |

Bốn scene prototypes lấy từ bốn quadrant của target. Trong ví dụ lưới 2×2, mỗi quadrant chỉ có một patch, nên scene prototypes tương ứng với bốn visual tokens trong bảng ở mục 3.

Mỗi entity lưu visual prototype và vị trí tương đối trong ảnh đích. Hai thông tin này phục vụ feature matching và relation-aware matching.

## 5. Feature-only optimal transport

### 5.1. Target node mass

ERT dành 60% tổng mass cho entity và 40% cho scene. Ba entity chia đều 0.6 và bốn scene chia đều 0.4.

| Target node | Mass $b_k$ |
|---|---:|
| Cat | 0.20 |
| Chair | 0.20 |
| Table | 0.20 |
| Scene 1 | 0.10 |
| Scene 2 | 0.10 |
| Scene 3 | 0.10 |
| Scene 4 | 0.10 |
| Tổng | 1.00 |

### 5.2. Feature cost

Giả sử adversarial patches đã centered và normalized có feature:

| Patch | $a_i$ |
|---|---|
| P1 | (0.9487, 0.3162) |
| P2 | (0.1961, 0.9806) |
| P3 | (−0.9806, 0.1961) |
| P4 | (0.3162, −0.9487) |

Chi phí feature giữa P1 và Cat:

$$D_{1C}=1-a_1^\top z_C=1-(0.9487\times0.9983+0.3162\times0.0590)\approx0.0343.$$

Một cost nhỏ cho thấy feature của P1 gần prototype Cat. Matrix raw cost được chia cho mean toàn bộ entries trong mỗi view. Trong ví dụ này mean là khoảng 0.97827, do đó $C^0_{1C}\approx0.0351$.

### 5.3. Semi-relaxed transport

ERT dùng entropic OT với target marginal cố định và patch marginal được relax bằng KL.

$$\min_{T\geq0,\ T^\top\mathbf1=b}\langle T,C^0\rangle+\varepsilon_{OT}\sum_{ik}T_{ik}(\log T_{ik}-1)+\kappa\operatorname{KL}(T\mathbf1\Vert\mathbf1/N).$$

Với cấu hình minh họa giống baseline ở solver ($\varepsilon_{OT}=0.1$, $\kappa=0.5$, 30 iterations), Sinkhorn cho initial plan $T^{(0)}$ xấp xỉ dưới đây. Bốn scene columns được gộp để dễ đọc.

| Patch | Cat | Chair | Table | Scene 1–4 gộp |
|---|---:|---:|---:|---:|
| P1 | **0.1901** | 0.0003 | 0.0000 | 0.0903 |
| P2 | 0.0001 | **0.1996** | 0.0000 | 0.0998 |
| P3 | 0.0000 | 0.0001 | **0.2000** | 0.1000 |
| P4 | 0.0098 | 0.0000 | 0.0000 | 0.1099 |

Tổng cột Cat bằng 0.20 (sai số do làm tròn), đúng target mass. Như vậy feature-only transport đang ưu tiên Cat ở P1.

## 6. Relation-aware transport

### 6.1. Relative spatial displacement

Mặc dù feature P1 gần Cat, bố cục của nó chưa phù hợp với vị trí Cat trong target.

Trong clean target, khoảng cách tương đối của Cat so với Chair:

$$q_C-q_H=(0.7221,0.7221)-(0.3027,0.7221)=(0.4194,0).$$

Cat nằm thấp hơn Chair khoảng 0.4194 theo trục $y$.

Barycenter của Chair sau initial plan:

$$\hat p_H=\frac{\sum_iT^{(0)}_{iH}p_i}{\sum_iT^{(0)}_{iH}}\approx(0.2502,0.7491).$$

Vị trí Cat kỳ vọng nếu giữ offset tương đối với Chair:

$$p_C^{expected}=\hat p_H+(q_C-q_H)=(0.6696,0.7491).$$

### 6.2. Relation cost

Chi phí khi P1 được gán cho Cat:

$$R_{1C}=\|(0.25,0.25)-(0.6696,0.7491)\|_2^2\approx0.4251.$$

Đối với P4:

$$R_{4C}=\|(0.75,0.75)-(0.6696,0.7491)\|_2^2\approx0.0065.$$

P4 có cấu trúc vị trí phù hợp hơn. Nếu một entity có nhiều neighbor, ERT lấy trung bình cost qua các neighbor. Scene nodes và isolated entities không có relation cost.

ERT chia relation cost cho mean của tất cả patch–entity entries trong mỗi view (cộng một floor nhỏ theo implementation), thu được $\widetilde R$. Tổng cost để tính lại transport là:

$$C^{new}=C^0+0.5\widetilde R.$$

| Assignment | Feature cost $C^0$ | Normalized relation cost | Tổng cost mới |
|---|---:|---:|---:|
| P1 → Cat | 0.0351 | 1.6236 | 0.8469 |
| P4 → Cat | 0.7567 | 0.0247 | **0.7691** |

Sau hai relation refinement rounds, mass gán cho Cat thay đổi:

| Patch | Initial feature-only plan | Final relation-aware plan |
|---|---:|---:|
| P1 | 0.1901 | 0.0622 |
| P2 | 0.0001 | 0.0007 |
| P3 | 0.0000 | 0.0000 |
| P4 | 0.0098 | **0.1371** |

Final plan (scene columns gộp):

| Patch | Cat | Chair | Table | Scene 1–4 gộp |
|---|---:|---:|---:|---:|
| P1 | 0.0622 | 0.0004 | 0.0000 | 0.1021 |
| P2 | 0.0007 | 0.1996 | 0.0000 | 0.0978 |
| P3 | 0.0000 | 0.0000 | 0.2000 | 0.1000 |
| P4 | 0.1371 | 0.0000 | 0.0000 | 0.1000 |

Target marginals tương ứng $(0.2,0.2,0.2,0.1,0.1,0.1,0.1)$ được giữ nguyên, trong khi patch row sums thay đổi. Cat barycenter chuyển từ khoảng $(0.2746,0.2749)$ lên $(0.5927,0.5945)$, gần target Cat center $(0.7221,0.7221)$ hơn.

Đây là điểm khác biệt chính: assignment được xác định từ feature similarity cùng với cấu trúc vị trí tương đối giữa các entity. Ví dụ chỉ minh họa một plan, không kết luận rằng relation refinement luôn làm mọi thành phần loss giảm.

## 7. Tính local loss

Sau khi giải final transport plan $\bar T=T^{(2)}$, ERT giữ plan cố định trong phép tính gradient của local loss. Hai thành phần được tính như sau.

### 7.1. Entity–scene feature loss $L_E$

$$L_E=\sum_{i,k}\bar T_{ik}(1-a_i^\top z_k).$$

Đây là raw cosine distance có trọng số assignment trên cả entity và scene nodes. Không lấy normalized feature cost hoặc cộng entropy/KL vào outer feature loss.

Kết quả với các vector và plan minh họa:

$$L_E\approx0.12582.$$

### 7.2. Relation loss $L_R$

Trước hết khôi phục prototype từ các adversarial patches theo transport plan:

$$\hat z_k=\operatorname{normalize}\left(\sum_i\bar T_{ik}a_i\right).$$

| Entity | Target prototype $z_k$ | Recovered prototype $\hat z_k$ |
|---|---|---|
| Cat | (0.9983, 0.0590) | (0.6827, −0.7307) |
| Chair | (0, 1) | (0.1978, 0.9802) |
| Table | (−0.9983, 0.0590) | (−0.9806, 0.1961) |

Relation loss so sánh difference vectors trên các cạnh của graph:

$$L_R=\frac{1}{|\mathcal E|}\sum_{(e,f)\in\mathcal E}\left[1-\cos(\hat z_e-\hat z_f,z_e-z_f)\right].$$

Hai cạnh cho kết quả:

| Edge | Relation loss |
|---|---:|
| Cat–Chair | 0.14163 |
| Chair–Table | 0.01420 |

Trung bình:

$$L_R=\frac{0.14163+0.01420}{2}\approx0.07791.$$

### 7.3. Local objective

Với $\lambda_R=0.5$:

$$\boxed{L_{local}=L_E+0.5L_R\approx0.12582+0.5(0.07791)=0.16478.}$$

Các giá trị trên là một surrogate và một view. Trong phương pháp thực tế, các local loss được lấy trung bình qua toàn bộ surrogate và views trước khi kết hợp với gradient base.

## 8. Insight từ phép tính

Một đặc điểm quan trọng của ví dụ này là relation refinement đưa Cat assignment đến vị trí phù hợp hơn về bố cục, nhưng raw feature loss tăng từ 0.04054 ở initial plan lên 0.12582 ở final plan; relation difference-vector loss cũng thay đổi từ 0.00708 thành 0.07791. Relative *spatial cost* trong plan và feature-difference $L_R$ là hai đại lượng khác nhau. Chúng có thể có trade-off với feature matching. Local objective được dùng với plan cố định, nhằm cung cấp gradient của cả feature và relation feature consistency.

| Phương pháp | Đơn vị local alignment | Cấu trúc |
|---|---|---|
| Local OT | Visual clusters vô danh | Feature matching, mass cluster đồng nhất |
| ERT | Caption-grounded entities + scene | Feature matching, target entity mass prior và layout giữa các node |

Bản chất ERT là định hình correspondence giữa visual patches và các target prototype có ý nghĩa ngữ nghĩa, sau đó bổ sung constraint về cấu trúc liên kết. Claim ở cấp caption cần dựa trên kết quả Exp32 và các ablation kiểm chứng, không suy trực tiếp từ ví dụ số.

## 9. Nguồn và tái lập

- [Figure PDF](ert_method_example.pdf), [script vẽ hình](draw_ert_example.py).
- [Novelty và methodology](novelty_analysis_method_v1.md).
- [Exp32 EDA](../exp32_ablation_ot_mpc_20261219/exp_32_report.md), [raw Exp32 data](../../outputs/exp32_ablation_ot_mpc_20261219/).
- Code: [ERTAttack.py](../../src/ORERT_Attack/ERTAttack.py), [structure.py](../../src/ORERT_Attack/ert_transport/structure.py), [solver.py](../../src/ORERT_Attack/ert_transport/solver.py), [losses.py](../../src/ORERT_Attack/ert_transport/losses.py).

Ví dụ dùng số giả lập tính bằng NumPy theo các biểu thức tương ứng của implementation. Không chạy thêm mô hình hoặc gọi API trong quá trình xây dựng minh họa.
