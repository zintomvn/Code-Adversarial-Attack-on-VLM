# Vì sao cosine fusion còn cách 1, và text thay đổi phần nào?

**Mục tiêu nghiên cứu.** Định lượng các thành phần sai số trong log FOA, kiểm tra tác dụng riêng của nhánh hút text ở E12 và thử một phép so ảnh có dùng caption mà ảnh đích sạch đạt đúng 1 khi tự so. Các phép tính mới chỉ đọc dữ liệu đã lưu trên CPU.

## 1. Mốc 1 ứng với vector nào?

Gọi \(v,t,a\) lần lượt là vector đơn vị của ảnh đích sạch, caption LLaVA độc lập và ảnh đang đo, trong cùng một encoder. Đặt \(\rho=v^\top t\). Monitor toàn ảnh dùng \(f=(0.6v+0.4t)/c\), với \(c=\sqrt{0.52+0.48\rho}\), rồi lấy trung bình \(D=1-a^\top f\) trên ba encoder. Mọi phép phân rã dưới đây đều tính riêng theo encoder trước khi lấy trung bình. Global loss và OSRT còn phụ thuộc crop và view. [Định nghĩa fusion](../anisotropy_fusion_text_loss_20261202.md)

Nếu đưa chính ảnh đích vào, \(a=v\) và \(v^\top f=(0.6+0.4\rho)/c\). Trên 20 cặp, \(\rho\) trung bình là 0,3122, khoảng 0,2261–0,4090 qua 60 tổ hợp encoder–cặp. Cosine của ảnh đích với fusion của chính nó trung bình là **0,8857**. Trên ba cặp Exp16 có số đo trực tiếp, cosine đó lần lượt là 0,8830, 0,8864 và 0,8831. Từ hướng ảnh đích, muốn đạt 1 theo monitor phải xoay về hướng fusion. Một ảnh có thể đạt cosine cao hơn chính ảnh đích theo phép đo này. [Góc suy từ E11](../cross_experiment_eda_20261202/fusion_geometry_inference.json) · [Đo trực tiếp trên Exp16](../proxy_failure_mechanism_20261205/MDIAG01_RESULTS.md)

Các log cũng phân biệt **chưa đạt 1 ở bước 300** với **không thể hội tụ về 1**. Trên 6.000 dòng Exp1, D trung bình giảm từ 0,60825 xuống 0,18818, riêng bước 250→300 còn giảm 0,00350. Tại ba endpoint Exp16, các phép thăm dò đã lưu đều tìm được thay đổi khả thi làm D giảm thêm. Ở 0000 và 0010, khi D giảm thì G+O trên bộ view cố định lại tăng. Đó là bằng chứng trực tiếp rằng loss và monitor có thể đi khác hướng tại cùng một endpoint. Giới hạn tiệm cận của quỹ đạo vẫn chưa biết. [Log Exp1](../proxy_failure_mechanism_20261205/E1_recovered_curve_summary.json) · [Đối chứng Exp16](../proxy_failure_mechanism_20261205/MDIAG01_RESULTS.md)

## 2. Tách sai số trên ba hướng

Trục thứ nhất là ảnh đích \(v\). Trục thứ hai là phần caption còn lại sau khi loại hình chiếu lên \(v\), tức \(e=(t-\rho v)/\sqrt{1-\rho^2}\). Viết \(a=xv+ye+r\), với \(r\) trực giao với \(v,e\). Từ ba tích vô hướng trong log có thể khôi phục

$$
x=a^\top v,\qquad y=\frac{a^\top t-\rho x}{\sqrt{1-\rho^2}},\qquad \|r\|^2=1-x^2-y^2.
$$

Trong hệ trục này \(f=uv+we\), với \(u=(0.6+0.4\rho)/c\) và \(w=0.4\sqrt{1-\rho^2}/c\). Từ \(\|a-f\|^2=2(1-a^\top f)\) cho hai vector đơn vị, ta có

$$
D=\underbrace{\tfrac12(x-u)^2}_{\text{trục ảnh}}
 +\underbrace{\tfrac12(y-w)^2}_{\text{trục caption trực giao}}
 +\underbrace{\tfrac12\|r\|^2}_{\text{ngoài mặt phẳng ảnh–caption}}.
$$

| Nhánh, bước | D toàn ảnh | Trục ảnh | Trục caption | Ngoài mặt phẳng | Tỷ trọng ngoài mặt phẳng |
|---|---:|---:|---:|---:|---:|
| E11, 1 | 0,61526 | 0,09806 | 0,13063 | 0,38657 | 62,8% |
| E11, 150 | 0,23714 | 0,00347 | 0,08143 | 0,15224 | 64,2% |
| E11, 300 | 0,19865 | 0,00102 | 0,07713 | 0,12050 | 60,7% |
| E12, 300 | 0,19657 | 0,00067 | 0,08979 | 0,10611 | 54,0% |
| E12C, 300 | 0,20916 | 0,00076 | 0,09842 | 0,10999 | 52,6% |

Mỗi dòng là trung bình trên 20 cặp × 3 surrogate. Cột cuối là tỷ số hai trung bình. Dùng các góc ảnh–text đã suy từ E11 theo đúng cặp và encoder, tổng ba thành phần khớp D trong **18.000/18.000 dòng** E11/E12/E12C, sai số tuyệt đối lớn nhất dưới \(1,14\times10^{-7}\). Với \(\rho\) đo trực tiếp ở ba cặp Exp16, tỷ trọng ngoài mặt phẳng lần lượt là 60,1%, 58,1% và 60,0%. [Kết quả theo từng cặp](metrics.json) · [Mã tính](audit.py) · [Log endpoint Exp16](../proxy_failure_mechanism_20261205/mdiag01_results/)

Trục ảnh chỉ đóng góp 0,00102 ở cuối E11 vì tọa độ \(x\) đã gần **tọa độ ảnh của fusion** \(u\). Cosine với ảnh đích vẫn là 0,8664. Cũng ở E11, \(a^\top t=0,3403\) trung bình đã vượt \(v^\top t=0,3122\), trong khi tọa độ caption riêng \(y=0,0727\) còn xa mức \(w=0,4641\) của fusion. Nguyên nhân đại số là \(a^\top t=\rho x+\sqrt{1-\rho^2}\,y\). Một phần điểm text đến từ hướng mà ảnh và caption đã chia sẻ. [Các tọa độ tính từ log](metrics.json)

**Phần dư chứa gì?** Log xác định được độ dài \(\|r\|\). Mọi phép quay của \(r\) trong không gian trực giao đều cho cùng ba cosine. Do đó log chưa phân biệt được nền, chủ thể, tư thế, dấu vết nguồn hoặc hướng chung của CLIP trong phần dư. Cặp 0000 có cosine ảnh 0,8822 nhưng Qwen mô tả hành động cắn đồ chơi thành đánh răng. Audit pixel Exp16 đo được tương quan biên nhiễu với đúng đích 0,0101, với đích khác 0,0187 và với đúng nguồn 0,2212. Phép đo pixel ấy chưa định danh thành phần \(r\) trong embedding. Khoảng cách phân bố giữa hai modality đã được mô tả trong nghiên cứu CLIP; việc quy lỗi của một ảnh cho cơ chế đó cần bằng chứng riêng. [Caption và phép đo biên](../target_shape_specificity_20261205/REPORT_vi.md) · [Liang và cộng sự, NeurIPS 2022](https://arxiv.org/abs/2203.02053)

## 3. Text giúp ở đâu?

E12C bỏ nhánh hút text trực tiếp khỏi global loss. Cả E12 và E12C vẫn dùng text trong OSRT, controller và hệ số chuẩn hóa. Trên cùng 20 cặp ở bước 300, E12 so với E12C làm cosine ảnh tăng **0,8815→0,8855** và cosine text tăng **0,2960→0,3158**. Trong mức giảm D bằng 0,01259, **68,6%** đến từ trục caption, **30,7%** từ ngoài mặt phẳng và **0,7%** từ trục ảnh. Những tỷ lệ này chỉ phân rã thay đổi của monitor. [Định nghĩa E12C](../per_experiment_diagnostics_20261204/E12C.md) · [Các thành phần đã đo](metrics.json)

Về caption, AvgSim tăng **0,6967→0,7200** và số lượt đạt ≥0,5 tăng **56→57 trên 60**. Theo điểm trung bình từng cặp, có 10 cặp tăng, 3 hòa và 7 giảm. Khoảng bootstrap 95% cho chênh lệch AvgSim là **[−0,0233; +0,0717]**, lấy lại 20 ID ảnh có hoàn lại, giữ ba VLM cùng nhau, 100.000 lượt, NumPy default_rng(20261205), percentile 2,5/97,5. InternVL tăng 0,050, GPT-5 tăng 0,025 và Qwen giảm 0,005. Mỗi VLM dùng caption đích sạch của chính nó làm tham chiếu. Judge là gpt-4o-mini. Exp1 vẫn cao hơn E12 ở cả AvgSim (0,7383) và số lượt đạt (59/60). [Điểm từng ID và VLM](../final_log_problem_audit_20261204/failure_matrix.csv) · [Đối chứng và tham chiếu](../exp12_14_20261203/RESULTS.md)

Một phép đo riêng trên 40 ảnh FOA sạch giữ nguyên prompt generic cho thấy tăng từ một lên ba caption LLaVA làm cosine ảnh–centroid held-out tăng **0,0249 trung bình, dương ở 40/40 ảnh**. Điều này phù hợp với giả thuyết rằng tổng hợp nhiều mô tả giảm phụ thuộc vào cách diễn đạt của một caption. Phép đo centroid chưa xác định chi tiết ngữ nghĩa nào tạo ra chênh lệch điểm E12. [Audit caption và centroid held-out](../README.md)

## 4. Cải tiến phép đo fusion có mốc tự so bằng 1

Để trả lời “hai ảnh có giống nhau khi xét thêm mô tả này không?”, áp dụng **cùng một phép biến đổi cho cả hai ảnh**. Với caption độc lập \(t\) cố định của cặp, bổ sung vào vector ảnh \(z\) một tọa độ là mức đáp ứng với caption, \(\phi_t(z)=[z,z^\top t]\). Cosine đối xứng thu được là

$$
S_t(a,v)=\frac{a^\top v+(a^\top t)(v^\top t)}
 {\sqrt{1+(a^\top t)^2}\sqrt{1+(v^\top t)^2}}.
$$

Tính chất \(S_t(v,v)=1\) đúng với mọi caption. Khi \(a^\top t=v^\top t\) nhưng \(a\ne v\), điểm vẫn dưới 1. Phép biến đổi tương đương dùng tích vô hướng với ma trận \(I+tt^\top\), tức trọng số 2 theo hướng \(t\) và 1 trên các hướng trực giao. Hệ số của tọa độ mới được chọn bằng 1 cho phép thử, chưa hiệu chuẩn trên dữ liệu. Phép đo dùng lại ba tích vô hướng sẵn có. [Mã tính](audit.py)

| Tương quan hạng Spearman với AvgSim, 20 ID mỗi nhánh | Fusion gốc \(1-D\) | Cosine ảnh \(a^\top v\) | Cosine đối xứng \(S_t\) |
|---|---:|---:|---:|
| E11 | 0,235 | 0,195 | 0,196 |
| E12 | 0,340 | 0,292 | 0,309 |
| E12C | 0,316 | 0,129 | 0,118 |

Phép đo đối xứng sửa đúng mốc so ảnh đích sạch. Tương quan hạng quan sát được của nó **thấp hơn fusion gốc ở cả ba nhánh**. Các nhánh dùng lại cùng 20 ID và chưa có tập xác nhận độc lập. Vì vậy nên giữ fusion gốc để đối chiếu lịch sử, dùng ba thành phần để giải thích sai số và dùng \(S_t\) khi cần mốc tự so bằng 1. Để kiểm tra text có giữ đúng hành động hay quan hệ, có thể so một caption đúng với một caption chỉ đổi hành động trên cùng ảnh đích sạch, rồi đo xem encoder held-out có giữ thứ hạng ấy trên ảnh được đánh giá hay không. Phép kiểm ngữ nghĩa này chưa được đo ở đây. [Tương quan và endpoint](metrics.json) · [Đối chứng về chi tiết cảnh](../target_shape_specificity_20261205/REPORT_vi.md)

**Tái lập.** Từ thư mục gốc, chạy chương trình audit.py trong thư mục này bằng Python có SciPy và các archive tại đường dẫn ghi trong manifest E11/E12/E12C. Chương trình kiểm tra SHA-256, ID, nhánh và thứ tự 300 bước trước khi tổng hợp. Dữ liệu trực tiếp của ba cặp Exp16 nằm trong repo. Bảng số đã lưu để đọc độc lập với các archive ngoài repo. [Manifest E11](../per_experiment_diagnostics_20261204/E11_metrics.json) · [Manifest E12](../per_experiment_diagnostics_20261204/E12_metrics.json) · [Manifest E12C](../per_experiment_diagnostics_20261204/E12C_metrics.json)
