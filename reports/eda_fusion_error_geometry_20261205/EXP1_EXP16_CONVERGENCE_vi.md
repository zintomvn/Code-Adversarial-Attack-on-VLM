# Exp1 và Exp16 có thật sự bị plateau?

**Mục tiêu.** Đo tác động riêng của phép chiếu pixel lên tốc độ tiến về hướng fusion, kiểm tra gradient nào chi phối global loss và xác định mức bảo đảm hội tụ có thể phát biểu từ dữ liệu. Dùng Exp1 làm đối chứng. Exp16 đã là nhánh Exp1 với phép chiếu pixel vào đồng thời hai miền hợp lệ của ảnh và của nhiễu. Hai nhánh có sẵn cùng 20 ID FOA, cùng loss, crop/photo, controller và 300 bước. Phân tích dưới đây dùng 12.000 dòng đã kiểm tra SHA-256, không cần tạo thêm ảnh. [Định nghĩa hai nhánh](../per_experiment_diagnostics_20261204/E16.md) · [Mã đo từ log](measure_plateau.py)

## 1. Giới hạn của một hàm loss

Cho \(K\) là tập ảnh mà phép chiếu Exp16 cho phép. Với mỗi encoder \(m\), \(a_m(x)\) là vector đơn vị toàn ảnh và \(f_m\) là hướng fusion cố định. Khoảng cách mà monitor đo là

$$
D(x)=1-\frac{1}{3}\sum_{m=1}^3 a_m(x)^\top f_m
=\frac{1}{6}\sum_{m=1}^3\|a_m(x)-f_m\|^2.
$$

Do các số hạng đều không âm, muốn \(D=0\) phải có **cùng một** \(x\in K\) thỏa \(a_m(x)=f_m\) ở cả ba encoder. Nếu các phép mã hóa chuẩn hóa liên tục trên hộp pixel đóng và bị chặn này, giá trị nhỏ nhất tồn tại. Nếu giao trên rỗng thì giá trị nhỏ nhất dương. Ví dụ đơn giản là một encoder \(a(x)=(\cos x,\sin x)\), miền cho phép \(x\in[-\pi/6,\pi/6]\) và hướng \(f=(0,1)\). Cosine lớn nhất bằng \(1/2\) cho mọi hàm loss dùng cùng miền và encoder. Với FOA hiện tại, cả tính khả đạt lẫn không khả đạt của cosine 1 đều chưa được chứng minh.

Thay D bằng \(\ell=h(D)\) với \(h\) khả vi và \(h'(D)>0\) chỉ nhân gradient của riêng D với một số vô hướng. Một điểm dừng của D vẫn là điểm dừng của \(\ell\). Khi kết hợp với các số hạng khác, trọng số tương đối có thể đổi, nhưng điều kiện tồn tại của ảnh đạt 1 vẫn như trên. Mốc tự so bằng 1 của cosine đối xứng trong báo cáo trước là tính chất của phép đo khi hai đầu vào trùng nhau. Nó không cung cấp bảo đảm một ảnh trong hộp pixel của nguồn có thể đạt mốc đó. [Kiểm tra mốc tự so](REPORT_vi.md)

## 2. Phương pháp đo plateau theo cặp

Lấy \(s_{ik}=1-D_{ik}\) sau cập nhật với ảnh toàn phần và reference cố định, ở cặp \(i\), bước \(k\). Trên cửa sổ cuối \(W\), đo xu hướng bằng loss bình phương

$$
Q_i(b,m)=\sum_{k\in W}\big[s_{ik}-b-m(k-\bar k)\big]^2.
$$

Do đã tâm hóa thời gian, Hessian là \(2\,\mathrm{diag}(|W|,\sum(k-\bar k)^2)\), xác định dương khi có ít nhất hai bước. Vì vậy **phép ước lượng độ dốc có nghiệm duy nhất tính được trực tiếp**: \(b=\bar s_i,\ m=\sum(k-\bar k)s_{ik}/\sum(k-\bar k)^2\). Bảo đảm này áp dụng cho việc đo xu hướng. Dùng cửa sổ 50 bước làm chính để đối chiếu báo cáo cũ, 25 và 100 bước để kiểm tra độ nhạy. Tính thêm gain \(s_{300}-s_{250}\) để thấy ảnh hưởng của riêng endpoint. Báo chênh lệch E16−E1 theo cùng ID, bootstrap 100.000 lần trên 20 ID, seed 20261205. Cách lấy mẫu lại giữ cả hai nhánh của một cặp cùng nhau. Khoảng này mô tả biến động giữa các cặp đã quan sát ở một run.

| Chỉ số trung bình trên 20 cặp | Exp1 | Exp16 | E16−E1, khoảng bootstrap 95% |
|---|---:|---:|---:|
| Cosine toàn ảnh bước 300 | 0,811817 | 0,812655 | +0,000839 [−0,002918; +0,004679] |
| Gain từ bước 250 đến 300 | +0,003504 | +0,003725 | +0,000221 [−0,002240; +0,002844] |
| Độ dốc 50 bước cuối, đơn vị \(10^{-5}\) cosine/bước | +9,21 | +10,38 | +1,17 [−3,15; +5,65] |
| Số cặp có độ dốc 50 bước cuối dương | 17/20 | 19/20 | — |

Ở Exp16, CI 95% của độ dốc trung bình trong 50 bước cuối là \([6,49;14,44]\times10^{-5}\). Trong 25 bước cuối, CI là \([-3,14;12,36]\times10^{-5}\). Cửa sổ ngắn tương thích với cả dao động quanh một mức và tiến bộ nhỏ. Dùng đúng cờ mô tả hậu nghiệm của audit trước, \(|s_{300}-s_{250}|\le0,002\) và \(|m_{50}|\le0,00002\), Exp1 có 0000/0005/0011, Exp16 có 0011/0018. Cặp 0011 gần phẳng ở cả hai nhánh. Ở 11/20 cặp, cosine cuối của Exp16 cao hơn Exp1. Không có bằng chứng rằng projection giải quyết plateau trên toàn panel. [Kết quả theo ID và cửa sổ](plateau_metrics.json) · [Định nghĩa cờ lịch sử](../proxy_failure_mechanism_20261205/OPTIMIZATION_AUDIT.md)

## 3. Hướng embedding, gradient pixel và tác động của projection

**Độ nhạy của cosine.** Với embedding thô \(z\ne0\), \(a=z/\|z\|\), \(s=a^\top f\), ta có \(\nabla_z s=(f-sa)/\|z\|\). Hướng dọc theo \(a\) có đạo hàm bằng 0 do chuẩn hóa. Trong mặt phẳng tiếp tuyến, chỉ hình chiếu của thay đổi embedding lên \(f-sa\) làm cosine đổi ở bậc nhất. Độ lớn của hướng này là \(\sqrt{1-s^2}\); ví dụ ở một encoder có \(s=0,8\), giá trị vẫn bằng 0,6 trước khi chia cho norm. Cosine cao vừa phải tự nó chưa giải thích được gradient pixel nhỏ. Ở miền pixel còn có Jacobian encoder, view và miền khả thi. Log E1/E16 không có đủ vector theo bước để định danh neuron, chiều ẩn hay pixel cụ thể. Phân rã theo mặt phẳng ảnh–caption trước đó đo **sai số vị trí**; một phần dư lớn không tự động tạo ra gradient pixel lớn. [Phân rã sai số](REPORT_vi.md) · [Các trường có trong log](../per_experiment_diagnostics_20261204/E16.md)

**Gradient ảnh và text.** Ở cùng endpoint và cùng bộ view đóng băng, log tách được \(g_G=g_I+g_T\). Đo đóng góp có dấu theo hướng gradient global bằng \(q_I=g_I^\top g_G/\|g_G\|^2,\ q_T=g_T^\top g_G/\|g_G\|^2\). Tổng bằng 1 khi \(g_G\ne0\). Đây là tỷ lệ hình chiếu của hai gradient lên hướng tổng. Nó có thể âm khi có triệt tiêu và không phải tỷ lệ pixel thay đổi hay phần trăm tác động lên caption.

| ID Exp16 | \(\|g_T\|/\|g_I\|\) | \(q_I\) | \(q_T\) | \(\cos(g_D,g_{G+O})\) | Điểm Qwen / InternVL / GPT |
|---|---:|---:|---:|---:|---|
| 0000 | 0,531 | 85,5% | 14,5% | −0,0067 | 0,4 / 0,8 / 0,5 |
| 0006 | 0,840 | 80,2% | 19,8% | +0,0308 | 0,9 / 0,9 / 0,7 |
| 0010 | 0,844 | 58,4% | 41,6% | +0,0013 | 0,6 / 0,6 / 0,4 |

Cặp 0006 và 0010 có tỷ lệ norm gần nhau, nhưng phần đóng góp của text vào hướng tổng khác hơn hai lần. Lý do đo được là \(\cos(g_I,g_T)\) lần lượt bằng −0,725 và −0,007. Cặp 0006 vẫn đạt trên cả ba VLM. Ở cả ba cặp, gradient monitor và gradient G+O gần trực giao. Trong phép thăm dò hữu hạn đã lưu ở 0000 và 0010, D có thể giảm đồng thời G+O tăng. Số liệu này xác nhận sự lệch giữa hai đại lượng tại hai endpoint, chưa xác định riêng tác động của crop, fusion hoặc OSRT. Ba cặp đã được chọn sau khi xem kết quả. [Gradient và finite-step gốc](../proxy_failure_mechanism_20261205/MDIAG01_RESULTS.md)

**Phép chiếu và chiều không gian ảnh.** Trong 50 bước cuối Exp16, 4,40% phần tử pixel–kênh bị chặn theo hướng ra ngoài, còn 64,14% thay đổi giá trị hiển thị mỗi bước. Vùng giữa ảnh thay đổi 91,87% phần tử, góc ảnh 8,82%, với độ phủ crop tương ứng 99,10% và 9,01%. Các số này xác định chênh lệch hỗ trợ theo vị trí. Chúng chưa cho biết phần tử bị chặn có mang nhiều độ nhạy với D hơn phần tử khác hay không. Không thể suy ra phần trăm gradient quan trọng bị chặn chỉ từ tỷ lệ phần tử. [Bảng gradient theo view và vùng](../per_experiment_diagnostics_20261204/E16.md)

## 4. Cách đọc kết quả cùng benchmark

Giữ endpoint bước 300 và báo ba kết luận riêng. Độ dốc cùng gain cho biết proxy còn tiến trong cửa sổ đã chọn. Tỷ lệ phần tử bị chặn, phần tử thay đổi và độ phủ crop cho biết miền pixel còn hoạt động ở đâu. Cosine gradient cùng cặp biến thiên hữu hạn đã lưu cho biết monitor và loss có đi cùng hướng ở một endpoint hay không. Khi chỉ có D và norm, ghi rõ bằng chứng còn thiếu để xác định nguyên nhân. Chỉ kết luận thay đổi caption từ điểm thực của từng VLM, dùng caption đích sạch của chính VLM đó và judge gpt-4o-mini. Các surrogate cung cấp thông tin cơ chế về chính quỹ đạo của chúng; kiểm tra transfer bằng encoder held-out là một phép đo độc lập. Trong panel này AvgSim tăng 0,7383→0,7433, còn số cặp đạt ≥0,5 trên cả ba VLM giảm 19→16. [Đối chiếu caption trên cùng cặp](../foa_joint_caption_agreement_20261205/REPORT_vi.md)

**Tái lập.** Từ gốc repo chạy Python với tệp [measure_plateau.py](measure_plateau.py). Script cần NumPy và các archive theo đường dẫn trong hai manifest của repo. Bảng JSON lưu số đo cho từng ID theo thứ tự 0000–0019, kể cả khi archive ngoài repo không có trên máy đọc báo cáo. [Kết quả đầy đủ](plateau_metrics.json)
