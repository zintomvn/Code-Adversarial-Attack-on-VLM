# Exp23 — Fusion ảnh–text và chuyển động trên mặt cầu

**Mục tiêu nghiên cứu.** Kiểm tra hai câu hỏi trên cùng các ID FOA. Khi cosine gần như đứng yên, liệu embedding có thực sự quanh một điểm? Khi dùng ảnh và caption đích cùng nhau, biểu diễn nào giữ đúng danh tính ảnh tốt hơn trong bài truy hồi ảnh sạch? Mã có tên exp23_fusion_geometry để phân biệt với [đề xuất Exp23 về local loss](../transfer_redesign_after_exp22_20261204/DESIGN_vi.md). Trạng thái là thiết kế và mã đo. Chưa chạy thí nghiệm trên MoLab.

## Cơ sở từ log và tài liệu

- Trong 50 bước cuối, độ dốc cosine dương ở 17/20 cặp Exp1 và 19/20 cặp Exp16. Cặp 0011 gần phẳng theo tiêu chí lịch sử ở cả hai nhánh. Mức tăng cosine cuối của Exp16 so với Exp1 là 0,00084, CI bootstrap ghép cặp 95% từ −0,00292 đến +0,00468. Một cơ chế giữ mọi cặp ở cùng điểm chưa phù hợp với dữ liệu này. [Bảng theo ID và cửa sổ](../fusion_error_geometry_20261205/EXP1_EXP16_CONVERGENCE_vi.md)
- Ở ba endpoint Exp16 có số đo trực tiếp, cosine giữa gradient monitor toàn ảnh và gradient G+O là −0,0067, +0,0308 và +0,0013. Như vậy một đoạn monitor gần ngang có thể xuất hiện khi loss vẫn thay đổi. Trong E12 so với E12C, 68,6% mức giảm D đến từ trục caption riêng. Cả hai quan sát đều chưa xác định được embedding di chuyển theo phương nào qua thời gian. [Gradient endpoint](../proxy_failure_mechanism_20261205/MDIAG01_RESULTS.md) · [Phân rã D](../fusion_error_geometry_20261205/REPORT_vi.md)
- Liang và cộng sự mô tả khoảng cách phân bố ảnh–text và hiện tượng hình nón khi khởi tạo. Levi và Gilboa ghi nhận hai lớp vỏ ellipsoid lệch tâm trong CLIP. Đó là kết quả trên phân bố embedding. Giả thuyết một **quỹ đạo theo thời gian** dao động quanh một điểm cần quan sát các bước của cùng ảnh. [Mind the Gap, NeurIPS 2022](https://arxiv.org/abs/2203.02053) · [The Double-Ellipsoid Geometry of CLIP, ICML 2025](https://proceedings.mlr.press/v267/levi25b.html)

## Phép đo thứ nhất — một điểm hay nhiều vị trí cùng góc?

Với \(f\) là trục fusion cố định, một vector đơn vị có thể viết \(a_k=\cos\theta_k\,f+\sin\theta_k\,u_k\), trong đó \(u_k\perp f\) là vector đơn vị khi \(\sin\theta_k\ne0\). Monitor chỉ nhìn thấy \(\cos\theta_k\). Góc \(\theta_k\) cố định tương thích cả với \(u_k\) đứng yên lẫn \(u_k\) quay. Ví dụ \(f=(1,0,0)\), hai vector \((0.8,0.6,0)\) và \((0.8,-0.6,0)\) đều cho cosine 0,8. Chúng cách nhau **73,74°**.

**Có thể đo từ scalar hiện có.** Với hai góc cực liên tiếp \(\theta,\phi\), khoảng cách góc thật \(d\) thỏa

$$
|\theta-\phi|\le d\le \min(\theta+\phi,\;2\pi-\theta-\phi).
$$

Cộng các cận qua cửa sổ thu được khoảng chứa độ dài đường đi rời rạc. Cận trên lớn chỉ có nghĩa log *cho phép* chuyển động lớn. Với monitor là trung bình ba cosine, góc suy ra là góc của hai vector ghép \([a_1,a_2,a_3]/\sqrt3\) và \([f_1,f_2,f_3]/\sqrt3\). Cận áp dụng cho không gian ghép này. Muốn kết luận riêng cho một encoder phải có số của chính encoder đó.

**Khi có vector liên tiếp của cùng encoder.** Tính ma trận \(G_{ij}=a_i^\top a_j\). Đường kính góc của cửa sổ là \(\max_{ij}\arccos G_{ij}\). Độ dài đường đi là \(\sum_k\arccos G_{k,k+1}\). Đường kính đo vùng đã đi qua, còn độ dài có thể tăng do đi tới lui nhiều lần trong một vùng hẹp. Nếu mọi điểm đều cách một tâm cố định không quá bán kính \(r\), đường kính không thể vượt \(2r\). Do đó đường kính lớn hơn \(2r\) bác bỏ giả thuyết đó cho bán kính \(r\) định trước. Chiều ngược lại chưa xác định được tâm. Nên báo cả đường kính và nửa đường kính làm cận dưới cho bán kính cần thiết; tránh chọn \(r\) sau khi biết kết quả.

So Exp1 với Exp16 theo cùng 20 ID, cùng trục full-image cố định, cửa sổ chính 50 bước, cửa sổ nhạy cảm 25/100. Báo 0011 trong toàn panel. Log lịch sử chỉ có scalar theo mọi bước và vài phép đo endpoint. Chế độ vector cần artifact chứa embedding liên tiếp thực sự. Một PNG cuối hoặc 50 lần encode cùng PNG không thay thế được artifact này.

## Phép đo thứ hai — đổi cách hợp nhất ảnh và text trong truy hồi sạch

Đối chứng dùng ảnh đơn, caption đơn và fusion sớm \(\mathrm{unit}(0.6v+0.4t)\). Phương án so sánh giữ hai danh sách ứng viên độc lập. Với mỗi ảnh truy vấn sạch, xếp ID theo cosine với ảnh gallery và với caption gallery, rồi xếp theo \(0.6\,r_{\rm ảnh}+0.4\,r_{\rm text}\), hạng nhỏ hơn đứng trước. Cách này giữ được hai tín hiệu khi độ lớn cosine ảnh–text và ảnh–ảnh khác thang. Giá phải trả là bỏ thông tin về khoảng cách giữa hai điểm liên tiếp trong một danh sách. Gộp hạng đã có tiền lệ trong truy hồi ảnh. [Nghiên cứu gộp hạng cho truy hồi ảnh](https://repositorio.unesp.br/server/api/core/bitstreams/85876764-91fa-4a49-a82c-232bee48eb3c/content)

Gallery gồm 20 ảnh đích sạch đúng ID FOA và caption LLaVA độc lập tương ứng. Dùng một view sạch khác của mỗi ảnh làm query, cố định cách tạo view trước khi đo để tránh tự khớp cùng embedding. Đo từng encoder held-out riêng. Giữ cùng gallery, cùng view và trọng số 0,6/0,4 cho cả hai nhánh fusion. Nếu có nhiều caption cho một ID thì cố định cách lấy centroid chung cho hai nhánh. Chỉ số chính là số ID truy hồi đúng duy nhất ở vị trí đầu. Báo thêm hạng từng ID và hạng trung bình, tính hạng trung bình cho điểm hòa. Nếu top-1 ngang nhau thì kết luận phép đo chính hòa, kể cả khi hạng trung bình khác. Các số này đo nhận dạng ảnh sạch; AvgSim/ASR cần caption đích sạch riêng của từng VLM và judge gpt-4o-mini.

## Mã và dữ liệu đầu vào

[Chương trình Python](../../src/exp/analysis/exp23_fusion_geometry.py) đọc một tệp và trả JSON qua stdout. Hai chế độ đầu dùng NumPy, chế độ truy hồi dùng thêm SciPy. Các lệnh sau mô tả giao diện cho lần chạy được cho phép.

~~~text
python src/exp/analysis/exp23_fusion_geometry.py trace trajectory.jsonl --window 50
python src/exp/analysis/exp23_fusion_geometry.py vectors full_image_embeddings.npz --window 50
python src/exp/analysis/exp23_fusion_geometry.py retrieval clean_gallery.npz
~~~

- **trace** đọc trajectory lịch sử, các trường arm, pair_id, step và fixed_distance_after. Kết quả gồm biên độ góc cực và hai cận đường đi, đơn vị độ.
- **vectors** đọc embeddings kích thước \(K\times d\), fusion kích thước \(d\), steps gồm \(K\) số nguyên. Mỗi tệp ứng với một ID, encoder, preprocessing và trục cố định. Ngoài các cận, trả độ dài đường đi quan sát và đường kính góc.
- **retrieval** đọc query, visual, caption và hai mảng ID query_ids, gallery_ids. Dòng visual và caption cùng thứ tự gallery, mỗi ID xuất hiện đúng một lần. Thứ tự query có thể khác gallery. Dùng ID số nguyên hoặc chuỗi Unicode trong NPZ.
