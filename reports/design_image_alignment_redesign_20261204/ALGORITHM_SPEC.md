# Đặc tả phép đo và điều kiện chốt prototype

Tài liệu này làm rõ **full design** [SLCG](DESIGN_vi.md). Một subset exploratory đã được tách thành [Exp22](../exp22_slcg_20261204/RUN_PROTOCOL.md): projected patches, full-target K10 teacher, top50% clean-margin mask; chưa có stable multi-view bank hoặc pre-projection intervention. Protocol Exp22, source review và GPU smoke là căn cứ cho lượt chạy đó; các lựa chọn chưa calibration trong full design dưới đây không tự trở thành đặc tính đã triển khai hoặc được xác nhận hiệu quả.

## 1. Correspondence phải được định nghĩa bằng phép tính cụ thể

Với target prototype t_j đã khóa và clean source patch s_i dưới đúng transform của ADV, tính:

\[
b_{ij}=s_i^\top t_j,\qquad
W_{ij}=\frac{\exp(b_{ij}/\tau_a)}{\sum_l\exp(b_{il}/\tau_a)}.
\]

Đây là soft correspondence quen thuộc, không phải novelty. Không normalize lại barycenter q_i=Σ_j W_ij t_j trong control Euclidean hoặc profile. Nếu control cosine cần normalize q thì phải ghi đây là thay đổi metric riêng. Text và caption không tham gia tính W.

Lưu margin top1−top2, entropy W và số prototype được gán. Một reliability mask khả thi là intersection của: prototype còn hợp lệ, margin vượt ngưỡng đã calibration và assignment đủ ổn định giữa các clean source views có vùng ảnh chồng lấn. Khi không đủ hai observations chồng lấn, đánh dấu “không đủ dữ liệu”, không tự coi là ổn định.

Không dùng current ADV score để chọn teacher hoặc tự giảm trọng số patch khó. W được tính lại từ clean source khi crop/photo đổi, rồi detach cho bước hiện tại; “frozen assignment” nghĩa là không phụ thuộc delta và không backprop xuyên W, không có nghĩa một ma trận cố định dùng cho mọi crop trong 300 bước.

Margin cao cũng có thể chỉ là background dễ ghép. Nó không chứng minh correspondence đúng semantic. Vì vậy negative controls và target coverage phải tồn tại; không gọi reliability mask là ground truth.

## 2. Target-bank stability không được giả định có sẵn

Một cách chuẩn bị cụ thể để thử là: lấy full-target patch grid làm tọa độ chuẩn; lấy nhiều crop target sạch đã khóa seed; dùng overlap giữa footprint của patch crop và patch full để tạo các cặp observation trong cùng ảnh; chỉ so các vùng có đủ overlap. Tính cosine agreement và độ phân tán feature của mỗi vùng, sau đó tạo prototypes từ những observations đã được giữ.

Mapping footprint là phép ghép hình học xấp xỉ. Attention và positional embedding của ViT thay đổi khi crop; inverse ROI pooling không khôi phục được feature full image chính xác. Phải đo disagreement sau mapping thay vì coi coordinate correspondence là feature correspondence. K-means hay clustering dùng để nén teacher không làm thuật toán tự trở thành khác biệt so với FOA.

Nếu số vùng đáng tin không đủ, local branch bằng 0. Nếu tất cả prototype giống nhau, E gần 0 và local gradient biến mất; đây là descriptor suy biến cần báo cáo, không phải hội tụ thành công.

## 3. Metric và gradient cần kiểm tra

Với hàng vector p và q, E có kích thước K×d:

\[
r(p)-r(q)=(p-q)E^\top,
\quad M=E^\top E,
\quad L_{sq}=\tfrac12(p-q)M(p-q)^\top.
\]

M là PSD, rank≤K−1. Center các hàng của T không bảo đảm Eμ_T=0. Không suy ra common mean direction hoặc covariance anisotropy đã được loại bỏ. Các sai số nằm trong nullspace của M sẽ không được local term nhìn thấy; global G/O vẫn cần hoạt động.

Với Huber, gradient theo hàng vector p là ψ((p−q)Eᵀ)E, trong đó ψ là đạo hàm Huber theo từng phần tử. Với feature unit p=z/||z||, gradient còn đi qua tangent projector (I−ppᵀ)/||z|| và encoder/crop Jacobian. Không suy pixel-gradient agreement trực tiếp từ feature cosine.

## 4. Đường hội tụ cần quan sát

Giữ một panel diagnostic cố định chỉ dùng surrogate để đo local loss, global image/fused cosine và source distance trước/sau các bước probe. Trong panel đó, freeze teacher, W, mask, crop, photo và detached model weights. Tách log này khỏi loss train thay đổi reference theo bước.

Mỗi probe ghi ba candidate: chỉ G+O, G+O+local và local-only với cùng scale bước được định trước. Chúng là shadow evaluations, không chọn candidate dựa trên VLM benchmark. Ghi actual movement sau đúng phép chiếu của arm, finite ΔG/ΔO/ΔLlocal và sign-change fraction so với baseline step.

Nếu local gradient đủ lớn để đổi nhiều pixel nhưng không giảm fixed-panel local loss, cần kiểm tra scaling, saturation và correspondence trước. Nếu local loss giảm nhưng score caption không tăng, đó là negative outcome về transfer, không tiếp tục ép local loss thấp bằng cách tăng lambda.

## 5. Thứ tự ablation gọn hơn

Đầu tiên giữ projected patches và teacher single-view, so local Euclidean với local profile **cùng W/q/mask**. Chỉ sau khi descriptor có tín hiệu mới tách pre-projection và stable target-bank thành hai thay đổi độc lập. Không gọi một run đổi cả teacher, space và metric là bằng chứng riêng cho từng thành phần.

Control lambda=0, uniform W và shuffled W phải có. Valid-image projection là một nhánh riêng so với Exp16. Chưa đưa dynamic weighting hoặc PCGrad vào bản đầu. Nếu muốn pipeline hoàn toàn không text, phải đổi đồng thời references của G, O và controller theo một protocol riêng; không gọi việc bỏ text khỏi local loss là đã bỏ text toàn pipeline.

## 6. Những lựa chọn còn phải khóa

K, số target views, overlap rule, tau_a, reliability thresholds, Huber eta, lambda và lịch probe vẫn cần calibration độc lập. Không có giá trị tối ưu đã được suy ra từ log cũ. Bước tiếp theo hợp lệ là diagnostic trên MoLab với các lựa chọn đã đăng ký, không phải production 20 mẫu ngay lập tức.
