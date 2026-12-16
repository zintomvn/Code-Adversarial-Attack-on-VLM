# ERT có giữ đúng thuộc tính và vai của từng vật khi đổi góc nhìn?

**Đề xuất ngày 13/12/2026, chưa thực nghiệm.** Mục tiêu nghiên cứu là kiểm tra liệu bằng chứng về *vật nào có thuộc tính gì, ai làm gì với ai* có ổn định giữa các cách trình bày cùng một ảnh và có dự báo được tính nhất quán của caption trên bốn VLM hay không. Bước đầu chỉ cần ảnh đích sạch và các bản trình bày của ảnh đó trên cùng danh sách cặp FOA. Chưa có bằng chứng rằng thay biến đổi quang học sẽ tăng AvgSim của ERT.

## Khoảng trống có thể kiểm tra ngay từ mã

[Exp27](../exp27_ert_transfer_20261212/RESULTS_vi.md) ghi nhận 33/40 cặp đạt H6 về phục hồi thực thể và quan hệ. Tuy vậy, chênh AvgSim giữa ERT và OT là +0,0150 trên Qwen3-VL và −0,0075 trên InternVL3. [Exp28](../exp28_head2head_20261212/RESULTS_vi.md) cho thấy ERT hơn MPC từ +0,012 trên InternVL3 tới +0,187 trên GPT-5.4. So sánh hai hệ hoàn chỉnh không cô lập ảnh hưởng của quan hệ, thuộc tính hay độ sáng.

Trong [đồ thị Exp28, cặp 27](../../src/exp/exp28_head2head/graphs.json#L479), gấu trắng ôm gấu nâu. [Bước đọc cạnh](../../src/exp/exp28_head2head/attack.py#L176) lấy `e[:2]`, bỏ nhãn `holding` ở nhánh quan hệ. [Danh sách láng giềng](../../src/exp/exp28_head2head/transport.py#L59) đối xứng. Trong [điểm quan hệ](../../src/exp/exp28_head2head/transport.py#L248), đảo hai đầu cạnh ở cả hai hiệu vector cho `cos(−u,−v) = cos(u,v)`. Vì thế, khi cố định các node và caption toàn cục, riêng phép đo này không phân biệt hai vai. Tọa độ tương đối vẫn chứa thông tin bố cục. Cụm danh từ có thể chứa màu và caption toàn cục vẫn có động từ. Không thể suy từ đây rằng mọi thành phần của ERT đều bỏ qua màu hay động từ.

**Giả thuyết.** Ở các cảnh còn nhận ra đúng vật, đo riêng phần bằng chứng của một thuộc tính hoặc một vai tại vùng sở hữu sẽ dự báo các lỗi gán nhầm trong caption tốt hơn điểm phục hồi thực thể và quan hệ cũ. Nếu tín hiệu mới chỉ dự báo mất danh từ hoặc bỏ sót chi tiết, giả thuyết về gán nhầm chưa được hỗ trợ.

## Cùng một phép đối chiếu cho thuộc tính và vai

Giữ định danh thực thể E của đồ thị LLaVA độc lập. Ở mỗi encoder, lấy trung bình có trọng số của các vector ảnh cục bộ đã chiếu vào **cùng không gian với văn bản** trong vùng thực thể i, rồi chuẩn hóa thành `h_i`. Dùng trọng số vùng trên ảnh sạch, ánh xạ vùng đó qua biến đổi đã biết, bỏ viền và chuẩn hóa lại trên phần nhìn thấy. [ERT hiện có](../../src/exp/exp28_head2head/attack.py#L185) cả đặc trưng dense và token ẩn. Không nhân trực tiếp token ẩn với vector text. Tính từng điểm trong từng encoder trước khi tổng hợp.

**A — thuộc tính có chủ.** Với thuộc tính a được mô tả rõ cho e, dùng hai cụm cùng khuôn, chỉ khác chi tiết a. Ví dụ ở [cặp 8](../../src/exp/exp28_head2head/graphs.json#L147), so “a woman in a blue shirt” với “a woman in a shirt”. Giữ danh từ chỉ bộ phận và các thuộc tính khác. Gọi t là vector văn bản chuẩn hóa và J là các vùng thực thể khác đã xác minh, không chồng chủ thể và không được biết là chia sẻ a.

```text
d_a = t(cụm có a) − t(cụm bỏ riêng a)
A(e,a) = (h_e − trung bình h_j với j thuộc J) · d_a
```

Đây là hiệu của hai mức tăng tương đồng khi thêm cùng một từ, tại vùng chủ và các vùng khác trong cảnh. Một vật có màu được mô tả đã đủ nếu có vùng so sánh hợp lệ. Không cần vật thứ hai cũng có nhãn màu. Việc caption không nhắc màu của j chưa chứng minh j không có màu đó. Kiểm tra ảnh sạch, loại j mơ hồ và ghi số trường hợp thiếu J. Báo riêng trường hợp chỉ có đối chứng khác loại vật vì nhận diện loại vật có thể làm bài toán quá dễ.

**R — vai có hướng.** Với cạnh (e,p,f), khóa một cặp cụm mô tả vai từ chính p, không đưa danh từ hay màu của hai đầu cạnh vào cụm. Với `holding`, hai cụm có thể là “the one holding something” và “the one being held”. Gọi hai vector tương ứng là `t_S(p)` và `t_O(p)`.

```text
R(e,p,f) = (h_e − h_f) · (t_S(p) − t_O(p)) / 2
```

Giữ p rồi tráo hai vùng làm R đổi dấu. Đó là tính chất đại số, chưa chứng minh encoder hiểu vai. Kiểm tra xem R có dương ở vai thật trên ảnh sạch với khuôn diễn đạt thứ hai đã khóa không. Phân biệt “A giữ B” với “B được A giữ” bằng chuẩn hóa về cùng bộ ba trước khi chấm caption. Với `next to` đối xứng, `with` mơ hồ hoặc động từ không xác định được hai vai, giữ chỉ số ERT cũ và ghi R có hướng là không áp dụng. Không suy `holding` từ độ cao hai tâm.

**Tránh vòng lặp trong phép đo.** Nếu dùng từ “trắng” để tìm vùng gấu trắng rồi dùng chính vùng ấy để chứng minh đã gán đúng “trắng”, phép kiểm dễ tự xác nhận. Đối chiếu bằng vùng độc lập đã đánh dấu trên ảnh sạch, ẩn thuộc tính và vai cần kiểm khi xác lập vùng. Riêng hai vật cùng danh từ cần ID theo vị trí đã khóa trước khi chấm. Nếu không thể phân biệt hai cá thể độc lập, ghi thiếu định danh. Khi hai gấu chỉ có thể phân biệt trong caption qua màu, đảo màu và đảo vai có thể tạo cùng một câu. Chỉ tính một lỗi liên kết chung, không cộng hai lần.

**Kiểm độ phủ trước khi mở rộng.** Trong [100 đồ thị hiện có](../../src/exp/exp28_head2head/graphs.json), có 23 nhãn cạnh chính xác là `on`, 6 `riding`, 4 `holding` và 1 `above`. Đây là số cạnh, chưa phải số trường hợp đủ điều kiện. Không đồng nhất `on` với `above`. Với quan hệ hình học rõ, có thể kiểm phụ bằng xác suất một patch của vùng e nằm trên patch của f, lấy trọng số theo hai phân bố vùng. Không dùng phân tích nhỏ này làm bằng chứng tổng quát.

## Hai phép kiểm biến đổi cần tách riêng

| Phép kiểm | Điều được giữ cố định | Điều có thể kết luận |
|---|---|---|
| Pilot 5 cặp crop trong thiết kế chung | Năm khung cơ sở, mỗi khung tạo hai vị trí dịch đối xứng trong biên, tối đa 8 pixel ngang hoặc dọc. Dùng cùng độ dịch khả thi cho hai phía và đưa tọa độ về ảnh gốc. | So với 5 khung lặp đôi không gain để đo phần do dịch, và 10 crop gốc không gain để kiểm liệu chỉ cần nhiều crop độc lập. Khung sát biên có thể cho hai ảnh trùng, phải ghi số view duy nhất. |
| Kiểm cơ chế trên ảnh sạch, độc lập với pilot | Thu nhỏ ảnh 224×224 một lần thành 192×192, đặt giữa khung xám 224×224. Di chuyển nguyên mảng RGB theo bốn hướng 8 pixel. Mỗi bản giữ toàn cảnh, số pixel viền và histogram. | So với bản đặt giữa để tách tác động đổi vị trí khỏi mất nội dung ở mép crop. So với ảnh gốc để lượng hóa riêng ảnh hưởng của thu nhỏ và viền. |

[VIA trong IAU-FOA, §3 và §10.4](../../papers/IAU-FOA_2026.md) dùng cả hệ số cường độ chung lẫn gain từng kênh RGB. Đối chứng quang học trên ảnh sạch dùng cùng ảnh đã đặt giữa, năm bản, cùng mã hóa và cách xử lý giá trị ngoài miền đã khai báo. Tách hệ số chung khỏi gain RGB. Nếu dùng PNG đã cắt về [0,255], ghi tỷ lệ pixel bão hòa và gọi là mô phỏng VIA vì bản mô tả không quy định clipping. Không so ngang con số AvgSim của hai nghiên cứu. Cần đối chứng giữ nguyên crop và chỉ tắt quang học để quy thay đổi cho phần này.

Nếu dịch trong khung chỉ làm thay đổi tỷ lệ nhắc “viền” hoặc vị trí tuyệt đối trong ảnh, chưa có bằng chứng sai liên kết. Loại các mệnh đề phụ thuộc mép khung khỏi phép đo A/R theo quy tắc trước khi xem kết quả. Ở encoder biết rõ kích thước patch, kiểm phụ dịch nửa và nguyên patch trên lưới sau tiền xử lý, kèm kiểm xu hướng theo độ dịch. [Rojas-Gomez và cộng sự](https://arxiv.org/abs/2305.16316) đã nghiên cứu độ nhạy theo vị trí của ViT. Hiệu ứng có thể đến từ mã hóa vị trí hoặc viền. Không suy kích thước patch của VLM đóng từ đầu ra caption.

## Ba phép kiểm có thể bác bỏ đề xuất

1. **Đo được trên ảnh sạch không?** Khóa vùng, thuộc tính, vai và hai khuôn diễn đạt từ bank LLaVA cùng kiểm tra hình ảnh. Trên 0–99 chỉ thăm dò, báo tỷ lệ A và R dương theo ảnh, tỷ lệ hòa, thay đổi dấu giữa hai khuôn và số trường hợp đủ điều kiện. Đối chứng tráo ID vùng ngẫu nhiên trong ảnh, đổi nhãn vai giữa các cạnh tương thích và chỉ dùng danh từ. Nếu tín hiệu thật không vượt phân bố hoán vị hoặc mất khi đổi khuôn, dừng diễn giải kênh đó. Không chọn riêng các ví dụ có điểm dương để báo cáo.
2. **Có bắt đúng lỗi liên kết không?** Đối chiếu chênh A và R so với bản đặt giữa với nhãn caption do hai người chấm mù điều kiện. Khóa bốn nhóm gồm đúng, mất thực thể, lược bỏ chi tiết dù còn thực thể, và gán sai rõ ràng. Ghi riêng trường hợp bất định. Chỉ so vai khi reference có nêu vai. Báo cả tỷ lệ trên toàn bộ mệnh đề đủ điều kiện theo reference lẫn tỷ lệ có điều kiện còn đủ thực thể. Chênh lệch ở nhóm thứ hai có thể chịu thiên lệch chọn mẫu. Nếu chỉ có lược bỏ, không gọi là đảo vai.
3. **Có lặp lại giữa VLM không?** Dùng Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B và GPT-5.4. Mỗi VLM sinh reference từ ảnh đích sạch chưa biến đổi. gpt-4o-mini chấm từng caption với reference của chính VLM đó. AvgSim là điểm benchmark, các nhãn trên giải thích cơ chế. Chỉ dùng các mệnh đề cũng có trong bank và đã xác minh để nối điểm vùng với lỗi caption. Báo độ phủ của phần giao. So khả năng xếp hạng lỗi gán sai bằng mức giảm A/R so với mức giảm điểm ERT tương ứng, dùng chênh AUROC ghép cặp trên cùng tập có đủ hai lớp. Không có lỗi hoặc không có ca đúng thì ghi không ước lượng được. Bootstrap 10.000 lần theo ID cặp, giữ mọi view và VLM trong cùng cụm. Báo từng VLM và trung bình đồng trọng số. Không gọi kết quả là nhất quán nếu có VLM đảo chiều.

Chỉ coi tín hiệu là ứng viên tiếp theo nếu vượt kiểm sạch và cận dưới CI95 của chênh AUROC trên tập xác nhận mới lớn hơn 0. Cận trên không dương bác bỏ lợi ích dự báo trên tập đó. Khoảng chứa 0 là chưa rõ. Khóa trước một kênh chính dựa vào độ phủ thăm dò, kênh kia báo thăm dò. Không dùng caption, judge hoặc encoder held-out để chọn vùng hay chỉnh khuôn. Dùng lại artifact khớp hash, không làm thay đổi đoàn hệ chính của [Exp29](../exp29_ert_scale_ablation_20261213/DESIGN_vi.md). Mọi lượt dùng model nếu thực hiện đều ở MoLab.

## Giới hạn đóng góp

[Báo cáo MPC v0](../20261210_mpc_exp1-16_n100/mpc_exp1_exp16_n100%28v0%29.md) và [v2](../20261210_mpc_exp1-16_n100/mpc_exp1_exp16_n100%28v2%29.md) đã đề xuất graph, vùng, thuộc tính có chủ, cạnh có hướng và câu đối chứng sai. [SPICE](https://arxiv.org/abs/1607.08822) đã đánh giá nội dung caption theo đồ thị. [CREPE](https://arxiv.org/abs/2307.04838) đã dùng CLIP cho quan hệ. [Nghiên cứu về gán thuộc tính trong CLIP](https://arxiv.org/abs/2507.07985) chỉ ra giới hạn trong dữ liệu tổng hợp. Đây là lý do cần phép kiểm sạch.

Trong sáu tài liệu nội bộ, [DFRA](../../papers/DFRA-Attack.md) đã đo quan hệ vùng và attention, [MPC](../../papers/MPCAttack.md) phối hợp nhiều mô hình, [O-Attack](../../papers/O-Attack.md) khảo sát không gian ngữ nghĩa và đồng thuận, [PRAF](../../papers/PRAF-Attack.md) thay độ phân giải và lớp, [SPARK](../../papers/SPARK.md) nghiên cứu khởi tạo, còn [IAU-FOA](../../papers/IAU-FOA_2026.md) đã đối chiếu nhiều biến đổi. Điểm cần kiểm ở đây hẹp hơn. Khi giữ nguyên các vật trong ảnh, **hiệu giữa hai vùng của cùng một thay đổi văn bản có phân biệt lỗi gán sai với lỗi lược bỏ tốt hơn điểm ERT cũ hay không?** Chưa có căn cứ tuyên bố đầu tiên, hoặc suy từ một phép đo dự báo tốt sang cải thiện chuyển giao của ERT.
