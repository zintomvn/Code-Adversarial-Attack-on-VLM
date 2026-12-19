# Image-only redesign sau khi bỏ text grounding

- [Thiết kế chính: SLCG](DESIGN_vi.md): visual embedding, stable local teacher, metric, crop, pixel update và ablations.
- [Đặc tả thuật toán và phép đo](ALGORITHM_SPEC.md): công thức W, teacher stability, derivative, fixed-panel probes và các lựa chọn còn phải khóa.
- [Bằng chứng thực nghiệm](EMPIRICAL_BASIS.md): phần đã đo và phần cần bổ sung nguồn/vector.
- [Review toán học](GEOMETRY_REVIEW.md): các phép rút gọn, nullspace và giới hạn centering.
- [Prior art và heuristic](PRIOR_ART_AND_HEURISTICS.md): đối chiếu paper và một phương án displacement phụ để phản biện, chưa chọn làm thiết kế chính.

Không phát triển CCEM/concept/confuser/patch–text trong hướng này. Các thành phần mới chỉ dùng visual features; text fusion gốc của Exp1 giữ trong control để cô lập local intervention. Nếu muốn bỏ text hoàn toàn khỏi G, OSRT và controller, đó phải là một ablation riêng.

Đã bắt đầu triển khai **một subset exploratory Exp22**: projected local patches, teacher K10 từ full target, clean-source soft assignment, mask top50% margin và hai metric Euclidean/profile. Xem [protocol Exp22](../exp22_slcg_20261204/RUN_PROTOCOL.md) và [review CPU/source](../exp22_slcg_20261204/CPU_REVIEW.md). Full design có pre-projection và stable multi-view teacher ở trên vẫn là đề xuất; không gán các đặc tính đó cho Exp22. Trạng thái GPU phải lấy từ báo cáo chạy Exp22, không suy từ tài liệu thiết kế.

Không bảo đảm novelty/transferability. Bản SLCG phải vượt các control cùng correspondence và compute; nếu không, không có bằng chứng đóng góp metric mới.
