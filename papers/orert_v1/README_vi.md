# Methodology OR-ERT

Bản tiếng Anh đối chiếu với code trong [src/ORERT_Attack](../../src/ORERT_Attack/). [methodology.tex](methodology.tex) là phần có thể đưa vào manuscript bằng lệnh input của LaTeX. [references.bib](references.bib) chứa BibTeX. [main.tex](main.tex) là file xem trước hai cột. Khi ghép vào paper, chuyển đoạn *Transfer evaluation* sang *Experimental Setup*.

| Baseline đã đọc | Cách tổ chức lấy làm mẫu | Thành phần được dẫn trong bản thảo |
|---|---|---|
| [FOA-Attack](https://proceedings.neurips.cc/paper_files/paper/2025/hash/540a3bf4863672cdaebfed69fa2ce335-Abstract-Conference.html) | §3.1--3.4 và Algorithm 1 ở phụ lục. Mở đầu bằng thiết lập bài toán, sau đó tách khớp toàn cục và cục bộ. | Global cosine và tiền lệ ghép cục bộ bằng OT trên các cụm. OR-ERT sử dụng entity/scene prototypes và mass phía node. |
| [M-Attack](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3ff71ee3d8ec70e172be0b2d56e73481-Abstract-Conference.html) | §4 Approach và Algorithm 1. Ghi rõ Input/Output, khởi tạo, vòng lấy crop và cập nhật. | Random crop trước khi khớp embedding. |
| [M-Attack-V2](https://arxiv.org/abs/2602.17645) | §3.1--3.3 và Algorithm 1. Đặt notation của view và phép lấy trung bình trước thuật toán. | Multi-Crop Alignment là tiền lệ lấy trung bình qua nhiều crop. OR-ERT tự tạo đích chung bằng crop ảnh đích và caption. |
| [MPCAttack](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Multi-Paradigm_Collaborative_Adversarial_Attack_Against_Multi-Modal_Large_Language_Models_CVPR_2026_paper.pdf) | §3.1--3.2 và [Algorithm 1 trong supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Li_Multi-Paradigm_Collaborative_Adversarial_CVPR_2026_supplemental.pdf). Công thức có nhãn, thuật toán tham chiếu lại các công thức. | Tiền lệ trộn đặc trưng ảnh và caption, cùng cách biểu diễn toàn pipeline bằng một thuật toán. |

## Những chỗ cần giữ khi đưa vào paper

- **Điểm chính để ablate.** Node vật thể từ caption với mass cố định, rồi hai cơ chế dùng quan hệ. Với relation cost, graph chỉnh plan bằng tọa độ tương đối. Với relation loss, graph chọn cặp feature để tính loss. Code chỉ sử dụng hai đầu cạnh và xem hàng xóm là vô hướng. [Solver](../../src/ORERT_Attack/ert_transport/solver.py) · [Local loss](../../src/ORERT_Attack/ert_transport/losses.py)
- **Công thức khớp implementation.** Mỗi crop đích trộn riêng với cùng caption rồi chuẩn hóa. Sau đó lấy trung bình 10 vector và chuẩn hóa lần nữa. Global attraction cộng qua surrogate, OSR lấy trung bình. Local energy dùng cosine distance thô. Cost đưa vào solver dùng cosine distance đã chia cho trung bình theo view. Gradient local giữ plan cố định và được trộn với gradient base ở cấp pixel. [Vòng cập nhật](../../src/ORERT_Attack/ERTAttack.py)
- **Các tài liệu nền.** MaskCLIP là tiền lệ cho dense grounding. Chizat và cộng sự là nguồn cho generalized Sinkhorn. IAU-FOA là tiền lệ cho biến đổi cường độ và gain màu. BibTeX lấy metadata từ các nguồn chính thức ghi ở đầu từng entry.
- **Giới hạn của claim.** Mô tả cấu trúc ERT như một thiết kế đã triển khai. Muốn khẳng định phần relation hay node có tên tạo ra gain, cần đối chiếu với các nhánh ablation tương ứng. [Kế hoạch và kết quả hiện có](../novelty_ablation_20261216/REPORT_vi.md)
