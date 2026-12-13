# Exp26 — kết quả từ output notebook đã lưu

**Kết luận:** output notebook ghi nhận **80/80 lượt hoàn tất**, H1 **PASS**, H2 **UNCLEAR**, H3 **PASS**. Điều kiện đi tiếp yêu cầu H2 và H3 cùng đạt; hiện **chưa đạt gate chung**. Chưa có kết quả caption/AvgSim/ASR hoặc held-out.

**Giới hạn xác minh quan trọng:** số dưới đây lấy từ output hoàn tất đã được MoLab giữ lại trong notebook. Khi kiểm tra lại, sandbox hiện tại chỉ có uptime vài phút và không còn `status.json`, raw trace hoặc ZIP kết quả ở vị trí cũ. Vì vậy **chưa audit lại được 80 receipt, 24.000 dòng, epsilon và hash PNG**. Không coi đây là kết quả đã xác minh artifact đầy đủ. [Bằng chứng output đã giữ](COMPLETED_NOTEBOOK_OUTPUT_20261212T0323Z.txt) · [Audit bị chặn và probe hồi phục](FINAL_AUDIT.json).

## Mục tiêu và lượt chạy

Kiểm tra trên 20 cặp FOA 0–19 xem gói 10 spatial views, transport entity–relation và chi phí conflict bậc nhất có cải thiện loss/gradient hay không. Bốn nhánh × 20 cặp × 300 bước, epsilon 16, alpha 1, momentum 0; lane chẵn/lẻ cân bằng. Output hiển thị `phase=done`, `state=complete`, `80/80`, hai lane complete, thời điểm UTC 23:09:33 ngày 11/12, tức khoảng **06:09:33 (+07), 12/12/2026**, elapsed **5 giờ 07 phút 26 giây**. Đây là thời điểm hiển thị kết thúc, không phải timestamp mới của filesystem hiện tại.

## Số liệu hiển thị (đã làm tròn)

| Nhánh | D cuối ↓ | cos(O,L), bước 151–300 | Phục hồi entity | Phục hồi relation |
|---|---:|---:|---:|---:|
| Exp16, tham chiếu lịch sử | 0,1873 | — | — | — |
| A: 10V | 0,1741 | — | 0,708 | 0,621 |
| B: 10V + OT | 0,1702 | 0,0039 | 0,736 | 0,655 |
| C: 10V + ERT | **0,1698** | **0,0359** | **0,827** | **0,787** |
| D: 10V + CERT | 0,1720 | 0,0332 | 0,805 | 0,761 |

Tất cả là proxy của ba CLIP dùng để tối ưu. Không suy hiệu quả transfer hoặc chất lượng caption từ các số này. Đồ thị entity được tách thủ công từ caption LLaVA độc lập, không phải pipeline tự động.

## Gate theo thiết kế

| Giả thuyết | Kết quả hiển thị | Đối chiếu gate |
|---|---|---|
| H1: gói 10 view so Exp16 | **PASS**, n=20; ΔD=−0,0132 | Thấp hơn ít nhất 0,005. Gói triển khai cũng đổi target crop aggregation và dùng trọng số uniform thay dynamic; không cô lập tác dụng riêng số view. |
| H2: CERT giảm conflict | **UNCLEAR**, n=20; Δcos(D−B)=+0,0293; D>C ở 9/20 cặp | Chưa đạt +0,05 và 16/20. Δcos vẫn dương, nên chưa chạm tiêu chí FAIL “CERT không cao hơn OT”. |
| H3: CERT giữ bố cục so 10V | **PASS**, n=20; Δentity=+0,097; Δrelation=+0,140; ΔD=−0,0021 | Entity 17/20 và relation 17/20 vượt +0,05; đều đạt 16/20; D không xấu hơn 0,01. Giao của hai tập 17 cặp chưa được khôi phục, không gọi đó là cùng 17 cặp. |

Output báo danh sách thiếu/không hợp lệ của H2, H3 đều rỗng và ngưỡng số cặp cố định 16/20. Chưa lấy được dữ liệu từng cặp, ER reference hoặc khoảng bootstrap số cụ thể để tính lại độc lập; không đưa khoảng tin cậy suy đoán. Dòng tiêu đề output ghi bootstrap 2000 lần, seed 0, nhưng không đủ để xác minh CI khi raw đã mất.

## Thành phần conflict chưa chứng minh lợi ích

CERT giảm conflict mass trong transport so ERT: G **0,196→0,038**, O **0,067→0,012**. Nhưng cosine gradient local–O thực tế giảm **0,0359→0,0332**; phục hồi entity giảm **0,827→0,805**, relation **0,787→0,761**, và D xấu hơn khoảng **+0,0022**. Đây là chênh các trung bình làm tròn, chưa có CI ghép cặp.

ERT đang tốt hơn CERT ở các trung bình surrogate trên bảng. H3 đạt khi so CERT với nhánh A không chứng minh chi phí conflict của D hữu ích so C. Không coi H2 UNCLEAR là chứng minh ý tưởng sai hoàn toàn; đồng thời không gọi gate đi tiếp đã đạt. Không chạy thêm caption/judge hoặc đổi tham số để cứu kết quả trong lần kiểm tra này.

Held-out được output ghi **not_cached**; không có phép đo held-out mới. Các bước benchmark nếu thực hiện sau phải dùng caption clean target của chính từng VLM làm reference và gpt-4o-mini làm judge theo quy định repo.

## Artifact và provenance

- [Verifier trước chạy](exp26_verifier_v1.json): 81/81 CPU tests và input/graph/hash checks. Đây là kiểm tra code trước chạy, **không thay thế audit output sau chạy**.
- Runner đã triển khai: `h57_ops_cur_zz20261211T180005Z_exp26.py`; SHA256 `8b2b806a41ec165b150703547c035b78a35c1eac1492524483ea6c0a5f1a6d8a`.
- Bundle đã triển khai: `32154291e9e1ddc25b0588055e8394ff5536272a343e441ee4630b9e496aec0a`. Hash này lấy từ receipt triển khai/verifier, chưa rehash filesystem kết thúc.
- Output cũ báo ZIP đầy đủ 55.780.602 byte, SHA256 `ae2b09c5b07a159213aa37eff6e687140dddf40956b2876c9c8d0099d7bda73b`; ZIP light 33.368.562 byte, SHA256 `e69593c18d7629220b84b97ddad67ab58112964c3ad3f79edcc9e2b346490788`. **Chưa tải và chưa xác minh độc lập hai archive; không còn thấy chúng trong sandbox mới.**
- Probe read-only 03:26–03:29Z ngày 12/12: cwd `/marimo`, sandbox uptime 254–438 giây, thiếu `/marimo/exp26_cert_20261212/status.json`; tìm có giới hạn trong persistent cache/tmp không thấy archive hoặc summary. Không restart kernel, không rerun attack, không tải model weights local.

Cần khôi phục ZIP hoặc raw artifact để hoàn thành audit và đọc số từng cặp/CI. Báo cáo này giữ nguyên bằng chứng hiện có và ghi rõ phần chưa kiểm chứng.
