# Protocol Exp8–Exp11: actual-step attribution và đối chứng tối ưu

Đăng ký trước chạy model ngày 02/12/2026, theo yêu cầu triển khai của người dùng. Mục tiêu vượt đồng thời AvgSim/ASR≥0,5 của baseline LocalOT và Exp1 trên benchmark caption FOA; chưa có bằng chứng phương pháp mới đạt mục tiêu. Prototype convex projection/PCGrad không được nhận là thuật toán mới. Novelty candidate nằm ở đo/kiểm soát bước pixel thực tế của pipeline OSRT, cần đối chứng và review rộng hơn.

## Bất biến bắt buộc

Gốc là `src/exp/exp1_osrt_no_ot`. **Giữ ADV random crop** và target crop, cùng seed, năm brightness/RGB views, singleton LLaVA bank, fusion0,6/0,4, ba surrogate/revision, global weighted model sum, OSRT model mean, beta1 không decay, epsilon16/255, momentum0,300 bước và historical two-stage model weights. Không thêm resolution, text loss, whitening hoặc patch feature. Delta cùng kích thước source. Giá trị weights có thể đổi theo quỹ đạo mới; không đổi công thức/reward controller.

## Arms

| ID | Can thiệp | Dữ liệu |
|---|---|---|
| E8_OSRT_actual_step_audit | Exact update Exp1 alpha1; thêm log actual-step derivatives và same-view finite probes | Hai cặp0000/0001 ×300, diagnostic; reuse Exp1 endpoint scores, không gọi baseline mới |
| E9_OSRT_feasible_step_projection | Chiếu actual baseline step lên hai halfspaces gG·d≤0,gO·d≤0 và box alpha/delta, không sign lại | 20 cặp0000–0019 ×300 nếu evidence gate đạt |
| E10_OSRT_PCGrad_sign | Symmetric two-objective PCGrad từ original G/O, rồi sign/clamp như baseline | 20 cặp; matched comparator, không novelty |
| E11_OSRT_half_step | Exp1 alpha0,5, các phần khác giữ nguyên | 20 cặp; movement-size control, có căn cứ diminishing returns/jitter ở log Exp1 |

Exp9 nếu baseline step đã khả thi phải trả đúng bước baseline. Float64 constraint normals, convergence tolerance ghi trong protocol/code; không hội tụ trả zero và log fallback. Zero-step có thể là nghiệm thật khi các mục tiêu đối nhau; không khẳng định common strict descent luôn tồn tại. Giữ delta-only projection của Exp1; image clamp vẫn ở photo/normalizer/save.

Exp10 dùng G'=G−min(G·O,0)O/||O||² và O'=O−min(G·O,0)G/||G||²; các mẫu số có guard và projection dùng original gradients, không dùng G' thay G khi tính O'. Không gọi đây là bản đầy đủ cho mọi multi-task PCGrad setting; nó là đối chứng đối xứng hai objective, đã định trước.

## Log và probe

Mỗi bước ghi raw losses/weights, crop/photo geometry, gradient norms/cosines, `gG·d0`, `gO·d0`, actual executed d, `gG·d`, `gO·d`, blocked/actual-change fractions, solver residual/iterations/fallback và movement differences. Ghi normalized directional cosine với zero-norm null, không tự gán zero là orthogonal. Tọa độ pixel-channel delta khác pixel trong ảnh visible sau image clamp.

Tại bước1/10/50/150/299, đánh giá candidate trước/sau trên **cùng views, target references và detached model weights đã tính**, không gọi controller lần nữa hoặc ghi history. Alpha/beta không đổi do probe. Do bước hữu hạn và crop đổi, first-order constraints không bảo đảm loss decrease thực; finite probes kiểm tra điều này. Fixed full-image distance tiếp tục là diagnostic, không tiêu chí tự chọn PNG tốt nhất. Log overhead probe riêng.

## Gate và trình tự

1. Review source độc lập và CPU arithmetic checks: E8/E1 gradient/update/PNG parity, analytic E9 projection, box/zero/opposed/fallback, E10 original-vector semantics, E11 alpha. Không pretrained local.
2. MoLab smoke nhỏ từng arm; verifier đúng identity/steps/epsilon và checkpoint archive đọc lại CRC/memberSHA/receipt/code/PNG. Giữ lịch sử Exp1–7 và notebook progress gọn.
3. Chạy E8 diagnostic hai mẫu. Trước long run, ghi bảng actual-step harm và finite probes; không dùng raw cosine conflict làm bằng chứng thay thế. Khóa gate trước pilot: bước harmful nếu một component có `gk·d0 > 1e-6 ||gk|| ||d0||` khi norms khác0; gate đạt nếu union G/O harmful ít nhất5% của600 bước **và** ít nhất một same-view finite probe xác nhận component tương ứng tăng loss hơn1e-5 objective units. Đây là ngưỡng vận hành định trước, không phải theorem/literature guarantee. Nếu không đạt, không đưa E9 thành main hypothesis, không chạy lại để săn kết quả. Không chọn gate từ điểm judge.
4. Có căn cứ thì queue E9/E10/E11, cùng20pairs/seed0/300steps. Nếu gate fail, E11 vẫn là control được hỗ trợ bởi jitter cũ; E9/E10 ghi rejected/not launched thay vì âm thầm thay lý do. Mọi điều chỉnh gate phải ghi trước production và không dựa judge.
5. Sau attack: Qwen3-VL, InternVL3 và GPT-5 caption; gpt-4o-mini judge với chính caption clean-target của mỗi VLM. Exact reuse reference + LocalOT captions/scores từ fixed E1 cache. Không chạy lại baseline attack hoặc caption/judge baseline. Exp1 scores join exact identity; báo paired gains đối với cả Exp1 và LocalOT.

N20 đã xem là exploratory; không đủ claim novel/SOTA. Thành công sơ bộ phải xét cả AvgSim và ASR, từng model/pair, runtime và correction rate; cần independent FOA pairs/seeds để xác nhận. Không dùng held-out encoder hoặc victim judge trong optimizer/tuning.
