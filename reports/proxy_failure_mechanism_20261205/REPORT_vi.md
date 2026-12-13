# Vì sao loss/cosine tốt nhưng caption vẫn sai?

Mục tiêu là phân biệt các cơ chế có thể giải thích sự không tương ứng giữa surrogate optimization và caption AvgSim/ASR. Đây là phân tích cơ chế; không gọi một nguyên nhân là chắc chắn chỉ từ correlation, không chọn method theo judge trên các pair đã xem.

**Đã bổ sung đo thực trên MoLab:** [MDIAG01 results](MDIAG01_RESULTS.md), ba saved endpoints Exp16, không rerun attack/caption/judge. D parity khoảng10⁻⁸; finite step0,25pixel đo được D và frozen G+O có thể thay đổi ngược chiều ở hai hard cases. Đã tìm thấy các bước feasible giảm từng objective; chưa có bằng chứng local minimum là nguyên nhân caption failure. [Exp1 full raw curves đã khôi phục](E1_recovered_mean_curves.svg).

Phạm vi chính: Exp1/Exp16/Exp22 n20 (Qwen, InternVL, GPT-5), cộng bằng chứng riêng từ ledger new500 (Qwen, Gemma). Không gộp population, score hoặc protocol references của hai benchmark. [Review embedding/loss và literature](EMBEDDING_LOSS_REVIEW.md), [audit tối ưu](OPTIMIZATION_AUDIT.md), [protocol diagnostic mới](DIAGNOSTIC_PROTOCOL.md).

## 1. Cơ chế mạnh nhất: đang tối ưu observable khác với tiêu chí được chấm

Pipeline có ít nhất bốn đại lượng khác nhau:

1. G/O: surrogate cosine loss trên crop/photo và weights thay đổi theo bước.
2. D: full-image cosine distance với fused target cố định, sau update.
3. Representation của held-out encoders/VLM: không cùng encoder, preprocessing hoặc readout với surrogate.
4. Caption judge score: mức khớp giữa caption ADV và caption clean target của chính recipient.

Giảm loss ở bước1 không suy ra D giảm trong mọi bước. D giảm cũng không suy ra VLM nhận đủ object/action/attribute/relation. Đây là mismatch có ngay từ định nghĩa, không cần giả định optimizer bị lỗi hoặc mắc local minimum.

Về hình học, cosine chỉ là một scalar projection. Cho target unit q, mọi vector unit `a = c q + sqrt(1-c²) u`, với u unit và vuông góc q, có cùng cosine c. Các u khác nhau vẫn có thể mang feature khác nhau. Công thức này không khẳng định mọi a đều reachable trong epsilon-box, nhưng cho thấy một cosine cao không xác định duy nhất nội dung hoặc bảo đảm compositional correctness.

Bằng chứng thực tế: Exp16 pair00 cosine 0,824 nhưng Qwen score0,4; pair18 cosine0,759 nhưng cả ba model thành công. Exp22 pair00 có fused cosine khoảng0,835 nhưng mean judge0,4. Các caption khác nhau dù pooled similarity cao; chưa có semantic annotation độc lập để quy lỗi cho một coordinate cụ thể.

## 2. D không phải khoảng cách tới chính ảnh target trong image-only space

`q = (0,6 i + 0,4 t)/z`, với i là target-image unit feature, t là target-text unit feature, `z=sqrt(0,52+0,48rho)`, `rho=i·t`.

Ngay cả **clean target image** cũng có:

`cos(i,q) = (0,6+0,4rho)/sqrt(0,52+0,48rho)`.

Khi image/text không cùng hướng, cosine này nhỏ hơn1. Vì vậy D(clean target) thường không bằng0. Một vector ADV đi gần text/fusion hơn có thể làm D thấp hơn mà không khôi phục image semantics tốt hơn. Ngược lại, D còn dương không đủ kết luận ảnh chưa được tối ưu hoặc cần thêm steps.

Điều này không chứng minh fusion gây hại: text có thể bổ sung thông tin target. Nó chỉ yêu cầu đo riêng image cosine, text cosine và clean-target reference trước khi diễn giải fused cosine. MDIAG01 đo chính những đại lượng này, không đổi fusion.

## 3. Embedding anisotropy có thật ở study mới, nhưng chưa xác định là nguyên nhân failure

ANISO trong ledger có independent-pool evidence: unrelated-image mean raw cosine0,49/0,47/0,38; centered về gần0. Đây là common-mode, nên cosine lớn tuyệt đối không tương ứng trực tiếp với tỷ lệ semantic target được khôi phục.

Tuy nhiên, centering chưa qua tiêu chí cải thiện native-score association ổn định. Top10 dimensions giữ82–88% **mean vector** không đồng nghĩa chúng giữ82–88% pairwise cosine hoặc semantic information. Các run Exp1/16/22 không có raw population vectors để tự xác định hình học ấy giải thích bao nhiêu failure.

Kết luận: anisotropy là một đặc tính representation đã đo ở study riêng; chưa có counterfactual chứng minh sửa nó làm ASR tăng. Không tự thay whitening/centering trong attack dựa trên đặc tính này.

## 4. Transfer gap và nội dung chưa được encode đúng

Ledger new500 báo held-out target alignment có association với score ngoài surrogate fit (partial rho0,14–0,29). Surrogate và held-out source-residual geometry cũng khác nhau. Điều này hỗ trợ việc surrogate score chưa mô tả hết outcome; không đo được phần trăm failure do transfer gap.

Các thất bại caption gồm object substitution, source/context retention và mất binding/action/attribute. Global pooled cosine không có một constraint tường minh rằng “đúng object phải làm đúng action với đúng object khác”. ARO/Winoground là prior evidence về giới hạn composition của VLM, không là chứng minh case cụ thể của ta. Không đưa lại text grounding/concept/confuser vào optimizer từ nhận xét này.

Trong fusion, image/text gradients có thể conflict sau pullback qua encoder dù hai reference cosine dương. Muốn quy lỗi phải tách đúng normalization z, giữ weights/reference detach và đo **finite effect của bước thật**. Raw gradient cosine âm không đủ.

## 5. Loss trade-off có bằng chứng, nhưng chưa có causality tới caption

Exp22: local Euclidean trên unit patch p và detached q có gradient tương đương `−p·q`. Nó không tự tạo structure/binding loss. Local norm đủ mạnh và đổi khoảng8,26% update ở last50, không phải no-op.

Trên120 current-panel probes, local cải thiện local so với bước base ở120/120, nhưng G kém base84/120, O kém base115/120. Đây là **opportunity cost** đã đo. G vẫn giảm so trạng thái trước bước ở120/120; không diễn giải thành optimizer thường đi lên global loss.

Không có causal ablation chứng minh chính các trade-off đó tạo caption regression. Local target query/representation có thể không hữu ích, gradient strength có thể quá lớn, hoặc surrogate-only gains không transfer. Các khả năng đó cần kiểm tra tách biệt, không chỉ chỉnh lambda cho local nhỏ hơn rồi mặc định sẽ thắng.

## 6. Có phải local minimum hoặc optimizer bị đứng không?

Audit Exp16 không ủng hộ việc toàn pipeline thường xuyên bị đứng:

- Mean D vẫn giảm khoảng0,00930 trong100 bước cuối,0,00373 trong50 bước cuối;18/20 và16/20 pair tương ứng có gain dương.
- 17/20 pair có best D sau bước250.
- Mean64,14% visible pixel-channel elements vẫn thay đổi ở last50; không bị clamp khóa toàn ảnh.
- Hard pair10/16 vẫn cải thiện D trong50 bước cuối nhưng caption fail trên một recipient. Low score không đồng nghĩa curve đã plateau.

Các số đó là chuyển động/gain trên diagnostic, không chứng minh chưa có local optimum của EOT objective. Ngược lại, slope nhỏ hoặc jitter cũng không chứng minh local minimum. Objective G/O thay crop/photo/controller nên một đường log không phải một hàm cố định để áp trực giác stationary convergence.

Diagnostic mới giữ một panel cố định và thử các hướng feasible quanh saved endpoint. Nếu tìm được loss giảm, chỉ kết luận có candidate tốt hơn trong neighborhood đã đo. Không tìm được không chứng minh local minimum. Muốn kiểm tra basin/horizon mạnh hơn cần continuation và restart matched-budget trên objective được khóa, rồi đánh giá endpoint độc lập; chưa được suy từ một vài probes.

## 7. Noise và hard cases

Exp16 endpoint-only noise chưa giải thích proxy gap: lấy mean cosine50 bước cuối vẫn có Pearson với AvgSim khoảng0,095, so endpoint0,091. Best-observed cosine cũng chỉ0,104; caption đang là bước300 nên không biết best-proxy ảnh sẽ có caption tốt hơn.

Không có repeated caption/judge trên toàn Exp16 nên chưa phân rã evaluation noise. Một model fail nhưng model khác pass trên cùng PNG cho thấy recipient dependence, không tự chứng minh randomness. Case10 GPT là regression thực trong score đã lưu (baseline/E1 đều0,7, Exp160,4), còn case7/16 InternVL khó lặp lại ở các controls; không gộp tất cả thành pair-intrinsic hard cases.

New500 rule-based census có nhiều third-object substitutions, nhưng head-noun heuristic provisional. Không dùng nó như human annotation hoặc suy failure chủ yếu do một loss duy nhất.

## 8. Ma trận kết luận hiện tại

| Khả năng | Bằng chứng | Kết luận cho phép |
|---|---|---|
| Sai phép tính D | Chưa thấy sai công thức; cần endpoint readback/parity | Kiểm tra số học bằng diagnostic, chưa tự kết luận bug |
| Objective/monitor/benchmark khác nhau | Định nghĩa code và caption counterexamples | Đã xác lập sự không tương đương; chưa định lượng causal contribution |
| Transfer gap | Held-out bổ sung score information trong study riêng | Có hỗ trợ; chưa có cùng panel held-out cho mọi Exp1/16 failure |
| Anisotropy | Independent-pool common-mode evidence | Có thật trong instrument đó, chưa chứng minh là nguyên nhân failure |
| Gradient/loss trade-off | E22 finite probes, E16 component dots | Có mechanism; chưa gán được tác động caption |
| Pixel đóng băng | E16 movement/bounds | Không phải giải thích toàn cục được hỗ trợ |
| Local minimum | Chưa có restart/continuation counterfactual | Chưa xác định; curve nhỏ/jitter không đủ |
| Noise | Small sample/discrete score, repeatability còn thiếu | Có bất định; chưa biết tỷ lệ đóng góp |

## 9. Bổ sung thực nghiệm và artifact

Đã thực thi [MDIAG01](MDIAG01_RESULTS.md) theo [protocol](DIAGNOSTIC_PROTOCOL.md), chỉ dùng ba endpoint Exp16 có sẵn để đo geometry, exact image/text gradient split và finite-neighborhood effects. Không chạy lại benchmark, không sinh lại captions/judge, không đổi ảnh chính. Raw kết quả và checks lưu riêng; không dùng protocol thay bằng chứng execution.

Exp1 raw logs đã được tìm thấy trong persisted cache MoLab, khôi phục và xác minh đủ20pair/6.000dòng. Đã vẽ loss curves gốc trong báo cáo này; không dùng interpolation từ compact aggregates như một run mới.
