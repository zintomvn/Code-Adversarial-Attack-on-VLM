# Cơ sở thực nghiệm cho thiết kế alignment chỉ dùng ảnh

**Mục tiêu nghiên cứu:** cải thiện ASR và mức tương đồng caption trên cùng các cặp FOA, bằng surrogate image encoders; không dùng text, concept bank hoặc caption của model đánh giá trong objective mới. Benchmark vẫn chấm caption adversarial so với caption clean target của chính VLM tương ứng. Đây là audit dữ liệu đã có, không phải một attack mới hoặc phép encode bổ sung.

## Những gì đã đo, và những gì chưa đo

| Phát biểu | Bằng chứng thực tế | Phạm vi kết luận |
|---|---|---|
| “Clean source và clean target image cosine rất cao” | Chưa tìm thấy bảng raw image-only source–target cosine tại delta=0 trong các artifact được kiểm tra | Không lấy D sau bước 1 hoặc cosine ADV cuối làm giá trị clean ban đầu |
| “Target-image cosine cao nhưng caption chưa tốt” | E12–14 lưu cosine image-only ADV–target **sau update**, full ảnh, ba CLIP; xem bảng dưới | Đã quan sát proxy–transfer gap; không xác định nguyên nhân hình học |
| “Image–text matched cosine thấp hơn image–image” | Full-target image–text rho được **suy ngược đại số** trong `fusion_geometry_inference.json`: mean .31215, min .22613, max .40900, 20 target × 3 model | Đây là cross-modal matched cosine; không phải random image similarity, covariance hoặc chứng minh anisotropy |
| “Anisotropy của các run đã được xác nhận” | Không lưu raw vectors, mean direction trên population, covariance spectrum/effective rank, random-pair similarity hoặc hubness | Chưa đo. Norm=1 và cosine cao/thấp không đủ xác nhận hoặc loại trừ anisotropy |
| “Modality gap gây thất bại” | Không có population-level image/text distributions hoặc counterfactual loại riêng gap | Chưa đo quan hệ nhân quả; pipeline image-only sẽ bỏ cross-modal fusion nhưng không tự sửa anisotropy image encoder |

Audit source `attack.py` xác nhận E15/16/18 khởi tạo `delta=0`, nhưng chỉ ghi `fixed_distance_after` sau update; reference đó là normalize(.6 image(target)+.4 text). Như vậy `1-D(step1)` vừa không phải clean-state vừa không phải image-only. Source fusion dùng cả source image và source text; các full/crop cosine trong view log cũng so với fused target. Không thể tách duy nhất image-image cosine từ một scalar fused cosine.

E12–14 có `post_full_image_target_cosines`, `post_full_image_text_cosines`, `post_full_image_source_cosines` nhưng đều **post-update**. Có thể biết ADV gần target và xa source đến đâu tại các bước được ghi; không suy ngược clean source–target cosine duy nhất từ hai cosine ADV đó. Chênh lệch hai cosine cũng không phải khoảng cách hình học source–target.

## Proxy–transfer gap có bằng chứng mạnh hơn giả thuyết anisotropy

| Arm, n=20 | ADV–target image cosine cuối | ADV–source image cosine cuối | Caption AvgSim |
|---|---:|---:|---:|
| E12 | .88548 | .42317 | .7200 |
| E12C | .88153 | .41754 | .6967 |
| E13, alpha .5 × 600 | .88479 | .41286 | .7067 |
| E14, alpha 1 × 600 | .88232 | .40965 | .7483 |

E13 có target-image cosine cao hơn E14 một chút nhưng caption thấp hơn .04167. Vì vậy chọn objective chỉ theo việc đẩy raw image cosine cao hơn chưa có bằng chứng là đủ. E12C cũng **chưa phải image-only pipeline**: G bỏ text attraction nhưng target/source fusion vẫn nằm trong OSRT và controller; không dùng kết quả đó để kết luận toàn bộ image-only đã thất bại.

Đối với E15/16/18, quét đủ 18.000 dòng cho thấy tương quan giữa fixed fused cosine cuối và mean judge theo 20 cặp chỉ Pearson .0906/.0906/.1268. E18 có D cuối thấp hơn E16 nhưng caption thấp hơn. Các con số không chứng minh cosine vô dụng; chúng chỉ bác bỏ việc coi scalar proxy là thước đo semantic transfer đầy đủ.

## Gradient conflict tồn tại; bằng chứng “xung đột gây thất bại” yếu hơn

Ở E12–14, late50 mean cos(G,O) từ −.0712 đến −.1313; bỏ O tại cùng trạng thái làm khoảng 11.87–13.13% phần tử update thay đổi. OSRT thực sự ảnh hưởng quyết định pixel, dù norm G lớn hơn O. LOO là counterfactual **một bước**, không chứng minh toàn bộ lợi ích/thiệt hại ASR của O.

Quét đủ 6.000 bước mỗi arm E15/E16/E18:

| Arm | Tỷ lệ view-pair cosine âm, có định nghĩa | Actual step ascent của G | Actual step ascent của O |
|---|---:|---:|---:|
| E15 | 23.16% | .0167% | 1.3833% |
| E16 | 12.60% | .0167% | 1.5000% |
| E18 | 10.97% | 0% | 2.2000% |

Actual ascent ở đây là cos(g, delta_after−delta_before)>1e−6, đạo hàm bậc nhất trên bước thực; chưa phải finite-step loss increase. View conflict không thường xuyên chuyển thành hướng update làm G/O tăng. Do đó không có cơ sở để mặc định thêm PCGrad hoặc projection solver là sửa đúng vấn đề chính. Norm lớn hơn cũng không đồng nghĩa view quyết định nhiều pixel: E15/E16 view 4 có norm lớn nhất nhưng LOO-update fraction thấp nhất.

## Pixel chưa “đứng hết ở epsilon”; valid-domain là cơ chế đã đo được

Tất cả 18.000 dòng giữ L∞≤16, không có gradient ngoài crop union. E15 dùng union100% qua năm crop nhưng không bỏ crop; E16/E18 mean union68.02%.

| Arm | Mean delta update changed | Mean visible update changed | Raw source+delta out-of-range sau update | Outward blocked |
|---|---:|---:|---:|---:|
| E15 | 88.90% | 87.82% | 4.2863% | 4.5181% |
| E16 | 64.71% | 64.71% | 0% | 3.3083% |
| E18 | 63.62% | 62.83% | 3.5529% | 2.7026% |

Đếm pixel-channel elements, không phải pixel RGB độc lập. E16 chiếu vào cả epsilon-box và valid-image box nên loại hidden out-of-domain perturbation, và visible update khớp delta update. Với E15/E18, encoder/photo/save clamp che một phần delta. Đây là thay đổi cơ chế thật; chưa đủ gán gain caption của E16 cho riêng cơ chế đó. Pixel ở biên vẫn có thể di chuyển vào trong; bound occupancy không phải phần pixel đóng băng.

E16 đạt AvgSim .74333 so với E1 .73833 và Local OT .73000, nhưng lợi thế so với Local OT tập trung ở InternVL; GPT-5 giảm. So E1, E16 mất ASR ở InternVL pair7/16 và GPT pair10. Vì vậy hợp lý dùng E16 làm control thực dụng về miền pixel, đồng thời giữ E1 làm control độc lập; chưa hợp lý tuyên bố E16 là lời giải semantic đã ổn định.

## Hệ quả cho một thiết kế image-only có thể bác bỏ

1. **Khóa định nghĩa image-only trên toàn graph:** G, OSRT source/target direction và controller đều dùng image features; caption chỉ để chấm endpoint. Chỉ bỏ một text term sẽ không đủ. Thay đổi này khác E1/E16, phải ghi rõ là một can thiệp mới.
2. **Đo clean image separation trước khi chọn geometry:** unit source–target cosine tại delta0, matched target-self, mismatched-image distribution và target-versus-independent-gallery margin. Source–target gần nhau có thể do nội dung thật; một vài cặp cao không chứng minh common-direction pathology.
3. **Nếu cần sửa anisotropy, cần calibration image bank độc lập:** lưu projected/raw features và mean/covariance/effective rank trên bank, validation riêng; so target retrieval trước/sau transform. Không fit whitening hoặc chọn dimensions trên 20 target hoặc theo judge. Chưa có dữ liệu này trong run hiện tại.
4. **Giữ measurement và optimization tách vai trò:** surrogate CLIP tối ưu; held-out VLM/encoders đo; clean target caption vẫn là reference. Không dùng judge/caption lỗi hiện tại làm negative/concept để tối ưu lại chính tập benchmark.
5. **Đánh giá thành phần bằng endpoint đối chứng**, không chỉ proxy hoặc raw-gradient agreement: giữ crop, five-view operator, budget, valid-pixel projection, seed và scoring cache; thay geometry từng bước. Tránh đổi cùng lúc loss, target reference, spatial support và optimizer rồi gán hiệu quả cho một thành phần.

Đây là ràng buộc thiết kế từ bằng chứng, không phải công thức attack đã được kiểm nghiệm hay đảm bảo tăng ASR. Các kết luận không có vector/finite probe được đánh dấu rõ thay vì bù bằng suy diễn.

## Provenance

- [SHA-256 từng nguồn audit](empirical_sources_sha256.json).
- [Lý thuyết và ranh giới anisotropy/fusion](../anisotropy_fusion_text_loss_20261202.md): literature review, không phải geometry measurement của dataset này.
- [Suy ngược matched target image–text cosine](../cross_experiment_eda_20261202/fusion_geometry_inference.json): fit đại số, có residual/conditioning/fold checks; không raw-vector measurement.
- [Geometry metrics E12–14](../gradient_embedding_research_20261203/logged_geometry_metrics.json): 36.600 dòng của 82 run, trong đó E12D chỉ hai mẫu; không trộn pilot với n20 production.
- [Quét toàn bộ E15/16/18](../final_log_problem_audit_20261204/group_e15_e18.json): 18.000 dòng, 60 SHA nguồn; digest `51c0a1791855b2c418b49b6db02a93a41838b60b292d030b65509a8ecef95032`.
- Source implementations: `src/exp/exp15_18_support_optimization/attack.py`, `src/exp/exp12_calibrated_alignment/attack.py`.
