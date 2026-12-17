# Exp31 • ERT 200 cặp và tuning tham số trên 100 cặp

Ngày 14/12/2026, múi giờ Asia/Bangkok. Kế hoạch do GPT-6.1 Sol High xây dựng theo yêu cầu người dùng. Code và notebook được giao cho GPT-6 Luna. Đây là kế hoạch và hợp đồng chạy, trạng thái thực thi thực tế nằm trong EXECUTION_STATUS_vi.md.

**Mục tiêu nghiên cứu.** Tái lập ERT gốc trên 200 cặp FOA với ngân sách 300 bước và khảo sát độ nhạy riêng của năm tham số gradient, loss và feature trên 100 cặp. Kiểm tra liệu kết quả sàng lọc 8 cặp ở 50 bước còn giữ được ở cỡ mẫu và ngân sách lớn hơn. Phương pháp, augmentation và giao thức đánh giá lấy từ Exp28, chỉ các tham số khai báo trong bảng được thay khi tuning.

## 1. Kết quả Exp30 dùng để lập kế hoạch

Đã kiểm lại ZIP thật bằng `reports/exp30_ert_tuning_20261213/verify_parameters.py`. Kết quả PASS đủ 88 receipt, 4.400 bước, 11 cấu hình × 8 cặp, ngân sách 50 bước. ZIP `parameters_full88.zip` SHA256 `32a260bbabd4ca0e67b7a7f635a9cf483f73f0311143dba8bac47b4bfa362539`; release `fd4ad062e9681c68605472bc5a59469645e1ec1897f83fab12efd1f33800d3c4`. Summary SHA256 `c3ecc406e97532c1497c55b4ec0b2d83c81ab2a7cecebc8a81f3af1387f074e4` khớp tệp hiện có.

| Cấu hình | D panel trung bình ↓ | ΔD so với baseline | Số cặp D thấp hơn / bằng / cao hơn |
|---|---:|---:|---:|
| lambda_low | 0,21373349 | −0,00209830 | 4 / 0 / 4 |
| rho_high | 0,21418502 | −0,00164677 | 5 / 0 / 3 |
| heat_tau_high | 0,21471474 | −0,00111705 | 4 / 0 / 4 |
| entity_mass_low | 0,21521538 | −0,00061641 | 4 / 0 / 4 |
| baseline | 0,21583179 | 0 | 0 / 8 / 0 |
| rel_cost_low | 0,21626932 | +0,00043753 | 2 / 0 / 6 |
| rel_cost_high | 0,21710118 | +0,00126938 | 3 / 0 / 5 |
| lambda_high | 0,21710343 | +0,00127164 | 2 / 0 / 6 |
| rho_low | 0,21780622 | +0,00197443 | 3 / 0 / 5 |
| entity_mass_high | 0,21815835 | +0,00232655 | 2 / 0 / 6 |
| heat_tau_low | 0,21922311 | +0,00339132 | 3 / 0 / 5 |

Khoảng bootstrap mô tả 95% của lambda_low−baseline là [−0,00442361; −0,00012473], lấy mẫu lại 8 ID cặp, 10.000 lần, seed 0. Đây là một trong mười phép so sánh sau sàng lọc và chưa hiệu chỉnh nhiều phép thử. Lambda_low đứng đầu ở 6/8 lần bỏ một cặp. Bỏ cặp 21 thì entity_mass_low đứng đầu, bỏ 26 thì heat_tau_high đứng đầu. Entity/relation cosine của lambda_low là 0,64734/0,66399, thấp hơn baseline 0,65602/0,67413. Kết quả gợi ý giảm trọng số quan hệ có thể giảm D trong panel, chưa chứng minh giữ cấu trúc tốt hơn hoặc tăng caption transfer.

Vì thứ hạng chưa ổn định, giữ đủ 11 cấu hình đã khai báo. Không ghép các mức đứng đầu vào một cấu hình mới. Kết quả 50 bước không được dùng thay endpoint 300 bước. Chưa có AvgSim hoặc ASR của lưới Exp30.

## 2. Cohort và đầu vào

Chọn numeric FOA ID 0–199 cho ERT200. Tuning dùng đúng 0–99, là tập dev đã quan sát trong Exp26–28 và chứa tám cặp Exp30 20–27. Người dùng chỉ định cỡ mẫu; chọn các khoảng ID này là quyết định thiết kế của AI, cần công khai trong báo cáo.

- ERT200 sinh một ảnh attack cho mỗi cặp, cấu hình gốc, 300 bước.
- Tuning100 gồm baseline và mười biến thể OFAT trên cùng 100 cặp. Baseline 0–99 lấy từ job ERT200, không chạy lần thứ hai nếu fingerprint khoa học khớp.
- Như vậy có 200 + 10 × 100 = **1.200 pair–config endpoint** và **360.000 bước** ở ngân sách 300. Tuning riêng có 1.100 endpoint khi tính cả baseline được dùng chung.
- Báo riêng ERT gốc trên 0–99 và 100–199. Không dùng 100–199 để chọn tham số. Tập 100–199 hiện chỉ có ERT gốc, nên chưa có phép so sánh cấu hình tuning trên tập mới. Muốn kết luận cấu hình được chọn cải thiện transfer trên tập mới phải có phép đánh giá ghép cặp bổ sung sau khi khóa, nằm ngoài 1.200 task hiện tại.

Mapping dùng numeric stem i→i từ `datasets/resources/images/bigscale/nips17/` và `datasets/resources/images/target_images/1/`, Resize cạnh ngắn 224 BICUBIC rồi CenterCrop224 theo Exp29. Không dùng thứ tự sort từ điển. Mỗi ảnh canonical PNG cần hash tệp và hash RGB. Giữ canonical 0–99 khớp bản Exp28 đã kiểm, không ghi đè khi khác hash.

Bank phải là LLaVA độc lập, gồm caption nguồn lẫn đích, khóa theo hash RGB và protocol. Graph 0–99 lấy từ bản Exp28 đã audit. Chưa có bằng chứng trong tài liệu hiện có rằng bank/graph 100–199 đã hoàn tất. Executor kiểm inventory MoLab trước, tái dùng phần có hash khớp. Nếu thiếu thì tạo bank LLaVA trực tiếp trên MoLab, sau đó tạo graph từ caption đó và kiểm nội dung trước khi phát hành. Không dùng caption của VLM đánh giá hoặc tự thêm entity/relation không được bank nêu. Cạnh trống hợp lệ, L_R=0 và relation cost=0 cho cặp không có cạnh, vẫn giữ cặp trong mẫu số.

Tuning 0–99 có thể chạy độc lập với quá trình chuẩn bị bank/graph 100–199 vì đã có input cũ. Fingerprint từng task phải dựa vào input và graph của chính cặp, để bổ sung cohort không làm vô hiệu endpoint đã hoàn thành.

## 3. Phương pháp cố định và lưới tuning

Giữ ba surrogate CLIP B/16, B/32, LAION g/14 cùng revision Exp28; uniform ensemble, fusion 0,6 image + 0,4 text; OSR, hook, token layer, normalization, 10 photo/crop views, target crop averaging, seed 2023. Photo dùng scale (0,25; 0,5; 1; 2; 4) lặp hai lần, gain RGB trong [0,5;1,5], cùng thứ tự RNG và clipping. Giữ L∞≤16 mức pixel, alpha1, momentum0, projection khả thi, 300 bước.

Gradient g = g_G + g_O + ρ ||g_G+g_O||/max(||g_L||, ε_num) × g_L. Local loss L_E + λ_R L_R. Giữ Sinkhorn ε0,1, 30 vòng, độ nới lỏng0,5, patch exponent0,5/(0,5+0,1), hai vòng relation. Zero gradient dùng nhánh xử lý như mã gốc. Không bổ sung loss thuộc tính hoặc vai có hướng trong Exp31.

| Cấu hình | Thay đổi duy nhất so với baseline |
|---|---|
| baseline | ρ0,30; λ_R0,50; relation cost0,50; heat τ0,50; entity mass0,60/scene0,40 |
| rho_low / rho_high | ρ0,15 / 0,45 |
| lambda_low / lambda_high | λ_R0,25 / 0,75 |
| rel_cost_low / rel_cost_high | relation cost0,25 / 0,75 |
| heat_tau_low / heat_tau_high | heat τ0,25 / 1,00 |
| entity_mass_low / entity_mass_high | entity mass0,40 / 0,80, scene mass là phần còn lại |

Từng cấu hình chạy trong process riêng để global constants không rò giữa task. Entity và scene mass tổng bằng 1, thay scene mass là hệ quả của cùng một yếu tố độc lập. Không thay solver ε vì default argument của hàm đã bind lúc import, thay ε cần hợp đồng riêng.

Phép đo cố định như Exp30. Primary D là trung bình 1−cosine tới fusion target cố định qua ba surrogate và panel gồm ảnh đầy đủ + bốn crop cố định. E/R dùng cấu trúc measurement dựng ở τ0,5, entity0,6/scene0,4 và relation cost0,5 cho mọi cấu hình. Các hằng số đo được khôi phục trong finally. Chỉ surrogate chọn tham số, held-out đo sau khi khóa.

## 4. Phép kiểm, lựa chọn và thống kê

Khóa input manifest, bank, graphs, code release, revisions và grid trước attack. Trước batch dài, đối chiếu cấu hình baseline với mã Exp28 trên cùng input, cùng budget ngắn. Kiểm invariant augmentation và RNG, valid RGB224, PNG hash, L∞ từ RGB nguồn, trajectory liên tiếp/hữu hạn, đúng cấu hình trong protocol, E/R reference cố định. Tiếp tục từ checkpoint phải cho endpoint tương đương với lượt không ngắt trong sai số số học đã ghi, PNG phải khớp nếu cùng deterministic execution. Kiểm trên MoLab, không nạp pretrained local.

Tất cả cấu hình cần endpoint300 trên đúng 100 cặp mới xếp hạng chính. Có thể lưu/báo panel ở50,100,200 để mô tả quỹ đạo và liên hệ Exp30, không loại nhánh hoặc đổi bước dựa vào điểm giữa chừng. Không dừng sớm vì D tạm xấu. Chỉ dừng vì resource, dữ liệu hoặc sự cố, ghi task chưa hoàn tất.

Với mỗi trong mười nhánh, tính ΔD_i = D_variant_i − D_baseline_i trên 100 cặp. Báo trung bình, median, CI95 bootstrap ghép cặp theo ID cặp 10.000 lần seed0, số thắng/hòa/thua, E/R và hash endpoint trùng baseline. Báo Holm điều chỉnh mười p-value permutation ghép cặp nếu kiểm định ưu thế. CI mô tả không tự trở thành CI đồng thời. Xếp hạng theo mean D, đồng điểm theo ID và ghi hòa. Báo độ nhạy khi bỏ từng cặp và kết quả riêng 20–27 so với 92 cặp còn lại. Không gọi 92 cặp độc lập với mọi nghiên cứu trước.

Gọi một thay đổi là ứng viên nếu ΔD<0, CI có cận trên<0, kết quả kiểm định nhiều phép so sánh được báo và hiệu ứng không phụ thuộc một cặp. Nếu không nhánh đạt, giữ ERT gốc. Cấu hình tốt nhất trên dev vẫn có thiên lệch chọn mẫu, không là chứng minh transfer. OFAT không ước lượng tương tác và không cho tối ưu toàn cục.

## 5. Lịch MoLab và ngân sách

Exp30 thực chạy 4.400 bước trong 3.625 giây với ba worker, khoảng 1,214 bước/giây tổng. Nội suy 360.000 bước là **82,4 GPU giờ theo thời gian thực của một GPU tương tự**, chưa gồm bank LLaVA, load/checkpoint/export và thay đổi tài nguyên. Đo lại tốc độ ở smoke mới. Không dùng 82,4 giờ như cam kết.

ERT200 riêng cần khoảng13,7 giờ nếu cùng throughput, đã vượt một phiên12 giờ. Chia baseline thành bốn shard50 cặp, khoảng3,43 giờ/shard. Mỗi cấu hình tuning100 cặp khoảng6,87 giờ, chia hai shard50 khoảng3,43 giờ/shard. Chia shard là đơn vị lưu/tiếp tục, không là giả thuyết riêng.

Scheduler luôn kiểm thời gian phiên thực tế, chỉ nhận shard/cặp mới khi đủ thời gian còn lại theo tốc độ đo gần nhất và buffer ít nhất30 phút. Dùng ngân sách chủ động khoảng9–10 giờ/phiên, drain trước hạn. Không giả định notebook hiện tại còn trọn12 giờ. Ba worker là mức đã dùng khoảng68GB trên GPU98GB ở Exp30, executor phải đo VRAM và throughput hiện tại, giảm lane nếu cần. Không mở nhiều GPU/session song song nếu chưa có tài nguyên thực tế và cơ chế lưu đã xác minh.

Ưu tiên baseline0–99 để có đối chứng dùng chung, sau đó baseline100–199 khi input mới khóa. Các shard tuning0–99 có thể được xếp trong khi bank100–199 đang được chuẩn bị nếu tài nguyên cho phép. Không để caption LLaVA và ba attack worker cạnh tranh VRAM không kiểm soát.

## 6. Lưu trữ, fingerprint và resume

Không chỉ dựa vào sandbox. Sau mỗi pair hoàn tất, đóng PNG/receipt/trace, tạo object ZIP chứa bytes ảnh thật, member hashes, protocol, input hashes, không chứa model weights, credential hoặc .env. Upload tới nơi lưu đã xác minh, đọc lại SHA256 và CRC trước khi ghi COMPLETE_DURABLE. Drive root đã được người dùng chỉ định trong Exp29 là `1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2`. Nếu Drive adapter chưa sẵn, giữ trạng thái thực tế và dùng bản mirror ngoài sandbox đã kiểm readback để bảo toàn artifact, không gắn nhãn Drive thành công.

Checkpoint giữa pair mỗi50 bước hoặc tối đa5 phút, gồm delta float32, next step, RNG states, previous gradient/direction, diagnostic deques/counters, trace offset/hash, elapsed và task fingerprint. Checkpoint không chứa weights. Nếu adapter chưa có exact intra-pair resume, công khai chỉ resume ở biên pair, pair dở chạy lại từ đầu, không giả mạo resume50. Ngừng nhận task khi lưu ngoài sandbox lỗi hoặc backlog quá3 pair/5phút.

Identity khoa học của task gồm method version, parameter values, source/target RGB, bank/graph của cặp, seed, revisions, preprocessing, objective và tổng bước. Cohort, shard, lane, session, file path và thời gian không đổi identity. Protocol release có thể khác, cần manifest alias nguồn để baseline0–99 dùng lại an toàn. Đối chiếu task identity, không chỉ tên config. Các endpoint Exp30 chỉ50 bước và input release cũ, giữ làm pilot, không dùng làm endpoint300. Người dùng yêu cầu chạy lại ERT200, đây là lượt tái lập mới có provenance liên kết Exp28, không ghi đè kết quả lịch sử.

## 7. Phạm vi benchmark và novelty

Nếu sau này caption/judge được thực hiện, mỗi VLM tự caption clean target làm reference của chính nó. gpt-4o-mini so reference với caption của cùng VLM trên ảnh attack. Bank LLaVA luôn độc lập. Tái dùng reference/score chỉ khi đúng hash ảnh và protocol. Held-out CLIP-L/14-336, SigLIP2-base, SO400M chỉ đo sau tối ưu, không calibrate hoặc chọn tham số. Các notebook attack không tự kích hoạt caption API trả phí khi chạy cell setup.

Exp31 kiểm độ nhạy và tái lập ở quy mô lớn hơn. Chưa tạo phương pháp mới. IAU-FOA đã có local OT/augmentation, DFRA đã có relational alignment, còn ERT gốc đã có entity/relation transport. [NOVELTY_vi.md](../exp30_ert_tuning_20261213/NOVELTY_vi.md) giữ đối chiếu sáu paper. Không gọi tuning hoặc một mức λ mới là novelty độc lập. Không chạy lại PRAF, optimizer grid Exp19 hay ablation Exp29 trong phạm vi này.

Sau khi hoàn tất, cập nhật kết quả, số task đủ/thiếu, tham số đã khóa, mức hash audit và giới hạn đo trong summary của reports. Không nâng kết quả surrogate thành AvgSim/ASR.
