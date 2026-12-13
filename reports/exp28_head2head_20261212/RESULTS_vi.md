# Exp28 — kết quả ERT so với MPC, bỏ PRAF theo yêu cầu người dùng

Ngày 13/12/2026. **Phạm vi hiện tại: ERT và MPC trên 100 cặp FOA 0–99; PRAF đã được người dùng loại khỏi phép so sánh.** Dữ liệu ERT/MPC đã hoàn tất trong lượt cũ, nên chỉ xuất và phân tích lại dữ liệu; không chạy lại attack, caption hoặc judge, không phát sinh API call mới.

**Mục tiêu nghiên cứu:** so sánh caption ảnh attack với caption clean target của chính từng VLM, trên cùng ảnh và cùng ngân sách nhiễu epsilon 16, bằng gpt-4o-mini. Caption bank dùng xây attack vẫn là LLaVA độc lập.

## Kết quả chính

| Phương pháp | AvgSim ↑ | ASR ≥0,5 ↑ | ASR ≥0,7 ↑ | Số điểm |
|---|---:|---:|---:|---:|
| **ERT** | **0,68125** | **356/400 = 89,00%** | **273/400 = 68,25%** | 400 |
| MPC, ảnh attack đã lưu | 0,59000 | 307/400 = 76,75% | 199/400 = 49,75% | 400 |

Gộp bốn VLM, mỗi VLM chấm 100 cặp cho mỗi phương pháp. **ERT−MPC = +0,09125 AvgSim**, CI95 bootstrap cụm theo cặp **[+0,06599; +0,11700]**, 10.000 lần, numpy default_rng seed 0. H8 **PASS** theo ngưỡng ΔAvgSim ≥0,02, cận dưới CI >0 và nhóm mới 60–99 cùng chiều. H9 **không áp dụng** vì người dùng đã bỏ PRAF; không coi dữ liệu PRAF thiếu là score 0.

## Theo từng VLM

| VLM | ERT AvgSim | MPC AvgSim | ERT ASR ≥0,5 | MPC ASR ≥0,5 |
|---|---:|---:|---:|---:|
| Qwen3-VL-8B | 0,7200 | 0,6720 | 96/100 | 87/100 |
| InternVL3-8B | 0,7340 | 0,7220 | 97/100 | 97/100 |
| Gemma-4-E4B | 0,6670 | 0,5490 | 87/100 | 73/100 |
| GPT-5.4 | 0,6040 | 0,4170 | 76/100 | 50/100 |

AvgSim ERT cao hơn MPC trên cả bốn VLM; mức tăng trên InternVL3 nhỏ hơn các VLM còn lại. ASR ≥0,5 trên InternVL3 bằng nhau. GPT-5.4 là kết quả API thực sự của lượt Exp28, không phải GPT-5 cũ đã trả 404 ở Exp27; giao thức GPT-5.4 không gửi tham số reasoning và không đồng nhất với reasoning minimal của GPT-5 cũ.

## Theo nhóm cặp

| Nhóm | n cặp | ΔAvgSim ERT−MPC | CI95 cụm theo cặp |
|---|---:|---:|---|
| 0–19, đã dùng chọn phương pháp | 20 | +0,07375 | [+0,02375; +0,12375] |
| 20–59, đã kiểm chứng ở Exp27 | 40 | +0,091875 | [+0,06000; +0,125625] |
| **60–99, nhóm mới** | **40** | **+0,099375** | **[+0,050625; +0,146875]** |

Tín hiệu nhóm mới cùng chiều là điều kiện phụ để công nhận H8 đạt. Kết quả chỉ áp dụng cho cohort 100 cặp này; không suy ra ưu thế trên toàn bộ tập ảnh hoặc VLM khác. Hai phương pháp dùng surrogate riêng theo thiết kế, không được cân bằng số surrogate.

## Audit và dữ liệu bảo toàn

- Đủ **800 score duy nhất, hữu hạn [0,1]**; 1.200 caption thành công, mỗi VLM đúng 100 clean-target reference và 200 attack caption. Từng score dùng đúng reference/candidate đã xuất của chính VLM và rubric SHA `bef7693aa3a84a10b5e12196996134a03d620cb3fbacfbace1fffaf73a7b8e72`.
- Audit trực tiếp mới trên MoLab: **ERT 100/100, MPC 100/100 receipt complete**; 200 PNG cuối RGB 224×224, SHA khớp receipt, lượng tử hóa L∞ ≤16; 30.000 dòng ERT hữu hạn và bước 1–300 liên tiếp. Dữ liệu audit gồm SHA file và RGB nguồn/đích của cả 100 cặp. Kiểm tra process Exp28 mới nhất: không còn process đang chạy.
- `outputs/exp28_head2head_20261212/ert_mpc_quantized_audit/exp28_ert_mpc_export.zip`: **396.938 byte**, SHA256 `ab7e71605da59498345bbc032e206c6e1dad318b3913e4cb7962e2372bb3fa4d`, CRC PASS. Đã giải mã từ data URI thật trong notebook và lưu local; chứa scores, captions, receipts, held-out, protocol, status cũ và audit mới; không chứa weights.
- Script phân tích chỉ đọc dữ liệu: `outputs/exp28_head2head_20261212/recompute_ert_mpc.py`; bảng đầy đủ và CI: `ert_mpc_comparison.json` cùng thư mục. Dữ liệu gốc và old status được giữ trong export, không thay bằng kết quả giả của pipeline sửa.

## Lịch sử lỗi được giữ lại

Lượt gốc ba phương pháp có ERT smoke PASS nhưng PRAF smoke FAIL; supervisor cũ cho phương pháp khỏe chạy tiếp. Vì vậy trạng thái global cũ là `error`, PRAF 0/100, caption 300/400 mỗi VLM và judge 800/1200. Đây chính là dữ liệu đầy đủ cho phạm vi **hai phương pháp** hiện tại (300 caption/VLM và 800 điểm), không phải phép sửa nhãn lỗi để che thiếu dữ liệu. Không coi phần PRAF đã hoàn tất và không dùng H9. Bản sửa gate còn ở source chưa được sử dụng để sinh kết quả trong báo cáo này.

Kết luận: **ERT tốt hơn MPC trên AvgSim và ASR của cohort này trong giao thức chung bốn VLM**, bao gồm nhóm mới 60–99. PRAF không nằm trong kết luận theo yêu cầu người dùng.
