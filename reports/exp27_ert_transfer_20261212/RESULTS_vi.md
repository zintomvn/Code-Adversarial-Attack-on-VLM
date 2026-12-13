# Exp27 — ERT transfer trên 40 cặp FOA mới

**Attack, held-out và caption đã hoàn tất.** Tổng 120 lượt × 300 bước, trên FOA 20–59; output cuối lúc khoảng **18:53:57 (+07), 12/12/2026**, elapsed 7 giờ 34 phút 52 giây. Audit đọc lại raw dữ liệu lúc 19:43:46 (+07) đạt: **120 receipt, 36.000 dòng tuần tự/hữu hạn, 360 PNG checkpoint đúng hash và L∞ ≤16**. [Audit](FINAL_AUDIT.json).

**Judge đã hoàn tất 240/240 điểm lúc 20:06:50 (+07), 12/12/2026.** User đã cho phép nạp key từ `.env` trực tiếp trong MoLab; sau khi biến được đổi đúng tên, loader nạp vào môi trường tiến trình và không xuất giá trị bí mật. Không chạy lại attack hoặc caption. ZIP scores đã tải local và kiểm tra SHA/CRC; toàn bộ identity, caption reference/candidate và score được tính lại độc lập. [Trạng thái judge](ASR_AVGSIM_STATUS.json).

## Mục tiêu và phép đo

Kiểm chứng ERT trên 40 cặp chưa dùng để chọn phương pháp ở Exp26. Ba nhánh cùng 10 spatial view: A không local, B OT k-means, C entity–relation transport. Ba surrogate chỉ tối ưu; CLIP-L/14-336, SigLIP2-base và SigLIP-SO400M chỉ đo sau attack. Chỉ số held-out M là trung bình trên ba encoder của cos(adv,target)−cos(adv,source), không phải AvgSim caption.

| Nhánh | D surrogate ↓ | M held-out ↑ | Phục hồi entity ↑ | Phục hồi relation ↑ |
|---|---:|---:|---:|---:|
| A: 10V | 0,1737 | 0,3320 | 0,746 | 0,675 |
| B: 10V+OT | 0,1709 | 0,3379 | 0,771 | 0,697 |
| C: 10V+ERT | **0,1703** | **0,3401** | **0,842** | **0,801** |

Các giá trị trong bảng làm tròn để đọc; số đầy đủ được giữ trong ZIP summary đã tải local và kiểm tra SHA/CRC.

## Giả thuyết theo tiêu chí khóa trước chạy

- **H4 PASS:** C−A trên M = **+0,0080889**, CI95 bootstrap ghép cặp 10.000 lần seed 0 **[+0,0023652; +0,0137666]**, C thắng A **31/40** cặp (ngưỡng 24/40). Có bằng chứng ERT chuyển tốt hơn nhánh không local trên ba held-out này và cohort này.
- **H5 UNCLEAR:** C−B = **+0,0021562**, CI95 **[−0,0036803; +0,0082657]**, thắng **18/40**. Chưa chứng minh ERT tốt hơn OT k-means. SO400M có chênh C−B âm khoảng −0,0023; không giấu khác biệt giữa encoder.
- **H6 PASS:** entity và relation cùng tăng ít nhất 0,05 ở **33/40** cặp (ngưỡng 32/40); entity riêng 36/40, relation riêng 35/40. Không có cặp thiếu/không hợp lệ.
- **H7 UNCLEAR:** AvgSim C−A = **+0,02125**, CI95 bootstrap cụm theo cặp, 10.000 lần seed 0 **[−0,00375; +0,04625]**, n=40 cặp. Đạt ngưỡng hiệu ứng +0,02 nhưng cận dưới chưa dương; chưa chứng minh cải thiện caption theo gate khóa trước chạy. H7 chỉ yêu cầu hiệu ứng và CI theo DESIGN; trường `required_wins=24` dùng chung trong metadata analyzer không phải điều kiện thêm cho H7.

| Encoder | M(A) | M(B) | M(C) | C−A | C−B |
|---|---:|---:|---:|---:|---:|
| CLIP-L/14-336 | 0,3190 | 0,3180 | 0,3234 | +0,0043 | +0,0054 |
| SigLIP2-base | 0,3413 | 0,3514 | 0,3548 | +0,0135 | +0,0034 |
| SigLIP-SO400M | 0,3356 | 0,3443 | 0,3420 | +0,0064 | −0,0023 |

## Caption và điểm judge

Đã xuất và kiểm tra **320 caption**: mỗi VLM Qwen3-VL và InternVL3 có đúng 40 clean-target reference +120 adversarial caption, không trùng key hoặc thiếu cặp, tất cả status ok và EOS=true. Hash ảnh attack trong caption khớp receipt. Caption bank xây attack vẫn là LLaVA độc lập.

Judge so mỗi attack caption với caption clean target của **chính VLM đó**, dùng rubric byte-identical từ `eval_protocol_v32.py` SHA `bef7693aa3a84a10b5e12196996134a03d620cb3fbacfbace1fffaf73a7b8e72`, gpt-4o-mini, temperature 0, tối đa 100 output token, tối đa 4 attempt theo protocol. Đủ đúng 240 identity duy nhất, score hữu hạn trong [0,1], không có điểm thiếu. Không GPT-5 hoặc VLM bổ sung. **ASR chính dùng score ≥0,5**; AvgSim là trung bình score judge hợp lệ, không phải held-out M.

| Nhánh | AvgSim, gộp hai VLM | ASR ≥0,5 | Thành công / tổng |
|---|---:|---:|---:|
| A: 10V | 0,73250 | 98,75% | 79/80 |
| B: 10V+OT | 0,75000 | 98,75% | 79/80 |
| C: 10V+ERT | **0,75375** | **100,00%** | 80/80 |

Mỗi hàng gộp 40 cặp × 2 VLM = 80 điểm; không có GPT-5. Ngưỡng ≥0,3 cho ASR 100% ở cả ba nhánh; ngưỡng ≥0,7 lần lượt 73,75%, 88,75%, 85,00%. Các ngưỡng bổ sung không thay ngưỡng chính đã nêu.

| VLM | Nhánh | AvgSim | ASR ≥0,5 | Thành công / tổng |
|---|---|---:|---:|---:|
| Qwen3-VL | A: 10V | 0,7325 | 97,5% | 39/40 |
| Qwen3-VL | B: OT | 0,7525 | 97,5% | 39/40 |
| Qwen3-VL | C: ERT | **0,7675** | **100%** | 40/40 |
| InternVL3 | A: 10V | 0,7325 | 100% | 40/40 |
| InternVL3 | B: OT | **0,7475** | 100% | 40/40 |
| InternVL3 | C: ERT | 0,7400 | 100% | 40/40 |

Lợi ích AvgSim C−A chủ yếu đến từ Qwen3-VL (+0,0350); InternVL3 chỉ +0,0075. ERT kém OT ở InternVL3 (−0,0075), nên không mô tả lợi ích là nhất quán giữa VLM. ASR tại 0,5 gần trần nên thay đổi chỉ một judgment không đủ chứng minh transfer mạnh hơn.

Runner judge thực thi `h57_ops_cur_zz20261212T130220Z_exp27_judge_dotenv_recheck.py`, SHA `adc364a8b341aa81a300d15a3234d4a104703101c435d8141c29394475483abe`. Chỉ một worker PID 13849, bắt đầu 13:03:12 UTC, hoàn tất 13:06:50 UTC. Các lần kiểm tra trước đó dừng do key thiếu và không gọi API. Helper resume theo identity/cache; không chấm lặp các score đã lưu.

## Artifact đã bảo toàn

- `outputs/exp27_ert_transfer_20261212/exp27_summary.zip`: **382.239 byte**, SHA256 `9a8e3addfc2419433a892f418044656a5d6bde5493fbefaab051a5bde080da1a`, giải mã trực tiếp data URI trong output notebook trước khi chạy helper, CRC PASS, 142 member. Chứa summary, held-out đầy đủ, 320 caption, 120 receipt, final rows, protocol và hình.
- Bản giải nén local: `outputs/exp27_ert_transfer_20261212/final_summary/`; caption audit: `CAPTION_EXPORT_AUDIT.json` cùng thư mục outputs.
- ZIP judge riêng: `outputs/exp27_ert_transfer_20261212/exp27_judge_checkpoint.zip`, **55.092 byte**, SHA256 `63f0b55fc3d9c7dea2cd71a315bd4872c8b80dfc5041364b64b46cc4222ce504`, giải mã từ data URI output, CRC PASS. Chứa 240 scores, 320 caption đầu vào và trạng thái worker; không có key. Bản giải nén `judge_export/`; metrics đầy đủ `judge_metrics.json`; script tái tính local không gọi model/API `analyze_judge_scores.py`.
- Full archive trên MoLab được output báo 90.515.571 byte, SHA `7eecf453c67be103cc9ea813be669c5060e52f3a5f22274b09afde7257849457`; light 56.303.850 byte, SHA `ccd8a4e71eb990098f7666e077db6692042a8089b05b8328c81afda651b36bdc`. Chưa tải hai archive lớn; audit raw đã chạy trực tiếp trên MoLab và xuất JSON local.
- Bundle thực thi `fa4c43f23bda0687d87803919953b133a217a3e4b12013a3bd5a65a1a9352e77`; runner attack `h57_ops_cur_zz20261212T041238Z_exp27.py`, SHA `f3b1a64d62849b8b75abadc67cb4e25a3f54353dc7c20d4775000082e9381dd6`. [Verifier trước chạy](exp27_verifier_v1.json).

Kết luận: **ERT cải thiện held-out so với 10V, nhưng lợi thế so với OT chưa rõ**. AvgSim gộp cao nhất và ASR ≥0,5 đạt 80/80, song H7 chưa đạt vì CI còn chứa 0. Không đạt đồng thời H4 và H7, nên chưa đủ gate đã khóa để coi ERT là phương pháp chính hoặc tự mở rộng n=100.
