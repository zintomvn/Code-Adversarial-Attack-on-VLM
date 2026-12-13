# Kết quả E8 và E11

Hoàn tất attack, caption và đánh giá lúc **21:44:03 ngày 02/12/2026, giờ Bangkok**. Kiểm tra lại lúc22:47:22/22 checkpoint đọc lại thành công từ persistent cache, không lỗi. Judge `gpt-4o-mini` so caption adversarial với caption target sạch của chính từng VLM.

## E11: 20 cặp, alpha0,5

| VLM | Average Similarity | ASR ≥0,5 |
|---|---:|---:|
| Qwen3-VL | 0,690 | 19/20 —95% |
| InternVL3 | 0,665 | 17/20 —85% |
| GPT-5 | 0,670 | 17/20 —85% |
| Gộp | **0,675** | **53/60 —88,33%** |

| Phương pháp, cùng20 cặp ×3 VLM | Average Similarity | ASR ≥0,5 |
|---|---:|---:|
| Exp1 OSRT, alpha1 | 0,7383 | 59/60 —98,33% |
| Baseline OSRT + Local OT | 0,7300 | 56/60 —93,33% |
| E11 OSRT, alpha0,5 | 0,6750 | 53/60 —88,33% |

E11 thấp hơn baseline0,055 điểm similarity và5 điểm phần trăm ASR; thấp hơn Exp1 lần lượt0,0633 và10 điểm phần trăm. Cả hai vẫn300 bước và L∞16; alpha0,5 có tổng độ dài bước danh nghĩa tối đa150 thay vì300 ở alpha1, nên đây không phải so sánh cùng tổng độ dài di chuyển.

## E8 pilot: chỉ2 cặp

Qwen3-VL0,650; InternVL30,650; GPT-50,600; gộp0,6333 và6/6 đạt ngưỡng0,5. Không gộp pilot2 mẫu với E11 trên20 mẫu. Gate E9/E10 không đạt:5/600 bước có đạo hàm bước cập nhật dương cho ít nhất một thành phần (0,83%, dưới5%); không có probe đáp ứng điều kiện tăng loss. E9/E10 được bỏ qua đúng quy trình.

## Tệp và xác minh

Tất cả6 nhóm arm/VLM tái sử dụng chính xác đối tượng caption target tham chiếu, caption baseline và điểm baseline từ cache cố định. Khóa và SHA256 caption/score có trong `final_results_check.json`. Không chạy lại baseline.

- [Điểm và kiểm tra từng model](final_results_check.json)
- [Xác minh ZIP](final_archive_verification.json)
- [ZIP ảnh, log, caption, điểm và code](C:/Users/Mario/Documents/ResearchReports/osrt_exp8_onward_20261202/osrt_exp8_onward_results.zip)
- Dữ liệu giải nén: `C:/Users/Mario/Documents/ResearchReports/osrt_exp8_onward_20261202/raw_results/`

ZIP19.049.772 byte,245 thành viên; CRC và SHA256 từng thành viên hợp lệ. E11 đủ6.000 dòng log, E8 đủ600 dòng, tất cả endpoint300 bước. SHA256 ZIP: `f0bd0cf10bb9f262d974762a84cb835d1d01494d655e8dd0d0d2c8b354277902`. Không chứa model weights hoặc tệp biến môi trường.
