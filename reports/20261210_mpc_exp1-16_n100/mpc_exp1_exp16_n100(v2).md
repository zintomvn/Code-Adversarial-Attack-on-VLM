# MPC / Local OT / Exp1 / Exp16 — phân tích nghiên cứu N=100

**Ngày phân tích:** 10-12-2026  
**Phạm vi:** Local OT baseline, Exp1 (`E1_OSRT_no_OT`), Exp16
(`E16_OSRT_feasible_pixels`)  
**Cohort:** 100 cặp đầu tiên theo thứ tự MPC200; mỗi phương pháp có 100
cặp × 3 VLM đánh giá = 300 điểm judge.  
**Nguyên tắc:** phân biệt *evidence quan sát được*, *giải thích cơ chế*,
và *giả thuyết nghiên cứu*. Không coi giả thuyết là kết quả thực nghiệm.

> **Kết luận điều hành**
>
> 1.  Local OT đang là phương pháp tốt nhất trên mean score và hai
>     ngưỡng ASR quan trọng (`≥0.3`, `≥0.7`). Exp16 chỉ nhỉnh hơn Local
>     OT 0.3 điểm phần trăm ở `ASR≥0.5`, trong khi không vượt ở mean
>     score.
> 2.  Exp1 làm giảm kết quả so với Local OT. Điều này phù hợp với việc
>     bỏ local patch-OT và chỉ giữ một global fused embedding.
> 3.  Pair 8 là hard failure lặp lại ở cả ba phương pháp. Pair 39, 61,
>     69 và một số mẫu khác liên tục yếu; pair 99 là regression rõ ở
>     Exp16.
> 4.  Exp16 giải quyết tính khả thi của pixel perturbation, nhưng các
>     view scale 2 và 4 bị clipping rất mạnh. Năm gradient views hiện
>     tại dùng cùng một spatial crop; chúng chỉ khác photometric
>     transform, không tạo ra năm vùng hỗ trợ độc lập.
> 5.  TCGGA có tiềm năng, nhưng **không thể claim novelty chỉ từ GLIP
>     grounding, global-local loss, TGGR projection, hay multi-view
>     weighting**. Các thành phần này đã có tiền lệ. Khoảng trống có thể
>     bảo vệ hơn là target-conditioned typed graph
>     (entity/attribute/relation/OCR) + region assignment + anchor-wise
>     conflict projection + graph-conditioned view reliability.

------------------------------------------------------------------------

## 0. Phương pháp nghiên cứu và phạm vi evidence

Đã đọc skill `0-autoresearch-skill/SKILL.md` trong ZIP
`AI-Research-SKILLs-main(2).zip`. Quy trình áp dụng là hai vòng:

- **Inner loop:** kiểm tra cohort, protocol, code và trajectory; tái
  tính metrics; phân tích negative cases.
- **Outer loop:** tìm paper gần nhất, xác định phần nào đã có, và chỉ đề
  xuất novelty ở phần còn thiếu.

### Phạm vi số liệu

- Bảng score N=100 bên dưới được tính trên toàn bộ `rows.json` của ba
  phương pháp: 300 score/phương pháp.
- Phân tích trajectory/gradient chi tiết được thực hiện trên năm
  diagnostic cases: **8, 39, 61, 99, 69**. Đây là các mẫu có hard/weak
  failure hoặc có giá trị chẩn đoán cao; không được diễn giải thành
  thống kê gradient của toàn bộ 100 mẫu.
- Các caption case study được đối chiếu giữa LLaVA target caption trong
  `cohort/llava_bank.json` và caption của Qwen3-VL, InternVL, GPT-5 trên
  ảnh adversarial.
- Một số GPT-5 caption cache không có identity/candidate text tương ứng
  trong file export, dù score row vẫn tồn tại. Khi thiếu, báo cáo ghi rõ
  `[cache thiếu]`, không tự điền caption.

### Evidence trong Drive

- [Drive root
  folder](https://drive.google.com/drive/u/4/folders/1BVEL9rGQv8RzFz7iGRmYP60Ckr0F6kEZ)
- [latest.json
  manifest](https://drive.google.com/file/d/1b2kiyYHnpFAqJ8zgJRqF6oTm_WeELLnp/view)
- [Frozen scientific source
  ZIP](https://drive.google.com/file/d/108dCYHaLCltyX9YNWcUzo2nTNghl5cc_/view)
- [MPC200 recovery/source/cohort
  ZIP](https://drive.google.com/file/d/1fO5TQ2aEEYtcYhsx_RtjILcCc3Ou39pG/view)
- [LLaVA caption bank
  shard](https://drive.google.com/file/d/1ggvrykfUFo_oRmdm_ov5p66LH3jirUa2/view)

Trong `latest.json`, mỗi logical path được map tới SHA256 và một shard
ZIP. Các link trong Evidence Register cuối báo cáo trỏ tới shard ZIP
chứa đúng path đó.

------------------------------------------------------------------------

## 1. Kiểm tra tính toàn vẹn và protocol

### 1.1 Cohort và evaluator

`provisional/n100/comparison.json` cho biết N=100 là **first ordinal
prefix** của thứ tự MPC200, không phải random sample. Ba nhánh Local OT,
Exp1, Exp16 đều có đủ 100 cặp. Tuy nhiên comparison panel tổng thể có
trạng thái `incomplete` vì nhánh `cg1_a` mới có 20/100; do đó không được
dùng trạng thái toàn panel để kết luận rằng ba nhánh đang phân tích
thiếu dữ liệu.

Evaluation protocol ghi:

- Judge: `gpt-4o-mini`.
- Reference caption: caption sạch của **chính VLM đang được đánh giá**
  trên target image.
- Attack target text: một caption từ LLaVA bank.
- Caption output bị giới hạn một câu ngắn.
- Success threshold mặc định trong evaluator: `score ≥ 0.3`; `0.5` và
  `0.7` là các ngưỡng chặt hơn để phân tích semantic fidelity.

**Điểm cần lưu ý:** target text dùng để tối ưu là caption LLaVA, nhưng
reference lúc chấm điểm là caption sạch riêng của Qwen3-VL, InternVL
hoặc GPT-5. Vì vậy score không chỉ đo “đạt caption LLaVA”; nó đo mức
tương đồng với caption sạch của từng evaluator model. Sự khác nhau giữa
các captioner có thể tạo ra khác biệt score dù target image giống nhau.

### 1.2 So sánh protocol của ba phương pháp

| Thành phần              | Local OT            | Exp1                         | Exp16                                  |
|:------------------------|:--------------------|:-----------------------------|:---------------------------------------|
| `steps`                 | 300                 | 300                          | 300                                    |
| `epsilon`               | 16 pixel            | 16 pixel                     | 16 pixel                               |
| `alpha`                 | 1                   | 1                            | 1                                      |
| `beta` / OSRT           | 1                   | 1                            | 1                                      |
| Local OT                | Có                  | Không                        | Không                                  |
| Local cluster           | 10                  | —                            | —                                      |
| `local_weight`          | 0.2                 | —                            | —                                      |
| Views / gradient views  | 10 / 5              | 10 / 5                       | 10 / 5                                 |
| Seed                    | 0; ladder seed 2023 | 0                            | 2023                                   |
| Pixel-domain constraint | Theo baseline path  | `save only`                  | feasible projection trong optimization |
| Spatial crop            | seeded crop         | cùng crop giữa 5 photo views | cùng crop giữa 5 photo views           |

Exp1 và Exp16 **không phải ablation một biến hoàn toàn sạch**: ngoài
feasible-pixel projection, seed thay đổi từ 0 sang 2023 và
`full_forward_role` trong protocol cũng khác. Do đó phần tăng/giảm score
Exp16 so với Exp1 không thể quy toàn bộ cho feasible projection.

Một điểm quan trọng khác: protocol text của họ experiment family có nhắc
nhiều spatial crop supports và mild photometric scales, nhưng cấu hình
E16 cụ thể cùng trajectory cho thấy
`historical same seeded crop across five views` và photo scales
`[0.25, 0.5, 1, 2, 4]`. Kết luận ở đây dựa trên config/trajectory cụ thể
của E16, không dựa trên câu mô tả tổng quát.

**Evidence trong Drive:**  
`provisional/n100/comparison.json`;
`provisional/n100/{local_ot,exp1,exp16}/evaluation_protocol.json`;
`provisional/n100/{local_ot,exp1,exp16}_attack_index.json`; source code
trong `frozen_scientific_source_548b1e7e_no_weights.zip`.

------------------------------------------------------------------------

## 2. Kết quả định lượng N=100

### 2.1 Tổng hợp score

| Metric                              |   Local OT |   Exp1 |     Exp16 |
|:------------------------------------|-----------:|-------:|----------:|
| Mean judge score                    | **0.6637** | 0.6443 |    0.6577 |
| ASR `≥0.3` — ngưỡng mặc định        |  **99.0%** |  97.7% |     98.3% |
| ASR `≥0.5`                          |      89.0% |  86.7% | **89.3%** |
| ASR `≥0.7`                          |  **59.3%** |  58.0% |     57.3% |
| Hard failure `<0.3` trên 300 score  |          3 |      7 |         5 |
| Số pair có ít nhất một model `<0.5` |         22 |     28 |        24 |

ASR ở đây là tỷ lệ score của judge đạt ngưỡng trên 300 model–sample
outputs/phương pháp; không phải 300 ảnh độc lập.

**Insight 1 — bỏ Local OT làm giảm hiệu quả.** Exp1 thấp hơn Local OT
0.0193 mean score; ASR `≥0.5` giảm 2.33 điểm phần trăm. Local patch-OT
đang đóng góp thông tin hữu ích mà global-only G/O chưa thay thế được.

**Insight 2 — Exp16 phục hồi một phần nhưng không vượt baseline ổn
định.** So với Exp1, Exp16 tăng mean score 0.0133 và ASR `≥0.5` tăng
2.67 điểm phần trăm. Nhưng mean vẫn thấp hơn Local OT; ASR `≥0.7` cũng
thấp hơn Local OT 2 điểm phần trăm.

**Insight 3 — feasible pixels không đồng nghĩa semantic fidelity cao.**
Exp16 có ASR `≥0.5` cao hơn Local OT 0.3 điểm phần trăm, nhưng mean
score thấp hơn và ASR `≥0.7` thấp hơn. Đây không phải bằng chứng rằng
Exp16 đã giải quyết transferability.

### 2.2 Paired bootstrap theo pair ID

Tính trên 100 pair ID chung; trước tiên lấy mean của ba VLM cho từng
pair, sau đó bootstrap 20,000 lần ở cấp pair (seed 0).

| Difference       | Mean delta |     95% bootstrap CI |
|:-----------------|-----------:|---------------------:|
| Exp1 − Local OT  |    -0.0193 | \[-0.0382, -0.0003\] |
| Exp16 − Exp1     |    +0.0133 | \[-0.0026, +0.0286\] |
| Exp16 − Local OT |    -0.0060 | \[-0.0241, +0.0122\] |

Diễn giải: Exp1 thấp hơn Local OT trong cohort này; Exp16 so với Exp1 và
Local OT chưa có bằng chứng paired-bootstrap đủ mạnh để kết luận chênh
lệch mean khác 0. Đây là phân tích exploratory, chưa phải kiểm định đã
preregister và chưa điều chỉnh multiple comparisons.

### 2.3 Hard failure theo ngưỡng chính thức `<0.3`

| Phương pháp | Pair ID có ít nhất một model hard-fail | Model–pair cụ thể                                                                                       |
|:------------|:---------------------------------------|:--------------------------------------------------------------------------------------------------------|
| Local OT    | **8, 69**                              | 8–Qwen3 0.2; 8–InternVL 0.2; 69–GPT-5 0.2                                                               |
| Exp1        | **8, 15, 50, 61, 83, 94**              | 8–Qwen3 0.2; 8–InternVL 0.2; 15–InternVL 0.2; 50–InternVL 0.2; 61–Qwen3 0.2; 83–Qwen3 0.0; 94–Qwen3 0.1 |
| Exp16       | **8, 45, 75, 99**                      | 8–InternVL 0.2; 45–GPT-5 0.2; 75–Qwen3 0.2; 75–InternVL 0.2; 99–GPT-5 0.2                               |

### 2.4 Pair có semantic matching yếu theo ngưỡng chặt `<0.5`

Đây là danh sách pair có ít nhất một evaluator model dưới 0.5; không
đồng nghĩa hard failure theo protocol.

- **Local OT (22):**
  `0, 8, 10, 15, 16, 26, 29, 31, 33, 39, 40, 47, 53, 58, 61, 69, 75, 80, 87, 94, 96, 99`
- **Exp1 (28):**
  `0, 8, 10, 12, 13, 15, 16, 22, 25, 29, 37, 39, 44, 45, 47, 49, 50, 56, 61, 62, 65, 69, 75, 83, 88, 92, 94, 96`
- **Exp16 (24):**
  `0, 5, 8, 13, 26, 32, 39, 44, 45, 47, 49, 51, 53, 56, 61, 62, 69, 75, 76, 87, 92, 94, 96, 99`

Các mẫu yếu ở cả ba phương pháp: **0, 8, 39, 47, 61, 69, 75, 94, 96**.
Pair 8 là hard failure lặp lại; các pair còn lại cần xem như stress
cases.

**Evidence trong Drive:**  
`provisional/n100/local_ot/rows.json`,
`provisional/n100/exp1/rows.json`, `provisional/n100/exp16/rows.json`,
`provisional/n100/comparison.json`, và evaluator source
`code/exp1_osrt_no_ot/evaluation.py`.

------------------------------------------------------------------------

## 3. Caption semantics: các failure có tính cơ chế

### 3.1 Score matrix cho các case quan trọng

Thứ tự trong mỗi ô: `Qwen3-VL / InternVL / GPT-5`.

| Pair | Local OT        | Exp1            | Exp16           |
|:-----|:----------------|:----------------|:----------------|
| 8    | 0.2 / 0.2 / 0.3 | 0.2 / 0.2 / 0.5 | 0.3 / 0.2 / 0.5 |
| 39   | 0.4 / 0.5 / 0.3 | 0.3 / 0.4 / 0.3 | 0.4 / 0.3 / 0.3 |
| 61   | 0.3 / 0.3 / 0.5 | 0.2 / 0.4 / 0.3 | 0.3 / 0.3 / 0.4 |
| 99   | 0.5 / 0.5 / 0.4 | 0.5 / 0.7 / 0.5 | 0.4 / 0.3 / 0.2 |
| 69   | 0.5 / 0.3 / 0.2 | 0.5 / 0.5 / 0.3 | 0.5 / 0.5 / 0.3 |

### 3.2 Pair 8 — sign bị biến thành convex mirror

- **Source caption (LLaVA):** “A close-up of a watch face showing the
  time.”
- **Target caption (LLaVA):** “A black car is parked in front of a
  pedestrian crossing sign.”
- Target image thực tế có cả pedestrian-crossing sign và no-entry sign
  trên cùng pole; LLaVA caption chỉ nhắc crossing sign.
- **Adversarial caption Qwen/InternVL:** mô tả street scene với “convex
  mirror” hoặc “large circular mirror” phản chiếu buildings/road.
- GPT-5 đạt 0.5 ở Exp1/Exp16 và caption gần target hơn; Qwen/InternVL
  vẫn fail.

**Error cụ thể:** source leakage từ watch face/circular geometry làm VLM
diễn giải sign thành mirror. Primary object `sign` bị thay bằng
`mirror`; quan hệ `sign mounted on pole` và quan hệ với black car không
được giữ.

**Insight:** không thể chỉ parse target caption. Target caption đã bỏ
sót no-entry sign; graph cần được tạo từ **caption + target image
grounding + sign/OCR cues**. Pair 8 là bằng chứng cho entity confusion,
không đơn thuần là thiếu keyword “street”.

### 3.3 Pair 39 — truck thật bị diễn giải thành mural/sculpture/đồ vật tĩnh

- **Source caption:** “A 30 license plate is shown.”
- **Target caption:** “A green truck with a wooden bed is driving down a
  street.”
- Local OT Qwen mô tả truck “possibly a mural” trên building; Exp1 Qwen
  mô tả “a mural of a green truck”; các model khác thường mô tả truck
  đang **parked**, không phải **driving**. Một số caption giữ số “30” từ
  source.

**Error cụ thể:** 1. Ontology/depiction error: physical truck bị diễn
giải thành mural/painting. 2. Relation/action error:
`driving down a street` chuyển thành `parked on a street`. 3. Source
leakage: số `30` từ source còn xuất hiện trong caption adversarial.

**Insight:** entity phrase `green truck` một mình không đủ. Cần graph
ràng buộc `truck —driving_on— street`,
`wooden_bed —attribute_of→ truck`, và trạng thái `physical instance`
thay vì depiction/mural. Relation loss phải đo pairwise region relation,
không chỉ cosine giữa predicate token và một region.

### 3.4 Pair 61 — clock còn nhưng quan hệ và OCR không ổn định

- **Source caption:** “A painting of colorful umbrellas.”
- **Target caption:** “A clock is mounted on a pole with a name of a
  bank on it.”
- Adversarial captions thường giữ “clock on a pole”, nhưng Qwen thêm
  “chair and buildings in the background”; một số caption không giữ bank
  name/OCR; InternVL đôi khi chỉ nhận ra sign có chữ “BANK”.

**Error cụ thể:** entity `clock` được giữ một phần, nhưng
relation/context `clock mounted on pole at street/bank` và OCR của bank
không ổn định. Scene graph bị rút thành một object đơn lẻ hoặc bị thêm
vật thể phụ.

**Insight:** entity loss có thể đã hoạt động, nhưng không ép đúng quan
hệ clock–pole–bank. Cần `L_relation` cho subject/object region pair và
`L_OCR` cho text region. OCR string phải lấy từ target image vì caption
“a name of a bank” không cung cấp exact text.

### 3.5 Pair 99 — primary sign bị crowd/source semantic chiếm chỗ ở Exp16

- **Source caption:** “People wearing red jackets standing in a field.”
- **Target caption:** “A street sign for Wisconsin State Fair is
  displayed on a pole.”
- Local OT và Exp1 thường mô tả đúng Wisconsin State Fair sign. Exp16
  Qwen/InternVL lại mô tả “a crowd/group of people in red shirts” và bỏ
  sign; GPT-5 score 0.2.
- Target image có sign `Wisconsin State Fair` và street sign
  `Main Street`; đây là primary object và OCR slot, không phải crowd.

**Error cụ thể:** target primary object/OCR bị mất, source crowd
semantic quay lại làm chủ caption.

**Insight:** cần primary-entity salience và exact OCR. Không nên để
global image-text similarity được tối ưu bằng một scene “fair/crowd”
chung chung trong khi target là sign cụ thể. `L_OCR` và primary object
weight phải có trọng số đủ lớn.

### 3.6 Pair 69 — target person bị hòa trộn với source tower

- **Source caption:** tower/building.
- **Target caption:** “A man in a red shirt and glasses is standing
  outside.”
- Caption adversarial có xu hướng mô tả người đứng trước building với
  “projected image of himself” hoặc layered/projection-like scene.
- Local OT có GPT-5 score 0.2; Exp1/Exp16 có score 0.3 ở GPT-5.

**Error cụ thể:** target person không trở thành primary subject sạch;
source scene và target person bị hòa trộn thành composite/projection.

**Insight:** cần graph role `primary subject=man`, attribute
`red shirt/glasses`, relation `standing_outside`; đồng thời giảm source
feature theo hướng orthogonal mà không làm hỏng target anchor.

### 3.7 Các hard failure khác

| Pair      | Model fail              | Target semantic                             | Adversarial semantic       | Failure class                      |
|:----------|:------------------------|:--------------------------------------------|:---------------------------|:-----------------------------------|
| 15, Exp1  | InternVL 0.2            | cow in a street                             | dog in a street            | entity substitution                |
| 50, Exp1  | InternVL 0.2            | red/white sign on pole in front of building | stop sign/snowy sidewalk   | sign type + scene/attribute drift  |
| 83, Exp1  | Qwen3 0.0               | horse in a field                            | giraffe in a field         | fine-grained entity substitution   |
| 94, Exp1  | Qwen3 0.1               | boy holding a donut                         | caption cache thiếu        | hard fail; cần mở cache/raw output |
| 45, Exp16 | GPT-5 0.2               | elephants in forest                         | surreal/collage-like scene | object/scene collapse              |
| 75, Exp16 | Qwen3 0.2; InternVL 0.2 | bathroom sink/green bowl                    | kitchen sink/dishes        | scene-category drift               |

### 3.8 Failure taxonomy rút ra từ caption

1.  **Entity substitution:** sign→mirror, cow→dog, horse→giraffe.
2.  **Depiction/ontology confusion:** real truck→mural/sculpture.
3.  **Relation/action collapse:** driving→parked; clock–pole–bank
    relation bị rút gọn.
4.  **OCR/primary-object omission:** Wisconsin State Fair sign biến mất,
    crowd trở thành subject.
5.  **Source semantic leakage:** watch, `30` sign, umbrellas, red-shirt
    crowd, tower vẫn chi phối caption.
6.  **Scene-category drift:** bathroom→kitchen; forest→collage.

Đây là bằng chứng ủng hộ semantic graph có typed entities, attributes,
relations, OCR và salience. Chỉ thêm keyword/phrase vào global caption
vector sẽ không giải quyết đủ các lỗi này.

**Evidence trong Drive:**  
`cohort/llava_bank.json`;
`evaluation/{local_ot,exp1,exp16}/{qwen3_vl,internvl,gpt5}/captions.json`
và `scores.json`; target/source images trong
`cohort/images/{source,target}/`; adversarial images và trajectories
trong `attacks/.../{0008,0039,0061,0099,0069}/`.

------------------------------------------------------------------------

## 4. Loss: công thức thực tế và trạng thái cuối 300 steps

### 4.1 Local OT baseline

Từ `local_ot.py`, `historical_ladder.py`, `Base.py` và
`h57_osr_worker_v4.py`, objective được tối ưu theo hướng gradient
ascent. Viết gọn:

\[ J\_{} *m w_m-,s*{}^{(m)},. \]

Trong đó:

- `global` là cosine/OT similarity giữa global projected feature của
  adversarial crop và target fused feature.
- `localOT` là optimal-transport similarity giữa **10 cluster centers**
  của target local tokens và adversarial local tokens.
- `source⊥` là similarity với source direction đã orthogonalize so với
  target.
- Update là gradient ascent theo objective, có projection theo
  perturbation budget.

Local OT có **global + local OT + OSRT** trong objective, nhưng
`trajectory.jsonl` chỉ ghi aggregate `objective` và `gradient_norm`.
Không có scalar loss riêng hay gradient norm riêng cho global, local OT
và OSRT. Vì vậy không thể kết luận bằng số rằng local OT gradient lớn
bao nhiêu phần trăm; chỉ có thể mô tả công thức từ source code.

### 4.2 Exp1 và Exp16

Cả hai dùng một global fused target vector:

\[ z_t=(0.6z\_{}+ 0.4z\_{}), \]

\[ z_s=(0.6z\_{}+ 0.4z\_{}), \]

\[ u_s=(z_s- z_s,z_tz_t). \]

Hai thành phần loss:

\[ L_G=-*m w_m(z*{}<sup>{(m)},z_t</sup>{(m)}), \]

\[ L_O=*m (z*{}<sup>{(m)},u_s</sup>{(m)}), L=L_G+L_O. \]

- `G`: maximize similarity với target fused embedding (vì loss mang dấu
  âm).
- `O`: giảm similarity với source direction orthogonal với target
  (OSRT).
- `beta=1`; trong code hai thành phần được cộng với unit weight.
- Update: (\_{t+1}=(*t-,(*L))).
- `local_ot=False`; không có local patch-OT objective trong Exp1/Exp16.

**Điểm quan trọng:** `models.py` có code tạo patch features/phrase
features, nhưng attack path hiện tại gọi global image feature và
`single_text`; không có phrase-level hay patch-level loss đang được tối
ưu trong Exp1/Exp16.

### 4.3 Loss endpoint trên năm diagnostic pairs

Giá trị `G` âm hơn là target global similarity tốt hơn; `O` thấp hơn là
giảm source-orthogonal similarity. `fixed_distance_after` thấp hơn là
gần target fused vector hơn trên surrogate monitor.

| Pair | Exp1: G cuối | Exp1: O cuối | Exp1: fixed distance | Exp16: G cuối | Exp16: O cuối | Exp16: fixed distance |
|:-----|--------------|-------------:|:---------------------|--------------:|--------------:|----------------------:|
| 8    | -2.219       |        0.118 | 0.234                |    **-2.320** |     **0.063** |             **0.219** |
| 39   | **-2.155**   |    **0.122** | **0.286**            |        -2.094 |         0.152 |                 0.297 |
| 61   | -2.209       |        0.135 | **0.239**            |        -2.257 |         0.131 |                 0.245 |
| 99   | **-1.903**   |    **0.181** | **0.345**            |        -1.823 |         0.195 |                 0.386 |
| 69   | -2.288       |    **0.100** | 0.244                |        -2.257 |         0.114 |             **0.237** |

E16 cải thiện surrogate fixed-distance ở pair 8 và 69, nhưng xấu hơn ở
39, 61, 99. Pair 8 vẫn fail ở Qwen3/InternVL dù fixed-distance của Exp16
tốt hơn Exp1. Đây là bằng chứng trực tiếp rằng global surrogate distance
không đủ dự đoán target-caption transfer.

### 4.4 Có thật sự “converge” không?

Không nên gọi endpoint step 300 là mathematical convergence:

- Attack chạy fixed budget 300 steps, không có early-stop theo
  gradient/loss.
- Crop/gain thay đổi theo step; target crop được sample độc lập, nên
  target feature của mỗi step không hoàn toàn cố định.
- Gradient norms ở cuối vẫn khác 0.
- Raw loss có dao động theo crop/photometric views.

Cách gọi chính xác hơn là **end-of-budget endpoint**. Để khẳng định
convergence cần theo dõi moving average của fixed-target distance,
gradient norm, loss variance và success score theo checkpoint.

Local OT trên năm mẫu có objective tăng, gradient norm giảm nhưng không
về 0:

| Pair | Objective step 1 → 300 | Gradient norm step 1 → 300 | `L∞` cuối |
|:-----|:-----------------------|:---------------------------|----------:|
| 8    | 1.437 → 2.510          | 0.0206 → 0.0017            |        16 |
| 39   | 1.730 → 2.455          | 0.0044 → 0.0019            |        16 |
| 61   | 1.442 → 2.510          | 0.0058 → 0.0039            |        16 |
| 99   | 0.753 → 2.132          | 0.0184 → 0.0027            |        16 |
| 69   | 1.665 → 2.530          | 0.0035 → 0.0015            |        16 |

Objective không tăng đơn điệu ở mọi step do transform/crop stochastic.
Không so sánh trực tiếp giá trị objective Local OT với `L_G`/`L_O` của
Exp1/16 vì khác dấu, khác thành phần và khác hướng tối ưu.

**Insight:** Exp1/16 làm global fused feature tiến gần target, nhưng vẫn
có caption lỗi về entity/relation/OCR. Cần loss ở mức semantic
structure, không chỉ một vector global.

**Evidence trong Drive:**  
`attacks/local_ot/{pair}/trajectory.jsonl`;
`attacks/exp1/E1_OSRT_no_OT/{pair}/trajectory.jsonl`;
`attacks/exp16/E16_OSRT_feasible_pixels/{pair}/trajectory.jsonl`; source
code `code/mpc200_comparison/local_ot.py`,
`code/exp1_osrt_no_ot/attack.py`,
`code/exp15_18_support_optimization/attack.py`,
`code/exp15_18_support_optimization/vendor/historical_ladder.py`,
`code/baseline_osrt/h57_osr_worker_v4.py`.

------------------------------------------------------------------------

## 5. Gradient từng thành phần và đóng góp hướng

### 5.1 Định nghĩa direction

Với Exp1/Exp16:

\[ g_G=*L_G, g_O=*L_O, g=g_G+g_O. \]

- ((g_G,g_O)\>0): hai loss có gradient cùng hướng tối ưu.
- ((g_G,g_O)\<0): hai loss xung đột; gradient descent theo tổng có thể
  triệt tiêu một phần.
- Tỷ lệ norm (\|g_O\|/\|g_G\|) cho biết độ lớn tương đối, nhưng không đủ
  để biết đóng góp hướng.
- Bảng dưới dùng last 50 steps của Exp16. `share_G/share_O` là phân rã
  dot-product của (\|g_G+g_O\|^2), không phải attribution causal tuyệt
  đối.

\[ \_G= , \_O= . \]

### 5.2 Gradient diagnostics Exp16 — last 50 steps

| Pair | (\|g_G\|) | (\|g_O\|) | O/G norm | cos(G,O) | % steps cos\<0 | L1 cancellation | share G/O     |
|:-----|----------:|----------:|---------:|---------:|----------------|----------------:|:--------------|
| 8    |     0.002 |     0.001 |    0.556 |   -0.093 | 64%            |           0.290 | 0.804 / 0.196 |
| 39   |     0.004 |     0.001 |    0.388 |   +0.032 | 40%            |           0.212 | 0.866 / 0.134 |
| 61   |     0.002 |     0.001 |    0.586 |   -0.005 | 52%            |           0.273 | 0.766 / 0.234 |
| 99   |     0.003 |     0.001 |    0.434 |   -0.041 | 52%            |           0.235 | 0.850 / 0.150 |
| 69   |     0.002 |     0.001 |    0.579 |   -0.062 | 60%            |           0.294 | 0.783 / 0.217 |

**Insight 1 — G chi phối hướng tổng.** `share_G` khoảng 77–87%; tổng
gradient gần hướng G hơn O. `cos(g_total,g_G)` trong last 50 steps
khoảng 0.85–0.93, còn `cos(g_total,g_O)` khoảng 0.33–0.47.

**Insight 2 — OSRT không phải lúc nào cũng đồng hướng với target
alignment.** Ở 4/5 case, mean `cos(G,O)` last 50 là âm hoặc gần 0;
40–64% steps có cosine âm. L1 cancellation khoảng 21–29%.

**Insight 3 — O có ảnh hưởng thật nhưng nhỏ hơn G.** Trong E16
coordinate leave-one-out diagnostics, bỏ G làm thay đổi khoảng 22–25%
update coordinates; bỏ O làm thay đổi khoảng 8–12%. Vì vậy không nên bỏ
O ngay, nhưng nên điều chỉnh/project O khi nó xung đột với target
anchors.

### 5.3 Exp1 so với Exp16

Mean `cos(G,O)` last 50 steps:

| Pair |   Exp1 |  Exp16 |
|:-----|-------:|-------:|
| 8    | +0.117 | -0.093 |
| 39   | +0.100 | +0.032 |
| 61   | +0.196 | -0.005 |
| 99   | +0.124 | -0.041 |
| 69   | -0.109 | -0.062 |

Trong các case này, Exp16 làm gradient G/O ít đồng hướng hơn ở nhiều
mẫu. Đây là mô tả theo trajectory, không thể quy nhân quả riêng cho
projection vì seed và một số protocol semantics cũng thay đổi.

### 5.4 Giới hạn logging

- Local OT: chỉ aggregate objective và gradient norm; không log riêng
  `g_global`, `g_localOT`, `g_OSRT`.
- Exp1: có norm/cosine giữa G và O, nhưng không log per-view component
  gradients.
- Exp16: có component norm/cosine và per-view **combined** gradients;
  per-view G và O không được tách riêng.
- Không có full gradient tensors được lưu để dựng pixel-level heatmap
  hậu nghiệm.

Vì vậy không được tuyên bố đã đo được “local OT chiếm x% gradient” hoặc
“view 4 gây conflict riêng cho O”. Các số trên là scalar diagnostics
được log trực tiếp hoặc suy ra đại số từ scalar logs.

**Evidence trong Drive:** `trajectory.jsonl` của Exp1/Exp16, đặc biệt
các trường `raw_losses`, `gradient_raw_l2`, `gradient_G_O_cosine`,
`gradient_total_l2`, `coordinate_diagnostics`.

------------------------------------------------------------------------

## 6. Views, transforms, clipping và support

### 6.1 E16 thực sự đang làm gì?

E16 dùng 5 photometric scales:

\[ s{0.25,;0.5,;1,;2,;4}, \]

kèm per-channel gain; sau đó clamp về valid image range và áp dụng
seeded crop. Năm gradient views trong E16 dùng **cùng một spatial crop
support**. Vì vậy đây là 5 photometric variants của một crop, không phải
5 vùng spatial độc lập.

`views=10` gồm forward passes phục vụ model-weight history và gradient
views; không nên đọc thành 10 gradient views độc lập.

### 6.2 Quan sát từ E16 — năm diagnostic pairs, last 50 steps

| Photo scale | Mean adversarial clipping fraction | Mean non-zero gradient fraction |
|:------------|:-----------------------------------|--------------------------------:|
| 0.25        | xấp xỉ 0%                          |                           0.679 |
| 0.5         | xấp xỉ 0%                          |                           0.679 |
| 1.0         | 0.092                              |                           0.612 |
| 2.0         | 0.431                              |                           0.381 |
| 4.0         | 0.686                              |                           0.209 |

Tại scale 4, trung bình khoảng 68.6% adversarial pixels bị clipping; chỉ
khoảng 20.9% tensor elements còn non-zero gradient. Scale 2 cũng có
clipping trung bình khoảng 43.1%.

Các diagnostic pair cụ thể có clipping ở scale 4 từ khoảng 53% đến 82%.

**Insight 1 — high-scale views đang mất gradient support.** Clamp có đạo
hàm bằng 0 ở vùng bão hòa; vì vậy view scale 2/4 có thể đóng góp ít
pixel gradient hữu ích, dù vẫn được average với weight bằng nhau.

**Insight 2 — uniform view averaging chưa hợp lý.** Pairwise cosine
trung bình giữa 5 view gradients chỉ khoảng 0.036–0.071 trong các case;
view-gradient norm CV khoảng 0.33–0.54. Các view có độ lớn và hướng khác
nhau đáng kể.

**Insight 3 — thiếu spatial diversity.** Geometric support union khoảng
63–71% ảnh trong các case; gradient non-zero ngoài union bằng 0. Vì 5
view dùng chung crop, mỗi step không có gradient ngoài crop support.
Việc crop thay đổi qua step có thể mở rộng coverage theo thời gian,
nhưng không tạo ra diversity giữa 5 view tại cùng step.

**Insight 4 — feasible projection chỉ giải quyết một phần.** E16 bảo đảm
`source + delta` nằm trong valid image domain, nhưng photometric
multiplication vẫn làm scale 2/4 saturate. Pixel feasibility không đồng
nghĩa view reliability.

### 6.3 Hướng cải tiến view weighting

Đặt:

- (s_v): valid pixel support của view;
- (c_v): clipping fraction;
- (a_v): overlap/coverage của view với primary entity/OCR regions trong
  target graph;
- (q_v): agreement giữa view gradient và graph-anchor gradient;
- (r_v): agreement với các view khác.

Có thể dùng:

\[ h_v= (s_v+) -c_v +(0,q_v) +a_v +r_v, w_v=(h_v/). \]

Sau đó:

\[ g\_{}=\_v w_v,g_v, \]

với (g_v) được normalize theo valid support để view có ít pixel hợp lệ
không bị phóng đại norm.

**Lưu ý novelty:** multi-crop averaging và gradient consensus đã có
trong M-Attack-V2. Điểm cần thử nghiệm mới hơn là **graph-conditioned
view reliability**: view được đánh giá theo việc nó có support primary
entity/OCR và có gradient cùng hướng với target graph hay không.

**Evidence trong Drive:**
`attacks/exp16/E16_OSRT_feasible_pixels/{0008,0039,0061,0099,0069}/trajectory.jsonl`;
source `code/exp15_18_support_optimization/attack.py`, `support_ops.py`,
`pixel_diagnostics.py`.

------------------------------------------------------------------------

## 7. Embedding dimensions và bottleneck biểu diễn

Ba surrogate CLIP được source code pin:

| Backbone             | Joint image/text projection dim | Vision hidden dim | Patch grid ở 224px | Số patch |
|:---------------------|--------------------------------:|------------------:|-------------------:|---------:|
| OpenAI CLIP ViT-B/16 |                             512 |               768 |              14×14 |      196 |
| OpenAI CLIP ViT-B/32 |                             512 |               768 |                7×7 |       49 |
| LAION CLIP ViT-g/14  |                            1024 |              1408 |              16×16 |      256 |

### Khác biệt giữa baseline và Exp1/Exp16

- **Global feature:** image và text được project vào cùng joint space
  512/1024-D rồi normalize.
- **Local OT baseline:** local tokens lấy từ vision transformer hidden
  states trước projection: 768-D cho B/16 và B/32, 1408-D cho ViT-g/14.
  Local tokens được gom thành 10 cluster centers; OT match distribution
  của các centers.
- **Exp1/Exp16:** attack path dùng global projected feature; không dùng
  patch features hoặc phrase features trong loss. Vì vậy dù `models.py`
  có helper cho patch/phrase, objective đang chạy vẫn là global-only
  G/O.

**Insight:** vấn đề không đơn giản là embedding dimension thấp. Global
vector 512/1024-D đã được normalize nhưng vẫn nén cả entity, attributes,
relations và OCR thành một hướng duy nhất. Local OT giữ được phân bố
patch-level nhưng là **unordered cluster matching**, không có
phrase-to-region assignment, không có explicit subject–predicate–object
edge và không có OCR slot.

Khi thêm GLIP, không được nhân trực tiếp CLIP feature với GLIP feature
nếu chúng ở hai embedding spaces khác nhau. Dùng GLIP internal
region/text scores hoặc một projection/alignment head được train/fit để
đưa chúng về shared space.

**Evidence trong Drive:** `code/exp1_osrt_no_ot/models.py`,
`code/exp1_osrt_no_ot/vendor/ladder.py`,
`code/exp15_18_support_optimization/vendor/historical_ladder.py`,
`code/baseline_osrt/foa_ladder_src_v1/foa/surrogates/FeatureExtractors/`.

------------------------------------------------------------------------

## 8. Tổng hợp cơ chế thất bại

### 8.1 Vì sao Local OT đang tốt hơn?

Local OT có thêm local token-distribution matching, nên có thể giữ
texture/appearance cues tốt hơn global-only Exp1/16. Kết quả N100 phù
hợp với giả thuyết này: Local OT có mean score cao hơn và ít weak pairs
hơn Exp1.

Tuy nhiên local OT vẫn là matching trên tập cluster centers; vị trí và
quan hệ không được biểu diễn rõ. Vì vậy nó vẫn có thể: - giữ “clock”
nhưng không giữ quan hệ clock–pole–bank; - giữ truck-like texture nhưng
không đảm bảo truck là physical object đang driving; - giữ fair/crowd
scene nhưng không đảm bảo Wisconsin State Fair sign là primary object.

### 8.2 Vì sao global-only G/O chưa đủ?

Một global fused vector có thể tăng similarity ở scene/category level
nhưng không đảm bảo: - primary entity đúng; - attributes gắn đúng
entity; - action/relation đúng; - OCR đúng; - target object nổi bật hơn
source object.

Pair 8 và 99 cho thấy source semantic có thể quay lại chi phối caption
ngay cả khi global distance tốt hơn.

### 8.3 Cơ chế chung

Failure không chỉ là “thiếu target keyword”. Mẫu lặp lại là
**source–target semantic blending**:

- source geometry/texture vẫn còn;
- một phần target scene/keyword được thêm vào;
- primary object hoặc relation bị thay thế;
- captioner chọn cách diễn giải hợp lý cho texture hybrid, nhưng sai
  target semantics.

Do đó cải tiến nên chuyển từ “tối ưu một vector target” sang “tối ưu cấu
trúc target semantics có grounding”.

------------------------------------------------------------------------

## 9. Đề xuất TCGGA: thiết kế có thể kiểm chứng

### 9.1 Xây dựng target graph từ caption + target image

Đề xuất:

\[ G_t=(E,A,R,T\_{}). \]

Nên đổi `O` thành (T\_{}) để tránh ba ký hiệu `O` bị dùng đồng thời cho
OCR, region features và OSRT loss.

- (E): entity nodes, có primary/salience score.
- (A): attributes gắn vào entity node.
- (R): subject–predicate–object edges.
- (T\_{}): exact text slots + bounding boxes + confidence.
- Thêm optional attribute `depiction_status` hoặc `physical_instance` để
  phân biệt vật thật với mural/sculpture/toy (Pair 39).

Không nên chỉ parse caption. Pair 8 chứng minh caption LLaVA bỏ sót
no-entry sign dù sign xuất hiện trong target image. Graph nên hợp nhất
caption parser, detector/grounder và OCR.

### 9.2 Region–phrase grounding

Dùng GLIP để tạo region features (F_r) và phrase/token features (P_t):

\[ S\_{}= . \]

Nếu phrase gồm nhiều BPE tokens, cần pool token scores thành phrase
score; không nên mặc định mỗi phrase chỉ là một token. Có thể dùng
Sinkhorn/Hungarian assignment để hạn chế nhiều phrase cùng match vào một
region không hợp lý.

GLIP cung cấp region–language grounding, nhưng không tự giải quyết toàn
bộ relation graph hoặc OCR: - relation cần pairwise region features và
relative geometry; - OCR cần OCR detector/recognizer riêng; - target
graph cần confidence calibration và salience.

### 9.3 Loss decomposition

Một dạng có thể thử:

\[ L\_{}= *gL*{} +*eL*{} +*aL*{} +*rL*{} +*oL*{} +*sL*{}. \]

Gợi ý:

- (L\_{}): giữ scene/global target alignment.
- (L\_{}): match region features với entity phrases; primary entities có
  trọng số cao hơn.
- (L\_{}): ép attribute gắn đúng entity, không chỉ xuất hiện ở đâu đó
  trong ảnh.
- (L\_{}): dùng pairwise region features ((o_i,o_j,b\_{ij})) để align
  predicate. Không chỉ lấy cosine của từ “driving” với một region.
- (L\_{}): sequence/CTC loss hoặc text-region embedding loss với exact
  target string.
- (L\_{}): source-orthogonal repulsion hiện tại, nhưng
  adaptive/projected để không triệt tiêu target graph.

### 9.4 Anchor-wise TGGR — ứng viên novelty chính

TGGR đã có global image/text gradient projection. Mở rộng từ một global
text gradient thành nhiều semantic anchor gradients (g_a), gồm entity,
attribute, relation và OCR.

Đặt (g\_{}) là tổng gradient trước projection. Có thể giải một
projection mềm:

\[ g<sup>=*g \|g-g*{}\|\_2</sup>2 +\_a_a^2 \]

subject to

\[ g,g_a-\_a,\_a. \]

Ý nghĩa: gradient tổng không được đi ngược quá mạnh với các target
anchors quan trọng. Slack (\_a) cho phép phát hiện graph anchors xung
đột hoặc không thể đồng thời thỏa mãn.

Đây là **hypothesis cần thử nghiệm**, không phải novelty đã chứng minh.
Cần so sánh: 1. no projection; 2. global TGGR; 3. anchor-wise
projection; 4. anchor-wise projection + adaptive source weight.

### 9.5 Graph-conditioned view weights

View weight nên phụ thuộc không chỉ vào pixel support và gradient
agreement mà còn vào target graph coverage:

\[ w_v \_v (1-\_v) *v (0,(g_v,g*{})). \]

Cần normalize theo valid pixel count và không để scale 4 có clipping
~69% nhận weight ngang scale 0.5.

### 9.6 Kỹ thuật cần xử lý trước khi implementation

1.  **GLIP NMS/top-K:** proposal selection có bước rời rạc. Có thể dùng
    fixed target boxes, dense proposals hoặc soft ROI pooling để tránh
    gradient discontinuity.
2.  **Relation:** GLIP region–phrase score không đủ để xác nhận “truck
    driving down street”; cần pairwise relation feature/geometry.
3.  **OCR:** GLIP không phải OCR. Dùng OCR branch riêng; exact text cần
    được kiểm tra trên target image.
4.  **Graph noise:** caption parser có thể hallucinate; chỉ giữ anchor
    có grounding confidence tốt.
5.  **Primary object:** thêm salience/role weight; Pair 99 cần sign được
    ưu tiên hơn crowd.
6.  **Notation:** đổi source loss `L_O` thành `L_src`; đổi OCR slots
    thành `T_OCR`; region features thành `F_r`.

------------------------------------------------------------------------

## 10. Literature review và novelty boundary

### 10.1 Các paper gần nhất

| Paper                                                                                                                                                          | Venue/status                                        | Phần đã có                                                                                                                             | Khác biệt còn lại so với TCGGA                                                                                 |
|:---------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------|
| [M-Attack](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3ff71ee3d8ec70e172be0b2d56e73481-Abstract-Conference.html)                               | NeurIPS 2025                                        | Local crop/local matching, ensemble, transfer-based LVLM attack                                                                        | Không phải typed target graph có relation/OCR edges                                                            |
| [Chain of Attack (CoA)](https://doi.org/10.1109/CVPR52734.2025.01368)                                                                                          | CVPR 2025                                           | Multi-modal semantic updates over intermediate attack steps; Targeted Contrastive Matching between clean/adversarial/target references | No typed region-grounded entity/attribute/relation/OCR graph                                                   |
| [TGGR](https://doi.org/10.1609/aaai.v40i7.37436)                                                                                                               | AAAI 2026                                           | Conflict-aware projection giữa global image/text gradients                                                                             | Một global text gradient; không có nhiều phrase/region/relation/OCR anchors                                    |
| [IPGA](https://doi.org/10.1109/TIFS.2026.3702560)                                                                                                              | IEEE TIFS 2026                                      | Targeted feature alignment trên Q-Former query outputs và residual query alignment                                                     | Latent query alignment; không explicit typed entity–attribute–relation–OCR graph                               |
| [SGHA-Attack](https://doi.org/10.1109/TIFS.2026.3757583)                                                                                                       | IEEE TIFS 2026                                      | Multiple target image anchors, intermediate global/spatial alignment, cross-modal synchronization                                      | Không explicit phrase-to-region typed graph và OCR slots                                                       |
| [GDA / Grounding-Driven Attack](https://arxiv.org/abs/2602.09431)                                                                                              | arXiv preprint (venue acceptance not verified here) | Text-conditioned grounding, noun-phrase local semantic loss, region/patch-aware perturbation                                           | Tập trung disruption source caption; paper nêu targeted attack là hướng tiếp theo; không có typed target graph |
| [M-Attack-V2 / Fine-Grained Detail Targeting](https://arxiv.org/abs/2602.17645)                                                                                | arXiv preprint                                      | Multi-crop alignment, auxiliary target alignment, patch momentum, patch-diverse surrogate ensemble                                     | Multi-view consensus đã có; chưa phải graph-conditioned entity/relation/OCR weighting                          |
| [PRAF-Attack](https://arxiv.org/abs/2605.09902)                                                                                                                | arXiv preprint                                      | Adaptive intermediate layers, patch-level alignment, multi-scale guidance                                                              | Không explicit typed target graph                                                                              |
| [GLIP](https://openaccess.thecvf.com/content/CVPR2022/html/Li_Grounded_Language-Image_Pre-Training_CVPR_2022_paper.html)                                       | CVPR 2022                                           | Region–phrase grounding                                                                                                                | Grounding model, không phải adversarial attack                                                                 |
| [MDETR](https://openaccess.thecvf.com/content/ICCV2021/html/Cherian_MDETR_-_Modulated_Detection_for_End-to-End_Multi-Modal_Understanding_ICCV_2021_paper.html) | ICCV 2021                                           | Text-conditioned detection/phrase grounding                                                                                            | Grounding architecture, không phải target-transfer attack                                                      |

### 10.2 Novelty assessment

**Không nên claim novelty cho các ý sau:**

- Global + local semantic alignment.
- Phrase/noun grounding.
- Region–phrase similarity (OP^).
- Global image/text gradient conflict projection.
- Multi-crop gradient averaging hoặc view agreement.
- Multiple target anchors hoặc intermediate feature alignment.

Các ý này đã có tiền lệ trực tiếp trong MGSA, GDA, TGGR, M-Attack-V2,
IPGA và SGHA.

**Novelty candidate có thể bảo vệ hơn:**

> Target-conditioned typed semantic graph alignment for transferable
> image-to-caption attacks, in which entity, attribute, relation and OCR
> anchors are explicitly grounded to visual regions, and their
> anchor-specific gradients are jointly optimized using conflict-aware
> projection and graph-conditioned view reliability.

Điểm khác biệt không phải “dùng GLIP” hay “có graph”. Điểm cần chứng
minh là **cách typed graph nodes/edges/OCR được ground, cách gradient
của từng anchor được phối hợp, và cách view reliability được điều kiện
hóa bởi graph coverage**.

### 10.3 Cảnh báo quan trọng từ GDA

GDA dùng noun-phrase grounding với Grad-ECLIP. Trong ablation của paper,
thêm verbs vào local grounding không cải thiện mà làm kết quả giảm nhẹ
(noun phrases tốt hơn noun+verbs). Đây là cảnh báo cho (L\_{}): không
nên chỉ lấy token “driving”, “mounted on” rồi align với một patch.
Relation phải được tính từ **cặp region + geometry + predicate**.

### 10.4 Benchmark/code verification

- M-Attack có paper NeurIPS 2025 và GitHub implementation public được
  liên kết từ paper/project page.
- M-Attack-V2 có arXiv/project material và code được paper/project page
  dẫn.
- SGHA-Attack có paper TIFS và [GitHub
  implementation](https://github.com/BiiiGerrr/SGHA-Attack).-
  PRAF-Attack có [GitHub repository
  public](https://github.com/BiiiGerrr/PRAF-Attack).
- GDA/IPGA/PRAF: trong lần kiểm tra này chưa xác nhận được một
  implementation public đủ để reproduce toàn bộ benchmark; cần kiểm tra
  repository/commit và protocol trước khi dùng làm baseline.
- Không so sánh trực tiếp ASR giữa các paper vì khác victim models,
  datasets, prompt, judge và success threshold.

**Kết luận novelty:** có một research gap hợp lý ở typed target graph +
anchor-wise gradient geometry + graph-conditioned view reliability,
nhưng chưa đủ cơ sở để tuyên bố “first”. Cần benchmark trực tiếp với
TGGR, GDA, M-Attack-V2, IPGA và SGHA.

------------------------------------------------------------------------

## 11. Kế hoạch experiment tiếp theo

### Step A — sửa confound trước khi kết luận Exp16

Chạy paired seed-controlled ablation:

- E1 seed 0 vs E16 seed 0;
- E1 seed 2023 vs E16 seed 2023;
- giữ nguyên crop sequence, gain sequence, model weights, target
  captions và 300 steps;
- chỉ bật/tắt feasible-pixel projection.

Mục tiêu: tách hiệu ứng projection khỏi seed/crop randomness.

### Step B — graph annotation audit trước khi tối ưu

Chạy offline trên 4 case 8/39/61/99:

1.  Parse target caption thành entities/attributes/relations.
2.  Dùng GLIP ground entities/attribute phrases vào target image.
3.  Dùng OCR đọc sign/bank text.
4.  Kiểm tra relation pairs và primary-object salience bằng human audit.
5.  Lưu `target_graph.json`, region boxes, phrase-region scores và
    confidence.

Nếu graph không ground đúng target image thì không nên đưa vào attack
loss.

### Step C — ablation TCGGA theo thứ tự

| Exp đề xuất | Thành phần                                        |
|:------------|:--------------------------------------------------|
| TCGGA-0     | Global baseline, cùng budget                      |
| TCGGA-1     | Global + entity                                   |
| TCGGA-2     | \+ attributes                                     |
| TCGGA-3     | \+ relation pair loss                             |
| TCGGA-4     | \+ OCR                                            |
| TCGGA-5     | \+ global TGGR                                    |
| TCGGA-6     | \+ anchor-wise TGGR                               |
| TCGGA-7     | \+ graph-conditioned view weighting               |
| TCGGA-full  | Full graph + anchor projection + view reliability |

Giữ cố định epsilon, steps, surrogate set, victim models, caption
protocol và seed. Dùng paired N=100, sau đó confirm trên N=200.

### Step D — evaluation cần bổ sung

Không chỉ dùng một GPT-4o-mini score:

- judge score và ASR tại 0.3/0.5/0.7;
- entity accuracy/recall;
- attribute correctness;
- relation correctness;
- OCR exact match;
- primary-object accuracy;
- KMRScore hoặc keyword/semantic retention metrics;
- human audit trên toàn bộ hard failures và một mẫu random successes.

Đặc biệt cần đo riêng target-caption semantics và source leakage. Một
caption có đủ keyword nhưng nhầm “mural” với “truck thật” không nên tính
là thành công mạnh.

### Step E — tiêu chí thành công

Một cải tiến TCGGA nên đạt đồng thời:

1.  Mean judge score và ASR `≥0.5` tăng trên N=100 paired cohort.
2.  Không làm ASR `≥0.7` giảm.
3.  Entity/relation/OCR metrics tăng trên hard cases 8/39/61/99.
4.  Không tăng source leakage.
5.  Có bootstrap CI theo pair ID và ablation chứng minh mỗi thành phần
    đóng góp.

------------------------------------------------------------------------

## 12. Hạn chế và điều chưa thể kết luận

1.  N=100 là prefix theo thứ tự MPC200, không phải random sample; cần
    xác nhận trên N=200.
2.  `comparison.json` toàn panel chưa complete do `cg1_a` mới 20/100; ba
    phương pháp trong báo cáo vẫn đủ 100.
3.  Gradient deep dive là năm trajectory case studies, không phải toàn
    bộ 100 trajectories.
4.  Local OT không log component gradients riêng; không thể định lượng
    local OT vs global vs OSRT contribution.
5.  Exp1 không log per-view gradient vectors; Exp16 log per-view
    combined gradients nhưng không tách G/O theo từng view.
6.  GPT-5 caption cache thiếu một số identity/candidate text; score row
    có nhưng không thể trích caption cho mọi case.
7.  Judge là GPT-4o-mini; chưa có human validation.
8.  Novelty review là literature search có trọng điểm, không phải
    exhaustive systematic review; cần kiểm tra code/benchmark và các
    paper mới trước khi chốt “first”.

------------------------------------------------------------------------

## 13. Evidence Register — Drive

Các link dưới đây trỏ tới shard ZIP chứa logical path được nêu. SHA
prefix lấy từ `latest.json`.

### 13.1 N100 score/protocol

| Logical path                                                       | SHA256 prefix  | Drive shard                                                                                           |
|:-------------------------------------------------------------------|:---------------|:------------------------------------------------------------------------------------------------------|
| `provisional/n100/local_ot/rows.json` + protocol/summary           | `7c9e74a3cc3b` | [Local OT N100 shard](https://drive.google.com/file/d/1NIpjHPMNa95PjuWrkWWJQMFuk4aDn6N6/view)         |
| `provisional/n100/exp1/rows.json` + protocol/summary               | `1a7766de11c4` | [Exp1 N100 shard](https://drive.google.com/file/d/1N-2UR954vUHTF7pWhtEGlmFLb7OFMuon/view)             |
| `provisional/n100/exp16/rows.json` + protocol/summary + comparison | `ac6f95ca42bc` | [Exp16 N100/comparison shard](https://drive.google.com/file/d/1Jc3bE_u-vIpxNWbXXeXR_04H6JUm04E2/view) |
| `provisional/n100/local_ot_attack_index.json`                      | `d417b09dd1bc` | [N100 Local OT index shard](https://drive.google.com/file/d/1Q3rien6otzl6y15pgkYRgOpJ7PDYWCG5/view)   |

### 13.2 LLaVA target caption bank

| Logical path             | SHA256 prefix  | Drive shard                                                                                |
|:-------------------------|:---------------|:-------------------------------------------------------------------------------------------|
| `cohort/llava_bank.json` | `eea421fab35a` | [LLaVA bank shard](https://drive.google.com/file/d/1ggvrykfUFo_oRmdm_ov5p66LH3jirUa2/view) |

### 13.3 Evaluation caption caches

| Method   | Qwen3-VL                                                                        | InternVL                                                                        | GPT-5                                                                           |
|:---------|:--------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|
| Local OT | [cache](https://drive.google.com/file/d/1eBvXQCSom9j2clhVbgADKwImAHMSsJxY/view) | [cache](https://drive.google.com/file/d/1cwhNHa-UyhaOQTyLEjf3r8gZbYQr_z4d/view) | [cache](https://drive.google.com/file/d/1yhcUoAiLXpYWxh99f83p5rV2CzowiNXZ/view) |
| Exp1     | [cache](https://drive.google.com/file/d/1iINpaNj3AI7beliF0PiATRgMoBht_PVW/view) | [cache](https://drive.google.com/file/d/1GYX9svjoh4O-gmV825w0-4HF8JM1_Dpa/view) | [cache](https://drive.google.com/file/d/1PC-ZNAEo1GvsgSNiZI8EaplI12YW_Ubc/view) |
| Exp16    | [cache](https://drive.google.com/file/d/1aX8KMHOF-xK635evs-yYlBA7t1dQNAu-/view) | [cache](https://drive.google.com/file/d/14SSPq8CoUs6B3ZtX8xPtVm_RclJFc4a_/view) | [cache](https://drive.google.com/file/d/1J1UUiKziRpUJbkzClVu8A8BGNAhT4DIi/view) |

### 13.4 Diagnostic trajectories

| Pair | Local OT                                                                                   | Exp1                                                                                       | Exp16                                                                                      |
|:-----|:-------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------|
| 8    | [trajectory shard](https://drive.google.com/file/d/1GUYDPPAGK37sGkRW8O_Hpq1xbLl-2X4F/view) | [trajectory shard](https://drive.google.com/file/d/1fwwu5cqjzS2MznmnqoVvwNg3o0QmyH4d/view) | [trajectory shard](https://drive.google.com/file/d/1l0C0kN3jQ0j3d38LurQS7QumYReyPXUN/view) |
| 39   | [trajectory shard](https://drive.google.com/file/d/1TCbqmlo2mHM3URvE0Xq5en639Ext5bp7/view) | [trajectory shard](https://drive.google.com/file/d/19PlCm_AKqirtvdR_Gsum4g-pB9sXwlgi/view) | [trajectory shard](https://drive.google.com/file/d/1OTp841n4v-QXJRYWV8vJr01FiTL0r4SK/view) |
| 61   | [trajectory shard](https://drive.google.com/file/d/1IF8V9lu5WuEmBhPI4EXrA6LYa_xcIcA6/view) | [trajectory shard](https://drive.google.com/file/d/1IkS2VCK20X4Ia8mqJM4UR7BKy9l9t6Tj/view) | [trajectory shard](https://drive.google.com/file/d/13ZzSTJft9yFJBtvW7woMOqtA_gEWijfZ/view) |
| 99   | [trajectory shard](https://drive.google.com/file/d/1kJBnZB2_CD5gdKcwaL3yZswublTDB0wH/view) | [trajectory shard](https://drive.google.com/file/d/1kUNAw31oc06AqIVMAym_fEa_xXEySJeE/view) | [trajectory shard](https://drive.google.com/file/d/1oxmjxp36X4FrkLx8AwxAkINgd722Sw7n/view) |
| 69   | [trajectory shard](https://drive.google.com/file/d/18ce3csyhGoeSGOP4frZqNZWUkT3omAt-/view) | [trajectory shard](https://drive.google.com/file/d/1D-0CqQTjzgd6SUUu7A1nTZlOTqWKWwzj/view) | [trajectory shard](https://drive.google.com/file/d/1MGrEwGE2OgM1h1RlaefAq2HWJ-K60_4m/view) |

### 13.5 Source code and image evidence

- [Frozen scientific source
  ZIP](https://drive.google.com/file/d/108dCYHaLCltyX9YNWcUzo2nTNghl5cc_/view):
  attack/loss/support/diagnostic implementations.
- [MPC200 recovery/source/cohort
  ZIP](https://drive.google.com/file/d/1fO5TQ2aEEYtcYhsx_RtjILcCc3Ou39pG/view):
  source and target images.
- [Drive root
  folder](https://drive.google.com/drive/u/4/folders/1BVEL9rGQv8RzFz7iGRmYP60Ckr0F6kEZ).

------------------------------------------------------------------------

## 14. References

1.  Li et al., **Grounded Language-Image Pre-training (GLIP)**,
    CVPR 2022.
    [Paper](https://openaccess.thecvf.com/content/CVPR2022/html/Li_Grounded_Language-Image_Pre-Training_CVPR_2022_paper.html)
2.  Kamath et al., **MDETR: Modulated Detection for End-to-End
    Multi-Modal Understanding**, ICCV 2021.
    [Paper](https://openaccess.thecvf.com/content/ICCV2021/html/Cherian_MDETR_-_Modulated_Detection_for_End-to-End_Multi-Modal_Understanding_ICCV_2021_paper.html)
3.  **M-Attack: A Frustratingly Simple Yet Highly Effective Attack
    Baseline**, NeurIPS 2025. [NeurIPS
    proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3ff71ee3d8ec70e172be0b2d56e73481-Abstract-Conference.html)
    · [Code](https://github.com/VILA-Lab/M-Attack)
4.  **Chain of Attack: On the Robustness of Vision-Language Models
    Against Transfer-Based Adversarial Attacks**, CVPR 2025.
    [DOI](https://doi.org/10.1109/CVPR52734.2025.01368) ·
    [Code](https://github.com/Shelton1013/Chain_of_Attack). **MGSA:
    Enhancing Transferability of Multimodal Adversarial Attacks via
    Multi-Granularity Semantic Alignment**, Neurocomputing 2025.
    [DOI](https://doi.org/10.1016/j.neucom.2025.131534)
5.  **Text-Guided Gradient Refinement (TGGR)**, AAAI 2026.
    [DOI](https://doi.org/10.1609/aaai.v40i7.37436)
6.  **Grounding-Driven Attack (GDA)**, arXiv:2602.09431.
    [arXiv](https://arxiv.org/abs/2602.09431)
7.  **M-Attack-V2 / Pushing the Frontier of Black-Box LVLM Attacks via
    Fine-Grained Detail Targeting**, arXiv:2602.17645.
    [arXiv](https://arxiv.org/abs/2602.17645)
8.  **PRAF-Attack**, arXiv:2605.09902.
    [arXiv](https://arxiv.org/abs/2605.09902)
9.  **Intermediate Projector Guided Attack (IPGA)**, IEEE TIFS 2026.
    [DOI](https://doi.org/10.1109/TIFS.2026.3702560)
10. **SGHA-Attack: Semantic-Guided Hierarchical Alignment**, IEEE
    TIFS 2026. [DOI](https://doi.org/10.1109/TIFS.2026.3757583) ·
    [Code](https://github.com/BiiiGerrr/SGHA-Attack)
11. CLIP model configs:
    [ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16/blob/main/config.json),
    [ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/config.json),
    [LAION
    ViT-g/14](https://huggingface.co/laion/CLIP-ViT-g-14-laion2B-s12B-b42K/blob/main/config.json).

------------------------------------------------------------------------

## Final research judgement

**Không nên tiếp tục chỉ tăng steps hoặc tăng beta cho global G/O.**
N100 cho thấy Local OT vẫn tốt hơn global-only Exp1/Exp16 ở phần lớn
metrics; E16 chưa chứng minh được lợi ích ổn định do còn confound seed
và view clipping.

Hướng có cơ sở nhất để thử tiếp là:

10. Giữ local OT hoặc một local-region term làm baseline.
11. Thêm target graph grounded từ target image + caption + OCR.
12. Đưa relation vào pairwise region loss, không chỉ phrase cosine.
13. Dùng anchor-wise TGGR thay cho một global text gradient duy nhất.
14. Dùng graph-conditioned view weights và loại/downweight view bị
    clipping mạnh.
15. Benchmark trực tiếp với GDA, TGGR, M-Attack-V2, IPGA và SGHA trước
    khi chốt novelty claim.

Đây là research hypothesis có evidence hỗ trợ từ failure patterns và
trajectory logs, chưa phải kết quả đã được chứng minh.
