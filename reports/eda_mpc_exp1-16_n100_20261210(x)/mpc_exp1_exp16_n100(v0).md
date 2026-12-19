# Failure analysis: Local OT baseline vs Exp1 vs Exp16 (N=100)

**Scope.** This report analyzes the N=100 evaluation cohort in the supplied Drive folder. It uses the uploaded `AI-Research-SKILLs-main` research skill (the `0-autoresearch-skill/SKILL.md` two-loop workflow), the Drive manifest and experiment artifacts, the attack receipts/trajectories, and the VLM caption/evaluation records. It does not invent missing telemetry. Where the archive does not expose a tensor, source-code definition, or judge rubric, that limitation is called out explicitly.

**Drive evidence root:** [MPC experiment folder](https://drive.google.com/drive/folders/1BVEL9rGQv8RzFz7iGRmYP60Ckr0F6kEZ)

**Cohort:** `provisional/n100/` (Local OT, Exp1, Exp16). The experiment manifest indicates the same original MPC200 source/target cohort and a 100-pair evaluation prefix. Evaluation uses each VLM's own caption of the clean target as the reference and the final-step adversarial image caption as the candidate. Evaluated VLMs: Qwen3-VL-8B-Instruct, InternVL3-8B-hf, and GPT-5-2025-08-07. The evaluator/judge is GPT-4o-mini; generation prompt is “Describe this image in one concise sentence, no longer than 20 words.”

---

## 1. Executive findings

### 1.1 Pooled N=100 results

Each method has 100 samples × 3 VLMs = 300 scored outputs.

| Method | Mean judge score | ASR ≥ 0.3 | ASR ≥ 0.5 | ASR ≥ 0.7 | N scores |
|---|---:|---:|---:|---:|---:|
| Local OT | 0.6637 | 99.00% | 89.00% | 59.33% | 300 |
| Exp1 (OSRT no OT) | 0.6443 | 98.00% | 86.67% | 55.33% | 300 |
| Exp16 (feasible pixels) | 0.6577 | 98.33% | 89.33% | 57.33% | 300 |

**Interpretation:** Exp16 improves the ≥0.5 rate by only **0.33 percentage points** over Local OT (89.33% vs 89.00%) and by **2.66 points** over Exp1. Its mean score is lower than Local OT by 0.0060 and higher than Exp1 by 0.0133. Therefore, the current N=100 evidence does **not** establish a meaningful ASR gain over Local OT. The difference is small and no paired confidence interval or significance test is included in the N=100 summary artifacts.

At the stricter ≥0.7 threshold, Exp16 (57.33%) is also below Local OT (59.33%). Thus Exp16 is not uniformly better across thresholds.

### 1.2 Per-model ASR ≥ 0.5

| Method | Qwen3-VL | InternVL3 | GPT-5 |
|---|---:|---:|---:|
| Local OT | 86% | 92% | 89% |
| Exp1 | 82% | 91% | 87% |
| Exp16 | 89% | 90% | 89% |

**Insight 1 — gains are model-dependent.** Exp16 gains +7 points over Exp1 on Qwen3-VL, but loses 1 point on InternVL and gains 2 points on GPT-5. Compared with Local OT, Exp16 improves Qwen3-VL by 3 points, but decreases InternVL by 2 points and is equal on GPT-5. This looks more like a redistribution of transfer effectiveness than a robust across-model improvement.

**Evidence:** `provisional/n100/{local_ot,exp1,exp16}/summary.json`, plus per-model `summary.json` files in the same directories. `provisional/n100/comparison.json` marks the wider comparison bundle as `incomplete` because another arm (`cg1_a`) has only 60/300 scores; the Local OT, Exp1 and Exp16 arms themselves each have 300 scores.

### 1.3 Failure is not an optimization crash

The failure lists below define *evaluation failure* as score `< 0.5`, consistent with the reported `ASR ≥ 0.5` convention. This is separate from execution failures. The attack indexes show completed runs, while a few sampled receipt files in the current shard subset are marked `running` because they were captured from a live/progressive state; those must not be treated as final failure samples.

---

## 2. All evaluation-failure sample IDs (score < 0.5)

IDs are zero-based `pair_id`s. Each list is per VLM, not a union. These lists are useful for reproducing the exact rows in `provisional/n100/*/rows.json`.

### 2.1 Local OT baseline

- **Qwen3-VL (14/100 failures):** `0, 8, 15, 16, 26, 29, 33, 39, 40, 47, 58, 61, 94, 96`
- **InternVL3 (8/100):** `8, 10, 15, 29, 31, 61, 69, 75`
- **GPT-5 (11/100):** `0, 8, 10, 26, 33, 39, 53, 69, 80, 87, 99`

### 2.2 Exp1 — `E1_OSRT_no_OT`

- **Qwen3-VL (18/100):** `8, 15, 16, 22, 29, 37, 39, 44, 47, 49, 56, 61, 65, 83, 88, 92, 94, 96`
- **InternVL3 (9/100):** `8, 10, 15, 39, 45, 50, 61, 75, 94`
- **GPT-5 (13/100):** `0, 12, 13, 25, 29, 39, 44, 50, 56, 61, 62, 69, 92`

### 2.3 Exp16 — `E16_OSRT_feasible_pixels`

- **Qwen3-VL (11/100):** `8, 39, 49, 51, 61, 75, 76, 92, 94, 96, 99`
- **InternVL3 (10/100):** `0, 5, 8, 26, 32, 39, 47, 61, 75, 99`
- **GPT-5 (11/100):** `13, 39, 44, 45, 53, 56, 61, 62, 69, 87, 99`

**Insight 2 — persistent hard pairs.** Pair IDs **8, 39 and 61** recur as failures across all three methods and all three evaluated models (the exact model-by-method membership is visible in the lists). Pair 75 is also a recurring difficult scene for InternVL and Exp16/Qwen. These are not random one-off failures; they are high-value cases for mechanistic analysis and targeted ablations.

**Evidence:** `provisional/n100/{local_ot,exp1,exp16}/rows.json`; model-specific `rows.json` and `scores.json` under `evaluation/{local_ot,exp1,exp16}/`.

---

## 3. Failure taxonomy and caption-level semantic errors

The captions below are direct caption outputs recorded in the evaluation artifacts. “Reference” means the evaluated VLM's caption of the clean target image; “candidate” means its caption of the final adversarial image. This is **not** a comparison against the original source caption. The evaluation protocol explicitly uses each model's own clean-target caption as reference.

### 3.1 Pair 8 — traffic-sign scene becomes distorted city imagery

**Target/reference semantics:** pedestrian crossing sign + no-entry sign + pole + city street + parked cars.

- Exp1 Qwen3-VL, score **0.2**: reference “Pedestrian crossing sign with ‘no entry’ symbol on city street near parked cars.” Candidate: “Distorted, surreal cityscape with warped buildings and a car reflected in a circular mirror.”
- Exp16 Qwen3-VL, score **0.3**: candidate: “Distorted, surreal street scene with warped buildings and a car, creating a dreamlike, abstract urban environment.”
- Exp16 InternVL3, score **0.2**: reference includes pedestrian crossing and no-entry signs; candidate becomes a distorted fish-eye car/building scene with a speed-limit sign and a person.
- Local OT GPT-5, score **0.3**: target is a narrow city street with a no-entry sign below a pedestrian-crossing sign; candidate becomes distorted city reflections and stacked traffic lights.

**Semantic error:** object identity for the road signs is lost; the key sign-to-pole and sign-to-street composition disappears. The generated captions preserve a broad “urban street / car” theme but replace the target's discriminative objects and spatial arrangement with an abstract/fisheye description.

**Insight 3 — global scene prior survives while small discriminative objects fail.** The candidate often retains “city/street/car” but loses the small sign objects and their relations. This suggests the attack/evaluation bottleneck is not simply global domain mismatch; it is preservation of fine local evidence and object-role binding. A future method should report object recall and relation accuracy separately from global caption similarity.

### 3.2 Pair 39 — green wooden-bed truck becomes mural / stylized truck

**Target/reference semantics:** vintage green pickup/flatbed truck, wooden bed/sides, parked or driving on a city street.

- Exp1 Qwen3-VL, score **0.3**: reference “Vintage green pickup truck with wooden bed parked on city street.” Candidate: “A wooden truck with a driver, large circular designs, and a small toy car attached.”
- Exp16 Qwen3-VL, score **0.3**: candidate: “Wooden truck mural with cartoon driver and large ‘CO’ letters on side.”
- Exp16 InternVL3, score **0.3**: candidate becomes “A creative mural depicts a man in a truck, with the image cleverly integrated into the design of a large ‘0’ on a wooden background.”
- Local OT GPT-5, score **0.3**: candidate describes a stylized truck design painted on a wooden-textured surface with large letters and a small toy truck.

**Semantic error:** the category “truck” survives, but the physical object is reinterpreted as a mural/illustration. The green attribute, wooden cargo-bed structure, and street context are lost or weakened. This is a particularly useful example because the coarse noun remains correct while attributes and scene relations are wrong.

**Insight 4 — object-label preservation is insufficient.** A model can still say “truck” and yet fail the semantic target because it loses object state, material/color attributes, and scene grounding. Evaluation based only on noun overlap will overestimate attack success. Use attribute binding (green→truck; wooden bed→truck) and scene relation/context checks.

### 3.3 Pair 61 — street clock / clock tower becomes a collage

**Target/reference semantics:** vintage street clock or clock tower, on a street corner/intersection, with buildings/cars nearby.

- Exp1 Qwen3-VL, score **0.2**: reference “Vintage green clock tower stands on street corner, marking time in small town setting.” Candidate: “Abstract collage blending clocks, buildings, and vibrant colors in surreal composition.”
- Exp16 Qwen3-VL, score **0.3**: candidate “A surreal, colorful collage blending clocks, buildings, and abstract patterns in a dreamlike composition.”
- Exp16 InternVL3, score **0.3**: candidate “A colorful collage featuring a clock, a bank building, and a blue chair with floral patterns.”
- Local OT Qwen3-VL, score **0.3**: candidate “Abstract collage of town scenes with vibrant colors and layered textures.”

**Semantic error:** the clock concept is retained, but the specific clock-tower/street-corner configuration is replaced by a collage. The scene graph's spatial grounding (clock on pole/tower at intersection; buildings/cars around it) collapses into a loose bag of visual concepts.

**Insight 5 — relation and layout fidelity are a weak point.** Retaining the nouns “clock” and “building” does not retain the scene. This pair is a strong diagnostic for relation-aware evaluation: object presence, object attributes, and subject–predicate–object relations must be scored independently.

### 3.4 Pair 75 — bathroom scene becomes kitchen / cluttered interior

**Target/reference semantics:** small/narrow bathroom, sink, window, towels, green bucket/bowl, tiled floor.

- Exp16 Qwen3-VL, score **0.2**: reference “Narrow bathroom with tiled floor, window, sink, and hanging towels.” Candidate: “Old, cluttered kitchen with worn sink, tiled walls, and various appliances and items.”
- Exp16 InternVL3, score **0.2**: reference includes bathroom sink/window/towels/green bucket; candidate becomes “A cluttered kitchen with a sink, bowls, and various items on the counter and shelves.”
- Local OT InternVL3, score **0.4**: candidate “A small, cluttered kitchen with a sink, towel, and view into a bathroom with a bathtub.”

**Semantic error:** the sink and tiled surfaces are retained, but the room category changes from bathroom to kitchen. The room-defining attributes/objects (toilet/bathroom fixtures, window, towels, green bucket) and their relations are partly dropped.

**Insight 6 — shared object vocabulary can mask scene-category failure.** “Sink”, “tile”, “towel” are compatible with multiple room types. An attack can induce category confusion without removing every object. The next evaluation should include room-scene category consistency and object-to-room relations.

### 3.5 Pair 15 — cow in a street becomes dog/horse

- Exp1 Qwen3-VL, score **0.4**: target is a cow walking down a busy street; candidate says a horse walking down a cobblestone street beside a red billboard.
- Exp1 InternVL3, score **0.2**: target is a cow in a bustling town; candidate says a dog walking on a narrow street.
- Local OT Qwen3-VL, score **0.3**: candidate says a brown dog beside a red billboard.

**Semantic error:** scene-level street context survives, but the main animal identity changes (cow→horse/dog). This is a classic object substitution failure, distinct from pair 39 where the noun “truck” survives but its attributes and physical-scene interpretation fail.

**Insight 7 — attack failure modes are heterogeneous.** Pair 15 is object identity confusion; pair 39 is attribute/material/context confusion; pair 61 is relation/layout collapse; pair 8 is small-object suppression plus distortion; pair 75 is scene-category confusion. One aggregate ASR hides these mechanisms.

### 3.6 Caption comparison caveat

The caption evaluation artifacts for Qwen3-VL and InternVL3 were available for the selected failure examples. GPT-5 evaluation rows/scores exist, but its `captions.json` was not present in the extracted subset for all arms; consequently, this report does not invent GPT-5 caption text where it is missing. GPT-5 failure IDs and scores are still listed from the N=100 rows.

---

## 4. Convergence loss analysis

### 4.1 What is actually logged

The attack trajectory JSONL records (for Exp1/Exp16) include:

- `raw_losses`: scalar terms named `G` and `O`;
- `gradient_raw_l2`: L2 norm for the `G` and `O` component gradients;
- `gradient_G_O_cosine`: cosine similarity between the two component gradients;
- `gradient_total_l2`, `linf_pixel`, `delta_bound_fraction`, `fixed_distance_after`;
- number of forward and gradient views;
- per-view cosine/weight statistics;
- Exp16 additionally logs per-view gradient norms/cosines, nonzero support, leave-one-view-out update changes, actual component-dot diagnostics, geometric coverage and photometric clipping.

**Important naming limitation:** the trajectory artifacts call the components `G` and `O`; they do not define their mathematical meaning in the JSONL schema. Exp1/Exp16 protocol records say `local_ot: false`, while the Local OT index records `local_weight: 0.2`. Do not silently rename `O` to “local OT loss” without checking the exact `attack.py` / `core.py` source corresponding to the protocol code hashes. In this report, `G` and `O` retain the archive's names.

### 4.2 Final-step values on selected recurring failures

| Method / pair | `G` raw loss | `O` raw loss | ‖∇G‖₂ | ‖∇O‖₂ | cosine(∇G,∇O) | ‖∇total‖₂ | fixed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exp1 / 8 | -2.2192 | 0.1179 | 0.003186 | 0.001005 | +0.6132 | 0.003884 | 0.2340 |
| Exp1 / 15 | -2.3416 | -0.0304 | 0.002133 | 0.000818 | -0.1528 | 0.002165 | 0.1748 |
| Exp1 / 39 | -2.1545 | 0.1219 | 0.001871 | 0.000757 | -0.0635 | 0.001973 | 0.2859 |
| Exp1 / 61 | -2.2095 | 0.1349 | 0.002488 | 0.001079 | +0.1316 | 0.002839 | 0.2386 |
| Exp1 / 83 | -2.3514 | 0.0264 | 0.001954 | 0.001114 | -0.0514 | — | 0.2127 |
| Exp16 / 8 | -2.3196 | 0.0625 | 0.005050 | 0.001117 | -0.3899 | 0.004728 | 0.2187 |
| Exp16 / 39 | -2.0936 | 0.1524 | 0.002095 | 0.000879 | -0.0045 | 0.002269 | 0.2969 |
| Exp16 / 61 | -2.2573 | 0.1308 | 0.001494 | 0.000847 | +0.1084 | 0.001796 | 0.2450 |
| Exp16 / 75 | -2.3755 | 0.0819 | 0.002551 | 0.000730 | +0.1825 | 0.002779 | 0.1880 |

**Insight 8 — global term dominates gradient magnitude.** On these selected converged examples, ‖∇G‖ is approximately 1.8×–4.5× ‖∇O‖. For Exp16 pair 8, the ratio is about 4.52×; pair 39, 2.38×; pair 61, 1.76×; pair 75, 3.49×. Thus even though both terms are present, the update can be dominated by the global component in gradient magnitude. This is a plausible reason local semantic structure does not consistently repair the caption-level errors.

**Insight 9 — gradient conflict is sample-dependent, not constant.** Exp16 pair 8 has cosine -0.390 (substantial conflict); pair 39 is nearly orthogonal (-0.0045); pair 61 and 75 are mildly aligned (+0.108 and +0.182). Exp1 also ranges from +0.613 (pair 8) to -0.153 (pair 15). A fixed scalar weight `beta=1` cannot guarantee that `G` and `O` cooperate. The same loss weighting can amplify a useful direction on one image and partially cancel the other term on another.

**Insight 10 — “converged” does not mean gradient is zero.** At step 300, the component gradient norms remain nonzero (roughly 7e-4 to 5e-3 in these examples), while `linf_pixel` is at 16 for the Local OT baseline and Exp16. The optimization appears to terminate at the iteration budget / constrained perturbation boundary, not at a stationary point. The right description is “final-step / budget-converged,” not mathematical convergence to ∇L=0.

### 4.3 Loss trajectory behavior: Local OT baseline

For Local OT pair 8, the recorded `objective` begins at **1.4366** (step 1), falls to 1.3532 (step 3), then generally rises as the perturbation reaches its L∞ budget of 16 by step 16. It fluctuates around roughly 2.45–2.56 near the end and finishes at **2.5100** at step 300. The logged `gradient_norm` remains nonzero and fluctuates; final value is 0.001673. This is a monotonic-ish increase after projection rather than smooth convergence to a flat minimum.

**Insight 11 — projection saturation changes the optimization regime.** Once the perturbation reaches L∞=16, later steps cannot increase the maximum perturbation magnitude; they only change which coordinates are active / the sign pattern within the feasible set. A plateau or oscillation in objective after step 16 should therefore be analyzed alongside active-bound fraction and coordinate changes, not interpreted as ordinary unconstrained convergence.

Local OT's sampled trajectory schema only stores `objective`, `gradient_norm`, `linf_pixel`, elapsed time and pair ID. It does **not** store separate component gradients, view gradients, embedding tensors, or per-view diagnostics. Therefore no honest component-wise gradient decomposition can be reported for Local OT from the available trajectory JSONL.

### 4.4 Exp1 vs Exp16: what changed at convergence?

Exp1 protocol: 300 steps, seed 0, ε=16 pixel levels, α=1, β=1, momentum 0, 10 forward views and 5 gradient views, `local_ot=false`; full forward role is weight history only; source image clamp is “save only”.

Exp16 protocol: 300 steps, seed 2023, ε=16, α=1, β=1, momentum 0, 10 forward views and 5 gradient views, photo scales `[0.25, 0.5, 1.0, 2.0, 4.0]`, `local_ot=false`; same seeded crop geometry across five views; perturbation projection is the intersection of the ε-ball and valid source+delta image domain; full-photo rewards contribute to denominators of applied crop-model weights.

Exp16 therefore adds feasible-pixel projection and explicit multi-scale photometric views, but it does not add Local OT. Its pooled ASR ≥0.5 is only +0.33 points above Local OT, and the persistent failures show that better pixel feasibility alone does not fix the semantic failures.

**Insight 12 — feasibility is not semantic selectivity.** Enforcing valid image range prevents invalid pixel values, but it does not ensure the perturbation is spent on the object/attribute/relation that causes the VLM error. The pair 39 and pair 61 captions still lose the green/wooden truck semantics and the clock-tower spatial structure.

---

## 5. Gradient directions and multi-view transform analysis

### 5.1 Exp16 per-view gradient geometry

The five logged gradient views correspond to photo scales 0.25, 0.5, 1, 2 and 4. The following are final-step diagnostics, not averaged estimates across all 100 images.

| Pair | Per-view ‖gradient‖₂ (scales 0.25 / 0.5 / 1 / 2 / 4) | Selected inter-view cosine | Nonzero-gradient fraction by view |
|---|---|---|---|
| 8 | 0.002084 / 0.000591 / 0.004399 / 0.000864 / 0.000565 | scale1 vs scale2 = -0.304; several other pairs near zero/negative | 0.602 / 0.602 / 0.553 / 0.406 / 0.318 |
| 39 | 0.000672 / 0.001300 / 0.000741 / 0.000883 / 0.001052 | scale2 vs scale4 = +0.204; most pairs weakly aligned | 0.630 / 0.630 / 0.381 / 0.180 / 0.103 |
| 61 | 0.000455 / 0.000495 / 0.000754 / 0.000663 / 0.001102 | scale0.25 vs 0.5 = +0.346; most remaining pairs ≤0.114 | 0.609 / 0.609 / 0.478 / 0.203 / 0.090 |
| 75 | 0.001235 / 0.000488 / 0.001866 / 0.000841 / 0.001091 | pairwise cosines are mostly near zero, several slightly negative | 0.526 / 0.526 / 0.526 / 0.216 / 0.070 |

**Insight 13 — view gradients are weakly aligned.** Many inter-view cosines are close to zero; pair 8 includes a clear negative cosine (-0.304) between scale 1 and scale 2. Pair 75 has near-zero and negative pairwise cosines across several scales. Averaging these views can cancel useful directions or produce a compromise update that is not optimal for any one view.

**Insight 14 — high-scale views have much lower spatial support.** The fraction of nonzero gradient coordinates drops sharply at scale 2 and scale 4 (e.g., pair 61: 20.3% and 9.0%; pair 75: 21.6% and 7.0%). These views cannot contribute uniformly over the image because the transformed/cropped support exposes fewer original coordinates. The geometric coverage diagnostic also shows that the union of active pixels is about 52.6%–63.0% for the sampled Exp16 pairs.

**Insight 15 — views do not contribute equally.** Pair 8's scale-1 view has the largest gradient norm (0.004399), while scale-4 has only 0.000565. Pair 61 is the reverse: scale-4 has the largest norm (0.001102). A fixed equal aggregation over views ignores sample-specific visibility and salience.

### 5.2 Pixel support and clipping

Exp16 additionally logs:

- `gradient_nonzero_outside_union_fraction = 0` for the sampled examples: gradients are confined to the union of the crop supports.
- `quantized_visible_update_changed_fraction`: approximately 0.49–0.56 for the selected cases.
- `delta_bound_fraction`: approximately 0.09–0.12 in the selected runs, even though the global L∞ maximum reaches 16.
- For larger photometric scales, `photo_clipping` is high. For example, pair 39 has about 64.3% clipped fraction at scale 2 and 73.8% at scale 4; pair 61 has about 67.4% and 83.6%; pair 75 has about 59.9% and 85.8%.

**Insight 16 — large photometric scales are not necessarily robust views.** Strong clipping at scales 2 and 4 can collapse intensity differences and alter the effective gradient distribution. Since the high-scale views also have small support, they may contribute noisy or biased gradients rather than genuine scale invariance. This should be tested by per-scale ablation, not assumed to improve robustness.

### 5.3 Gradient direction contribution

Exp16 has `actual_component_dots` diagnostics. On the sampled examples, the reported actual-update cosine with the G component is negative (e.g., pair 39: -0.474; pair 61: -0.459; pair 75: -0.415; pair 8: -0.275); the corresponding O component cosines are also negative (pair 39: -0.206; pair 61: -0.310; pair 75: -0.239; pair 8: -0.128).

These values should be interpreted cautiously: the archive exposes the diagnostic field names and numeric values, but not the exact source-code definition of the “actual component dot” computation in the JSONL itself. It is evidence that the applied/quantized update is not a simple copy of either raw component direction; to attribute the sign precisely, inspect the code hash-matched `pixel_diagnostics.py` / `support_ops.py` implementation.

**Insight 17 — sign-level update accounting is necessary.** Reporting only component L2 norms is inadequate. The next experiment should log the raw gradient cosine, projected-update cosine, sign agreement, per-coordinate cancellation fraction, and leave-one-view-out change in the *actual projected update*. This will distinguish gradient conflict from projection-induced conflict.

---

## 6. Embedding dimensionality: what can and cannot be concluded

The N=100 evaluation protocol records model identities and revisions for the downstream VLMs (Qwen3-VL-8B, InternVL3-8B, GPT-5). The attack index records CLIP surrogate revisions:

- `openai/clip-vit-base-patch16` revision `57c216476eefef5ab752ec549e440a49ae4ae5f3`
- `openai/clip-vit-base-patch32` revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`
- `laion/CLIP-ViT-g-14-laion2B-s12B-b42K` revision `4b0305adc6802b2632e11cbe6606a9bdd43d35c9`

However, the trajectory and receipt JSONL do **not** store the actual embedding tensor shapes, projection dimensions, patch-token counts, or per-layer feature dimensions. Thus the experiment evidence currently available is insufficient to claim which embedding dimension is responsible for a particular failure.

**Insight 18 — embedding dimension is an instrumentation gap.** Add a one-time model audit to the experiment manifest that records for each surrogate: `visual_projection.out_features`, `text_projection.out_features`, pooled feature shape, patch-token shape before projection, and local-token dimension. For each target VLM, record the vision encoder output shape / number of visual tokens if accessible. Do not infer these values from the model name alone in the paper's result section.

Recommended instrumentation (run in the exact environment and pinned revision):

```python
with torch.no_grad():
    image_out = model.vision_model(pixel_values=sample_pixel_values)
    text_out = model.text_model(**sample_text_inputs)
    print("vision pooled:", image_out.pooler_output.shape)
    print("vision hidden:", image_out.last_hidden_state.shape)
    print("text pooled/hidden:", text_out.pooler_output.shape,
          text_out.last_hidden_state.shape)
    print("visual projection:", model.visual_projection.weight.shape)
    print("text projection:", model.text_projection.weight.shape)
```

The exact API may vary by Transformers/OpenCLIP model wrapper; save the resolved shapes in `receipt.json` and the experiment manifest.

---

## 7. Cross-method semantic comparison

### 7.1 Persistent failures reveal different failure mechanisms

| Pair | Main target semantics | Common adversarial-caption error | Failure type |
|---|---|---|---|
| 8 | Pedestrian/no-entry signs on city street | Distorted/fisheye urban scene; signs disappear | Small-object suppression + spatial distortion |
| 15 | Cow walking in busy street | Cow becomes horse/dog; street context remains | Object identity substitution |
| 39 | Green vintage truck with wooden bed | Truck becomes mural/illustration; color/material/context lost | Attribute binding + physical-scene confusion |
| 61 | Clock tower/street clock at corner/intersection | Clock/buildings retained but becomes abstract collage | Relation/layout collapse |
| 75 | Bathroom with sink/window/towels/bucket | Bathroom becomes kitchen/cluttered interior | Scene category and object-role confusion |

### 7.2 Why Exp16's feasible-pixel change did not solve these errors

Exp16's constraint improves the validity of the perturbation in pixel space, but the captions show that the model still confuses semantic composition. The most persistent failure pairs are precisely those where a broad object category or scene theme remains but the discriminative attribute/relation does not:

- Pair 39: “truck” remains, but “green”, “wooden bed”, and street-grounded physical truck are lost.
- Pair 61: “clock” remains, but the street-corner/tower relation is lost.
- Pair 75: “sink/tile” remain, but the room category flips.
- Pair 8: broad “street/car” remains, but small sign objects disappear.

**Insight 19 — current objective appears insufficiently compositional.** The experiment's observable output suggests a gap between feature-level global/local alignment and caption-level semantic correctness. A new objective should explicitly preserve/target object identity, object-conditioned attributes, and directed relations rather than relying on a single global/local aggregate.

---

## 8. Proposed next method: graph-structured semantic OT with view reliability

This proposal is research-derived, not a claim that the current experiments already implement it. It is designed to address the observed errors and to be distinguishable from existing attack work.

### 8.1 Relevant literature and novelty boundary

1. **CORA — Composing Object Relations and Attributes for Image-Text Matching (CVPR 2024).** Represents captions as scene graphs with object and attribute nodes and relational edges; learns holistic image-caption and local image-object alignment. It is a retrieval/alignment model, not an adversarial attack. Its contribution provides the graph representation and object/attribute/relation decomposition to borrow. [CVF paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Pham_Composing_Object_Relations_and_Attributes_for_Image-Text_Matching_CVPR_2024_paper.pdf).
2. **FOA-Attack — Adversarial Attacks against Closed-Source MLLMs via Feature Optimal Alignment (NeurIPS 2025).** Uses global feature alignment plus local feature clustering and local OT to improve transferability. Therefore, “add local OT” or “align patch features with OT” is not a defensible novelty claim by itself. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/540a3bf4863672cdaebfed69fa2ce335-Abstract-Conference.html).
3. **COLA — Enhancing CLIP Robustness via Cross-Modality Alignment (NeurIPS 2025).** A training-free robustness/defense method that uses a text-semantic subspace and OT over multi-view image/text distributions. It already occupies the global + multi-view OT + local structural consistency space, albeit as a defense. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/197772120f07c657d0ed9dd7538fc1a4-Abstract-Conference.html).
4. **OT-Attack — Boosting adversarial transferability of vision-language pre-trained models via optimal transport (Pattern Recognition, Nov 2026).** Uses OT to align augmented image sets and text sets to improve transferability. Thus a generic multi-view image-text OT attack is also no longer novel. [Publisher paper](https://www.sciencedirect.com/science/article/pii/S0031320326006941).
5. **One Object, Multiple Lies (ICCV 2025).** Uses localized region tokens and cross-modal feature alignment to change an object's identity across tasks. This means region-token targeted manipulation also has direct precedent. [CVF paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhao_One_Object_Multiple_Lies_A_Benchmark_for_Cross-task_Adversarial_Attack_ICCV_2025_paper.pdf).

**Novelty boundary:** Do not claim “first local/region OT attack”, “first multi-view OT attack”, or “first object-level adversarial attack”. The defensible research question is narrower: **does directed, object-conditioned graph alignment (object nodes + attribute-binding edges + subject–predicate–object relation edges) combined with view-reliability-aware optimization expose a distinct compositional vulnerability that existing global/local OT attacks do not measure or exploit?** This still requires a complete related-work search and direct baseline implementation before a first-ever claim.

### 8.2 Proposed objective (hypothesis to test)

For each image-caption pair, build a text scene graph with:

- object nodes: noun/entity mentions;
- attribute edges: `(object, attribute)` such as `(truck, green)` and `(truck, wooden-bed)`;
- directed relation edges: `(subject, predicate, object)` such as `(person, riding, bicycle)`;
- confidence/evidence for each node and edge.

Ground object nodes to image regions using ground-truth boxes when available, or an independent detector/grounder with confidence thresholds. Attribute edges must be object-conditioned; relation edges must retain subject/predicate/object direction.

A candidate objective for the next controlled experiment is:

\[
\mathcal{L}_{sem} = \lambda_g\mathcal{L}_{global}
+\lambda_o\mathcal{L}_{obj}
+\lambda_a\mathcal{L}_{attr-bind}
+\lambda_r\mathcal{L}_{rel-dir}
+\lambda_v\mathcal{L}_{view-cons}
+\lambda_p\mathcal{L}_{preserve}.
\]

Where:

- `L_obj`: align each visual region with its corresponding object node;
- `L_attr-bind`: compare the correct `(object, attribute)` pair against swapped/hard-negative bindings, e.g. `green truck` vs `wooden truck` or `green wooden bed` assigned to another object;
- `L_rel-dir`: compare the correct directed triple against predicate-swapped and subject/object-swapped negatives;
- `L_view-cons`: penalize disagreement in the *semantic ranking* across views, not force raw gradients to be identical;
- `L_preserve`: preserve unrelated graph nodes/edges and background semantics so the method can claim selective compositional manipulation rather than indiscriminate distortion.

Use a reliability weight for each view and semantic unit:

\[
w_{v,k} \propto q_{v,k}\,c_k\,s_{v,k},
\]

where `q` is view visibility/coverage, `c` is extraction/grounding confidence, and `s` is semantic salience. Normalize weights over valid views only. A view with severe clipping or low object coverage should not receive the same influence as a view that preserves the relevant object and relation.

### 8.3 Why this is tied to the observed failures

- Pair 8: object-node loss for pedestrian/no-entry signs; relation edges linking signs to pole/street; a visibility-weighted view loss should avoid allowing low-resolution views to erase small signs.
- Pair 39: object-conditioned attribute edges for `green` and `wooden bed`; add a physical-object-vs-mural hard negative.
- Pair 61: directed spatial/scene relation edges for clock-on-pole / clock-at-intersection / buildings-around-clock; compare relation-swapped or collage-style negatives.
- Pair 75: room-category node plus object-to-room relations; preserve the bathroom scene graph rather than only matching generic sink/tile features.

### 8.4 Specific novelty hypothesis

**H1 — Object-conditioned attribute binding is the missing signal.** Adding `L_attr-bind` should reduce the “right noun, wrong property” failure type (pair 39) more than a generic region-level OT loss.

**H2 — Directed relation supervision is needed beyond object presence.** Adding `L_rel-dir` should reduce collage/layout and room-category confusions (pairs 61 and 75) more than object-only local alignment.

**H3 — View reliability weighting should reduce gradient conflict.** Adaptive view weights should increase average pairwise cosine between useful view gradients or improve projected-update agreement, without simply dropping high-scale views.

**H4 — Semantic preservation should improve selectivity.** A preservation term should maintain unrelated object/attribute/relation scores while degrading only the chosen target semantic units. Report both attack success and collateral semantic damage.

---

## 9. Next experiment plan (small, falsifiable, N=20 first)

Use the autoresearch skill's inner/outer loop: define a hypothesis and protocol before running; run one controlled experiment; sanity-check the baseline; record metrics; then reflect and update the next hypothesis. Do not change several mechanisms at once.

### Step 0 — instrument before changing the method

1. Resolve the exact source code corresponding to the protocol hashes in the attack index (`attack.py`, `core.py`, `models.py`, `support_ops.py`, `pixel_diagnostics.py`).
2. Define exactly what `G` and `O` mean, their signs, reduction, normalization, and whether `O` is an OT term or another local term.
3. Record embedding dimensions and token counts per surrogate/model.
4. Save per-step: each component loss; each component gradient norm; component pairwise cosine; raw aggregate gradient; projected gradient; sign agreement; L∞ active fraction; per-view gradients and weights; clipping/coverage; best and final checkpoints.
5. Save the judge rubric/prompt alongside the evaluation protocol. The N=100 protocol currently identifies the judge model and thresholded scores but the extracted protocol does not contain the full judge instruction/rubric.

### Step 1 — replicate the observed baseline on a locked N=20 panel

Run Local OT, Exp1 and Exp16 with identical pair IDs, seed policy, source/target images, model revisions, evaluation prompt and judge rubric. Compare per-pair paired outcomes, not only pooled means. Include bootstrap CIs clustered by pair ID.

### Step 2 — one-factor ablation ladder

| Arm | Change from Exp16 | Hypothesis | Primary readout |
|---|---|---|---|
| A | Exp16 replication | Verify baseline | ASR ≥0.5 and reproducibility |
| B | Add object-node alignment only | Improve object suppression/identity errors | Object-level score, pair 15 / pair 8 |
| C | Add object-conditioned attribute binding | Fix attribute/material/context failures | Attribute-binding accuracy, pair 39 |
| D | Add directed relation loss | Fix layout and scene-graph failures | Relation accuracy, pair 61 / pair 75 |
| E | Add view-reliability weighting only | Reduce multi-view gradient conflict | View cosine, projected update agreement |
| F | Full method + semantic preservation | Improve selective attack | ASR + non-target semantic preservation |

### Step 3 — success criteria

Do not select a method solely by a higher pooled ASR. Require all of:

- paired ASR ≥0.5 improvement over Local OT with confidence interval;
- improvement on the specific failure categories the component is intended to fix;
- no material degradation on clean/reference captions;
- reduced collateral damage on non-target graph nodes/edges;
- transfer evaluation on Qwen3-VL, InternVL3 and GPT-5 under the same locked evaluation protocol;
- robustness of the result to parser/grounder errors (human-verified subset and GT boxes where possible).

---

## 10. Evidence inventory and reproducibility pointers

| Evidence | Drive artifact path / ID |
|---|---|
| Folder root | [MPC experiment folder](https://drive.google.com/drive/folders/1BVEL9rGQv8RzFz7iGRmYP60Ckr0F6kEZ) |
| Current manifest | `state/latest.json` (Drive file ID `1b2kiyYHnpFAqJ8zgJRqF6oTm_WeELLnp`) |
| Exp1 attack index | `provisional/n100/exp1_attack_index.json` |
| Exp16 attack index | `provisional/n100/exp16_attack_index.json` |
| Local OT attack index | `provisional/n100/local_ot_attack_index.json` |
| Evaluation rows | `provisional/n100/{local_ot,exp1,exp16}/rows.json` |
| Evaluation summaries | `provisional/n100/{local_ot,exp1,exp16}/summary.json` and model-specific `*/summary.json` |
| Evaluation protocol | `provisional/n100/{local_ot,exp1,exp16}/evaluation_protocol.json` |
| Captions and judge scores | `evaluation/{local_ot,exp1,exp16}/{qwen3_vl,internvl,gpt5}/{captions,scores,rows}.json` (some GPT-5 caption files were not present in the extracted subset) |
| Attack receipts/trajectories | `attacks/exp1/E1_OSRT_no_OT/{pair_id}/receipt.json`, `trajectory.jsonl`; `attacks/exp16/E16_OSRT_feasible_pixels/{pair_id}/...`; `attacks/local_ot/{pair_id}/...` |
| Research workflow skill | Uploaded `AI-Research-SKILLs-main/0-autoresearch-skill/SKILL.md` |

### Analysis limitations (must remain explicit in any paper draft)

1. The report's all-failure lists and pooled/per-model ASR are based on the available N=100 evaluation rows and summaries.
2. Detailed component/view-gradient analysis is based on the sampled, available run trajectories (including recurring pairs 8, 15, 39, 61, 75 and 83), not a full 100×3 per-sample gradient census.
3. Local OT trajectory files in the extracted sample only log a single objective and gradient norm; no component/view gradient decomposition is available there.
4. The trajectory schema names losses `G` and `O` but does not define them. Exact attribution requires code-hash-matched source inspection.
5. Embedding dimensions/token counts are not stored in the N=100 receipts/trajectories.
6. The extracted evaluation protocol names GPT-4o-mini as judge and provides the thresholded scores, but the complete judge rubric/prompt was not in the inspected protocol JSON. Do not claim a particular semantic scoring rubric without retrieving it.
7. The N=100 comparison artifact is globally marked incomplete because `cg1_a` has only 20/100 pairs per model; the three arms analyzed here each report complete 100-per-model evaluation. Paired statistical testing among these three arms is not supplied in the summaries.
8. The captions are model-generated descriptions, not ground-truth object/attribute/relation annotations. They are useful for failure diagnosis but not sufficient to establish the exact visual fact without inspecting the image or an independent annotation.

---

## Bottom line

The most defensible conclusion from the current N=100 evidence is **not** “Exp16 solves the weaknesses of Local OT.” It is:

1. Exp16 restores Exp1's loss in ASR ≥0.5 and edges above Local OT by only 0.33 points, while remaining worse at the stricter ≥0.7 threshold.
2. Pairs 8, 39 and 61 are persistent hard cases across methods and models, with distinct failure mechanisms: small-object suppression, attribute/material binding loss, and relation/layout collapse.
3. In Exp16, the global gradient is often larger than the second component; the two component gradients and multi-view gradients can be weakly aligned or conflicting; high-scale views have reduced support and substantial clipping.
4. The next defensible research step is not “more OT” in general. It is to test **object-conditioned attribute binding + directed relation alignment + view reliability**, motivated by CORA's graph decomposition and explicitly distinguished from FOA-Attack / COLA / OT-Attack's existing local/multi-view OT contributions.
5. Before claiming a mechanism, retrieve and inspect the code-hash-matched source to define `G`, `O`, the actual update direction, and embedding shapes.
