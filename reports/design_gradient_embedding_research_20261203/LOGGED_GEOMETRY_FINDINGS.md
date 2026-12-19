# Evidence review: embedding, loss and pixel updates

2026-12-03. CPU analysis of saved logs/PNGs only; no encoder, attack, caption or judge execution.

**Research objective:** identify measured weaknesses that could explain caption similarity/ASR below the desired baseline, before changing the optimizer. The benchmark reference remains each evaluated VLM's own clean-target caption; independent LLaVA captions belong to the surrogate caption bank.

Analyzed all **36,600 trajectory records from82 runs**: E12/E12C300steps×20, E13/E14600steps×20, E12D300steps×2. Main numerical artifact: [logged_geometry_metrics.json](logged_geometry_metrics.json), including every input trajectory SHA, per-pair metrics, scale summaries and exploratory caption joins. E12D is a two-pair diagnostic and is never pooled with N20 arms. Cross-check prior E1/E11 findings against [the earlier gap review](../cross_experiment_eda_20261202/GAP_REVIEW.md).

## 1. A measured transfer gap persists despite strong surrogate alignment

| Arm | Final fixed fused distance | Target-image cosine | Target-text cosine | Caption AvgSim |
|---|---:|---:|---:|---:|
| E12 calibrated text |0.196575|0.885482|0.315830|0.7200|
| E12C image-only G |0.209161|0.881534|0.296043|0.6967|
| E13 alpha0.5×600 |0.178996|0.884787|0.352769|0.7067|
| E14 alpha1×600 |0.178542|0.882317|0.357353|0.7483|

Cosines in this table are post-update full-image diagnostics, averaged across three surrogate models and20 pairs. Fixed distance uses the original fused reference; it is not1minus target-image cosine alone. These are different scalar measurements, not interchangeable objectives.

E13 and E14 end at almost the same fixed distance, yet caption AvgSim differs by0.04167. E13 has slightly higher target-image cosine while scoring lower on captions. Thus improving this image cosine alone is insufficient to identify the better transfer trajectory. E14's pairwise final-distance/caption Pearson correlation is0.0036 (Spearman−0.234); target-text/caption Pearson is0.293. These N20 exploratory correlations do not identify causes and are not corrected for multiple comparisons.

Removing or capping text attraction did not improve the main benchmark relative to Exp1. E12 beats E12C descriptively by0.02333 AvgSim, but neither beats Exp1's0.73833. This rejects a strong claim that shutting off above-clean text attraction is already an effective remedy. Above-clean text cosine did not establish harmful text pressure in the first place.

## 2. Gradient opposition exists; OSRT still changes pixel decisions

Late50 statistics, all denominators are **pixel-channel tensor elements**, not spatial pixels:

| Arm | G/O cosine | Opposite signs | Remove O: actual update changed | O/G norm ratio | Outward blocked |
|---|---:|---:|---:|---:|---:|
| E12 |−0.0867|35.75%|12.14%|0.674|4.15%|
| E12C |−0.1313|36.61%|13.13%|0.712|4.17%|
| E13 |−0.0875|36.26%|12.14%|0.640|3.00%|
| E14 |−0.0712|35.46%|11.87%|0.646|4.41%|

The global gradient's larger norm does not make OSRT irrelevant. At the same iterate, omitting O changes roughly12% of the applied updates late in these runs. This is a counterfactual update effect, not evidence that12% is beneficial or harmful semantic change. Likewise, opposite component signs and negative continuous cosine do not imply the combined sign/clipped step increases either loss.

The current logs retain actual-step dots only at five probe steps per main pair (1/10/50/150/299). Counts with normalized G-or-O directional cosine>1e−6 are E12:1/100, E12C:0/100, E13:2/100, E14:1/100. **These are sparse observations and do not estimate all600-step harm rates.** E12D logs every step and has5/600, two pairs only. This agrees with keeping the earlier rejected conflict gate separate from a new coverage hypothesis.

## 3. Most pixels are not frozen at the perturbation limit

E14 final raw-delta bound occupation averages10.91%, but late outward-blocked fraction is4.41%. Across the run,62.17% of pixel-channel elements actually change per step on average;65.88% request a nonzero update, with the difference explained by outward blocking. A pixel at a bound can move inward. Final bound fraction is not a frozen-pixel fraction.

E14's late raw `source+delta` image-out-of-range fraction is5.39%. This quantifies out-of-domain values before image clamping, not the spatial mask of the photometric clamp and not the percentage of all gradients killed. The logs do not retain per-pixel gradient vectors or per-view clamp masks. They cannot locate all dead gradients in center versus border or attribute a caption failure to them.

PNG perturbation statistics below use **final saved, quantized and clamped RGB differences**, not the raw optimization delta. In particular E13 has half-integer delta values:15.5can round to a saved difference16. Hence PNG `abs_delta==16` need not equal raw `abs(delta)>=16` occupation. These denominators and representations must remain separate.

## 4. Crop frequency is strongly concentrated at the center

All five gradient views in each step share one ADV rectangle; their difference is photometric. Actual rectangles give the same300step exposure geometry in every arm, while E13/E14 add another300 draws.

For20pairs×300steps, mean crop area is68.02% of the image. Mean per-view inclusion frequency is99.03% in central112×112,25.66% in the outer16px band, and8.61% in the four16×16corner squares. The four corner squares differ from the four individual corner pixels reported in older coverage notes. Only0.01285% of image pixels have never been included after300steps, but rare inclusion remains very different from frequent optimization.

The historical first-step union sees68.59% of pixels on average; after10steps96.78%, after50steps99.56%. Almost all pixels are eventually geometrically visible, so the evidence supports **unequal exposure**, not a claim that large regions are never seen. It does not prove irreversible early anchoring or that the margins contain task-critical objects.

Final E14 PNG mean absolute differences are center9.892, border8.002, corner squares5.690 intensity units. Corresponding saved-difference16 fractions are12.95%,7.85%,3.64%. Per-pair spatial correlation between coverage count and mean absolute visible difference averages0.244. This is consistent with spatial concentration of the final perturbation, but shared image structure/clamping can confound it; it is not a gradient heat map or causal transfer explanation.

## 5. Five large placements change support without extra gradient views

The independent [geometry simulation](large_crop_coverage_simulation.json) reuses each logged h,w and compares five copies of one seeded rectangle with five large placements: four image corners plus center. It runs no models and predicts no ASR.

|300-step geometric statistic|Historical|Five large placements|
|---|---:|---:|
|Mean view area fraction|68.02%|68.02%|
|Center112 inclusion|99.03%|96.51%|
|Border16 inclusion|25.66%|39.20%|
|Corner-square16 inclusion|8.61%|23.25%|
|Mean per-step union|68.02%|100%|
|All pixels first included at step1|No|Yes|

This is a concrete support intervention that keeps five large views and the same aggregate crop area. Exposure remains unequal because large rectangles overlap at the center. Rotating photometric assignments is a proposed design choice, not something this purely geometric simulation evaluates. It must preserve the independent target crop and original losses/controller if the aim is to isolate ADV placement.

Dividing the aggregated gradient by a strictly positive pixel-coverage map and then taking its sign cannot change the sign update: `sign(g/c)=sign(g)` for c>0. Such normalization is not an effective intervention under the current optimizer. Changes must affect view selection/relative gradients before summation, or alter the actual feasible step magnitude; both require explicit controls.

## 6. Heavy photometric transforms alter the proxy, but harm is not established

For E14's last50steps, scale0.25/0.5/1/2/4 target-image cosines average0.8568/0.8715/0.8691/0.8496/0.8120; fused cosines are0.7969/0.8127/0.8112/0.7916/0.7555. Thus4×views align worse with the target surrogate than moderate views. This is a measured score difference, not a semantic-preservation test.

Using **clean source pixels as a counterfactual**, the same logged gains/scales would saturate0%/0%/5.32%/36.47%/67.47% of RGB elements at the upper clamp. This static clean calculation is not the unlogged per-step ADV saturation mask. The actual-gradient contribution by scale and caption transfer without the4×view have not been measured. Therefore the logs motivate a photometric audit, but do not establish that4×augmentation hurts the attack; hard views can also encourage transfer.

## 7. There is no measurement of embedding anisotropy here

No full feature vectors, dimension-wise activations, covariance, singular values, random-pair cosine distribution or hubness counts are saved. Norms, reference cosines and fusion normalizers cannot identify whether a few embedding dimensions dominate. A cross-modal mean gap is also distinct from anisotropy within a modality. Whitening or dropping dimensions would change the optimized metric and may remove useful semantics; its justification requires clean-bank diagnostics and independent evaluation, not high surrogate cosine alone.

## 8. Horizon helps the proxy, with diminishing and nonmonotone late progress

Within E13, mean fixed distance changes0.198880at300→0.178996at600 (19/20pairs improve). Within E14 it changes0.187537→0.178542 (17/20improve). E14's final50-step mean gain is−0.000839:13/20pairs worsen over that window. Mean final-minus-best regret is0.006673. This supports diminishing/stochastic progress, not proof of a local minimum.

Do not assign caption scores to unscored step300 checkpoints. Historical E1 and new E14step300 diagnostics are close but not byte-identical trajectories; new runtime floating-point/sign dynamics can diverge. Endpoint caption differences relative to cached E1 are descriptive comparisons, while the within-run distance checkpoints directly measure proxy progression. Neither justifies selecting a best PNG with the held-out judge.

**Priority supported by these data:** isolate spatial exposure first with a five-large-view placement control; instrument actual per-view clamp/gradient support before attributing a failure to clamping; obtain feature vectors on an independent clean calibration bank before testing anisotropy correction. Preserve G/O, beta1 and the original controller for the exposure experiment. Each remedy remains a falsifiable hypothesis rather than a promised improvement.
