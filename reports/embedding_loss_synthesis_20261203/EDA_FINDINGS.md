# Saved-log EDA: Exp15, Exp16 and Exp18

Analyzed18,000 records from60completed300-step pair runs, plus saved captions/scores. [Reproduction script](analyze_new_runs.py) and [metrics with source SHA](new_run_metrics.json). CPU-only; no encoder, optimizer, caption or judge was executed. All fractions below concern pixel-channel elements unless stated otherwise. Late statistics average steps251–300, then20pairs.

Research objective: explain which measured changes improve surrogate optimization, which improve caption transfer, and which claims remain unsupported. Each evaluated VLM uses its own clean-target caption as benchmark reference; the attack uses independent LLaVA captions.

## Outcome and convergence

|Arm|D50|D100|D300|AvgSim|ASR>=0.5|
|---|---:|---:|---:|---:|---:|
|E15 five large crop positions|0.256577|0.212121|0.186251|0.72167|55/60|
|E16 valid image-domain projection|0.288389|0.228154|0.187345|0.74333|56/60|
|E18 milder photometric scales|0.292732|0.221559|0.183621|0.70500|57/60|

Original E1's saved benchmark is AvgSim0.73833,ASR59/60; LocalOT is0.73000,56/60. E16 raises AvgSim over E1 by0.005 but loses three thresholded successes. E18 has the best final fixed fused distance among these three and the worst caption mean. E15 improves early distance and spatial support but does not beat E1's caption outcome. None establishes that lower surrogate distance or broader support alone identifies the best attack.

Endpoint-minus-best distance regret is0.00464/0.00474/0.00498 for E15/E16/E18. Last50 mean distance gains remain0.00161/0.00372/0.00261. These are stochastic fixed-distance descriptions; no fixed-objective projected stationarity test is logged, so they do not establish local minima. D is full-image distance to the original fused target reference, whereas optimization uses cropped views and dynamic model weights.

## E15 expands real gradient support, but support is not efficacy

E15's five large positions yield100% geometric union each step. Late total-gradient nonzero support is92.59%, compared with68.54% for E16 and66.23% for E18, which retain the shared single crop. No run has nonzero gradient outside its geometric union.

|Late visible update fraction|E15|E16|E18|
|---|---:|---:|---:|
|Central112×112|89.03%|91.87%|89.18%|
|Outer16px band|80.00%|25.08%|24.22%|
|Four16×16corner squares|69.01%|8.82%|8.53%|

This is direct evidence that E15 updates the image margins far more often, beyond a purely geometric promise. It does not show that those margins contain the target-relevant concepts or that margin updates improve transfer. Its caption score is lower than E1. Rotating positions and photometric assignments also changes gradient agreement; their joint effect is the tested intervention.

Late pairwise view-gradient cosine means are0.0102(E15),0.0632(E16),0.1164(E18). E15's spatially different gradients are less aligned globally, but this can reflect disjoint support as well as semantic disagreement. Do not label these values harmful without applied-step and outcome evidence.

## G and OSRT both affect applied updates

|Late gradient/update statistic|E15|E16|E18|
|---|---:|---:|---:|
|O/G norm ratio|0.642|0.623|0.677|
|G/O cosine|−0.0374|−0.0525|−0.1174|
|Opposite component signs|49.04%|36.35%|35.95%|
|Remove O: actual update changed|16.07%|11.97%|12.03%|
|Remove G: actual update changed|32.97%|24.38%|23.91%|

The larger G norm does not make O irrelevant. These leave-one-out measurements compare the realized, arm-specific projected updates at one state; they are not independent attacks and do not prove the removed component helped or hurt captions. E15's higher sign opposition partly accompanies its much larger overall gradient support, so percentage denominators must be retained.

Actual component dot products are logged at every step in these arms. With normalized directional cosine>1e−6, union G/O first-order harm appears in84/6000(E15),91/6000(E16),132/6000(E18), or1.40%/1.52%/2.20%. Almost all flags involve O; G flags are1/6000,1/6000,0/6000. A positive `gradient_component dot actual_step` predicts a local linear increase. There are no matching finite-step component probes here, so it is not a measured finite loss increase, causal semantic harm or proof that a projection repair will improve transfer.

## E16 removes hidden invalid pixels, not all clamping

Late raw `source+delta` out-of-range fractions are5.34%(E15),0%(E16),4.56%(E18). E16 therefore executes its intended domain constraint. Raw epsilon16 bound occupation at the final endpoint is11.30%/9.66%/8.89%, respectively. Late outward-blocked fractions are5.92%/4.40%/3.70%.

**E16's4.40% blocking uses the intersection of epsilon and valid image bounds.** It must not be read as epsilon16 occupation, or as evidence that more pixels are stuck than in a delta-only arm. Native image bounds depend on the clean pixel value. A boundary pixel can still move inward. Photo scaling may still saturate valid pixels after this projection.

E16 visible update fraction equals its delta update fraction(64.14%late), consistent with its valid raw image state. This is a useful implementation invariant, not a proof of higher caption success. The observed AvgSim increase and ASR reduction remain a trade-off on exposedN20, one seed.

## E18 reduces photometric clipping but does not improve caption mean

Actual ADV clipping is measured on the full photometric image before crop. For E16 at scales0.25/0.5/1/2/4, late clipped fractions are0/0/5.34%/36.56%/67.48%. For E18 scales0.5/0.75/1/1.25/1.5, they are3.33%/3.97%/8.72%/16.19%/24.40%. E18 can still clip negative hidden raw image values even at scale0.5; its state is delta-only, unlike E16. These cross-arm clipping numbers combine scale schedules with different resulting trajectories and domain constraints.

For E16, scale4 has the largest per-view gradient norm(0.000964, already divided by5), despite only22.11% nonzero support and67.48%photometric clipping. Removing that view changes4.04% of applied updates. A high norm on fewer pixels is compatible with concentrated influence; it does not establish useful or harmful semantic guidance. The moderate scale0.25view changes8.29% of updates when removed. Norm alone does not predict sign-update influence.

E18 view norms are relatively similar(0.000832–0.000877), removal effects5.77%–6.56%, and gradient agreement is higher. Yet its caption mean0.705 is below E1. Thus this ablation rejects a strong claim that reduced clipping or more consistent photo gradients is sufficient to improve caption transfer. It does not prove extreme augmentations are universally necessary.

## Embedding claims and observed caption failures

These new logs contain fused crop cosines, not separate image/text features, covariance, eigenvalues or full embedding vectors. They cannot measure embedding anisotropy, a small set of dominant dimensions, image/text modality gap or loss of a specific semantic concept. Exp17's independent calibration audit is required for those questions; its PCA diagnostics must not be presented as a validated new attack metric.

Saved failure examples, without regenerating captions:

- E15 pair7/Qwen0.4: target is a European street with balconies and clock tower; candidate describes a church facade, clock, sign and statue. Broader support did not ensure scene-level context.
- E15 pair13/Qwen0.4: target bundt cake being sliced becomes partially eaten pecan pie with a knife. Object subtype/action remain wrong.
- E16 pair0/Qwen0.4: red chew toy held by a person becomes a toothbrush/teeth cleaning. Valid pixel projection does not repair the interaction.
- E16 pair16/InternVL0.4: citrus including lemon in one blue woven basket becomes oranges in two wire baskets. Shared object identity is insufficient for context/details.
- E18 pair9/InternVL0.4: two dogs wrestling a toy in snow becomes a dog with a circular foam-covered object on a wooden floor.
- E18 pair13/GPT-5 0.3: almond bundt cake on glass stand becomes a plastic-wrapped loaf cut with scissors.

All below0.5cases and exact saved reference/candidate text are retained in the JSON. The failure descriptions do not attribute the error to crop, clamping or anisotropy. E16's failure on pair7 and E18's failure on pair7 illustrate remaining context errors across interventions.

Pair-level correlations remain exploratoryN20. Final D versus caption mean Pearson values are−0.091/−0.091/−0.127(E15/E16/E18). E18 G/O cosine versus caption mean is−0.674: better caption samples here actually tend to have a more negative component cosine. This is a useful counterexample to treating cosine conflict as an automatic failure signal, not evidence that increasing conflict helps. Shared image difficulty, content and trajectory are confounders.

Conclusion constrained by these logs: spatial exposure, valid pixel state and photo clipping are real controllable mechanisms, but none alone resolves proxy-to-caption transfer. Keep OSRT attribution distinct from LocalOT, whose comparable per-component gradient attribution is unavailable. Next explanations require independent representation diagnostics and concept-sensitive evaluation rather than relabeling proxy improvements as semantic success.
