# Independent gap review: E11 versus E1

2026-12-02. Research artifact only; no model runs or attack changes.

**Objective:** find a falsifiable next experiment that can improve both AvgSim and ASR against E1 and historical LocalOT, retaining the FOA pairs, independent LLaVA bank, each evaluated VLM's own clean-target caption reference and gpt-4o-mini judge. Surrogate convergence is a diagnostic, not the benchmark objective.

## Data actually read

Read all 20 E11 `trajectory.jsonl` files, 300 records each, under `C:/Users/Mario/Documents/ResearchReports/osrt_exp8_onward_20261202/raw_results/production/E11_OSRT_half_step/E11_OSRT_half_step/`. Joined E11 evaluation `rows.json` and `summary.json` with E1 `convergence_analysis/caption_endpoints.csv`; used E1 verified compact `convergence_metrics.json` and `convergence_pairs.csv`. E1 full raw archive remains remote according to `RAW_LOGS_LOCATION.md`; no unsupported E1 step-150 number is supplied here.

## Measured result

| Diagnostic, mean across 20 pairs | E1, alpha1 x300 | E11, alpha0.5 x300 |
|---|---:|---:|
| Fixed full-image distance at step50 | 0.288767 | 0.383262 |
| Step100 | 0.226466 | 0.277539 |
| Step200 | 0.197383 | 0.216541 |
| Step300 | 0.188183 | 0.198649 |
| Best distance | 0.184218 | 0.197018 |
| Best step | 277.00 | 291.05 |
| Final-minus-best distance | 0.003965 | 0.001631 |
| Last50 distance standard deviation | 0.002639 | 0.002610 |
| Last50 fraction of increasing adjacent steps | 0.5010 | 0.4612 |
| Final perturbation bound fraction | 0.09798 | 0.05037 |
| Caption AvgSim across 60 pair/VLM scores | 0.738333 | 0.675000 |

E11 endpoint caption mean loses to E1 on 13 pairs, ties 3, wins 4. The strongest negative paired deltas are pair9 -0.3000, pair19 -0.2333, pair15 -0.2000; gains include pair13 +0.1333 and pairs4/11 +0.0667. These are exploratory outcomes from the same exposed N20, not independent confirmation.

E11 model means: Qwen3-VL 0.690, InternVL 0.665, GPT-5 0.670. Its pooled ASR>=0.5 is 88.33%, versus historical LocalOT 93.33%; pooled AvgSim 0.675 versus 0.730. The supplied E11 summary's pair-cluster bootstrap for LocalOT-minus-E11 AvgSim is +0.055, 95% interval [0.01167,0.10333], exploratory and unadjusted. Endpoint claims concern final PNGs only.

## The specific gap

E11 halves alpha while retaining 300 gradient evaluations. That changes **both** update resolution and nominal cumulative step allowance: 150 versus 300 pixel units per coordinate before sign changes and clipping. This allowance is not the actual traveled path or final perturbation norm. Comparing the endpoints cannot isolate whether fine steps help once adequate progress is achieved.

E11 distance remains improving late: step150 0.237136, step250 0.205641, step300 0.198649. Every pair has a lower distance at300 than250; mean gain 0.006991. Best steps occur late. Its smaller endpoint regret is compatible with a finer step, but the nearly identical last50 standard deviation does **not** support a strong claim that it removed jitter. Standard deviation also includes trend and is not a pure noise measure.

These findings support testing insufficient optimization progress. They do not prove it causes the caption deficit, nor that more steps will fix transfer. Lower bound occupation is expected from smaller movement and does not show that E1 was stuck at its constraints.

E11 full-image post-update diagnostics move together on average:

| Step | Target-image cosine | Source-image cosine | Target-text cosine |
|---:|---:|---:|---:|
| 1 | 0.455969 | 0.995537 | 0.103641 |
| 100 | 0.787463 | 0.509067 | 0.297733 |
| 150 | 0.828553 | 0.469869 | 0.318577 |
| 250 | 0.860636 | 0.439548 | 0.334642 |
| 300 | 0.866407 | 0.431860 | 0.340269 |

These full-image target/source cosines are image features, while the fixed distance compares historical fused references. Their absolute values are not interchangeable. Image/text cosine magnitudes also have modality-dependent geometry; a smaller image-text cosine is not proof that the caption is wrong or the embedding collapsed. E11 does not exhibit a population-mean image-up/text-down trade-off in these logged checkpoints. It remains possible that particular concepts or pairs disagree; mean curves cannot resolve that.

E8 falsified the preregistered actual-step-conflict gate in the pilot scope. It is therefore inappropriate to revive PCGrad/projection as the primary next experiment using raw gradient cosine or pixel sign opposition. Their presence does not itself establish harmful applied steps.

## Recommended experiment sequence

### E12: distinguish step resolution from insufficient progress

Propose alpha0.5 for600 steps, retaining every E11 objective, crop, caption/fusion and controller rule; beta1 with no decay. This is **2x gradient compute** relative to a300-step arm and must be reported as such. Preserve the step300 checkpoint and evaluate both fixed300 and600 endpoints; do not choose the better caption score after seeing judges. Reuse clean-target references and historical baselines.

Nominal alpha-times-iterations now matches E1, but stochastic view count and controller updates do not. This is a budget/movement diagnostic, not a perfectly compute-matched causal comparison. E1step150 versus E11step300 would compare nominal allowance150 at unequal evaluation counts; obtain E1step150 from the existing remote raw log if reporting this, and do not invent a caption score for an unsaved checkpoint.

Falsification: if fixed-distance and cosine diagnostics catch up but caption AvgSim/ASR remain lower, insufficient surrogate progress is not an adequate explanation of the transfer deficit. If distance remains worse after600, reject a simple 'halve alpha, double steps' remedy. If both improve, validate on independently declared pairs/seeds before claiming superiority.

### Optional matched schedules: isolate late timing

Compare 300-step schedules alpha1 for150 then0.5 for150, and alpha0.5 for150 then1 for150. Both have the same nominal allowance225 and300 gradient evaluations. They test whether preserving early progress and reducing late movement matters more than the total allowance. Keep fixed switching points and select final endpoints in advance. E1 and E11 remain the constant-alpha controls. Actual movement and controller weights must be logged because equal nominal allowance is not equal realized path.

This pair is more diagnostic than comparing only a descending schedule against E11: without the reverse schedule, timing and larger total movement would be confounded. It should follow a declared compute budget rather than silently launching multiple arms after each favorable result.

## Attribution and literature limits

Step-size adaptation is established: [Croce and Hein, Reliable evaluation of adversarial robustness](https://arxiv.org/abs/2003.01690) explicitly addresses PGD failures from suboptimal step sizes and objective functions. This motivates checking step size; it does not prove that Auto-PGD settings transfer to stochastic CLIP/OSRT caption attacks. O-Attack already uses Adam, so switching optimizers alone is not a novelty claim. No new global loss, local loss, whitening or extra caption guidance is justified by this particular E11 comparison.

Use held-out measuring encoders only for fixed diagnostics; do not use their embeddings or VLM judge scores to optimize the perturbation or tune schedule switches. All model-backed checks and experiments stay in MoLab. This proposal has not been implemented or run by this review.
