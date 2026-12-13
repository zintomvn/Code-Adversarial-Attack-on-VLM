# Novelty audit: gradient control for OSRT

Date: 2026-12-02. Research only; no model execution or attack change.

**Objective.** Improve ASR and AvgSim over the recorded baseline and Exp1, using the same FOA image pairs, fixed perturbation budget, independent LLaVA caption bank, evaluated VLMs, and judge protocol. Each evaluated VLM's own clean-target caption remains its scoring reference. A better surrogate objective alone is not evidence of a better attack.

**Conclusion.** Target image/text guidance, representation fusion, multi-model collaboration, gradient conflict correction, and box-aware optimization all have substantial prior art. Projecting an OSRT step onto gradient halfspaces and a feasible box is a candidate application of established constrained optimization, not an established new algorithm. Its usefulness in this pipeline remains unmeasured. A defensible contribution would require evidence that actual sign/clipped steps cause a specific failure, that a targeted controller fixes that failure, and that held-out attack scores improve over strong controls.

## Reading and verification scope

Read the complete local `papers/O-Attack.md` (913 lines) and `papers/MPCAttack.md` (420 lines), in bounded chunks, including appendices. Both refer to PNG equation/table assets; those asset directories are absent from `papers/`. Missing images were not treated as readable evidence. Checked the official arXiv pages and MPCAttack HTML equations, and read the actual local reference implementation files listed below. O-Attack's algorithm image remains absent locally; its optimizer was independently checked in source. Large numerical tables embedded only as absent images were not reconstructed.

The online arXiv records verify O-Attack v1, submitted 2026-09-27, and MPCAttack v3, revised 2026-03-23. Source versions may differ from a particular published experiment: preserve commit identifiers before any reproduction. [O-Attack](https://arxiv.org/abs/2609.33833), [MPCAttack](https://arxiv.org/abs/2603.04846).

## Closest methods and collision with proposed claims

| Prior | Existing mechanism | Claim it prevents | Distinction still testable here |
|---|---|---|---|
| O-Attack | Stable late-layer vision/text anchors; stochastic encoder dropout, image views and caption mixing; target-image score and target-minus-source text score; mean/variance consensus | Novelty from adding image/text objectives, multiple views/layers, or semantic consistency alone | Whether preserving Exp1's existing representation/controller while changing its actual feasible pixel step improves transfer |
| MPCAttack | Image/text fusion and joint CLIP, InternVL, DINO representation objective | Novelty from fusion, concatenation, multiple paradigms, or contrastive target/source alignment alone | A controller for the particular G/O trade-off rather than an expanded encoder ensemble |
| PCGrad | Removes a gradient component along a conflicting task gradient | Novelty from projecting away a conflicting gradient alone | Explicit constraints on the final step after sign and perturbation bounds, instead of raw-gradient correction followed by sign |
| CAGrad | Trades average-loss improvement against worst task improvement | Novelty from balancing a default objective with conflict avoidance alone | Retention of an experimentally strong OSRT step under its exact constraints; needs a CAGrad comparison |
| MGDA | Minimum-norm convex combination of task gradients and common-descent/Pareto reasoning | Novelty from a common descent direction or a small gradient QP alone | A task-specific, measured application; no claim that the QP itself is new |
| TA-MOO | Adversarial generation with task-oriented multi-objective weights; emphasizes unmet goals while maintaining achieved tasks; includes ensemble and transformation attacks | Novelty from prioritizing unfinished surrogate goals or adapting weights for attack alone | Explicit realized-step control for G/O, provided its advantage over TA-MOO is demonstrated |
| Mind the box | Studies attack optimization under the intersection of norm and image-domain constraints | Novelty from observing that feasible image bounds matter | Different norm/task setting does not establish a novel general optimization principle |
| Alternating Objectives | Alternates attack losses to avoid reliance on one objective | Novelty from alternating G and O updates alone | Useful inexpensive control; cannot claim alternating objectives is new |

Sources: [O-Attack paper and code](https://github.com/Summu77/O-Attack), [MPCAttack paper and code](https://github.com/LiYuanBoJNU/MPCAttack), [PCGrad](https://arxiv.org/abs/2001.06782), [CAGrad](https://arxiv.org/abs/2110.14048), [MGDA for multi-task learning](https://proceedings.neurips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html), [TA-MOO](https://arxiv.org/abs/2304.13229), [Mind the box](https://arxiv.org/abs/2103.01208), [Alternating Objectives](https://arxiv.org/abs/2212.07992).

The matrix is a targeted prior-art check, not an exhaustive novelty search. It cannot establish that no earlier work used the exact constrained step.

## Exact overlap with the two supplied papers

### O-Attack

In its notation, each model/view score is averaged over selected visual anchors. Let those scores be `r_v = cos(adv, target_image)` and `r_t = cos(adv, target_text) - cos(adv, source_text)`. Its minimization objective is

`L = -mean(r_v) + lambda_v var(r_v) + alpha[-mean(r_t) + lambda_t var(r_t)]`.

The local source `src/O-Attack/oattack/attacks.py` uses Adam on the perturbation, with the score-gradient sign reversed before the optimizer step, followed by perturbation clamping. It supports variance modes; the intended consensus mode must be identified in the exact run configuration. Its appendix explicitly limits the transfer argument: the distribution-shift bound requires a victim approximation assumption and gives no arbitrary-victim success guarantee. [Official paper](https://arxiv.org/abs/2609.33833).

Consequently, adding text guidance, model/view score variance, dropout or late-layer anchors to OSRT would be a literature-derived variant requiring attribution and controls. These are not evidence that the current OSRT failure is representation collapse.

### MPCAttack

Paper Eq. (4) fuses source/target CLIP image and caption features using `lambda=0.6`. Eq. (5) concatenates individually normalized paradigm blocks. Important implementation qualification: the local released script concatenates fused CLIP blocks, mean InternVL tokens and DINO features without an explicit normalization of every fused/pooled block immediately before concatenation. `info_nce_loss` then normalizes the entire concatenated vector. Do not conflate this code path with Eq. (5). [Official equations](https://arxiv.org/html/2603.04846v3).

Read `src/MPCAttack/utils.py::info_nce_loss` and `src/MPCAttack/generate_adversarial_examples_MPCAttack.py`. The code maximizes negative binary cross-entropy with logits `omega*s_t/tau` and `s_s/tau`, using momentum `0.9` and a sign/clamped perturbation step. Equivalently, its minimized cross-entropy is

`CE = log(1 + exp((s_s - omega*s_t)/tau))`.

**Algebraic consequence of the local code, not a paper claim:** for one example, `grad(CE) = sigmoid((s_s-omega*s_t)/tau)/tau * (grad(s_s)-omega*grad(s_t))`. The temperature changes a positive scalar, not the instantaneous single-example direction. Momentum, different examples, numerical precision or other terms can make that scale affect later updates. Thus replacing a two-score weighted objective with this binary InfoNCE alone does not create a new per-example semantic direction. The HTML Eq. (6) has ambiguous numerator typography; the explicit local function is the authority for this code-level statement.

If all concatenated blocks are unit normalized, concatenated cosine is the arithmetic mean of block cosines. It introduces no cross-block interaction terms by itself. In the released path, differing block norms can instead induce implicit block weights. Neither observation proves that MPC's experimentally observed transfer gains are absent; it restricts the mechanism one may claim.

## What can justify an actual-step controller

For minimized component losses G and O, write `g_G=grad(G)`, `g_O=grad(O)`. With beta fixed at one, the Exp1 reference step is

`d0 = clip(delta - alpha*sign(g_G+g_O), -epsilon, epsilon) - delta`.

The first-order component changes are `g_G dot d0` and `g_O dot d0`. Raw `g_G dot (g_G+g_O)` is not this quantity. A raw-gradient correction followed by `sign` and clamp does not preserve its original Euclidean orthogonality or descent inequalities. This is an algebraic reason to measure the applied step; it is not proof that the measured Exp1 steps actually harm G or O.

One candidate is the closest feasible step

`min_d 0.5 ||d-d0||^2`

subject to perturbation-step bounds and `g_G dot d <= 0`, `g_O dot d <= 0`. For the unchanged perturbation convention, step bounds are `max(-alpha,-epsilon-delta_i) <= d_i <= min(alpha,epsilon-delta_i)`.

Apply the resulting d directly. **Do not take its sign afterward.** Zero is feasible under the non-strict halfspaces, so the controller may stall. A strict G-retention requirement can make the joint constraints infeasible; retention, slack penalties, numerical tolerance and fallback behavior must be declared. A solver returning zero is neither proof of local minimum nor a successful attack update.

Adding `[0,255]` image-domain bounds changes the constraint convention relative to Exp1's delta-only clamp; test it as a separate factor, rather than silently crediting the controller. Similarly, image quantization/save clamping can modify the evaluated artifact. Model preprocessing clamps can produce zero derivatives or asymmetric effective steps and require explicit auditing.

The QP, halfspaces, box constraints and projection solvers are standard. The plausible empirical contribution is a calibrated retention/fallback rule for the existing OSRT objective, supported by a taxonomy of harmful applied steps and held-out gains. There is no ASR or AvgSim guarantee from first-order surrogate descent.

## Minimum discriminating controls

1. Preserve Exp1's crop/views, encoder checkpoints, caption/fusion references, controller, beta=1, random seed policy, budget and iteration count. Compare the saved baseline and Exp1 without relabeling them.
2. Log the true d, both component directional derivatives, actual same-view loss changes, clipped/blocked fractions, move size, solver residuals and zero/fallback rates. Reuse the same sampled views for before/after attribution; otherwise sampling noise obscures a step's effect.
3. Compare unchanged Exp1, smaller-step Exp1, raw PCGrad followed by the same sign/clamp, and the constrained-step candidate. Match step size or report movement so improvement is not explained only by shorter steps. For a research novelty claim, add CAGrad/MGDA/TA-MOO or justify precisely why their task/goal assumptions cannot be instantiated.
4. Keep embedding changes out of the first gradient-control experiment. O-Attack style anchors/consensus and MPC style encoder fusion are separate hypothesis families with substantial prior art.
5. On independently declared samples/seeds, report per-pair and per-VLM AvgSim and ASR deltas, threshold comparator, uncertainty and runtime. Never select a controller checkpoint using the evaluated VLM's score and then call it held-out evaluation.

Existing late Exp1 weights reported by the parent analysis are almost uniform (entropy about 0.99974, mean maximum weight about 1.0229). Those statistics do not support declaring weight collapse the cause of failure. Embedding anisotropy, caption-image mismatch, gradient saturation and local minima likewise require direct measurements; none follows from high surrogate cosine alone.

## Additional 2026 check

[Seeing No Evil: Blinding Large Vision-Language Models to Safety Instructions via Adversarial Attention Hijacking](https://aclanthology.org/2026.acl-long.833/) is real and relevant to broad gradient-conflict claims, but studies visual jailbreaking through suppression of instruction-prefix attention and anchoring generation on adversarial image features. Its task and access assumptions differ from held-out semantic caption transfer with frozen CLIP surrogates. It is not direct evidence that G/O conflict explains the present logs, nor a directly matched G/O projection baseline. The abstract and opening PDF pages were checked; this audit does not claim a full reading of that additional paper.

## Decision

Proceed first with a measured actual-step attribution audit. If it finds material G or O harm, evaluate one minimally changed constrained-step controller against the controls above. If it does not, reject gradient conflict as the primary causal explanation and investigate the demonstrated representation-to-caption mismatch instead. Do not add a complex new loss to compensate for an unmeasured failure mode. The report proposes a falsifiable pipeline-specific improvement; it does not certify global novelty or promise to beat the baseline.
