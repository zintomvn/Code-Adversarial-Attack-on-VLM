# OSRT-V2-Attack

Research objective: test whether replacing S2PA_OSRT10 local OT with differentiable text–image token alignment, averaging five captions, and reducing conflicting OSRT repulsion improves convergence and transfer on the same **50 FOA pairs, 0000–0049**. This directory contains the new experiment code. The released original source remains unchanged.

## What is retained

The original source is `../S2PA_OSRT10_attack_source/S2PA_OSRT10_attack_source/`. Its `h57_foa_harness_ladder_worker_v1.py` is copied unchanged to `vendor/ladder.py`; `models.py` reads its pinned surrogate snapshot inventory. The new runner uses those same three surrogate CLIPs, the same projected global embedding path and caption final-pooler projection, fusion `.6 image + .4 text`, OSRT source orthogonalization, beta base `1`, **300 steps**, **alpha=1 pixel**, **epsilon=16 pixels**, zero momentum, and the five original photometric intensity scales `.25,.5,1,2,4` with channel gains `U(.5,1.5)`. Pixel tensors use `[0,255]`, equivalent to alpha `1/255`, epsilon `16/255` in unit-scale code.

The original ensemble is a **sum** with dynamic weights summing to three, whereas OSRT is a **mean** over three models. V2 preserves that relative scale. Stable softmax replaces the original potentially overflowing exponential without changing the mathematical weighting rule. Caption and view aggregation are means; model embeddings from different CLIP spaces are never averaged together.

## Exact local loss and the necessary text-only interpretation

A fixed caption embedding has zero derivative with respect to image pixels. Text-only therefore means an **image-conditioned text-token readout**, not the frozen caption centroid alone. This is an explicit experimental interpretation of the requested text-only branch. Intermediate CLIP token projection is exploratory and has not been established to be semantically grounded.

For each surrogate, normalize five final caption embeddings individually, average, then normalize again: `c = norm(mean_5(norm(e_c)))`. Use the independent LLaVA captions of the clean target for the global target; use clean-source LLaVA captions for the original OSRT source fusion. Both local adv and target readouts use **the same five TARGET-caption content-token groups**; otherwise text-only would compare disjoint fixed token convex hulls.

Let `P(x)` be row-normalized visual patch tokens after the frozen vision final LayerNorm and visual projection. Let `Q_c` be the row-normalized projected content tokens of target caption c, excluding BOS, EOS and padding. There are no learned projections. Temperature is `.1`:

```text
A_c(x) = softmax(Q_c @ P(x).T / tau, dim=patch)
E_c(x) = A_c(x) @ P(x)
b_c(x) = softmax(sum_dim(Q_c * E_c(x)) / tau, dim=token)
r_c(x) = b_c(x).T @ Q_c
r(x)   = norm(mean_5(r_c(x)))
z_text(x)   = r(x)
z_concat(x) = norm(concat(r(x), norm(f_image(x))))
L_local = 1 - cosine(z_adv, z_target)
```

Each caption contributes `1/5` to the pre-normalization readout and its Jacobian; differentiation proceeds through the shared final normalization. This **is not equal** to averaging gradients of five separate cosine losses. Five captions are batched in the text pass, cached, and do not require five vision passes. Targets and caption features have no gradient; images flow through attention to the full-image delta.

For view v and surrogate m, minimize:

```text
t_vm = norm(.6 f_target_vm + .4 c_target_m)
s_m  = norm(.6 f_source_clean_m + .4 c_source_m)
u_vm = norm(s_m - dot(s_m,t_vm) t_vm)       # zero if degenerate
L_global_vm = 1 - cosine(f_adv_vm,t_vm)
L_osr_vm = cosine(f_adv_vm,u_vm)
L = mean_v[sum_m w_vm (L_global_vm + .2 L_local_vm)]
    + beta * mean_vm[L_osr_vm]
```

The original dynamic surrogate history ratio uses positive similarity reward `cos_global+.2*cos_local`, followed by softmax, scaled so `sum(w)=3`. Weights are detached. Each photometric copy retains its own history: a full-view no-gradient diagnostic updates the history before the three spatial views. Extending one crop to multiple spatial views necessarily adds history updates. A change of local similarity to negative distance would incorrectly change the ratio; this implementation retains similarity rewards.

## Six configurations and view/update rules

`concat_temporal`, `concat_distance`, `concat_gradient`, `text_temporal`, `text_distance`, `text_gradient` each run all 50 pairs. The three controllers modify **only the OSRT coefficient**, using beta0=1:

```text
temporal: beta_t = (1 - t/(T-1))^2, t=0..T-1
distance: beta_t = clamp(d_t/d_0,0,1), or 0 when d_0<=1e-8
gradient: g_A=grad(L_global+.2 L_local), g_R=grad(L_osr)
          beta=0 when ||g_A||<=1e-12
          beta=1 when dot(g_A,g_R)>=0
          otherwise beta=min(1, .5 ||g_A||² / -dot(g_A,g_R))
```

`d_t` is the detached mean surrogate distance to the **fixed full-frame clean target fused embedding**, not a moving crop distance. Gradient-aware gating gives a continuous-gradient attraction bound before the sign update. It does not prove monotonic progress after sign, projection or changing views; the log includes the actual sign-direction dot and post-update distance to check that limitation. Temporal with T=1 retains beta1.

Three spatial views are full frame, a crop with area ratio `.5–.9`, and a crop with ratio `.2–.5`. Each has five intensity scales: **15 views/iteration**. Source and target crops have independent fixed seeded streams shared across configurations; targets receive spatial crops only. Crop views additionally receive SIT. Full-frame intensity-scale1 is an exact identity: no channel brightness gains and no SIT, ensuring a whole-image gradient path. Four remaining full-frame photometric views and ten crop photometric/SIT views average gradients back to the same full-image delta. No crop mask is used during the delta update. Final image is the unaugmented source plus delta.

SIT adapts the upstream SIA random 3×3 partition and ten per-block operations: resize, vertical/horizontal shift, vertical/horizontal flip, 180° rotation, intensity scale, bounded noise, DCT low-pass and dropout. The port uses out-of-place block concatenation to preserve autograd. Python and torch randomness are seeded per pair/iteration; kernel-level determinism is not claimed. Upstream commit and source SHA are recorded in `vendor/sit_provenance.json`. This is an adaptation, not the complete upstream classifier attack. Brightness augmentation is the original per-channel multiplicative gain/intensity-scale path.

## Run on MoLab

All pretrained weights, model loading and GPU smoke tests are restricted to MoLab. No weights are included in this code or deployment bundle. Cache lookup is attempted first using exact pinned revisions and file inventory; `--allow-downloads` fetches missing files **inside MoLab**.

```bash
python -m pip install -r requirements.txt
# Reuse n50 fixed-alignment input ZIP and caption_bank.json from its completed result ZIP.
python attack.py --molab --allow-downloads \
  --input-zip /path/foa_n50_fixed_alignment_inputs.zip \
  --caption-bank /path/caption_bank.json \
  --output-dir /path/outputs/smoke5 --pairs 0 1 --steps 5
# Separate warmed timing, same six configurations:
python attack.py --molab --allow-downloads \
  --input-zip /path/foa_n50_fixed_alignment_inputs.zip \
  --caption-bank /path/caption_bank.json \
  --output-dir /path/outputs/timing30 --pairs 0 --steps 30
# Full run: 6 x 50 x 300 = 90,000 optimizer iterations.
python attack.py --molab --allow-downloads \
  --input-zip /path/foa_n50_fixed_alignment_inputs.zip \
  --caption-bank /path/caption_bank.json --output-dir /path/outputs/n50
```

The CLI uses the documented fixed method constants. `config_n50.json` is a human-readable manifest, not a separate executable config parser. `--config-ids` can shard the six configurations across isolated GPUs/output directories. Do not run concurrent writers in one output directory. Smoke/timing outputs have separate protocol fingerprints and cannot accidentally resume into production. A partially completed pair restarts from step0; completed pairs resume after receipt and PNG hash checks. Pair receipt writes are atomic and a missing index row is repaired from the completed receipt.

```bash
python evaluation.py --molab --allow-downloads \
  --protocol vendor/eval_protocol_v32.py \
  --attack-index /path/outputs/n50/attack_index.json \
  --output-dir /path/outputs/evaluation
```

Evaluation uses Qwen3-VL-8B, InternVL3-8B, full GPT-5, and the requested **gpt-4o judge**. The newer explicit user choice supersedes the repository default gpt-4o-mini. Each VLM captions the clean target itself; its own target caption is the reference for its adversarial caption. LLaVA optimization-bank captions are never the judge reference. Neither VLM nor judge feeds back into optimization. Evaluator validates paired input/output receipts, exact sample coverage and saved PNG budget, caches captions/judgments, and keeps errors out of success denominators. See evaluator CLI help for partial smoke coverage arguments. Surrogate distance is a diagnostic, not a held-out transfer score. Primary output is the final-step `adv.png`; `best_anchor.png` is diagnostic and does not select primary results.

## Logs, artifacts, ETA and persistence

```text
output/
  protocol.json                # inputs/bank/model revisions/code SHA fingerprint
  attack_index.json            # completed artifacts, paths, hashes and timings
  clean/{source,target}/0000.png
  concat_temporal/0000/
    receipt.json               # completion, exact saved hashes, RGB/input hashes, PNG L∞
    trajectory.jsonl           # every optimizer iteration
    adv.png                    # final primary result
    best_anchor.png            # surrogate-anchor diagnostic only
```

Each iteration records raw global/local/OSRT values, all weighted components and exact total, beta, per-view/per-surrogate components and dynamic weights, crop boxes, SIT block operations, photometric gains, component gradient norms/cosines, sign-direction dot, full-frame distance before/after, best distance, overshoots, nonzero gradient coverage, delta L∞ and boundary fraction. Stream seed plus fixed code identify stochastic tensor draws; the logs do not store every noise tensor.

Estimate full attack time from warmed timing30 **per configuration**, not CPU contract timings: `sum_config(50*300*median_warmed_seconds_per_step_config)` plus encoding/loading/checkpoint costs. Add caption/judge measured request throughput and model loading. The total has 90,000 attack steps; there are 900 adversarial VLM descriptions, 150 unique clean-target references and optionally 150 clean-source controls. Sixteen or twenty sample results cannot replace the required 50.

MoLab sandbox output files may be temporary. The deployment notebook must persist an output archive after completed pairs, and make that artifact downloadable; local atomic receipts alone do not survive sandbox destruction. Never place model caches or API keys into output archives.

## CPU verification and portable code

These checks use random tensors/arithmetic model doubles only and load no pretrained model:

```bash
python -m unittest discover -s src/OSRT-V2-Attack/tests -v
python src/OSRT-V2-Attack/build_bundle.py --output outputs/osrt_v2/osrt_v2_code.zip
```

Tensor tests verify image gradients for both representations, caption order invariance, controller edge cases, full-frame projection budget and a two-step mocked attack with component accounting and saved-PNG checks. Evaluation tests check reference provenance, model identities, cache resume, invalid scores, budget/hash violations and paired sample statistics. GPU sanity and attack effectiveness still require the independent MoLab smoke and full experiment.
