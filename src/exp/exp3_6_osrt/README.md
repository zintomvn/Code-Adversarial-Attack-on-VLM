# Independent OSRT experiments 3--6

Research objective: measure Average Similarity and ASR changes versus historical OSRT+LocalOT and the frozen Exp1 OSRT-minus-OT control on identical FOA pairs 0000--0019. These are four independent arms, not cumulative changes. Effectiveness is unknown until evaluation.

All arms retain three frozen original CLIP snapshots, global image/text fusion 0.6/0.4 from the original ONE-caption LLaVA bank, fixed source reference, OSRT beta=1, alpha=1 pixel, epsilon=16 pixels, zero momentum, 300 production steps. Delta is full-image shaped. Historical optimization clamps delta only; image clamping occurs inside the encoder and PNG save. No OT, patch clustering, visual anchor, global/local floor or NLP parser is used.

| Arm | Gradient views | Target views | Additional objective |
|---|---|---|---|
| E3_OSRT_text_centroid | Historical five brightness+same-step-crop views, plus one full-frame text branch | Historical independent target crop | mean over 3 models of 1-cos(full adv image, normalized mean of 5 normalized target-caption features), coefficient 1 |
| E4_OSRT_multi_resolution | Full-frame downsample/upsample at 112,140,168,196,224 | Same spatial operator on clean target | None |
| E5_OSRT_identity | One full-frame identity | Full-frame identity | None |
| E6_OSRT_uniform_coverage | One full-frame plus four nonoverlapping quadrants resized to 224 | Identical operator on target | None |

E4 changes spatial sampling before CLIP's fixed 224-resolution normalizer, not ViT positional embeddings or an internal token pyramid. E6 geometric support count is exactly 2 for every pixel per step: full-image exposure plus its own quadrant. This does not imply equal nonzero gradients or guarantee avoidance of local minima. E4/E5/E6 intentionally replace the historical target crop policy with paired geometry; the experiment is not a brightness-only causal ablation.

Historical two-stage model-weight updates are preserved: detached full-image observation against the current target, followed by the gradient-view observation, using the original NumPy formula/order and weights summing to 3. Full-image features are shared within a step; an identity gradient forward may supply the identical detached history observation. E5 weights are close to uniform because the two observations match, but the original 1e-8 denominator means they are not asserted exactly uniform. Global uses weighted model sum; OSRT uses model mean; each averages its actual gradient views. The Exp3 T term averages three models and uses one full-image gradient; its five-caption bank never replaces the one-caption global/OSRT bank.

Input ZIP SHA: `3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90`.
Historical one-caption bank SHA: `37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e`.
Exp3 five-caption bank SHA: `77cc37c0e043355bdeb4c53d47c6e502e7745e7aef6c34697e2102bbc50ed2fa`.

All model weights and model-backed tests stay in MoLab. Exact remote caches are used before missing snapshots are fetched directly in MoLab. CPU arithmetic fixtures load no pretrained models. A real two-pair smoke must pass artifact verification before production.

Example:

    python attack.py --molab --allow-downloads --config-id E3_OSRT_text_centroid --input-zip /marimo/dev100_clean_inputs.zip --caption-bank /marimo/eda_h57_llava_dev100_caption_bank.json --five-caption-bank /marimo/osrt_fg_caption_bank.json --output-dir /marimo/osrt_exp3_6_20261201/smoke/E3 --pairs 0 1 --steps 3
    python verify_run.py --output-dir /marimo/osrt_exp3_6_20261201/smoke/E3 --pairs 0 1 --steps 3 --summary /marimo/osrt_exp3_6_20261201/smoke_E3_verification.json

Production uses the identical command without the smoke subset and with steps 300 in a separate directory. Config ID is mandatory; there is no accidental four-arm default launch. Completed receipts and protocol/PNG hashes repair the receipt/index crash window. Interrupted pairs restart at step zero with the previous trace renamed; they do not claim exact partial optimizer resume.

Per-step logs include each loss, model weights, actual target/OSRT cosine, applied gradient norms, G/O/T coordinate sign conflict and L1 cancellation, leave-one-component-out sign and projected movement changes, bound versus outward-blocked fractions, geometric coverage, fixed-target distance and runtime. Counts use B*C*H*W pixel-channel elements. Gradient counterfactuals do not include re-encoding alternative updates or claim caption benefits.

Evaluation uses Qwen3-VL, InternVL and full GPT-5, with gpt-4o-mini judging. Each evaluated VLM's own clean-target caption is the reference. `--baseline-archive` must be accompanied by `--fixed-baseline-cache-root`: exact baseline caption jobs AND judge identities/scores are imported. Missing/mismatched baseline realization fails closed instead of regenerating captions or scores. This prevents the prior 19/20 GPT-5 baseline-caption variations. Reference cache imports also require matching model/prompt/generation/image/protocol identities. Historical baseline attack images are reused, never re-optimized.

No changes are made to Exp1's frozen source, outputs, evaluations or checkpoints. Cleanup belongs to notebook orchestration and must preserve research artifacts and caches required for restoration.
