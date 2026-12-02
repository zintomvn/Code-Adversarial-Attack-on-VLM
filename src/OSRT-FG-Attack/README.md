# OSRT fine-grained pilot n20

Research objective is to improve target-caption judge similarity and ASR versus OSRT plus Local OT on FOA pairs 0000–0019. This separate runner preserves historical V2.

Six arms are B_OT, B_readout, G_dynamic, F_fixed, F_dynamic and M_dynamic. Every arm uses 300 steps, alpha1 pixel, epsilon16 pixels, zero momentum and betaOSRT1 throughout. Global fusion remains .6 image plus .4 independent five-caption LLaVA centroid. Held-out encoders and evaluated VLMs never feed back into optimization.

Ten views per step are five full-frame and five broad-crop views with area .5–.9. Crop views receive SIT. Full-frame scale1 is identity; the other four scales receive a seeded permutation of resize, Gaussian blur, gamma and bounded noise. Global/OSRT means use ten views, fine-grained terms only five full-frame views. Model contributions sum for global/baseline local with weights summing3, while OSRT and fine-grained terms average across models. Surrogate weights use global reward history in every controlled arm.

Fine-grained terms rank target clauses above candidate-negative clauses. FLAIR-inspired uses phrase-conditioned pooling of projected visual tokens and cosine with pooled phrase embeddings. FineLIP-inspired uses bidirectional mean-of-max projected token cosine, divided2. These are adaptations on frozen CLIPs. Image gradients flow through frozen backbone forwards to delta.

Span-preserving clause extraction uses punctuation boundaries and records exact caption indices/offsets. Candidate negatives prefer the same pair's source then other targets. Lexical Jaccard overlap >=.5 and maximum positive cosine >=.8 on any surrogate are excluded, with at most8 negatives. This is heuristic screening, not ground-truth absence. phrase_audit/*.json records candidates/exclusions/status. Empty candidate sets fail explicitly. Independent grounding audit is required before long runs. Weights normalize per original caption.

TG/TL dynamic weighting uses gradient norms after all views/encoders aggregate, EMA .9, desired ratio .25, instantaneous cap .5 of global norm, lambda cap10 and near-zero cutoff .001 of global norm. Fixed weights are .2. OSRT beta is always1.

## Local OT provenance

B_OT uses original hidden visual patch tokens normalized along patch dimension. Original vendored FOA kmeans and Sinkhorn/OT methods are invoked. K10 follows pinned harness CLUSTER_NUMBER=10, overriding Base class default5. Target centers invoke the original Loss class kmeans method with its100-iteration cap; adversarial centers invoke the original Extractor method with the upstream default stopping rule. Minimizing1-OT attracts target because original OT returns transport-weighted cosine with detached transport plan. If kmeans returns detached centers, autograd fails rather than substituting zero gradient.

## MoLab execution

All model loading, GPU runs and checkpoint downloads happen only in MoLab. Exact cached snapshots are attempted first. Example smoke command, with absolute MoLab input paths substituted:

    python attack.py --molab --allow-downloads --input-zip /path/inputs.zip --caption-bank /path/caption_bank.json --output-dir /path/smoke5 --pairs 0 1 --steps 5

Timing uses --pairs 0 --steps 30 in a separate output directory. Default production uses pairs0–19, six arms and300steps. --config-ids can shard arms into separate output directories. Evaluation command:

    python evaluation.py --molab --allow-downloads --protocol vendor/eval_protocol_v32.py --attack-index /path/n20/attack_index.json --output-dir /path/evaluation

Persist output archives after completed pairs. Never archive weights or credentials. Incomplete pairs restart at step0. Complete pairs resume only with matching fingerprint and image hashes. Logs flush each iteration. Evaluation uses Qwen3-VL, InternVL and full GPT5, with each VLM's own clean-target caption as reference. Judge defaults to gpt4o-mini.

Gradient logs include raw/weighted component norms, all pairwise dot/cosines, total alignment, dynamic weights/caps, phrase counts, view parameters and delta bounds. Same-state counterfactual sign flips and projected updates quantify local influence. Unaugmented fixed-target comparisons and attention/winners are saved at predetermined diagnostic steps.

## CPU verification

    python -X utf8 -m unittest discover -s src/OSRT-FG-Attack/tests -v
    python src/OSRT-FG-Attack/build_bundle.py --output outputs/osrt_fg/osrt_fg_code.zip

These checks use tensors and arithmetic fixture models. Real original kmeans/OT gradient fixture skips when kmeans-pytorch is absent locally and must run on MoLab. Grounding checks, GPU smoke and measured effectiveness remain separate checks. Full research protocol is packaged as PROTOCOL_PLAN.md.
