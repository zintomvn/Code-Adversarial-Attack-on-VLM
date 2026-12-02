# FGV2 target visual anchor pilot

Research objective is to improve both targeted-caption Average Similarity and ASR over the saved F_fixed and historical OSRT + Local OT results on the same FOA pairs0000–0019. The flagship arm is FGV2_anchor, with300steps, seed0, alpha1pixel, epsilon16pixels, zero momentum and constant OSRT beta1. This is a new hypothesis motivated by EDA, with no claimed effectiveness before VLM evaluation.

Historical attack sources and saved outputs remain separate. Baseline adversarial images are reused for caption/scoring comparisons. The new runner uses the same three frozen optimizing CLIPs. Held-out encoders are exclusively measurement tools.

## Local representation and self-consistent target reference

Global image embeddings and projected final patch embeddings P remain the prior CLIP path. Hidden local features H concatenate individually L2-normalized middle-layer and final-layer raw patch tokens, followed by L2 normalization. The middle layer is depth//2. These features remain within each vision tower and are not claimed to be aligned directly with text.

Text queries choose target patches through projected cosine scores. Per-query scores are centered and divided by detached patch-score standard deviation clamped to0.02. Attention uses temperature0.5 and the top25% patches, with at least4. Flat target scores below standard deviation0.02 fall back to uniform attention, explicitly logged.

The text-selected target H pool supplies a detached seed. Both the clean-target reference readout and adversarial readout then use the SAME seed-to-H attention operator, including uniform fallback. Local anchor loss compares the normalized adversarial H pool with the detached target reference H pool. This self-consistent construction makes identical clean-target/adv features match to floating-point tolerance. Merely comparing the initial text-selected pool with a different visual attention operator would create a spurious self-loss, which this design avoids.

The same reference/adv attention weights pool projected P patches for the local positive score. Target global and local positive scores are detached floors. Each query loss is anchor cosine distance plus0.5 SmoothL1 of the global positive deficit plus0.5 SmoothL1 of the local positive deficit. Deficits use ReLU and SmoothL1 beta0.1. Cosine anchor distance is clamped below at0 for numerical stability. No negative ranking loss is used in this pilot; OSRT source repulsion remains active.

## Fact queries and provenance

MoLab must have spaCy3.8.7 and the pinned en_core_web_sm3.8.0 parser. No parser checkpoint is downloaded or loaded locally. Missing dependency parser fails explicitly. Queries preserve all five full captions, noun chunks including count/attributes, and contiguous verb-subtree spans including grammatical subjects/objects. Conjoined/open-complement verbs inherit subject spans from ancestors when applicable. Every query stores exact text offsets and all source-caption mentions.

Canonical deduplication occurs across captions within each family. Full-caption/relation overlap across families is retained deliberately. Up to6 queries per family are chosen by deterministic round-robin across the five caption sources, giving at most18 queries. Each active family gets equal base mass, uniformly divided among its selected queries. Detached dynamic factors clamp1+Lq/mean(Lq) to[0.5,2], multiply base weights and normalize. Omitted queries, family coverage and weight-cap rates are recorded. Query extraction and target calibration are research heuristics and do not establish semantic fact truth.

## Ten-view schedule

Five full-frame views use mild scales0.85,0.95,1,1.05,1.15 and RGB gains0.95–1.05. Scale1 is exact identity. Four remaining views receive a permutation of resize down/up0.9–1, blur sigma0.2–0.6, gamma0.95–1.05 and additive noise±1pixel. Each fine-grained target image receives exactly the same seeded full-frame transform as its adv view. Full-frame target global/OSRT fusion remains unaugmented.

Five broad-crop views keep area0.5–0.9, original scales0.25,0.5,1,2,4, RGB gains0.5–1.5 and SIT. Target broad crops use the prior independent crop stream and spatial transforms only. Global and OSRT average ten views, FG averages five full-frame views. There are no extra adversarial encoder passes for FG. The identity target features are cached; four mildly augmented target passes are needed per model per step. Clipping fractions, transform parameters, per-view gradient contributions and paired-target metadata are logged.

## Gradient controller

After aggregation over views and surrogate encoders, project only a conflicting FG gradient against global attraction G. OSRT gradient O remains unchanged with coefficient1. The update is G+O+lambda*FG_projected. Lambda uses0.9EMA norms, target FG/global ratio0.35, instantaneous norm cap0.5, maximum lambda10 and near-zero guard0.001 of global norm. Constants and exact encoding/aggregation conventions are in config_n20.json.

The logged raw weighted scalar objective is G_loss+O_loss+lambda*FG_loss. Once projection is active, its ordinary gradient differs from the actual update vector. Logs explicitly distinguish these quantities, record projection coefficients, raw/projected/weighted norms and an exact update-vector accounting residual. No monotonicity guarantee is claimed after sign/projection. Same-state counterfactuals record sign and projected pixel changes, plus fixed-target distance comparisons at specified diagnostic steps.

## Execution and persistence

All pretrained model operations and GPU work occur only on MoLab. Exact cached CLIP snapshots are tried first. Missing weights may be fetched directly in MoLab with --allow-downloads. NLP dependencies are also installed only in MoLab. Preserve the existing torch/CUDA installation when installing additional dependencies.

    python attack.py --molab --allow-downloads --input-zip /path/inputs.zip --caption-bank /path/caption_bank.json --output-dir /path/smoke --pairs 0 1 --steps 5
    python attack.py --molab --allow-downloads --input-zip /path/inputs.zip --caption-bank /path/caption_bank.json --output-dir /path/production

Default production is one arm x20pairs x300steps. Smoke, timing and production have different output directories/fingerprints. The original 50-pair manifest and independent five-caption LLaVA bank are hash-checked. Each pair checkpoint contains its actual fact_audit.json, source-span queries, base weights and clean-target calibration/self-match diagnostic. Receipts and every trajectory row bind that audit hash. Resume preserves completed checkpoint audit bytes and rejects missing/corrupt audits. Interrupted pairs restart from step0.

The MoLab wrapper must persist fact_audit.json with each pair checkpoint, alongside receipt, final PNG, diagnostic PNG and JSONL. Dense attention is logged at diagnostic steps, with scalar entropy and flat/fallback flags every step. No model weights or credentials belong in result archives.

Evaluation uses Qwen3-VL, InternVL and full GPT5 with each model's own clean-target caption reference, and gpt4o-mini judging. Existing clean-target/reference caches can be reused only under exact model/prompt/generation/hash identity. New images use fresh caption jobs. Historical baseline GPT5 descriptions may need generation because earlier records lacked them. ASR0.3 is saturated on the prior pilot, so report ASR0.5/0.7 and similarity with paired uncertainty as well.

CPU fixture verification loads neither vision nor NLP checkpoints. Independent formula checks, arithmetic runner checks and real MoLab self-match/gradient sanity are reported separately. Effective transfer must be evaluated from the generated captions and judge scores.
