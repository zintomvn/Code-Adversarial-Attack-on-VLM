# Exp15–18 implementation protocol

Research objective: improve caption AvgSim and ASR >= 0.5 over the fixed OSRT + Local OT baseline, then compare against Exp1. No improvement is claimed before MoLab evaluation.

Each production arm uses the same 20 FOA pairs, 300 steps, alpha=1 pixel, epsilon=16 pixels, beta=1 without decay, momentum=0, five gradient views, independent target crop, singleton independent LLaVA bank, original surrogate identities and original global/OSRT losses. Preserve the detached current crop/full reward controller and historical sampler base seed 2023. Do not rerun completed Exp1 or Local OT evaluations.

| Arm | Single intervention |
|---|---|
| E15_OSRT_five_large_crops | Draw historical ADV crop h,w. Place at four corners and center; rotate photo-to-position assignment with step. Each view keeps h,w and resize224. |
| E16_OSRT_feasible_pixels | Historical shared ADV crop/photo. Project delta to coordinate interval [max(-16,-source), min(16,255-source)]. |
| E18_OSRT_mild_photos | Historical shared ADV crop. Scales (.5,.75,1,1.25,1.5), with historical RGB draws and all other settings fixed. |
| Exp17 geometry audit | Encode an independent clean calibration split on MoLab. Report feature geometry and matched/mismatched separation. No automatic new metric loss or whitening attack. |

Default independent production order: E15, E18, E16. Do not combine interventions or launch a 600-step extension implicitly. E1 parity control is a synthetic CPU contract and/or a three-step MoLab smoke, not another n20 production experiment.

The loss in all three attack arms is unchanged: G is the negative weighted sum of fused target cosines; O is mean cosine to the source direction orthogonalized against the target; both are averaged across five views. Accumulate gradients before sign and preserve summation order. Positive spatial rescaling after aggregation followed by sign is not implemented as an improvement.

Diagnostic arithmetic must not change updates. Reuse existing G/O backwards for per-view gradient diagnostics. Log spatial crop inclusion separately from gradient support and rendered pixel changes; photo clipping separately from valid-image clipping and epsilon projection. Leave-one-view-out effects are same-state shadow updates, not caption effectiveness. Record denominator, projection rule and whether an observation is sparse.

All model-backed execution, including smoke tests and Exp17 encoding, is MoLab-only. Cache-first model loading; no local weights. Local checks use synthetic arrays/tensors without pretrained models. Production may start only after actual MoLab smoke output and checkpoint reload pass the verifier. A build manifest binds the reviewed source; completed pair receipts are reused, interrupted pairs are archived and restarted rather than pretending to resume optimizer state from PNG.

Benchmark: Qwen3-VL, InternVL3 and GPT-5 each use their own fixed clean-target caption as scoring reference. Reuse exact fixed reference and Local OT caption/score caches. Judge gpt-4o-mini. Held-out encoders measure only and never select loss, direction or checkpoint. Caption generation identity must remain compatible with the original fixed evaluation protocol; record runtime dependency versions separately.

Report endpoint300, all three models, pooled60 scores with pair-clustered uncertainty, failures and computation time. Exp17 diagnostics do not constitute evidence of attack transfer. This development n20 has already been inspected repeatedly; independent pairs/seeds are needed for confirmation.

Status at creation: implementation in progress; no new MoLab run started.
