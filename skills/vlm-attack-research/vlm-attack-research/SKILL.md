---
name: vlm-attack-research
description: How this repo's VLM adversarial-attack pipeline is built and measured - CLIP-surrogate construction, independent caption bank, held-out CLIP instruments, per-recipient victim captioning (Qwen3-VL-8B, Gemma4-E4B), judge scoring, and the arm names (FOA, G3, S2PA, OSRT10, DTA, COV, H57, MPC). Use this skill whenever you design, admit, review, build, or interpret a hypothesis, arm, construction worker, held-out measurement, victim stage, or judge analysis in this project, even if the user does not mention the pipeline by name. It carries pipeline structure, model pins, entrypoints, and project-specific method rules. It does not hold results (see reports/) or MoLab run mechanics (molab-notebook skill).
---

# VLM attack research: pipeline and method rules

Read these first; this skill does not repeat them:
- `AGENTS.md`: roles, judge, caption-bank and no-duplicate rules.
- `reports/README.md`: objective, data, construction/evaluation boundary, current state.
- `reports/clip_eda_hypotheses.md` and `reports/h01_h56_duplicate_experiment_audit.md`: what has already been tested. Check them before admitting anything.

Results live in those files. Quote a number only after checking the raw artifact there.

## Pipeline shape
Five stages with strict information flow. The flow exists so that scores reflect transfer to models the construction never saw.

1. **Construct**: CLIP surrogates optimize adversarial images. Source and target text come from the independent LLaVA-1.5-7B caption bank. Victim captions, outputs, references and judge scores never enter construction (losses, gradients, selection, fallbacks).
2. **Held-out measure**: SigLIP2-base-patch16-224 is the standard instrument. Extra readouts (SO400M, CLIP-L) are allowed. Held-out encoders instrument stages; they are not a rejection gate and never share a model with construction.
3. **Victim caption**: each recipient captions the original uncropped target (its own reference) and the adversarial image, in the same environment.
4. **Judge**: gpt-4o-mini-2024-07-18, the original FOA `GPTScorer` rubric, temperature 0, two caption strings only.
5. **Analyze**: paired per pair, pair-cluster bootstrap. Metrics are AvgSim (mean judge score) and ASR (score > 0.5).

Exact pins, seeds, decoding settings, entrypoint scripts and manifests: `references/models-and-entrypoints.md`.

## Arm glossary
Definitions only; the defining code is cited in the reference file.
- **FOA / F0**: official FOA-Attack (CLIP B16/B32/Laion-G14 ensemble, global cosine plus local OT). **G3**: O-Attack released images (ids 0-99), a baseline with cached scores. **MPC**: official MPCAttack, comparison only.
- **S2PA**: FOA-style ladder with a fused image+LLaVA-text target and photometric augmentation. **OSR / OSRT10**: orthogonal source repulsion, the T variant with a text-aware source feature.
- **DTA (Dc, DcF, DgF)**: auxiliary anchor from SD1.5 variants of the target or from the source guide. **H57**: regional initializer plus two-view caption refinement. **COV**: H57 target-driven coverage.

## Method rules (project-specific)
- **Pair within one environment.** Compare arms only inside one MoLab sandbox and one library stack. The same code on a new sandbox is not bit-identical, and the run-to-run noise is about .02 per pair on the held-out cosines, so a single run per arm cannot resolve smaller effects.
- **Use frozen rules on pairs you did not select on.** Dev pairs chosen for an arm's failures give inflated gains on re-run (regression to the mean). Admit the decision rule, pair set and stopping rule in the admission file before running; confirm only on unexposed pairs. Keep remaining100 reserved unless the user releases it.
- **Keep roles separate in selection too.** Variant, strength or hyperparameter selection uses the construction surrogates only, never a held-out encoder or one from its family. Caption-based held-out scores are biased toward arms that optimize the same LLaVA caption string; check with a source-orthogonal or other family-independent readout.
- **Never correlate a paired delta with a covariate computed from one arm of the same run.** Use an independent replicate.
- **Reuse, don't re-run.** G3, FOA and H59 images and their cached judge scores are controls. Run victim and judge stages only for new arms; state the environment-shift caveat when mixing cached and fresh scores. Before admission, label every arm new, required control, or duplicate.
- **Regenerate references with the arms.** Clean-target references come from the same environment, decoding and library pins as the adversarial captions.
- **Label truncated runs as truncated.** A cost stop or a coordinator-judgment stop is not a frozen-rule outcome. Record the rule change.
- **Mechanism is not benefit.** Gradient conflict, pre-update snapshots, crop-level gains, receipts and replay agreement establish arithmetic or mechanism only. Do not report them as native efficacy.
- **Skipped means unmeasured.** Cases gated out by a compute cutoff are unmeasured, not failures.
- **Judge key stays out of the repo and the sandbox.** Judge steps run on MoLab with its secrets; ask the user when the key is needed.

## Admission gate (before any long run)
A hypothesis is admitted only when its admission file, written before any result (`written_before_any_result`), contains:
- the hypothesis and the EDA basis; the arms, each labeled new, required control, or duplicate (`duplicate_check`);
- the pair set with its exposure caveat, and the unit of analysis (pair x victim);
- a frozen decision rule with explicit `promote` and `close` branches, plus what is reported either way;
- the held-out stage, if any, with its frozen pass condition;
- the budget, approvals for installs or new models, and the verification plan.

Default efficacy rule, as used in `DR/h57_osrt_dta_admission_v1.json` (`decision_rule_frozen`): promote only if mean paired difference d > 0, the 95% pair-cluster bootstrap lower bound > 0 (resample pairs with both victims together, 10,000 resamples, seed 0), and both per-victim means >= 0. Otherwise close. A promoted result needs fresh confirmation on unseen pairs under a separately written amendment; the confirmation uses the same rule.

Held-out gate pattern: a victim-free condition frozen in advance, for example "mean source-orthogonal residual no higher than the base arm's on two encoders". Failing it means the arm is not run. It screens; it never replaces the victim and judge result.

Two-stage designs: run a futility block first; run stage two only if the frozen rule says so, and apply the rule to the pooled pairs.

Success target: AvgSim >= 0.62 per recipient on the fixed 200 (`reports/README.md`).

Verification: a verifier fails a check only for issues that can change a result or break a research rule (pairs, model revisions, seeds, decoding, the decision rule, role separation, unapproved installs). Procedural gaps become non-blocking notes. Write every coordinator decision into the admission file in the same turn, because verifiers read the file text, not the message. After an executor's verification round starts, amend the admission only to unblock it; queue new ideas for the next admission.

## Do not
- Import `src/FOA-Attack/FOAttack.py` or `MyAttack.py`: they hard-code a GPU and merge all three stages.
- Edit a config of a reported run; copy to a new versioned name.
- Use victim captions as a bank, or the older project200 bank, for current primary claims.
- Feed released G3/FOA images into construction.
- Treat the combined200 as an independent test set.
- Add loss terms, weights, layer sweeps or selectors as a follow-up to a measurement alone; a measured association needs its own admitted hypothesis first.

## Known inconsistencies to check before relying on them
The caption bank (AGENTS.md says Florence; workers use LLaVA), judge model (one config says gpt-4o; `src/FOA-Attack/gpt_evaluate.py` defaults to gpt-3.5-turbo; current runs pin gpt-4o-mini-2024-07-18), the S2PA surrogate list, and placeholder pins in the fresh DTA pin files. Read the code or admission that governs the run.
