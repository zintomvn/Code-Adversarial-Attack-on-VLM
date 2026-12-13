# Exp12–14: calibrated text attraction and optimization horizon

Research objective: test whether stopping text attraction at the clean target crop's own text cosine improves targeted caption Average Similarity and ASR, and distinguish half-step size from insufficient optimization horizon. These are hypotheses, not established improvements or novelty claims.

All arms start from frozen E1: original independent ADV/target crops, five seeded brightness/RGB views, original singleton LLaVA bank, three pinned CLIP surrogates, full source fusion, original two-stage model-weight controller, original fused-target OSRT directions, beta=1 and epsilon=16. ADV crop is never removed. Controller rewards always use original fusion even when the global attraction loss changes. Target crop is sampled once per step and never given ADV photometric transforms. No T-centroid, OT, whitening or resolution changes.

For unit ADV feature a, detached clean target-crop feature v and text t, define c=norm(.6v+.4t), rho=v·t and original detached weight w. New global is sum over models of `(w/c)[.6(1−a·v)+.4 relu(rho−a·t)]`, averaged over five views. At the hinge, PyTorch ReLU derivative is zero. Below the hinge the gradient equals original fusion attraction; this does not claim equal scalar loss. Rho may be negative and is not a universal semantic upper bound.

| Required config | Loss / alpha / endpoint |
|---|---|
| `E12D_OSRT_calibration_audit` | Original E1 G+O, alpha1, pairs0/1×300; calibrated loss/step are shadows only |
| `E12_OSRT_target_calibrated_text` | Calibrated image+hinge text G, original O; alpha1,20×300 |
| `E12C_OSRT_image_attraction_control` | Only image attraction `.6w/c(1−a·v)` in G; O/controller still original fusion; alpha1,20×300 |
| `E13_OSRT_half_step_600` | Original E1 G+O, alpha.5,20×600 |
| `E14_OSRT_unit_step_600` | Original E1 G+O, alpha1,20×600 |

E13/E14 save `adv_step0300.png` with SHA metadata and final `adv.png` at600. Completion receipt is written only after the final endpoint. Do not regenerate E1 attacks; step300 images are diagnostic checkpoints unless explicitly evaluated in a separate pinned analysis.

Locked materiality gate for E12/E12C: on E12D's600 steps, at least20% of model×view observations have margin a·t−rho >1e−4 AND mean shadow actual update changed fraction ≥1%. This detects intervention magnitude, not efficacy, harm or validity of the semantic premise. Do not tune this gate with judge feedback. If it fails, skip E12/E12C; horizon controls can still proceed.

E12D logs original/image/hinge-text gradient norms every step. Other arms compute component shadow gradients only at sparse probe steps1,10,50,150,299 to limit overhead. Global scalar values and crop calibration observations remain logged every step. Probe images, target refs, directions and weights are frozen to the original sampled step; no controller/history update occurs. Probe compares original G/O and calibrated attraction on the actual candidate; E12D additionally evaluates the unapplied calibrated candidate. This adds encoder/backward overhead; five ordinary history and gradient views alone are not total runtime cost. Full image/text/source cosine diagnostics reuse the existing post-update ADV forward; clean image refs are cached once.

All weights, pretrained smoke tests and production stay in MoLab, using available pinned checkpoints first. CPU checks use arithmetic tensors/encoders only. CLI requires config, accepts three-step smoke or predefined300/600 endpoint; output directories must be arm-specific:

    python attack.py --molab --allow-downloads --config-id E12D_OSRT_calibration_audit --input-zip /marimo/dev100_clean_inputs.zip --caption-bank /marimo/eda_h57_llava_dev100_caption_bank.json --output-dir /marimo/osrt_exp12_calibrated_20261203/smoke/E12D --pairs 0 1 --steps 3
    python verify_run.py --output-dir /marimo/osrt_exp12_calibrated_20261203/smoke/E12D --pairs 0 1 --steps 3 --summary /marimo/osrt_exp12_calibrated_20261203/smoke_E12D_verification.json

Independent CPU math/runner review and model-backed smoke must pass before long runs. Caption/evaluation uses Qwen3-VL, InternVL and GPT-5, judge gpt-4o-mini, exact saved E1 per-VLM clean-target references and fixed historical LocalOT captions/scores. No reference/baseline regeneration. Surrogate scalar logs are not held-out measurement or proof of caption transfer. Original code/artifacts remain unchanged; source provenance is recorded separately.
