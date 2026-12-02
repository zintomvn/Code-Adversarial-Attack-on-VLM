# Historical OSRT minus Local OT

Research objective: measure similarity/ASR change when removing Local OT from the released historical S2PA_OSRT10 baseline, preserving the original FOA pairs0000–0019 and nonlocal optimization path. This experiment does not claim improvement before evaluation.

Arm E1_OSRT_no_OT uses one historical independent LLaVA caption per source/target, fusion0.6image+0.4text, constant OSRT beta1, 300steps, alpha1pixel, epsilon16pixels and zero momentum. The pinned dev100 input ZIP and bank are validated by whole-file SHA, each caption SHA and exact RGB SHA.

Five photometric copies have scales0.25/0.5/1/2/4 and seeded RGB gains0.5–1.5. Each copy has one full-image forward that updates the historical dynamic-model-weight history, followed by one cropped forward supplying the optimizing gradient. This is10forwardviews but only5gradientviews. Target and source crop streams preserve the historical seeded rectangles. There is no SIT, extra full-frame transform or identity exemption. Delta alone is clamped during optimization; image is clamped in photometric copies and save.

The minimizing objective is negative weighted target cosine plus the mean orthogonal-source cosine. Local OT, kmeans, patch clustering and all FGv2 floors/anchors are absent. Removing OT also removes OT from the historical reward used by dynamic model weights; this is a full minus-OT ablation, not a frozen-model-weight counterfactual.

All vision model execution and weights stay in MoLab. Cache-first pinned snapshots are loaded only after --molab, Linux, /marimo and CUDA guards. Local tests use arithmetic tensors, not pretrained models.

Smoke:

    python attack.py --molab --allow-downloads --input-zip /marimo/dev100_clean_inputs.zip --caption-bank /marimo/eda_h57_llava_dev100_caption_bank.json --output-dir /marimo/osrt_ablation/smoke --pairs 0 1 --steps 5
    python verify_run.py --output-dir /marimo/osrt_ablation/smoke --pairs 0 1 --steps 5 --summary /marimo/osrt_ablation/smoke_verification.json

Default production uses20pairs and300steps. verify_run.py must return exit0 with status passed and passed true before production. Completed checkpoints resume only under matching code/protocol/PNG SHA and rebuild a missing index entry. Interrupted pairs restart from0. A pair completion index row includes clean source/target paths, adv PNG, receipt and fingerprints. Workers share the scientific protocol fingerprint because --pairs selects execution shards of the same predeclared20pair design; index merge must require exact protocol equality and reject duplicate pairs.

Evaluation reuses the frozen Qwen3-VL, InternVL and full GPT5 caption/judge protocol. Each VLM uses its own clean target caption, exact-reference-cache reuse only; gpt4o-mini judges. Historical Local OT adversarial images can be imported with --baseline-archive rather than regenerated. No judge or held-out encoder enters optimization.

Five CPU contract tests passed: historical NumPy model-weight operation order, delta-only clamp, original zero-OT objective/gradient-sign equivalence, actual two-step arithmetic runner/views and artifact/evaluation acceptance plus corruption/endpoint rejection. An independent reviewer also invoked the actual historical LadderLoss and OT singleton formula on10seeds; gradients agreed within1.19e-7 and all update signs matched. These establish implementation consistency, not attack effectiveness. Actual MoLab model smoke is still required.
