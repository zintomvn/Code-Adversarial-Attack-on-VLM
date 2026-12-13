# Exp15/16/18: independent support, feasible pixels and photo ablations

Research objective: improve targeted caption AvgSim and ASR against saved E1 and fixed OSRT+LocalOT by testing one support/photo/domain change per arm. Effectiveness remains unmeasured. E1 losses/controller, source fusion, singleton LLaVA bank, independent target crop, three pinned surrogate models, beta1, alpha1, epsilon16 and300 steps remain unchanged.

- `E15_OSRT_five_large_crops`: retain historical crop h/w; five positions are top-left, top-right, bottom-left, bottom-right, center. Photo index i uses position `(i+step)%5`. All five views remain large crops, with no full-image gradient or low-resolution view.
- `E16_OSRT_feasible_pixels`: only project delta to the intersection of epsilon16 and valid source+delta pixel range. Photometric saturation is still possible.
- `E18_OSRT_mild_photos`: only change scales to .5/.75/1/1.25/1.5; seeded RGB gains remain .5–1.5.
- `E1_OSRT_parity_control`: smoke-only3step control, never a new20pair baseline run.

Actual sampler base seed is2023. Original frozen E1/vendor code is preserved; new protocol corrects historical seed metadata. Logs retain original losses, model rewards/weights and boxes, plus per-view gradient norms/cosines, leave-one-view-out projected update differences, actual G/O step dots, geometric/gradient support, photo clipping, continuous visible update and separately quantized visible change. Region diagnostics distinguish center112, border16 and corners16. Photo clipping fractions are full-frame before crop. E16 bound/outward and leave-one-out diagnostics use its actual valid-image projection. Diagnostics add CPU/GPU synchronization overhead and do not introduce loss terms.

CPU checks use arithmetic encoders only. Every pretrained/model-backed test or run must be in MoLab using existing pinned caches first. No model weights are included. The default vendor evaluation adapter is byte-identical to the historical adapter; no unverified processor-argument change is made. Qwen3-VL, InternVL and GPT-5 use each model's own saved clean-target reference; gpt-4o-mini judges. Exact fixed reference/baseline cache is required, with no baseline regeneration.

Build after CPU review:

    python src/exp/exp15_18_support_optimization/build_bundle.py --output outputs/exp15_18_20261203/osrt_exp15_18_code.zip

The ZIP includes attack, audit, evaluation, tests and orchestration. `build_receipt.json` is external and pins both ZIP and manifest SHA256, avoiding a circular manifest dependency. Current user scope is implementation only; the following are deployment instructions for a separately authorized MoLab launch.

Unpack code under `/marimo/osrt_exp15_18_20261203/code`; copy the reviewed build receipt to the root and restore pinned input ZIP, independent LLaVA bank and `fixed_e1_evaluation_cache`. In a persistent notebook definitions cell execute:

    exec(open('/marimo/osrt_exp15_18_20261203/code/orchestration/notebook_support.py').read())

This starts actual disk-backed archive watchers. Keep the cell/session active. In a display cell execute:

    exec(open('/marimo/osrt_exp15_18_20261203/code/orchestration/progress_display.py').read())

Only after watcher startup, launch the orchestration process in MoLab:

    python -u /marimo/osrt_exp15_18_20261203/code/orchestration/pipeline.py --build-receipt /marimo/osrt_exp15_18_20261203/build_receipt.json

Pipeline uses one worker, all four configs×two pairs×3steps smoke, strict artifact verification and eight actual disk-pickle readbacks before production. Production order is Exp15, Exp18, Exp16, each20×300; then caption/evaluation with original fixed references/baseline. It waits for the watcher durability gate; launching the process without the notebook watcher will fail closed. New attempts use unique smoke directories, while verified complete production pairs are reused. Interrupted pairs restart at step0, retaining prior traces; no exact mid-pair resume is claimed. Progress refreshes every10seconds and includes current step/loss/distance and recent logs. Historical model/image/caption artifacts are not modified.

Exp17 is an independent geometry audit only: see `GEOMETRY_AUDIT.md`. It requires an independently supplied calibration manifest, excludes benchmark images, and never launches an attack or adds a loss automatically. It is not part of the production attack queue.
