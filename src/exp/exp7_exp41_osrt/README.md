# E7 / E4.1: controlled gradient-view ablations from frozen E1

Research objective: measure whether removing the adversarial crop (E7) or adding resolution variation after the existing adversarial crop (E4.1) improves targeted caption Average Similarity and ASR versus saved Exp1 and OSRT+LocalOT. Effectiveness is unknown until evaluation. Reuse Exp1 control artifacts; never rerun its attack.

Required configs:

| Config | Five gradient views, in exact order |
|---|---|
| `E7_OSRT_full_frame_gradient` | Original brightness scales .25/.5/1/2/4 with original seeded RGB gains, then full 224 frame; no ADV crop |
| `E41_OSRT_crop_multi_resolution` | Original brightness/RGB, then the same historical ADV random-resized crop shared across five views, then resolution 56/112/168/196/224 down/up to 224 |

E4.1 keeps photometric augmentation. Resolution 224 leaves the already cropped view unchanged. Bilinear interpolation uses antialiasing; autograd propagates through crop and both resizing operations to the original full-image delta. No gradient tensor is manually resized. E7 is not E5 identity: it keeps five photos and historical independent target cropping. E4.1 is not E4R: its clean target reference is never given the resolution operator and it retains brightness/RGB.

Both arms retain the E1 source reference (full clean image + original single LLaVA caption, .6/.4), independently sampled target crop each step, target image/text fusion, three pinned surrogate CLIPs, the original two-stage model-weight controller (full photometric observation then gradient-view observation), mean over five views, weighted model sum G and model-mean O, beta=1, alpha=1 pixel, epsilon=16, zero momentum, 300 steps. Controller formula is unchanged; realized weights can change with transformed rewards. No LocalOT, text-centroid or additional loss. Full-sized delta is initialized with `zeros_like(source, requires_grad=True)` and only delta is projected; image is clamped by the historical encoder/save path.

For E7, full-history and gradient branches observe the same photometric image. The gradient-stage reward ratio becomes `r/(r+1e-8)`, so realized model weights are approximately one for ordinary nonzero rewards. They are not asserted exactly one. This is a consequence of removing the ADV crop while retaining the controller, not a separate controller modification.

Logs retain original loss/cosine/weight fields and add actual source/target geometry, resolution, operator order and coordinate/projected delta-update diagnostics. E7 has full potential support; actual derivatives can still be zero due to photometric/encoder clamps. E4.1 has crop ROI potential support. Five history forwards + five gradient-view forwards per step are preserved, plus unchanged target/distance forwards; no speed equivalence is claimed.

All model-backed execution, including smoke tests, stays in MoLab using existing caches first. Local tests use arithmetic encoders only. Mandatory arm-specific output directories prevent collision:

    python attack.py --molab --allow-downloads --config-id E7_OSRT_full_frame_gradient --input-zip /marimo/dev100_clean_inputs.zip --caption-bank /marimo/eda_h57_llava_dev100_caption_bank.json --output-dir /marimo/osrt_exp7_exp41_20261202/attack/E7 --pairs 0 1 --steps 3
    python verify_run.py --output-dir /marimo/osrt_exp7_exp41_20261202/attack/E7 --pairs 0 1 --steps 3 --summary /marimo/osrt_exp7_exp41_20261202/verify_E7.json

Use E41 config and a separate E41 output for its smoke. Production uses pairs 0–19 and 300 steps only after independent arithmetic review and MoLab smoke verification. Completed receipts skip verified pairs; interruption restarts that pair from step zero, preserving the previous trace. No exact mid-pair optimizer-state checkpoint is claimed.

Evaluation retains Qwen3-VL, InternVL, GPT-5 and gpt-4o-mini judging. Reference is each VLM's own clean-target caption imported exactly from the saved E1 cache, never regenerated. Historical LocalOT image/caption/judge scores are reused with strict identities via `--baseline-archive`, `--fixed-baseline-cache-root` and `--reference-cache-root`. Existing E1 rows/scores are compared afterward without regenerating E1 captions or attacks. New config IDs restrict evaluation to these two arms.

`E1_SOURCE_PROVENANCE.json` records original source SHA256. Originals stay untouched. `build_bundle.py --output ...` builds a code-only ZIP and SHA manifest; default is ignored repo `outputs/`, never `src/`. Orchestration is separately versioned and intentionally excluded from the frozen attack bundle.
