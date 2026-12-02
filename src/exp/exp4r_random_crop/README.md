# Exp4R: random adversarial crop before five resolution views

Research objective: measure targeted-caption Average Similarity and ASR versus the preserved Exp4, frozen Exp1, and saved OSRT + Local OT baseline on the same FOA pairs. Effectiveness has not been measured for this revision.

The new config is `E4R_OSRT_multi_resolution_random_adv_crop`. The original Exp4 and its results are preserved separately. This revision changes only adversarial spatial views. A single historical `SeededCrop(pair, 'adv', True)` crop is sampled per step, resized to 224, and shared by the five resolution views: 112, 140, 168, 196 and 224 (each downsampled then restored to 224). The crop changes deterministically with the step using the original Exp1 schedule. There are no brightness transforms. Even the 224 view includes the crop.

The clean target stays uncropped: each target reference uses only its paired full-frame resolution operator. Source fusion remains full clean source image plus its original single LLaVA caption (0.6 image / 0.4 text). Three frozen CLIP surrogates, global loss and OSRT, beta=1, alpha=1, epsilon=16, zero momentum, and the original two-stage model weights are unchanged. Global is a weighted model sum and OSRT a model mean; both average five views. No Local OT or additional loss is introduced.

Delta remains `torch.zeros_like(source, requires_grad=True)`. Its per-step gradient is supported inside the sampled original-image crop and exactly zero outside it. Potential geometric support is 5 inside the crop and 0 outside; this does not guarantee uniform cumulative coverage or avoidance of local minima. The full untransformed source+delta forward is detached and retained for historical weight observations: five gradient views plus one shared history forward per step. Delta-only projection remains unchanged.

Per-view logs record actual crop box, resolution, crop-before-resolution order, and separate full-target operators. Logs retain component gradients/conflicts, losses/cosines, weights, projected-update diagnostics, geometric support, distance and runtime. `verify_run.py` checks the deterministic crop, target geometry, support, scalar reductions and saved image budget.

CPU verification uses arithmetic encoders only, with no pretrained model loading. All model weights and model-backed execution remain in MoLab. This code revision has not launched an attack in MoLab. To run this arm when requested:

    python attack.py --molab --allow-downloads --config-id E4R_OSRT_multi_resolution_random_adv_crop --input-zip /marimo/dev100_clean_inputs.zip --caption-bank /marimo/eda_h57_llava_dev100_caption_bank.json --output-dir /marimo/osrt_exp4_random_crop_20261202/smoke/E4R --pairs 0 1 --steps 3
    python verify_run.py --output-dir /marimo/osrt_exp4_random_crop_20261202/smoke/E4R --pairs 0 1 --steps 3

Keep new outputs in this separate directory. Config ID is mandatory; there is no multi-arm default launch. Completed receipts/protocol/PNG hashes support pair-level recovery; interrupted pairs restart from step zero and retain the previous trace. No exact partial optimizer resume is claimed.

Evaluation remains Qwen3-VL, InternVL and GPT-5, judged by gpt-4o-mini against each VLM's own clean-target caption. Historical baseline images, caption jobs and judge identities/scores are reused with strict cache checks. No previous experiment outputs, checkpoints or model caches are changed.
