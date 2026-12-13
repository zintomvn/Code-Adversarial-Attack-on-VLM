# Exp22: exploratory projected local image metric ablation

Research objective: improve held-out caption AvgSim and ASR≥0.5 by testing local image–image geometry while retaining the working E1 G/O baseline. Success is unproven. The evaluated VLM's own clean-target caption remains the reference; gpt-4o-mini is the judge. Existing independent LLaVA singleton captions are used only by the unchanged global fusion. No concepts, queries or local text supervision are added.

This first batch is a **simplified SLCG metric ablation**, not the complete stable-teacher/pre-projection redesign. All local patches are final visual LayerNorm plus existing frozen visual projection and unit normalization. Per-model clean FULL-target patches form K10 deterministic cosine-kmeans prototypes (seed2023, max30 iterations). Five seeded large clean target crops are diagnostic only, matched to full prototypes by maximum cosine; no filtering/augmentation bank or semantic stability certification.

For each current ADV photo/crop, encode CLEAN source with exactly the same photo/crop. Detached W=softmax(sTᵀ/.1); q=WT is NOT unit normalized. The reliability mask selects margin(top1−top2)≥the per-view clean-source median; ties may retain more than50%. This engineering rule is not semantic calibration or objectness. Same teacher/q/mask for both metric arms; hashes are logged at smoke/probe steps.

- `E22A2_OSRT_projected_euclidean`: λ1, masked patch mean of .5 SUM_d(p−q)².
- `E22C_OSRT_projected_profile`: λ1, masked patch mean of .5 MEAN_K((p−q)(T−mean(T))ᵀ)².
- `E22D_OSRT_slcg_audit`: apply exact E1 step, shadow both local gradients.
- `E22Z_OSRT_lambda_zero`: apply exact E1 step, Euclidean local diagnostic only.

Raw metric scales are intentionally **not norm-matched**; log norm ratios and actual sign/projected-update changes. No lambda tuning, PCGrad, adaptive weighting or pre-projection intervention. Empty mask and collapsed profile give zero local gradient. Projection is historical delta-only epsilon16, alpha1; ADV crop, target crop, five scales .25/.5/1/2/4, RGB gains, G/O reductions and controller remain E1. Local autograd goes back to original crop ROI; no full-frame gradient spreading.

All model-backed runs, including smoke, are MoLab only; cache-first pinned model loading. CPU tests use weight-free arithmetic fixtures. Run `python -m unittest discover -s src/exp/exp22_slcg_image_alignment/tests -p test_slcg.py`. Tests include exact E1 D/Z science-field/final-PNG parity, detached references, metric formula, collapse/empty mask, ROI, and checkpoint resume with uncommitted trace suffix trimming.

MoLab diagnostic example (one arm; repeat all4 arms):

```sh
python code/attack.py --molab --config E22A2_OSRT_projected_euclidean --diagnostic-only --pairs 0 1 --steps 3 --input-zip /marimo/dev100_clean_inputs.zip --caption-bank /marimo/eda_h57_llava_dev100_caption_bank.json --output-dir /marimo/exp22/diagnostic/A2
```

`release_gate.py --diagnostic-roots DIR_A2 DIR_C DIR_D DIR_Z --output gate.json` rechecks code/input/trace/image/checkpoint hashes, finite geometry, ROI, identical A2/C teachers/q/masks and D/Z baseline parity. Each candidate independently requires mean actual update-change≥1% over six pilot rows, fixedλ1; inactive arm is excluded without tuning. Common numerical/identity failure closes all. Gate is not semantic/efficacy evidence. For steps>3 attack independently rebuilds/validates that gate; production is at most A2/C ×20pairs×300, never rerun historical baseline.

Every10steps and final, atomic `checkpoint.pt` stores only delta, histories, fixed step1 diagnostic panel, next step, distance, elapsed time, code/input/config fingerprint and committed trace SHA. It stores no model weights. Restore validates identity, finite bounds and trace prefix, then removes uncommitted suffix; indexed crop/photo RNG preserves the next step. Completed receipts skip only when final image SHA matches. Keep checkpoint files in MoLab persistent storage and verify disk readback before long runs.

Sparse probes at steps1/3/10/50/150/299 freeze reference, weights and assignments: before/base/base+local/local-only candidates measured on (i) fixed step1 panel for convergence and (ii) current frozen panel for local attribution. No history updates in probes; no judge selection. Extra cost:15 clean-source encodes per step,21 preparation encodes per pair (three models counted), additional local backward, and sparse probe encodes; equal step count is not equal compute.

Build with `python src/exp/exp22_slcg_image_alignment/build_bundle.py --output-dir outputs/exp22_slcg_20261204`. It includes source/orchestration/tests/docs/vendor and emits external manifest/receipt with SHA plus CRC verification. Original E1 snapshots are preserved; `frozen_e1_provenance.json` records their hashes.
