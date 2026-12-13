# MDIAG01 saved-endpoint diagnostic

Research objective: distinguish remaining surrogate progress, fixed-monitor versus stochastic-objective mismatch and finite-neighborhood behavior on saved E16 pairs0/6/10. This does not measure a new method's efficacy or select an image with the judge.

The only model-backed entry `diagnose.py` requires Linux `/marimo`, CUDA and `--molab`, with cache-first original three CLIP revisions. No caption/judge API or victim calls. Source, target and ADV bytes remain unchanged. Candidate perturbations are transient measurement tensors; no PNG or new checkpoint is saved. Models/weights stay entirely in MoLab. Frozen attack code is untouched.

`prepare_bundle.py` builds three-pair input ZIP from existing local raw artifacts and validates saved PNG receipt hashes. It includes original protocol, receipts and row300 metadata. No model-backed execution occurs during packing or CPU tests. Input identity pins and each member SHA are rechecked inside MoLab before any encode.

Use `python diagnose.py --molab --inputs INPUTS.zip --input-sha256 SHA --output-dir /marimo/mdiag01/results --pairs 0` for smoke; then remaining6/10 after review. Each output records repeatability D three times, logged D parity, target-own fused D and closed-form identity, full image/text source/target cosine, exact image/text G split scalar+gradient parity, six gradient norms/pair cosines, and16 candidate probes (D/GO descent alpha.25/.5/1/2 plus8 random sign radius.5, seed20261205). Frozen row300 G/O is measured at the saved POST-update endpoint; original row300 loss was PRE-update.

E16 integer alpha1 and valid-domain projection permit saved visible ADV−source; no latent optimizer checkpoint is loaded, so outputs explicitly label saved-PNG diagnostic, not exact continuation. No finite set of unsuccessful candidates proves a local minimum. A candidate improvement does not prove caption improvement. Numerical D repeat range is measured, not run-to-run uncertainty. Hard cap20GPUminutes checked between pairs; no new downloads unless explicitly enabled on MoLab.

CPU test: `python -m unittest discover -s src/exp/diagnostics/mdiag01_endpoint_20261205/tests`. These are synthetic arithmetic checks only; pretrained local models are never loaded.
