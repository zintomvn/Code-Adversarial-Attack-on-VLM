# Exp17: independent calibration audit only

Objective: measure CLIP geometry before proposing any image-image metric loss. This command never changes an attack or releases Exp17. It uses the frozen E1 three-surrogate loader, with cache-first checkpoints and downloads allowed only inside MoLab.

    python geometry_audit.py --molab --calibration-manifest /marimo/independent_calibration/manifest.json --benchmark-input-zip /marimo/dev100_clean_inputs.zip --output-dir /marimo/exp17_geometry_audit

Add `--allow-downloads` only if pinned checkpoints are missing in MoLab. The CLI fails outside MoLab before importing any checkpoint loader, and refuses feature/output paths outside `/marimo`. Do not download feature or PCA artifacts to the local workspace. They are research diagnostics, not model weights or validated attack transforms.

The calibration manifest schema is:

```json
{
  "schema": "independent-clip-geometry-calibration-v1",
  "dataset_provenance": "Dataset version, split, selection rule and source",
  "caption_source": "independent_llava",
  "caption_provenance": "Independent LLaVA checkpoint, prompt, seed and bank SHA",
  "rows": [
    {
      "id": "sample_0000",
      "image_path": "images/sample_0000.png",
      "rgb_sha256": "SHA256 of decoded RGB array bytes, no header",
      "caption": "The independent caption for this image.",
      "caption_sha256": "SHA256 of the exact UTF-8 caption bytes",
      "split": "fit",
      "group_id": "optional independently assigned semantic class"
    }
  ]
}
```

Require at least32distinct images in each of `fit` and `validation`, total64minimum. This is an operational minimum, not a theorem establishing reliable anisotropy estimation. At N=32, centered covariance rank is at most31 even for512/1024/1664dimensions. Reports expose this limit. No covariance inverse or automatic whitening is performed. Larger independent samples are preferable.

Rows have unique IDs, decoded RGB hashes and captions (case/whitespace normalized for duplicate detection). Every image in the pinned dev100 source/target ZIP is excluded by exact decoded RGB hash, which exceeds the minimum exclusion of the benchmark20pairs. Exact RGB deduplication cannot establish that differently resized or recropped files do not depict the same original scene; dataset provenance and independent split review remain necessary. Provenance declarations also do not independently authenticate which model produced a caption. Do not substitute evaluated VLM references for the independent caption bank.

For each frozen surrogate the audit encodes final raw CLS, final post-LayerNorm/pre-projection image pooler, projected image features, pre-projection text EOS pooler and projected text features. It saves unnormalized features, then reports covariance spectra for both unnormalized and unit-normalized representations, mean direction, sampled nonmatching cosine, entropy effective rank and participation ratio. `fit` PCA bases are only descriptive; validation data never fit those bases. Native-coordinate contribution concentration is reported as basis-dependent. Truncated eigenbasis contributions need not reconstruct the entire cosine.

Image-text positive/deranged-negative margins and recall1 use declared image-caption pairs. Deranged captions can still share semantics. Optional `group_id` enables clean image-image class discrimination; absent independently assigned repeated labels, image-image margins explicitly report unavailable. Neither test measures adversarial effectiveness.

Files `features_molab_only.npz` and `diagnostic_fit_pca_molab_only.npz` must remain in MoLab. `metrics.json`, protocol and SHA manifest contain diagnostic provenance. All outputs specify `attack_release:false`. No numeric efficacy/metric-selection gate is invented from these diagnostics.

The official [IsoCLIP paper](https://arxiv.org/abs/2603.19862) and [repository](https://github.com/simomagi/IsoCLIP) were checked. Its projector-restriction formula uses the SVD of `Wi.T @ Wt` and calibrated top/bottom spectral bands. This audit does not implement or select that algorithm, and the saved PCA diagnostic basis is not called IsoCLIP. The paper also reports degradation on inter-modal retrieval; do not apply an intra-modal metric blindly to the original text fusion.

CPU contract checks:

    python -m unittest discover -s src/exp/exp15_18_support_optimization/tests -p test_geometry_metrics.py -v

Those tests use synthetic arrays and tiny synthetic PNGs only. Pretrained encoding/smoke and any later attack remain MoLab-only. A model-backed audit has not been run by the implementation agent.
