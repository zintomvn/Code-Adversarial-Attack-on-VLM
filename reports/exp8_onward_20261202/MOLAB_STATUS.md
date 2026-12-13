# E8 onward MoLab — complete

Checked2026-12-02 at22:47 Bangkok. Pipeline PID19750 completed at21:44:03 Bangkok. E8 completed2/2 pairs and E11 completed20/20 pairs, all300 steps. Captions and evaluations are complete on Qwen3-VL, InternVL3 and GPT-5. E9/E10 were skipped by the fixed pilot gate. No restart or duplicate run was needed.

All four arms passed actual GPU smoke tests. All22 production checkpoint archives subsequently passed actual disk-pickle readback, ZIP CRC and every member SHA, with zero persistence errors. E11 Average Similarity is0.675; ASR≥0.5 is53/60. Clean-target references, baseline captions and baseline score objects match the fixed cache exactly across all6 arm/VLM groups.

E8's gate failed:5/600 rows (0.83%) have positive actual-step component cosine, below5%, and no same-view finite probe has a qualifying loss increase. The completed E8 pilot is reported separately on its two pairs.

The same runtime has the pinned surrogate and caption-model caches; no weights are downloaded or exported locally. Runtime remaining lease is not exposed in the notebook UI.

Notebook: https://molab.marimo.io/notebooks/nb_i3ncXds1evRTzCCSjVY77d

Remote root: /marimo/osrt_exp8_onward_20261202

Frozen scientific bundle SHA256: 9f74bd64375815100a62798d6cdb6426465d2faa791616de0c88517c6a29cd74

Reviewed orchestration pipeline SHA256: 3d104e957adacb0f5c6d540949f937b9c05d831dfb0c3c9489451dfaa7639b11

UTF8 support SHA256: 308b40d1035db514040cad6bc016a95efc239ac47842f14d26791a846b01288f

Final archive: `C:/Users/Mario/Documents/ResearchReports/osrt_exp8_onward_20261202/osrt_exp8_onward_results.zip`. Extracted raw files: `raw_results/` in the same directory. No weights or environment files were exported.

See [RESULTS.md](RESULTS.md), [final_results_check.json](final_results_check.json) and [final_archive_verification.json](final_archive_verification.json). Scientific protocol: [EXP8_ONWARD_PROTOCOL_vi.md](../evidence_guided_method_20261202/EXP8_ONWARD_PROTOCOL_vi.md).

