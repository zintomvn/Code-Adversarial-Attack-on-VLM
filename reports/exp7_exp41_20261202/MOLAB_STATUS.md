# MoLab E7/E41 status

Completed 2026-12-02 17:21:54 UTC+7; checked 18:05:47 UTC+7.

Both arms completed 20/20 attacks, 300 steps per pair, verification and all three caption/judge evaluations. All 40 checkpoint archives passed restore checks. There are no recorded persistence errors.

Pooled AvgSim / ASR at 0.5: E7 **0.2033 / 18.33%**, E41 **0.6283 / 85.00%**; fixed baseline **0.7300 / 93.33%**, E1 **0.7383 / 98.33%**. Each uses the same 20 pairs and matched clean-target caption references.

See [final results and comparison](RESULTS.md), [raw status](final_results_check.json), [archive verification](local_archive_verification.json) and [matched E1 comparison](e1_matched_comparison.json).

All raw artifacts are downloaded and extracted under C:/Users/Mario/Documents/ResearchReports/osrt_exp7_exp41_20261202/raw_results. The complete results ZIP is saved beside that directory, contains 12,000 trajectory rows and no model weights, and passed CRC plus all manifested file SHA checks.

Notebook: https://molab.marimo.io/notebooks/nb_i3ncXds1evRTzCCSjVY77d

Remote root: /marimo/osrt_exp7_exp41_n20_20261202.

Frozen attack bundle SHA256: 9e80af255475ee36104479a4ea7fc614e3332ce6971c7808e12d6b791114515f.

