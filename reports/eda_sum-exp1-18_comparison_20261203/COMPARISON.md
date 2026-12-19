# Comparison through Exp18

ASR uses judge score >=0.5; score is caption similarity, not CLIP cosine. Each main arm has20 FOA pairs and3 VLMs. Cells: AvgSim / successes / denominator.

| Arm | Qwen | InternVL | GPT-5 | Pooled |
|---|---|---|---|---|
| LocalOT_historical | 0.7250 / 18/20 | 0.7150 / 18/20 | 0.7500 / 20/20 | 0.7300 / 56/60 |
| E1_OSRT_no_OT | 0.7050 / 19/20 | 0.7550 / 20/20 | 0.7550 / 20/20 | 0.7383 / 59/60 |
| E2_OSRT_visual_anchor | 0.7250 / 19/20 | 0.7100 / 20/20 | 0.7000 / 18/20 | 0.7117 / 57/60 |
| E3_OSRT_text_centroid | 0.6500 / 17/20 | 0.6650 / 18/20 | 0.7300 / 19/20 | 0.6817 / 54/60 |
| E4_OSRT_multi_resolution | 0.0950 / 1/20 | 0.0800 / 0/20 | 0.0750 / 1/20 | 0.0833 / 2/60 |
| E41_OSRT_crop_multi_resolution | 0.6850 / 19/20 | 0.5600 / 15/20 | 0.6400 / 17/20 | 0.6283 / 51/60 |
| E5_OSRT_identity | 0.0750 / 2/20 | 0.0800 / 1/20 | 0.0400 / 0/20 | 0.0650 / 3/60 |
| E6_OSRT_uniform_coverage | 0.1350 / 2/20 | 0.1550 / 2/20 | 0.0500 / 0/20 | 0.1133 / 4/60 |
| E7_OSRT_full_frame_gradient | 0.2250 / 5/20 | 0.2050 / 3/20 | 0.1800 / 3/20 | 0.2033 / 11/60 |
| E11_OSRT_half_step | 0.6900 / 19/20 | 0.6650 / 17/20 | 0.6700 / 17/20 | 0.6750 / 53/60 |
| E12_OSRT_target_calibrated_text | 0.6950 / 18/20 | 0.7250 / 19/20 | 0.7400 / 20/20 | 0.7200 / 57/60 |
| E12C_OSRT_image_attraction_control | 0.7000 / 19/20 | 0.6750 / 17/20 | 0.7150 / 20/20 | 0.6967 / 56/60 |
| E13_OSRT_half_step_600 | 0.7200 / 20/20 | 0.7200 / 19/20 | 0.6800 / 17/20 | 0.7067 / 56/60 |
| E14_OSRT_unit_step_600 | 0.7650 / 19/20 | 0.7400 / 19/20 | 0.7400 / 20/20 | 0.7483 / 58/60 |
| E15_OSRT_five_large_crops | 0.7150 / 18/20 | 0.7350 / 19/20 | 0.7150 / 18/20 | 0.7217 / 55/60 |
| E16_OSRT_feasible_pixels | 0.7400 / 19/20 | 0.7700 / 18/20 | 0.7200 / 19/20 | 0.7433 / 56/60 |
| E18_OSRT_mild_photos | 0.7350 / 20/20 | 0.6850 / 18/20 | 0.6950 / 19/20 | 0.7050 / 57/60 |

Exp2 historical baseline captions differ from fixed cache; its original baseline pooled mean0.7267. Treat the cross-run comparison as descriptive. Exp4/5/6 have archived summaries rather than complete paired raw captions. Exp7 removed ADV crop contrary to the intended design and is invalid as an ROI/full-update ablation. Two-pair pilots E4R/E8/E12D are excluded from this main ranking. Exp9/10 were gated out; Exp17 is audit-only. Older F_fixed/FGv2 runs are not pooled because protocol/bank/reference matching is not established.

Sources: cross_experiment_eda_20261202/experiment_summary.csv; exp12_14_20261203/final_results_check.json; exp15_18_20261203/final_results_check.json. No new model execution.
