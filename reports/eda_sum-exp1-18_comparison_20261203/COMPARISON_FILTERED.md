# Filtered experiment comparison

Excluded by request: Exp13/14. Also omitted historical failed/problematic Exp4/5/6 and invalid-geometry Exp7; omission is not proof that every low score was a software bug. Exp4.1 is a separate corrected run. Two-pair pilots remain excluded.

Cells: AvgSim / ASR percentage at judge score >=0.5. Each VLM n20; pooled n60.

| Method | Qwen3-VL | InternVL | GPT-5 | Pooled AvgSim | Pooled ASR |
|---|---:|---:|---:|---:|---:|
| Baseline OSRT + Local OT | 0.725 / 90% | 0.715 / 90% | 0.750 / 100% | 0.7300 | 56/60 (93.33%) |
| Exp1 - no Local OT | 0.705 / 95% | 0.755 / 100% | 0.755 / 100% | 0.7383 | 59/60 (98.33%) |
| Exp2 - visual anchor | 0.725 / 95% | 0.710 / 100% | 0.700 / 90% | 0.7117 | 57/60 (95.00%) |
| Exp3 - text centroid | 0.650 / 85% | 0.665 / 90% | 0.730 / 95% | 0.6817 | 54/60 (90.00%) |
| Exp4.1 - crop + multi-resolution | 0.685 / 95% | 0.560 / 75% | 0.640 / 85% | 0.6283 | 51/60 (85.00%) |
| Exp11 - alpha0.5 x300 | 0.690 / 95% | 0.665 / 85% | 0.670 / 85% | 0.6750 | 53/60 (88.33%) |
| Exp12 - calibrated text | 0.695 / 90% | 0.725 / 95% | 0.740 / 100% | 0.7200 | 57/60 (95.00%) |
| Exp12C - image attraction | 0.700 / 95% | 0.675 / 85% | 0.715 / 100% | 0.6967 | 56/60 (93.33%) |
| Exp15 - five large crops | 0.715 / 90% | 0.735 / 95% | 0.715 / 90% | 0.7217 | 55/60 (91.67%) |
| Exp16 - feasible pixels | 0.740 / 95% | 0.770 / 90% | 0.720 / 95% | 0.7433 | 56/60 (93.33%) |
| Exp18 - mild photos | 0.735 / 100% | 0.685 / 90% | 0.695 / 95% | 0.7050 | 57/60 (95.00%) |

Exp2 has a different historical baseline caption cache; cross-run ranking is descriptive. Similarity is caption judge score, not CLIP cosine. Original comprehensive table and source metrics are preserved.
