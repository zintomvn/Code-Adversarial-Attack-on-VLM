# E7 and E41: final results

> Requirement correction: the executed E7 removed the adversarial crop from the loss/gradient view. The user did not request this removal. These E7 scores describe that incorrectly specified configuration and must not be used to conclude that distributing crop-derived updates across the full image is ineffective. E41 retained the adversarial crop. See [implementation audit](IMPLEMENTATION_AUDIT_vi.md). Frozen raw artifacts and scores are preserved unchanged.

**Requirement correction:** the executed E7 removed the adversarial crop, contrary to the user's requirement to retain it. Its results describe `E7_OSRT_full_frame_gradient` as actually implemented; they are not a valid evaluation of the user's intended method. Original code and result archives remain unchanged. See [implementation audit](IMPLEMENTATION_AUDIT_vi.md).

Research objective: improve targeted caption similarity and ASR over frozen E1 and Baseline OSRT + Local OT on the same 20 FOA source–target pairs.

Checked: 2026-12-02 18:05:47 UTC+7. Pipeline completed at 17:21:54 UTC+7. Both arms completed 20/20 attacks with 300 steps per pair, passed verification, and completed captions and judging for Qwen3-VL, InternVL and GPT-5. All 40 pair checkpoints were restored and checked; no persistence errors were recorded.

| Method | Qwen3-VL AvgSim / ASR ≥0.5 | InternVL AvgSim / ASR ≥0.5 | GPT-5 AvgSim / ASR ≥0.5 | Pooled AvgSim | Pooled ASR ≥0.5 |
|---|---:|---:|---:|---:|---:|
| Baseline OSRT + Local OT | 0.725 / 90% | 0.715 / 90% | 0.750 / 100% | 0.7300 | 93.33% (56/60) |
| E1: OSRT without Local OT | 0.705 / 95% | 0.755 / 100% | 0.755 / 100% | 0.7383 | 98.33% (59/60) |
| E7: full-frame gradient | 0.225 / 25% | 0.205 / 15% | 0.180 / 15% | 0.2033 | 18.33% (11/60) |
| E41: crop + multi-resolution | 0.685 / 95% | 0.560 / 75% | 0.640 / 85% | 0.6283 | 85.00% (51/60) |

Each model has n=20; pooled results have 60 model–pair scores. AvgSim is the gpt-4o-mini judge's semantic similarity between the evaluated-image caption and the same VLM's clean-target caption. It is not surrogate CLIP cosine.

E41 performs much better than E7, but both remain below the frozen baseline and E1 overall. Pooled AvgSim differences relative to baseline are −0.5267 for E7 and −0.1017 for E41; relative to E1 they are −0.5350 and −0.1100. E41's Qwen ASR exceeds baseline by 5 percentage points while its Qwen AvgSim remains lower.

The 120 new score rows use exactly the same clean-target caption strings as the fixed E1 reference cache. Historical baseline captions and score objects were imported unchanged and checked against the fixed cache. E1 was reused; it was not rerun.

## Download and raw records

- [Complete results ZIP](C:/Users/Mario/Documents/ResearchReports/osrt_exp7_exp41_20261202/osrt_exp7_exp41_n20_results.zip)
- [Final raw result check](C:/Users/Mario/Documents/ResearchReports/osrt_exp7_exp41_20261202/final_results_check.json)
- [Matched E1 comparisons](C:/Users/Mario/Documents/ResearchReports/osrt_exp7_exp41_20261202/e1_matched_comparison.json)
- [Local archive verification](C:/Users/Mario/Documents/ResearchReports/osrt_exp7_exp41_20261202/local_archive_verification.json)
- Extracted raw files: C:/Users/Mario/Documents/ResearchReports/osrt_exp7_exp41_20261202/raw_results

The ZIP contains all 40 complete trajectories (12,000 rows), adversarial and clean images, receipts, protocols, raw captions and scores, verification reports, code and orchestration records. It contains no model weights. Download is also available through the notebook's “Download all E7 and E41 results” button.

ZIP: 30,730,977 bytes; 369 manifested members. CRC and every member SHA256 passed local verification.

SHA256: `981793f19e8bf504cf6f1d30522cf5212310660f57e3719a20f562304fedb40c`

