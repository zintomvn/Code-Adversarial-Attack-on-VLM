> **Correction (main agent, 16/12/2026).** This file says that no ERT-vs-FOA comparison exists and that pairs 100-199 have no VLM results. Both statements are wrong. `outputs/exp31_eval_run/judge/*.jsonl` holds 5,600 scores: 7 methods (Ours-ERT, M-Attack-v2, MPC-Attack, FOA-Attack, M-Attack, X-Transfer-Paired, AttackVLM) x 200 FOA pairs (0-199) x 4 VLMs, one judge session, shared references. Recomputed with `../scripts/baselines_200.py`; see section 2 of `../REPORT_vi.md`.

# Experiment lineage (ERT and ancestors) and evaluation integrity (Exp27, Exp28, Exp31)

Part 1 = lineage table, not-like-for-like list, README claim audit (Haiku reader, spot-checked by me). Part 2 = evaluation-integrity audit with recomputation from saved per-pair files (Haiku auditor, key numbers re-run by me). The two parts overlap in places; where they disagree, section "0. Reconciliation" below states which one I trust and why.

## 0. Reconciliation and what I verified myself

Re-run by me from saved files (read-only):
- Exp28: from the 800 rows in `outputs/exp28_head2head_20261212/ert_mpc_quantized_audit/run/judge/*.jsonl` I recomputed ERT AvgSim 0.68125 (356/400 at >=0.5) and MPC 0.59000 (307/400), paired mean difference 0.09125, pair-cluster bootstrap (10,000 draws, numpy `default_rng(0)`, 100 pairs) CI [0.06599, 0.11700]. All equal `reports/exp28_head2head_20261212/RESULTS_vi.md:9-14`.
- Exp27 vs Exp28 ERT images on pairs 20-59: adversarial `adv_sha256` identical in 0/40 receipts (`outputs/exp27_ert_transfer_20261212/final_summary/receipts/E27C_10V_ERT/*.json` vs `outputs/exp28_head2head_20261212/ert_mpc_quantized_audit/receipts/ERT/*.json`), although `attack.py`, `transport.py`, `core.py`, `models.py`, `surrogates26.py`, `vendor/*` are byte-identical (cmp) and the entity/edge lists are identical for 20-59 (auditor check). Cause of the divergence is not established (GPU non-determinism amplified by 300 sign steps, library version, hardware, or an unlogged change are all candidates; nothing local discriminates).
- Spot-read: `reports/exp27_ert_transfer_20261212/RESULTS_vi.md:3-57`, `reports/exp28_head2head_20261212/RESULTS_vi.md:1-45` and `DESIGN_vi.md:20-69`, `reports/exp12_14_20261203/RESULTS.md:9-35`, `reports/mpc200_comparison_20261206/MPC_RESULTS_vi.md:1-16`, `reports/README.md:1-40`, `reports/exp31_ert200_tune100_20261214/PLAN_vi.md:28-48`, `EXECUTION_STATUS_vi.md:1-14`, `RHO_VLM_EVAL.md:1-12`, `reports/exp29_ert_scale_ablation_20261213/STUDY_PLAN.json` (`status: design_only_not_launched`), MPC official generator lines 113-117, 122-123, 128, 196-199, 249-259. All numbers quoted from these files in Part 1 and Part 2 matched.

Corrections to Part 1 (Haiku B file):
- Part 1 "NOT like-for-like" items 5 and 6 (three different MPC numbers, MPC VLM panel "contradiction") concern the historical MPC200 and mpc_exp27 comparisons. Exp28's own MPC row is a fresh scoring: DESIGN_vi.md:28 says caption and judge for the methods run in one MoLab session and "Khong dung lai diem MPC cu" (old MPC scores not reused); DESIGN_vi.md:40 repeats that only the images were reused; the 800 judge rows contain both methods for the same 4 VLMs, same references, same rubric SHA. So inside Exp28 the ERT-vs-MPC judging is like-for-like. What is not like-for-like inside Exp28: surrogates (ERT 3 CLIP; MPC 5 incl. InternVL3-1B and DINOv2; DESIGN_vi.md:30, 65), MPC attack images generated earlier by the official code in process lanes (each lane calls `set_seed(2023)` once, so not bit-identical to a sequential run), MPC's captioner for its own text term is InternVL3-1B (the "independent LLaVA bank" statement holds for ERT only), MPC uses random init + momentum 0.9 + a single crop per step while ERT uses zero init + sign + 10 views, and ERT is the method tuned on the same pair pool (0-19 selection, 20-59 validation).
- Part 1 item 9 / "RHO_VLM_EVAL source NOT FOUND" is resolved by Part 2: the numbers come from `outputs/exp31_rho_eval/judge/*.jsonl` (1,200 rows, pairs 0-99); the "Ours-ERT" row is the Exp31 baseline run, not the Exp28 ERT run (0/100 PNG hash matches, 19/400 identical captions, different protocol fingerprint, GPT-5.4 reference captions differ in 94/100 pairs); no receipts exist for the rho_low/rho_high images and no status document records the run.
- Pair-pool contamination (Part 2 section 3, confirmed against `PLAN_vi.md:28-31`): Exp31 PLAN states tuning uses exactly pairs 0-99, "the dev set already observed in Exp26-28 and containing the 8 Exp30 pairs 20-27". The Exp28 DESIGN (`DESIGN_vi.md:24`) called 60-99 "never used"; after Exp31 no pair in 0-99 is unseen by the tuning process. The Exp31 held-out set is 100-199 and has no VLM or judge results.

Cross-check of ERT vs the published baseline: there is no ERT-vs-FOA (or ERT-vs-IAU-FOA/M-Attack) comparison anywhere in the repo on a shared pair set and panel. ERT is compared with MPC (Exp28, 100 pairs, 4 VLMs) and with its own arms A/B (Exp27, 40 pairs, 2 VLMs). The only FOA-baseline row is the historical "OSRT + Local OT" 0.7300 on FOA 0-19 with a different panel (Qwen3-VL, InternVL3, GPT-5) and the singleton LLaVA bank.

---

# Part 1 (Haiku B file)

# B lineage: ERT (entity-relation transport) and its ancestors

Repo root: `d:/University/Research/Graduation thesis/Experiments/Code-Adversarial-Attack-on-VLM`. Read-only pass. No attacks, model loads or API calls. Citations are `file:line` into the repo. Where a file is a `reports/...` path it is relative to the repo root. Abbreviations: `R` = `RESULTS_vi.md` (or `RESULTS.md` where stated), `D` = `DESIGN_vi.md`, `P` = `PLAN_vi.md`.

Standard abbreviations: AvgSim = mean judge score (gpt-4o-mini) of the attacked-image caption vs. the same VLM's clean-target caption. ASR = share of scores >= 0.5 unless noted. "NOT FOUND" = not located in the cited files.

---

## 1. Lineage table

Ancestor chain as the user framed it: Exp1 -> Exp12-14 -> Exp15/16/18 (Exp16 = projected support) -> Exp22 -> Exp26 (CERT, where ERT first appears as arm C) -> Exp27 -> Exp28 -> Exp29/30/31. Side experiments (Exp3, Exp7/E41, E8/E11, Exp19) are listed where they touch the lineage.

Common setup for the FOA-0-19 family (Exp1 through Exp22, plus Exp3/7/8/11): VLM panel Qwen3-VL, InternVL3, GPT-5. Judge gpt-4o-mini. Reference = each VLM's own clean-target caption (cache). Caption bank = one historical independent LLaVA caption per image ("singleton"). Surrogates = three pinned CLIP models.

| Exp | Adds (+) / removes (-) vs previous | Surrogates | Pairs (ID, n) | Caption bank | Judge | VLM panel | Metrics (pooled unless stated) | Source (file:line) |
|---|---|---|---|---|---|---|---|---|
| **Baseline "OSRT + Local OT"** (released S2PA_OSRT10, the FOA-style reference) | Local OT present | 3 CLIP | FOA 0000-0019, n=20 (60 scores) | singleton LLaVA dev100 bank | gpt-4o-mini | Qwen3-VL, InternVL3, GPT-5 | AvgSim **0.7300**, ASR>=0.5 **56/60** | `reports/exp12_14_20261203/RESULTS.md:11`; per VLM: `:22` (GPT-5 0.750/20, InternVL 0.715/18, Qwen 0.725/18); also `reports/exp15_18_20261203/RESULTS.md:7` |
| **Exp1** E1_OSRT_no_OT | -Local OT (removes OT from the released baseline) | 3 CLIP (E1 base; `src/exp/exp12_calibrated_alignment/README.md:5`) | FOA 0000-0019, n=20 | singleton LLaVA: `src/exp/exp1_osrt_no_ot/README.md:5`, bank path `:15` | gpt-4o-mini (`src/exp/exp1_osrt_no_ot/README.md:20`) | same 3 VLMs | AvgSim **0.7383**, ASR **59/60**. Per VLM: Qwen 0.705/19, InternVL 0.755/20, GPT-5 0.755/20 (`:23`) | `reports/exp12_14_20261203/RESULTS.md:12`, `:23`; `reports/exp7_exp41_20261202/RESULTS.md:14`; `reports/exp8_onward_20261202/RESULTS.md:16` |
| **Exp3** E3_OSRT_text_centroid (T loss on top of G+O) | +text-centroid loss T | 3 CLIP (T = mean over three surrogates; `reports/exp3_deep_analysis_20261202/REPORT_vi.md:15`) | FOA 20 pairs, n=20 | 5-caption centroid from LLaVA bank | gpt-4o-mini (`REPORT_vi.md:53`) | GPT-5 0.730, InternVL 0.665, Qwen 0.650 (`:53`) | pooled AvgSim **0.68167**, ASR>=0.5 **90%**; below baseline (`:53`). Pearson(1-D300, score) = -0.02067 (`:57`) | `reports/exp3_deep_analysis_20261202/REPORT_vi.md:53,57` |
| **Exp7** E7 full-frame gradient | crop removed (see caveat) | 3 CLIP | FOA 20, n=20 | singleton LLaVA | gpt-4o-mini | 3 VLMs | AvgSim **0.2033**, ASR **11/60** | `reports/exp7_exp41_20261202/RESULTS.md:15`. **Invalid** as a test of the intended method: the executed E7 removed the adversarial crop (`:3`, `:5`) |
| **Exp7/E41** crop + multi-res | +multi-resolution, crop kept | 3 CLIP | FOA 20, n=20 | singleton LLaVA | gpt-4o-mini | 3 VLMs | AvgSim **0.6283**, ASR **51/60** | `reports/exp7_exp41_20261202/RESULTS.md:16` |
| **Exp8 pilot** (E8, gradient-conflict gate) | pilot only | 3 CLIP | FOA 0000, 0001 (n=2) | singleton LLaVA | gpt-4o-mini | 3 VLMs | pilot AvgSim 0.6333, 6/6 (`reports/exp8_onward_20261202/RESULTS.md:23-24`). Gate **FAIL**: 5/600 steps had directional harm (0.83%, gate 5%) | `reports/exp8_onward_20261202/PILOT_CONCLUSION_vi.md:3,5,7` |
| **Exp11 / E11** (Exp1 with alpha=0.5) | -step size (alpha 1 -> 0.5), 300 steps | 3 CLIP | FOA 20, n=20 | singleton LLaVA | gpt-4o-mini | 3 VLMs | AvgSim **0.675**, ASR **53/60** | `reports/exp8_onward_20261202/RESULTS.md:12,18`; caveat that alpha 0.5 is not the same total path length (`:20`) |
| **Exp12** calibrated text attraction (hinge on text term), alpha=1 x 300 | +calibrated text hinge in G (O unchanged) | 3 CLIP (`src/exp/exp12_calibrated_alignment/README.md:5`) | FOA 0-19, n=20 | singleton LLaVA (`:5`) | gpt-4o-mini (`reports/exp12_14_20261203/RESULTS.md:5`) | Qwen3-VL, InternVL3, GPT-5 | AvgSim **0.7200**, ASR **57/60**. Below baseline and Exp1 (`:31`) | `reports/exp12_14_20261203/RESULTS.md:13` |
| **Exp12C** image-only control | image term only in G | same | FOA 0-19 | same | same | same | AvgSim **0.6967**, ASR **56/60** | `reports/exp12_14_20261203/RESULTS.md:14` |
| **Exp13** E1 loss, alpha=0.5 x 600 | +horizon 600 (alpha halved) | same | FOA 0-19 | same | same | same | AvgSim **0.7067**, ASR **56/60** | `reports/exp12_14_20261203/RESULTS.md:15` |
| **Exp14** E1 loss, alpha=1 x 600 | +horizon 600 (compute differs from Exp1's 300 steps) | same | FOA 0-19 | same | same | same | AvgSim **0.7483**, ASR **58/60**. +0.0183 vs baseline, +0.0100 vs Exp1. Compute not matched (600 vs 300) | `reports/exp12_14_20261203/RESULTS.md:16,29` |
| **Exp15** five large crops | +5 large crop positions (no full frame) | 3 CLIP (`src/exp/exp15_18_support_optimization/README.md:3`) | FOA 0-19 | singleton LLaVA | gpt-4o-mini | 3 VLMs | AvgSim **0.7217**, ASR **55/60** | `reports/exp15_18_20261203/RESULTS.md:8` |
| **Exp16** feasible pixels (projected support) | **Ancestor of ERT**: projects delta onto epsilon-16 AND valid-pixel intersection; only the projection changes vs Exp1 | 3 CLIP | FOA 0-19 | singleton LLaVA | gpt-4o-mini | 3 VLMs | AvgSim **0.7433**, ASR **56/60**. Per VLM: Qwen 0.740/19, InternVL 0.770/18, GPT-5 0.720/19 (`:18`). Bootstrap CI contains 0 for all three arms; no numbers given (`:21`) | `reports/exp15_18_20261203/RESULTS.md:9,18,21`; definition `src/exp/exp15_18_support_optimization/README.md:6` |
| **Exp18** mild photometric | photometric scales changed only | same | FOA 0-19 | same | same | same | AvgSim **0.7050**, ASR **57/60** | `reports/exp15_18_20261203/RESULTS.md:10` |
| **Exp19** step size / momentum on Exp16 | +step alpha / momentum (proxy only) | 3 CLIP (`reports/exp19_step_momentum_20261211/RESULTS_vi.md:5`) | FOA 0,1,10,11,12,18 (n=5, hard cases) | independent LLaVA (`:5`) | none (not measured) | none | D (surrogate) only: a1/m0 **0.192870** (control), a2/m0 0.198768 (UNCLEAR), a1/m0.9 0.208451 and a2/m0.9 0.217484 (REJECT). No AvgSim or ASR measured (`RESULTS_vi.md:14-16`, `:52`; `reports/README.md:30`) | `reports/exp19_step_momentum_20261211/RESULTS_vi.md:13-16,52` |
| **Exp22** A2 local image alignment | +squared-Euclidean patch loss (local Euclidean, lambda=1). Centered-profile C was diagnostic only, not run | 3 CLIP (inherited from Exp1; `reports/exp22_slcg_20261204/README.md:12`) | FOA 0-19, n=20 | singleton LLaVA (inherited) | gpt-4o-mini (`reports/exp22_slcg_20261204/RESULTS.md:3`) | Qwen3-VL, InternVL3, GPT-5 | AvgSim **0.7167**, ASR **55/60** (Qwen 0.7350/19, InternVL 0.6900/17, GPT-5 0.7250/19; `:11-13`). Below baseline 0.7300/56 and Exp1 0.7383/59 (`:14`, `:16`) | `reports/exp22_slcg_20261204/RESULTS.md:11-16,26-28` |
| **Exp26** CERT (arms A=10V, B=10V+OT, C=10V+ERT, D=10V+CERT) | **+ERT first appears as arm C** (10 spatial views, entity-relation transport, relation cost). CERT = D adds conflict cost | 3 CLIP (`reports/exp26_cert_20261212/RESULTS_vi.md:21`) | FOA 0-19, n=20 | none (no captions) | none | none | **Surrogate-only**: D final ref Exp16 0.1873 (`:15`); A 0.1741 (`:16`); B 0.1702 (`:17`); **C (ERT) 0.1698, entity recovery 0.827, relation recovery 0.787** (`:18`); D (CERT) 0.1720, entity 0.805, relation 0.761 (`:19`). H1 PASS (`:27`), H2 UNCLEAR (`:28`), H3 PASS (`:29`). No held-out (`:39`). Raw artifacts not recovered (`:5`) | `reports/exp26_cert_20261212/RESULTS_vi.md:5,15-19,27-29,39` |
| **Exp27** ERT transfer (arms A=10V, B=10V+OT k-means, C=10V+ERT) | +ERT transfer test on new pairs; held-out encoders added | optimize: 3 CLIP B/16, B/32, LAION g/14 (`reports/exp27_ert_transfer_20261212/DESIGN_vi.md:14`). Held-out (measure only): CLIP-L/14-336, SigLIP2-base-224, SigLIP-SO400M-384 (`DESIGN_vi.md:14`) | FOA 20-59, **n=40** (80 scores) (`reports/exp27_ert_transfer_20261212/RESULTS_vi.md:9`) | independent LLaVA bank (`RESULTS_vi.md:34`, no count given) | gpt-4o-mini, temperature 0 (`RESULTS_vi.md:36`) | **Qwen3-VL, InternVL3 only** (no GPT-5; `RESULTS_vi.md:36`) | Held-out M: A **0.3320**, B 0.3379, C **0.3401** (`:13-15`). H4 (C-A on M) +0.0080889, CI95 [+0.0023652; +0.0137666], 31/40 wins PASS (`:21`). H5 (C-B) +0.0021562, CI [-0.0036803; +0.0082657], 18/40 UNCLEAR (`:22`). H6 33/40 PASS (`:23`). **H7 AvgSim C-A +0.02125, CI [-0.00375; +0.04625] UNCLEAR** (`:24`). AvgSim pooled over 2 VLMs: A **0.73250**, B **0.75000**, C **0.75375** (`:40-42`); ASR: 79/80, 79/80, 80/80 (`:40-42`). Per VLM AvgSim: Qwen A 0.7325, B 0.7525, C 0.7675; InternVL A 0.7325, B 0.7475, C 0.7400 (`:48-53`) | `reports/exp27_ert_transfer_20261212/RESULTS_vi.md:9-24,34-42,48-53,67` |
| **Exp28** head-to-head ERT vs MPC (PRAF removed per user) | ERT re-run is a separate arm (same method, new pairs 0-99). MPC images reused from h57_mpc200_pack, not re-attacked | ERT: 3 CLIP. **MPC: 5 surrogates** (CLIP B/16, B/32, LAION G/14, DINOv2, InternVL3-1B) (`reports/exp28_head2head_20261212/DESIGN_vi.md:30`; also `reports/exp30_ert_tuning_20261213/ANALYSIS_vi.md:19`). MPC images: `DESIGN_vi.md:34,38` | **FOA 0-99, n=100** (800 scores, 1,200 captions) (`reports/exp28_head2head_20261212/RESULTS_vi.md:39`) | independent LLaVA bank (`RESULTS_vi.md:5`, count not given) | gpt-4o-mini (`RESULTS_vi.md:39`) | **Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B, GPT-5.4** (`RESULTS_vi.md:20-23`) | Pooled AvgSim **ERT 0.68125 / MPC 0.59000**; ASR>=0.5 **356/400 vs 307/400**; ASR>=0.7 273/400 vs 199/400 (`RESULTS_vi.md:9-12`). H8 dAvgSim **+0.09125**, CI95 [+0.06599; +0.11700] (`:14`). Per VLM ERT/MPC AvgSim: Qwen 0.7200/0.6720, InternVL 0.7340/0.7220, Gemma 0.6670/0.5490, GPT-5.4 0.6040/0.4170 (`:20-23`). Subsets dAvgSim: 0-19 +0.07375; 20-59 +0.091875; 60-99 +0.099375 (`:31-33`) | `reports/exp28_head2head_20261212/RESULTS_vi.md:9-23,31-33,39` |
| **Exp29** ERT 1000 pairs + 9 ablations (A1-A9) | design only | - | planned cohort 100/200/500/1000 (`reports/exp29_ert_scale_ablation_20261213/DESIGN_vi.md:1,3`) | - | - | Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B, GPT-5.4 (planned) | **NOT RUN** (`reports/exp29_ert_scale_ablation_20261213/README.md:3`; `DESIGN_vi.md:3`). No results exist | `reports/exp29_ert_scale_ablation_20261213/DESIGN_vi.md:42-50` lists the ablation matrix |
| **Exp30** ERT parameter sensitivity (OFAT, 11 configs) | 5 parameters x 2 levels, 50 steps, gradient/loss/feature only | 3 CLIP (`reports/exp31_ert200_tune100_20261214/PLAN_vi.md:46`) | FOA 20-27, n=8, 88 endpoints, 50 steps (`reports/exp30_ert_tuning_20261213/README.md:3,22,24`) | - | - | - | **Surrogate D only.** lambda_low dD = -0.00209830, 4/0/4 wins (`reports/exp31_ert200_tune100_20261214/PLAN_vi.md:11-13`). Bootstrap CI for lambda_low [-0.00442361; -0.00012473] (`PLAN_vi.md:25`). No AvgSim or ASR (`PLAN_vi.md:27`) | `reports/exp30_ert_tuning_20261213/README.md:22,24`; `ANALYSIS_vi.md:11-15` (ERT-OT and 10V CIs) |
| **Exp31** ERT200 (pairs 0-199) + tuning100 (pairs 0-99, 10 OFAT variants) | ERT reproduction at 300 steps on 200 pairs; tuning on 100 pairs | 3 CLIP | ERT200 pairs 0-199 (in progress); tuning 0-99 not started | independent LLaVA bank (source + target captions) for 0-99 from Exp28; bank 100-199 to be built (`PLAN_vi.md:40`; not verified as singleton) | gpt-4o-mini (planned, `PLAN_vi.md:93`) | planned: Qwen3-VL, InternVL3, Gemma-4-E4B, GPT-5.4 | **Status**: 18 pairs complete at 16:05 UTC 14/12 (`EXECUTION_STATUS_vi.md:11`); 19 checkpoints saved (`:29`). **No ERT200 AvgSim/ASR yet**. The `RHO_VLM_EVAL.md` file (untracked in git) reports an exploratory 100-pair rho table with AvgSim figures, see Section 3 | `reports/exp31_ert200_tune100_20261214/EXECUTION_STATUS_vi.md:7-13,29`; `PLAN_vi.md:27,93` |
| **MPC200** (MPC cohort, not FOA) | context: MPC baseline on its own 200-pair cohort | MPC: 5 surrogates (assumed as in Exp28; not re-verified) | MPC cohort 200 pairs (`reports/mpc200_comparison_20261206/PROTOCOL_vi.md:15`) | cohort/llava_bank (not verified) | gpt-4o-mini (`MPC_RESULTS_vi.md:3`) | Qwen3-VL 0.652/169, InternVL3 0.684/186, GPT-5 0.680/181 | AvgSim pooled **0.672**, ASR>=0.5 **536/600** (`reports/mpc200_comparison_20261206/MPC_RESULTS_vi.md:7-12`). **Raw score/caption/reference not recovered** (`:5`); numbers come from an earlier session summary | `reports/mpc200_comparison_20261206/MPC_RESULTS_vi.md:5,7-12,15-16` |
| **mpc_exp27 comparison** (MPC vs Exp27 arms, FOA 20-59, Qwen only) | MPC scores from the old MPC200 run, compared to Exp27 arms | MPC: not stated here | FOA 20-59 (n=40) | differs (0/40 identical references, `reports/mpc_exp27_comparison_20261212/RESULTS_vi.md:38-39`) | gpt-4o-mini | Qwen3-VL only (`:22`) | MPC 0.6825 (38/40); A 0.7325 (39/40); B 0.7525 (39/40); **C (ERT) 0.7675 (40/40)** (`:26-29`). C-MPC dAvgSim +0.0850, CI95 [+0.0325; +0.1400] (`:33-35`) | `reports/mpc_exp27_comparison_20261212/RESULTS_vi.md:22-39` |
| **mpc n100** (Local OT, Exp1, Exp16 on MPC cohort pairs 0000-0099) | Exp1 and Exp16 re-run on the MPC cohort | 3 CLIP (B/16, B/32, LAION g/14; `reports/20261210_mpc_exp1-16_n100/mpc_exp1_exp16_n100(v3).md:74`) | MPC cohort pair IDs 0000-0099 (`mpc_exp1_exp16_n100(v3).md:70`); not verified as FOA IDs | `cohort/llava_bank.json`, one LLaVA-1.5-7B caption per image (`mpc_exp1_exp16_n100_20261210.md:582`) | GPT-4o-mini (`mpc_exp1_exp16_n100_20261210.md:65`) | qwen3_vl, internvl, gpt5 (`:64`) | mean judge: Local OT **0.6637** (ASR>=0.5 89.00%), Exp1 **0.6443** (86.67%), Exp16 **0.6577** (89.33%) (`mpc_exp1_exp16_n100_20261210.md:18-19,196-199`). Exp1-LocalOT CI [-0.0387, -0.0003] (`:213-216`). Exp16-LocalOT CI [-0.0233, 0.0117] | `reports/20261210_mpc_exp1-16_n100/mpc_exp1_exp16_n100_20261210.md:18-19,196-216`; v3 provenance `mpc_exp1_exp16_n100(v3).md:85-96` |

Notes on the table:
- Exp7 and Exp11 and Exp8 are side branches of the Exp1 family and are not ERT ancestors. They are listed because they change the same baseline.
- Exp3 is a T-loss branch on Exp1 (not on the ERT path). It is included because it also comes from the same FOA 20 pairs.
- Exp16 is the only ancestor in Exp15/16/18 whose change (projection) is kept in the ERT lineage. Exp15/18 are dead ends.

---

## 2. NOT like-for-like list

Each item is a place where two numbers that a reader may compare differ in at least one of: caption bank, judge, VLM panel, surrogates, pair IDs or n, threshold.

1. **Exp27 vs Exp28 (ERT numbers).** Pairs: FOA 20-59 (n=40) vs FOA 0-99 (n=100). VLM panel: Qwen3-VL + InternVL3 (2 VLMs) vs Qwen3-VL + InternVL3 + Gemma-4-E4B + GPT-5.4 (4 VLMs). Same ERT method, different ERT runs. ERT Qwen AvgSim: 0.7675 (Exp27, `reports/exp27_ert_transfer_20261212/RESULTS_vi.md:50`) vs 0.7200 (Exp28, `reports/exp28_head2head_20261212/RESULTS_vi.md:20`).
2. **Two ERT runs on pairs 20-59 are not the same images.** Exp30 analysis (`reports/exp30_ert_tuning_20261213/ANALYSIS_vi.md:32`): PNG hash matches 0/80, candidate captions match 6/80, scores match 48/80, while references match 80/80. The authors say not to pool them. Do not treat Exp27 and Exp28 ERT on 20-59 as the same sample.
3. **Exp28 ERT vs MPC: surrogates.** ERT = 3 CLIP. MPC = 5 surrogates including DINOv2 and InternVL3-1B (`reports/exp28_head2head_20261212/DESIGN_vi.md:30,65`). The authors say the two are not balanced. Exp28 gives no separate ablation for the method (`reports/exp30_ert_tuning_20261213/ANALYSIS_vi.md:19`).
4. **Exp28 ERT vs MPC: images and code.** MPC images are from `h57_mpc200_pack`, generated by MPCAttack code at commit `7b195a5b` (`DESIGN_vi.md:34,38`), not by this pipeline. Compute, step count and code differ.
5. **Exp28 MPC (0.5900) vs MPC200 (0.672) vs mpc_exp27 MPC (0.6825).** Three different MPC numbers. Different pair sets (FOA 0-99 vs MPC cohort 200 vs FOA 20-59), different VLM panels (Exp28 = 4 VLMs incl. Gemma-4-E4B and GPT-5.4; MPC200 = Qwen, InternVL3, GPT-5; mpc_exp27 = Qwen only), and different reference captions (`reports/mpc_exp27_comparison_20261212/RESULTS_vi.md:38-39`: 0/40 identical). Also the VLM panel of MPC is stated inconsistently (see item 6).
6. **MPC VLM panel contradiction.** `reports/mpc_exp27_comparison_20261212/RESULTS_vi.md:22` says "MPC has Gemma, Exp27 has InternVL", while `reports/mpc200_comparison_20261206/MPC_RESULTS_vi.md:9-11` says MPC200 used Qwen3-VL, InternVL3 and GPT-5, and Exp28 says MPC was scored on Gemma-4-E4B and GPT-5.4 (`reports/exp28_head2head_20261212/RESULTS_vi.md:22-23`). Which VLMs MPC was scored on cannot be settled from these files.
7. **mpc n100 (Local OT / Exp1 / Exp16) vs FOA-20 Exp1 / Exp16 / baseline.** The n100 means (0.6443-0.6637) use pair IDs from the MPC cohort (`cohort/manifest.json`, `mpc_exp1_exp16_n100(v3).md:70`), with a single LLaVA-1.5-7B caption per image (`mpc_exp1_exp16_n100_20261210.md:582`). FOA-20 uses the singleton LLaVA dev100 bank (`src/exp/exp1_osrt_no_ot/README.md:5`) and FOA pairs 0-19. The FOA-20 Exp1 is 0.7383 (`reports/exp12_14_20261203/RESULTS.md:12`) and the n100 Exp1 is 0.6443. Also the n100 pair IDs are not confirmed to match FOA IDs.
8. **n100 evaluation status.** Provisional: `RUN_MANIFEST.json` says `planned_not_executed` (`mpc_exp1_exp16_n100_20261210.md:87-88`); evaluation summaries still `running` (`:92-94`); GPT-5 references differ across arms: Local OT vs Exp1 91/100 match, Local OT vs Exp16 95/100, Exp1 vs Exp16 92/100 (`:106-108`). Paired-comparison tables in the artifact are empty (`:221`). The report itself says no significance claim is supported (`:220`).
9. **Exp31 rho table vs Exp28 ERT on the same 100 pairs (this is the largest unreconciled mismatch).** `reports/exp31_ert200_tune100_20261214/RHO_VLM_EVAL.md:7-10` gives ERT: Qwen 0.7270, InternVL 0.7270, Gemma 0.6780, GPT-5.4 0.6040. Exp28 gives Qwen 0.7200, InternVL 0.7340, Gemma 0.6670, GPT-5.4 0.6040 (`RESULTS_vi.md:20-23`). ASR>=0.5: Exp31 gives InternVL 0.96, Gemma 0.89, GPT-5.4 0.80. Exp28 gives 97/100, 87/100, 76/100 (`RESULTS_vi.md:20-23`). Pooled AvgSim: 0.6840 (`RHO_VLM_EVAL.md:24`) vs 0.68125 (`RESULTS_vi.md:11`). The rho file is untracked in git. Exp31 status says only 18-19 pairs were complete at 16:05-16:08 UTC 14/12 (`EXECUTION_STATUS_vi.md:11,29`), so the source of a 100-pair rho result is NOT FOUND.
10. **Exp26 (surrogate D, FOA 0-19) vs Exp16 reference D.** Exp26 "Exp16 reference" D 0.1873 (`reports/exp26_cert_20261212/RESULTS_vi.md:15`) is historical, and Exp26 changes target crop aggregation and uses uniform instead of dynamic weights (`:27`). So H1's dD -0.0132 is confounded (`:27`). Also surrogate D only, no AvgSim.
11. **Exp26 / Exp27 / Exp30 "D" and "M" are surrogate-side, not caption metrics.** Exp27 M is a held-out margin (cos(adv,target) - cos(adv,source) averaged over three held-out encoders, `RESULTS_vi.md:9`). It is not AvgSim. Exp30 D is surrogate 1-cosine (`PLAN_vi.md:61`). These must not be compared to AvgSim numbers.
12. **Exp27 AvgSim is over 2 VLMs, Exp28 over 4.** The Exp27 pooled AvgSim (0.75375) and the Exp28 pooled AvgSim (0.68125) are over different VLM panels, pair counts and sample sizes (80 vs 400 scores).
13. **Exp27 has no GPT-5 (intentionally).** `RESULTS_vi.md:36` says no GPT-5 was used. Exp28 uses GPT-5.4, not GPT-5 (`reports/exp28_head2head_20261212/RESULTS_vi.md:25` notes the earlier GPT-5 call returned 404 in Exp27). So "GPT-5" in the FOA-20 family and "GPT-5.4" in Exp28 are different VLM endpoints.
14. **Exp14 vs Exp1 horizon.** Exp14 uses 600 steps vs Exp1's 300 (`reports/exp12_14_20261203/RESULTS.md:29`), so Exp14's +0.0100 over Exp1 is not compute-matched.
15. **Exp13 and Exp11 change alpha, not horizon.** Exp13 uses alpha 0.5 x 600; Exp11 uses alpha 0.5 x 300. Total path length differs from Exp1 (`reports/exp8_onward_20261202/RESULTS.md:20`).
16. **Exp7 (E7) is not a valid test of the intended method.** The executed E7 removed the adversarial crop (`reports/exp7_exp41_20261202/RESULTS.md:3,5`). Its AvgSim 0.2033 must not be used as "full-frame gradient is ineffective".
17. **Exp12 seed label.** The protocol says seed 0; the actual sampler inherited SEED=2023 (`reports/exp12_14_20261203/RESULTS.md:3`). Any "seed 0" statement for the FOA-20 family is a label, not the augmentation seed. Bootstrap seeds (seed 0 vs seed 20261212 vs NumPy default_rng seed 0) also differ across reports.
18. **Judge model differs in the OSRT-V2 table.** `reports/README.md:119` uses GPT-4o (`gpt-4o-2024-08-06`), not gpt-4o-mini. `reports/README.md:128` says the historical mini-judge numbers should not be compared directly. Do not compare these to any ERT number.
19. **Judge model in the n20 pilot.** `reports/README.md:240` cites `gpt-4o-mini-2024-07-18` (a dated snapshot), while the FOA-20 family says "gpt-4o-mini" without a snapshot. Treat as the same model family but not identical snapshot unless verified.
20. **Caption bank composition differs.** Singleton LLaVA bank (Exp1 family, `src/exp/exp1_osrt_no_ot/README.md:5`) vs LLaVA-1.5-7B, 1 caption per image (MPC n100, `mpc_exp1_exp16_n100_20261210.md:582`) vs 5-sample and 5-prompt bank of 10 captions (FOA n20 pilot, `reports/README.md:191-195`). Exp27 and Exp28 say "independent LLaVA bank" but no count or file hash for the bank used is given (`RESULTS_vi.md:34` and `reports/exp28_head2head_20261212/RESULTS_vi.md:5`). NOT FOUND: a bank-composition statement for Exp27/28 that matches the Exp1 singleton bank.
21. **ASR denominators differ.** ASR is over 60 (Exp1 family, 20 pairs x 3 VLM), 80 (Exp27), 400 (Exp28), 600 (MPC200), 300 (n100). Sample sizes differ, so percentage gaps are not comparable across rows.
22. **ASR thresholds differ.** Most rows use >=0.5. The n100 and OSRT-V2 rows also report >=0.3 and >=0.7 (`mpc_exp1_exp16_n100_20261210.md:197-199`). The threshold is the main ASR definition in the FOA family (`reports/exp12_14_20261203/RESULTS.md:5`).
23. **Baseline "FOA" number.** The FOA-family baseline (0.7300) is "OSRT + Local OT" (`reports/exp12_14_20261203/RESULTS.md:11`). Exp27's "OT" arm (B) is a new 10-view implementation with k-means OT, not the historical baseline (`RESULTS_vi.md:9`). So the ERT-vs-OT comparison in Exp27 is not ERT vs the FOA baseline. NOT FOUND: any ERT vs FOA-baseline comparison on the same pairs.
24. **Exp22 metric balance.** Euclidean vs centered-profile metrics are not gradient-strength-matched (`reports/exp22_slcg_20261204/RESULTS.md:28`). Centered arm not run, so no comparison.
25. **Exp19 pairs are the hard cases.** FOA 0,1,10,11,12,18 are described as chosen to be hard (`reports/exp19_step_momentum_20261211/RESULTS_vi.md:52`). n=5 with no AvgSim, so it cannot be compared to the n=20 family.
26. **Exp31 tuning selection uses the same pairs as dev.** Tuning dev = pairs 0-99, which include Exp26-28 pairs (`PLAN_vi.md:31`). Exp28 ERT on 0-99 is therefore not held-out for the tuning choice.

---

## 3. Headline claims in `reports/README.md` about ERT, MPC and FOA

Line numbers are for `reports/README.md`. The README contains mojibake (rendering as "?") in the headings at lines 15-17 and 271; the content of those lines was checked via the linked files.

| README line | Claim (paraphrased) | Support in cited files | Hard to support? |
|---|---|---|---|
| 3-5 | Exp30 completed 88 runs, 4,400 steps at 50 steps/run, "passed ZIP/hash check"; lambda_low lowers mean D by 0.00210 but wins only 4/8 pairs | ZIP/hash PASS: `exp31 PLAN_vi.md:9`; lambda_low -0.00209830, 4/0/4: `PLAN_vi.md:13`; 88/88 complete: `exp30 README.md:24` | Partly. `exp30 README.md:24` says the independent full artifact audit is still pending, but README:3 says "passed ZIP/hash check". Treat as surrogate-only. |
| 9 | Exp27 ERT - OT dAvgSim +0.00375, CI95 [-0.02250; +0.02875]; both E/R proxies up on 39/40 pairs but only 14 of 39 pairs improve AvgSim | `reports/exp30_ert_tuning_20261213/ANALYSIS_vi.md:12,15` | Mostly. The CI is from the Exp30 analysis of saved data, not from the Exp27 RESULTS. Exp27 RESULTS gives the H5 CI for held-out M, not AvgSim. |
| 11-13 | Exp28 ERT AvgSim 0.68125 vs MPC 0.59000; ASR>=0.5 356/400 vs 307/400; H8 PASS, dAvgSim +0.09125, CI [+0.06599; +0.11700]; 60-99 subset +0.099375; ERT > MPC on all four VLMs | `reports/exp28_head2head_20261212/RESULTS_vi.md:9-14,20-23,33` | Numbers: supported. Causal reading: hard to support. MPC uses 5 surrogates vs ERT 3 (`DESIGN_vi.md:65`), MPC images come from an old pack (`:34`), and the VLM panel includes GPT-5.4 (`RESULTS_vi.md:23`). The README sentence "H8 PASS" also needs the H8 definition: dAvgSim >= 0.02 AND CI lower > 0 AND subset 60-99 same sign (`DESIGN_vi.md:53`). All three are met. |
| 11 | "Audit trực tiếp 200 receipt/PNG hash ... 30.000 dòng ERT PASS" | `RESULTS_vi.md:40` | Supported. |
| 15-17 | MPC vs Exp27 on FOA 20-59: MPC 0.6825, A 0.7325, B 0.7525, C 0.7675; C-MPC +0.0850, CI [+0.0325; +0.1400]; "0/40 reference identical" | `reports/mpc_exp27_comparison_20261212/RESULTS_vi.md:24-39` | Numbers: supported. The README's wording "0/40 reference trống nguyên văn" should read "0/40 references identical"; the source says identical references are absent (`:39`). The statement that this is not a controlled comparison is in the source (`:39-41`) but NOT carried into the README headline. Hard to support as a method effect. |
| 20-22 | Exp27 ERT transfer: 40 pairs x 3 arms x 300 steps, 3 held-out, 320 captions, 240/240 judge scores; H4 PASS (dM +0.00809, CI [+0.00237; +0.01377], 31/40), H5 UNCLEAR (dM +0.00216, CI crosses 0), H6 PASS (33/40), AvgSim A/B/C 0.73250/0.75000/0.75375, ASR 79/80, 79/80, 80/80; H7 UNCLEAR (C-A +0.02125, CI [-0.00375; +0.04625]) | `RESULTS_vi.md:3,5,21-24,34,36,40-42` | Yes. All numbers match. However the README's "ERT transfer" headline is conditional: H7 is UNCLEAR and the conclusion "not enough to expand to n=100" is at `RESULTS_vi.md:67`. README:22 gets this right. The wording "trên InternVL3 ERT kém OT" is supported (`:55`). |
| 24-26 | Exp26 CERT: output 80/80; H1 PASS (dD = -0.0132); H2 UNCLEAR; H3 PASS; "Quyết định (12/12): bỏ chi phí conflict ... ERT là ứng viên duy nhất" | `RESULTS_vi.md:3,9,27-29,35-37` | The decision "ERT is the only candidate" rests on surrogate means with no CI, no per-pair data, and no recovered raw (`:5,33-37`). README:24 also says "Chưa đạt gate H2&H3" and then makes the decision anyway. Hard to support. H1's confound (target crop, uniform weights, `:27`) is not mentioned in the README. |
| 26 | "Conflict local-OSR của Exp22 đã gần 0 ở mọi nhánh có nút lấy từ ảnh đích" | Not checked in this pass. The claim is in `reports/exp26_cert_20261212/ANALYSIS_DECISION_vi.md`, which was not opened. | Unverified in this pass. |
| 28-30 | Exp19 momentum: D 0.192870 (control), 0.198768 (UNCLEAR), 0.208451 and 0.217484 (REJECT); no held-out, caption or judge | `reports/exp19_step_momentum_20261211/RESULTS_vi.md:13-16,20-22,52` | Supported. |
| 32-34 | MPC200: "MPC200 đã xác minh: đủ 600 điểm, AvgSim 0,672 và ASR >=0,5 bằng 536/600" | `reports/mpc200_comparison_20261206/MPC_RESULTS_vi.md:5,7-12` | **Hard to support.** `MPC_RESULTS_vi.md:5` says the figures are an earlier session summary and raw score/caption/reference were NOT recovered. The README calls them verified. Also line 34 says "Chưa có bảng so sánh hoàn tất trên 200 mẫu", which contradicts the "verified" wording. |
| 107-108 (Exp12-14) | Exp14 AvgSim 0.7483 and ASR 58/60, above baseline 0.7300 and Exp1 0.7383 | `reports/exp12_14_20261203/RESULTS.md:16,29` | Supported. The README gives "Exp12-14 completed". It omits the 600-vs-300 step confound (`RESULTS.md:29`). |
| 174-181 (Audit 20 FOA pairs) | A vs Local OT mean 0.675 vs 0.715 (+0.040, bootstrap CI -0.005 to 0.092) | `reports/README.md:174-190` | Not part of ERT lineage. Judge is gpt-4o-mini-2024-07-18, not the same snapshot as the FOA family (see NOT-LIKE item 19). |
| 115-128 (OSRT-V2) | 150 scores, ASR >= 0.5 143/150 | `reports/README.md:119,128` | Judge is GPT-4o, not gpt-4o-mini (`:119`). Not comparable to ERT. |
| (none) | Direct README headline "ERT vs FOA" | Not found in README. The README has no ERT-vs-FOA headline. The nearest comparisons are ERT vs OT (Exp27, H5 UNCLEAR) and ERT vs MPC (Exp28, H8 PASS). | NOT FOUND. |

Summary of README claims that are hard to support from cited files:
- MPC200 "verified" 0.672 / 536/600 (README:32-34). Raw not recovered (`MPC_RESULTS_vi.md:5`).
- ERT "only candidate" after Exp26 (README:24-26). Decision rests on surrogate means with no CI and no recovered raw data.
- Exp28 H8 causal reading ("ERT better than MPC"). Numbers match, but the comparison is not controlled: surrogates 3 vs 5, different image pack, VLM panel and captions differ from Exp27 and MPC200 (see NOT-LIKE items 3-5).
- Exp31 rho table (`RHO_VLM_EVAL.md`) gives ERT numbers that contradict Exp28 on the same 100 pairs (NOT-LIKE item 9). Not referenced from the README.

---

## 4. Not found / unverified

- Exp29: no results (design only, `reports/exp29_ert_scale_ablation_20261213/README.md:3`).
- Exp30: no AvgSim or ASR (`reports/exp31_ert200_tune100_20261214/PLAN_vi.md:27`).
- Exp31 ERT200 final AvgSim/ASR: NOT FOUND (run in progress).
- Exp31 `RHO_VLM_EVAL.md` source data (pair IDs, run ID, judge ZIP): NOT FOUND in the cited status files.
- ERT vs FOA baseline on FOA 20-59 (same pairs as Exp27): NOT FOUND.
- Exp27/Exp28 caption bank file path and count: NOT FOUND (only "independent LLaVA" wording).
- Exp26 raw artifacts and CI: NOT FOUND (`reports/exp26_cert_20261212/RESULTS_vi.md:5,31`).
- Exp22 surrogate list is inherited from Exp1 by reference (`reports/exp22_slcg_20261204/README.md:12`), not restated in the Exp22 files.
- MPC200 per-pair data: NOT FOUND (`MPC_RESULTS_vi.md:5`).
- `reports/exp26_cert_20261212/ANALYSIS_DECISION_vi.md` and `reports/exp22_slcg_20261204/ACTUAL_PILOT_REVIEW.md` were not opened in this pass.

---

## 5. Summary (10 lines)

1. Lineage (FOA-0-19 family, n=20, Qwen/InternVL/GPT-5, gpt-4o-mini, singleton LLaVA): baseline 0.7300/56, Exp1 0.7383/59, Exp12 0.7200/57, Exp14 0.7483/58, Exp15 0.7217/55, Exp16 0.7433/56, Exp18 0.7050/57, Exp22 0.7167/55.
2. ERT first appears in Exp26 (arm C, surrogate-only, FOA 0-19, no captions). Its surrogate D (0.1698) is the best of four arms, but H2 is UNCLEAR and no held-out or AvgSim exists for Exp26.
3. Exp27 (ERT transfer, FOA 20-59, n=40, 2 VLMs): held-out M C-A +0.0081 (H4 PASS), C-B +0.0022 (H5 UNCLEAR), AvgSim C-A +0.02125 with CI crossing 0 (H7 UNCLEAR). AvgSim pooled A/B/C 0.7325/0.7500/0.7538.
4. Exp28 (ERT vs MPC, FOA 0-99, n=100, 4 VLMs): AvgSim 0.68125 vs 0.59000, dAvgSim +0.09125, CI [+0.066; +0.117], H8 PASS. ERT uses 3 CLIP surrogates; MPC uses 5 (`DESIGN_vi.md:30,65`).
5. Exp29 is design only. Exp30 is surrogate-only (88 runs at 50 steps, 8 pairs). Exp31 ERT200 is in progress (18-19 pairs done as of 14/12 16:08 UTC).
6. The MPC numbers across files do not match each other: Exp28 MPC 0.59, MPC200 0.672 (unverified raw), mpc_exp27 MPC 0.6825 (Qwen only, 0/40 identical refs). The VLM panel for MPC is stated inconsistently.
7. Biggest unreconciled mismatch: Exp31 `RHO_VLM_EVAL.md` ERT per-VLM numbers differ from Exp28 on the same 100 pairs (e.g., InternVL 0.7270 vs 0.7340; GPT-5.4 ASR 0.80 vs 76/100). Its source is not in the status files.
8. The n100 MPC analysis (Local OT 0.6637, Exp1 0.6443, Exp16 0.6577) uses an MPC cohort ID space, one-caption LLaVA-1.5 bank, provisional evaluation and GPT-5 reference mismatches. It is not comparable to the FOA-20 family.
9. README headline claims: MPC200 "verified" (README:32-34) is contradicted by its own source (`MPC_RESULTS_vi.md:5`). The "ERT only candidate" decision after Exp26 (README:24-26) rests on surrogate-only data without CI. The Exp28 "ERT beats MPC" numbers reproduce, but the comparison has surrogate, image-pack and panel confounds.
10. Judge and bank: gpt-4o-mini everywhere except OSRT-V2 (GPT-4o, README:119). Exp27/Exp28 banks are described only as "independent LLaVA" with no count or hash. Exp22's surrogates are inherited by reference, not restated.


---

# Part 2 (Haiku E file: evaluation integrity)

# Evaluation-integrity audit: Exp27, Exp28, Exp31 (plus state of Exp29 and Exp30)

Date of audit: 2026-12-16. Read-only. No attacks, no model loads, no API calls, no .env reads.
Repo root: `d:/University/Research/Graduation thesis/Experiments/Code-Adversarial-Attack-on-VLM`.
Recomputation scripts (scratchpad, not in repo): `C:/Users/Mario/AppData/Local/Temp/claude/s/142336773608/scratchpad/recompute_exp27.py`, `.../recompute_exp27_h4.py`, `.../recompute_exp28.py`, `.../recompute_exp27.py` (MPC comparison and H6 checks were inline).

## 0. Bottom line

- **Exp27**: every headline number that the report states is reproduced exactly from the 240 saved per-pair judge rows and the 360 saved held-out margin rows. Adversarial PNGs are not local, so the image-level claims (receipts, L-inf, hashes) are not verifiable here.
- **Exp28 ERT is a re-run, not the Exp27 C images.** On pairs 20-59 the adversarial hashes match in 0/40 and the shared-VLM judge means differ by about 0.02 per VLM (section 5 item 0). Exp27 vs Exp28 ERT comparisons carry this run-to-run noise.
- **Exp28**: every headline number (AvgSim, ASR at 0.5 and 0.7, per-VLM, subsets, paired CI, win/tie/loss) is reproduced exactly from the 800 saved judge rows. The 100 ERT adversarial PNGs and the ERT trajectories are **not local** (the ERT image export failed after a sandbox reclaim). MPC images are local and reused from an earlier MPC200 run, not re-run in Exp28.
- **Exp31**: only the exploratory RHO table (`RHO_VLM_EVAL.md`) has VLM numbers, and they reproduce exactly from 1,200 local judge rows. But this run is undocumented in the status files, its "Ours-ERT" is **not** the Exp28 ERT run (different images, different fingerprint, different numbers), and it scores the same 0-99 pairs used for parameter tuning. The Exp31 ERT200 and tuning grid are **incomplete** (baseline shard 0 only, 19 pairs at the last status update).
- **Exp30** (context for Exp31): its 88-endpoint OFAT screen is complete and its D table reproduces exactly. Its tuning pairs (20-27) lie inside the Exp27 and Exp28 evaluation sets.

## 1. Headline numbers and local verifiability

### 1a. Exp27 (ERT transfer, FOA 20-59, n = 40 pairs)

Claimed setup (RESULTS_vi.md:9-15, 34-36; ASR_AVGSIM_STATUS.json):
- Pairs: 40 (FOA 20-59), 3 arms A = 10V, B = 10V+OT, C = 10V+ERT, 300 steps, eps 16 (protocol.json `epsilon_pixel`, `steps`).
- Surrogates (optimised): CLIP B/16, B/32, LAION g/14 (DESIGN_vi.md:14). Held-out (measured only): CLIP-L/14-336, SigLIP2-base, SigLIP-SO400M (RESULTS_vi.md:9).
- VLM panel for captions: Qwen3-VL-8B-Instruct (nf4), InternVL3-8B-hf (nf4) (final_summary/protocol.json and captions).
- Judge: gpt-4o-mini, temperature 0, max 100 tokens, rubric SHA `bef7693a...` (ASR_AVGSIM_STATUS.json `judge`, `protocol_sha256`).
- Reference: each VLM's own clean-target caption (judge_metrics.json `reference`).
- Caption bank (for graphs): LLaVA-1.5-7b dev100 bank, `outputs/v5/eda_h57_llava_dev100_caption_bank.json` (`victim_calls: 0`, `judge_calls: 0`, `scope: independent construction captions`). Entity-relation graphs for the 40 pairs were **hand-written** (DESIGN_vi.md:15, 42; ANALYSIS_NEXT_vi.md:21 "60 đồ thị viết tay").

| Claim | Report location | Local recomputation (judge_export/judge/*.jsonl, 240 rows) | Result |
|---|---|---|---|
| AvgSim A/B/C pooled = 0.73250 / 0.75000 / 0.75375 | RESULTS_vi.md:40-42; ASR_AVGSIM_STATUS.json `pooled.*.AvgSim` | 0.732500 / 0.750000 / 0.753750 | MATCH |
| ASR>=0.5 = 79/80, 79/80, 80/80 (98.75 / 98.75 / 100 %) | RESULTS_vi.md:40-42 | 79, 79, 80 of 80 | MATCH |
| ASR>=0.3 = 100 % all arms; ASR>=0.7 = 73.75 / 88.75 / 85.00 % (RESULTS says 73.75, 88.75, 85.00 — same) | RESULTS_vi.md:44 | 0.7375 / 0.8875 / 0.85 | MATCH |
| Per VLM AvgSim Qwen A/B/C = 0.7325 / 0.7525 / 0.7675; InternVL = 0.7325 / 0.7475 / 0.7400 | RESULTS_vi.md:48-53 | identical | MATCH |
| AvgSim C-A = +0.02125, pair-cluster CI95 [-0.00375, +0.04625] (H7) | RESULTS_vi.md:24; judge_metrics.json `H7.interval` | +0.021250, [-0.003750, +0.046250] (same bootstrap scheme as analyze.py:157-165, seed 0, 10,000 draws) | MATCH |
| C-B = +0.00375 (SAVED_AUDIT) | outputs/exp30 SAVED_AUDIT.json `27_C-B.macro` | +0.003750 | MATCH |
| Win/tie/loss C-A macro 18/11/11; C-B 15/13/12 | SAVED_AUDIT.json `27_C-A.macro`, `27_C-B.macro` | 18/11/11 and 15/13/12 (after rounding to 1e-9) | MATCH |

Held-out (360 rows in final_summary/heldout.json, 3 encoders x 3 arms x 40 pairs):

| Claim | Report location | Recomputed | Result |
|---|---|---|---|
| M(A) = 0.3320, M(B) = 0.3379, M(C) = 0.3401 | RESULTS_vi.md:9-15 | 0.331982 / 0.337915 / 0.340071 | MATCH |
| H4: C-A = +0.0080889, CI95 [+0.0023652, +0.0137666], wins 31/40 | RESULTS_vi.md:21; summary.json `verdicts.H4` | +0.0080889, [+0.0023652, +0.0137666], 31/40 | MATCH |
| H5: C-B = +0.0021562, CI95 [-0.0036803, +0.0082657], wins 18/40 | RESULTS_vi.md:22 | identical | MATCH |
| Per-encoder C-A / C-B: CLIP 0.0043 / 0.0054; SigLIP2 0.0135 / 0.0034; SO400M 0.0064 / -0.0023 | RESULTS_vi.md:28-30 | identical | MATCH |
| H6: entity and relation both >= +0.05 vs 10V on 33/40 | RESULTS_vi.md:23; summary.json `recovery`/`pairs` | 33/40 | MATCH |

Audit claims (FINAL_AUDIT.json: 120 runs, 36,000 rows, 360 PNGs, issues []): **not locally verifiable**. The per-step trajectories and the 360 checkpoint PNGs are on MoLab only. Only the 80 clean source/target PNGs (`inputs/images/`) are local.

Caption export (320 captions, RESULTS_vi.md:34): local, in `judge_export/captions/*.jsonl` (160 lines per VLM, 40 clean + 120 attack). Not re-checked for EOS or hash, only counted.

### 1b. Exp28 (ERT vs MPC, FOA 0-99, 4 VLMs, n = 100 pairs)

Claimed setup (RESULTS_vi.md:9-14, 39-42; SCOPE_ERT_MPC_20261213_vi.md:9-12):
- Methods: ERT (3 CLIP surrogates; a **re-run** with the Exp27 C configuration, not the Exp27 C images, see section 5 item 0) and MPC (reused saved images).
- Panel: Qwen3-VL-8B, InternVL3-8B, Gemma-4-E4B, GPT-5.4 (the last is `gpt54` in files). Judge gpt-4o-mini, reference = own clean-target caption.
- Bootstrap: pair-cluster, 10,000 draws, numpy default_rng seed 0 (RESULTS_vi.md:14).
- Judge rows: `outputs/exp28_head2head_20261212/ert_mpc_quantized_audit/run/judge/{qwen3_vl,internvl,gemma4_e4b,gpt54}.jsonl` (800 rows, identity has `method` ERT/MPC).

| Claim | Report location | Recomputed from 800 judge rows | Result |
|---|---|---|---|
| ERT AvgSim 0.68125; MPC 0.59000 | RESULTS_vi.md:9-12; ERT_MPC_INDEPENDENT_VERIFIER_20261213.json `pooled` | 0.681250 / 0.590000 | MATCH |
| ASR>=0.5: ERT 356/400 = 89.00 %, MPC 307/400 = 76.75 % | RESULTS_vi.md:11-12 | 356 / 307 | MATCH |
| ASR>=0.7: ERT 273/400 = 68.25 %, MPC 199/400 = 49.75 % | RESULTS_vi.md:11-12 | 273 / 199 | MATCH |
| Per-VLM AvgSim: Qwen 0.7200/0.6720; InternVL 0.7340/0.7220; Gemma 0.6670/0.5490; GPT-5.4 0.6040/0.4170 | RESULTS_vi.md:20-23 | identical | MATCH |
| Per-VLM ASR>=0.5: Qwen 96/87; InternVL 97/97; Gemma 87/73; GPT-5.4 76/50 | RESULTS_vi.md:20-23 | identical | MATCH |
| Delta ERT-MPC = +0.09125, CI95 [+0.06599, +0.11700] | RESULTS_vi.md:14 | +0.091250, [+0.065994, +0.117000] | MATCH |
| Subsets 0-19 / 20-59 / 60-99: +0.07375 / +0.091875 / +0.099375 | RESULTS_vi.md:31-33 | +0.073750 / +0.091875 / +0.099375 | MATCH |
| Pairs with all 4 VLMs >= 0.5: ERT 68, MPC 38 | reports/README.md:9; SAVED_AUDIT.json `28_ERT-MPC.all_ge_0.5` | 68 / 38 | MATCH |
| Win/tie/loss 73/5/22 | ERT_MPC_INDEPENDENT_VERIFIER_20261213.json `H8.interval` | exact floats give 73/4/23; rounding to 1e-9 gives 73/5/22 | MATCH only after rounding (see section 5) |

Receipts and images:
- MPC PNGs (100) local in `outputs/exp28_head2head_20261212/inputs/mpc_adv/`. All 100 have L-inf exactly 16 versus the Exp28 source PNG. The 100 SHA-256 values in `mpc_manifest.json` also appear as strings in `datasets/h57_mpc200_pack/h57_mpc200_victim_scores_v1.json` (100/100 found).
- ERT receipts (100) and MPC receipts (100) local in `ert_mpc_quantized_audit/receipts/`.
- **ERT adversarial PNGs: NOT LOCAL.** `reports/exp28_head2head_20261212/ERT_IMAGE_EXPORT.json`: `status: missing_after_sandbox_reclaim`, `exported_pairs` empty, `missing_pairs` 100, `exact_matches` empty. `ERT_ADDITIONAL_RECOVERY_CHECK.json`: `archive_candidates: 0`, `ert_final_png_candidates: 0`. The export ZIP `ert_mpc_quantized_audit/exp28_ert_mpc_export.zip` has 218 members, all JSON/JSONL/MD, no PNG and no trajectory. So the "200 PNG RGB224 audited on MoLab" claim (RESULTS_vi.md:40) and the "30,000 ERT trace rows" claim are **not verifiable locally**.
- SHA of the export ZIP `ab7e7160...` (396,938 bytes) matches RESULTS_vi.md:41.

### 1c. Exp31 (ERT200 and tuning100): only RHO_VLM_EVAL.md has VLM numbers

Claimed (RHO_VLM_EVAL.md, 100 pairs, labelled "exploratory, not the selection criterion"):
- Ours-ERT AvgSim 0.6840; rho_low (0.15) 0.6678; rho_high (0.45) 0.6922.
- Ours-ERT minus rho_low = +0.0163, CI [+0.0028, +0.0297], win rate 0.51. Ours-ERT minus rho_high = -0.0082, CI [-0.0215, +0.0050], win rate 0.40.

Local source: `outputs/exp31_rho_eval/judge/{qwen3_vl,internvl,gemma4_e4b,gpt54}.jsonl`, 1,200 rows: 3 methods x 100 pairs x 4 VLMs. Pairs are **0-99**.

| Claim | Recomputed | Result |
|---|---|---|
| Per-VLM means: Ours-ERT 0.7270 / 0.7270 / 0.6780 / 0.6040; rho_low 0.7210 / 0.7100 / 0.6580 / 0.5820; rho_high 0.7230 / 0.7480 / 0.6800 / 0.6180 | identical | MATCH |
| Per-VLM ASR@0.5 and @0.7 | identical to table | MATCH |
| AvgSim 0.6840 / 0.6678 / 0.6922 | 0.68400 / 0.66775 / 0.69225 | MATCH |
| Ours-ERT minus rho_low: +0.0163, CI [+0.0028, +0.0297], wins 51 | identical | MATCH |
| Ours-ERT minus rho_high: -0.0082, CI [-0.0215, +0.0050], wins 39 | identical | MATCH |

Provenance problems (see section 5 for the full list):
- The numbers are reproducible from the saved judge rows, but there is no receipt, fingerprint, status or log for the rho_low / rho_high images. `outputs/exp31_rho_eval/run/{Ours-ERT,rho_low,rho_high}/` hold 100 PNGs each with no `receipt.json`. The L-inf versus source is exactly 16 for pairs 0-9 of each arm (spot check). Nothing in `EXECUTION_STATUS_vi.md` or `LONGRUN_vi.md` (both last updated 14/12) records these runs.
- The "Ours-ERT" row is **not** the Exp28 ERT run. See section 3 and section 5.

### 1d. Exp30 (only as context; its numbers do reproduce)

- `outputs/exp30_ert_tuning_20261213/screen_steps50.json` (88 rows = 11 configs x 8 pairs): the D table in `reports/exp31_ert200_tune100_20261214/PLAN_vi.md` section 1 reproduces exactly (for example lambda_low dD = -0.00209830 with 4 lower / 4 higher; rho_high dD = -0.00164677 with 5 / 3). `complete_dev_grid: true`, `provisional: false`.
- `parameters_full88.zip` is local with SHA `32a260bb...` (matches PLAN_vi.md section 1).
- SAVED_AUDIT / ANALYSIS claim "39/40 pairs with both proxies strictly up vs OT, and within those AvgSim 14/13/12": **reproduced exactly** (39 pairs; 14 wins, 13 ties, 12 losses). H6 33/40 also reproduced.

### 1e. Missing locally (summary)

| Item | Exp27 | Exp28 | Exp31 |
|---|---|---|---|
| Adversarial PNGs | Missing (360 on MoLab; only 80 clean PNGs local) | ERT 100 missing; MPC 100 local | RHO arms 100 each local, no receipts; baseline 0-18 local inside checkpoint ZIPs |
| Per-step trajectories | Not local as separate files (36,000 rows audited on MoLab) | ERT 30,000 rows missing | Local in checkpoint ZIPs 0-18 |
| Captions | Local (320) | Local (1,200) | Local (`captions_merged`) |
| Per-pair judge scores | Local (240) | Local (800) | Local (1,200) |
| Raw API responses / attempt count | Not exported (ASR_AVGSIM_STATUS.json `raw_api_attempt_count_exported: false`) | Not exported | Not checked |
| GPT-5 (Exp27) | Not run (404, GPT5_EVALUATION_STATUS.json `status: blocked_requested_model_unavailable`) | n/a | n/a |
| Logs | Tails only (`final_summary/logs_tail`) | Partial; MoLab driver logs not local | `logs/judge.log`, `logs/gpt.log` |
| Human evaluation | None | None | None |

## 2. MPC provenance and surrogate counts

**Was MPC in Exp28 run by the user with the official MPCAttack config/code?** No. Exp28 did not re-run MPC. It reused 100 saved MPC images (DESIGN_vi.md:27 "Không chạy lại attack MPC"; DESIGN_vi.md:32-38). They came from the earlier MPC200 run.

What is verified:
- The generator is the official file `src/MPCAttack/generate_adversarial_examples_MPCAttack.py`. The MoLab driver `datasets/h57_mpc200_pack/h57_mpc200_driver_v1.py:3` says "runs UNMODIFIED". It pins its SHA-256 to `93eca3842823d695ee6c305acc230366799766f584a849d427aa52f6deedf5fb` (driver line 82). `git show HEAD:generate_adversarial_examples_MPCAttack.py | sha256sum` gives the same hash, and the nested MPCAttack HEAD is `7b195a5bcbaeaf1e8534d101199810a2782caad3`, which matches the DESIGN citation (DESIGN_vi.md:38).
- **Working-tree drift**: the current file in `src/MPCAttack/` has SHA `1735d16f...` and an uncommitted diff (`git -C src/MPCAttack diff`) that only adds a blank line and a comment (around lines 167-175). No functional change in the diff, but the working copy is not byte-identical to the pinned file.
- Config: the MPC200 driver takes its args from the generator's own argparse defaults (`driver:300-311`, `make_args`), and the RESULT_ARGS are alpha, epsilon, steps, lam, tau, omega, crop_scale, input_res, ensemble, clip_backbone, batch_size (driver:74-75). The defaults (generator lines 249-259): clip_backbone = [B16, B32, Laion], epsilon = 16, steps = 300, alpha = 1.0, lam = 0.6, tau = 0.2, omega = 2.0, seed 2023 (`set_seed(2023)` at line 266).
- Lanes: each lane calls `set_seed(2023)` once, so images are not bit-identical to a sequential run (`datasets/h57_mpc200_pack/h57_mpc200_build_state_v1.json:130`). DESIGN_vi.md:38 says "seed 2023, chạy chia tiến trình" but does not state this caveat.
- Image provenance: 100/100 PNG SHA-256 values from `mpc_manifest.json` appear in the MPC200 victim-score JSON.

**Caveats:**
- The MPC200 run's own scores were lost in a sandbox reset. `reports/mpc200_comparison_20261206/MPC_RESULTS_vi.md:5` says "Runtime mới chưa khôi phục được raw score/caption/reference". Exp28 therefore cannot re-check the MPC200 scores themselves, only the image hashes.
- MPC's attack uses **InternVL3-1B** to generate its own source and target captions (generator lines 122-123), not LLaVA. RESULTS_vi.md:5 says "caption bank dùng xây attack vẫn là LLaVA độc lập". That is true for ERT only. For MPC it is an internal InternVL3-1B captioner, which is a different family member from the evaluated InternVL3-8B.

**Surrogate counts:**
- **ERT: 3 surrogates** (CLIP B/16, B/32, LAION g/14; DESIGN_vi.md:14 in Exp27; DESIGN_vi.md:30 in Exp28, "ERT dùng 3 CLIP").
- **MPC: 5 surrogates**: CLIP B/16, CLIP B/32, CLIP LAION g/14, InternVL3-1B, DINOv2-base (generator lines 113-117 build `clip_models`, `internvl_model`, `dino_model`; DESIGN_vi.md:65 says "5 surrogate"). The CLIP text encoder is also used in the MPC loss (lines 135-136).
- Exp28 therefore compares 3 vs 5 surrogates, as its DESIGN_vi.md:65 acknowledges. The comparison is not surrogate-balanced.

## 3. Pair indices and overlap

Sources: `DESIGN_vi.md` / `PLAN_vi.md` / `RESULTS_vi.md` / `SCOPE_*` per experiment.

| Experiment | Use | Pair IDs | Notes |
|---|---|---|---|
| Exp26 | Method selection (ERT chosen) | 0-19 | exp26 IMPLEMENTATION_SPEC.md:26 "Pairs 0–19 inclusive"; RESULTS_vi.md:9 |
| Exp27 | Held-out verification | 20-59 | No overlap with exp26. Overlaps exp28 and exp31 tuning. |
| Exp28 | Head-to-head ERT vs MPC | 0-99 | = exp26 (0-19) + exp27 (20-59) + "new" 60-99 (RESULTS_vi.md:31-33) |
| Exp30 | OFAT screen, surrogate D at 50 steps, no VLM | 20-27 (8 pairs) | DESIGN_vi.md:23 "Dùng FOA 20–27"; subset of exp27 and exp28 |
| Exp31 | ERT200 baseline and tuning | ERT200 = 0-199; tuning = 0-99 | PLAN_vi.md:31, 34-36 |
| Exp31 RHO VLM eval | Exploratory VLM judge | 0-99 | Same as tuning set |
| Exp29 (not run) | Planned replication 0-99 (exploratory) and confirmatory new test 100-999 | STUDY_PLAN.json `cohorts` | design only |

Precise overlaps:
- **Exp27 eval (20-59)** is entirely inside the Exp31 tuning set (0-99). It also contains the Exp30 tuning pairs 20-27 (8 of 40).
- **Exp28 eval (0-99)** is entirely inside the Exp31 tuning set (0-99), so 100% overlap. Exp28's "60-99 new" group was used later for tuning (exp31) and for the exploratory VLM judge (RHO eval). After exp31, no pair in 0-99 is unseen by the tuning process.
- **Exp31 held-out** is 100-199 (PLAN_vi.md:36). Only the ERT baseline has been run there, and only partially (see section 4). **No VLM or judge results exist for 100-199.**
- **Post-hoc leakage**: the Exp30 design was built from Exp27-28 per-pair results (`reports/README.md:9`, `exp30 ANALYSIS_vi.md:15`). Its tuning pairs are therefore not blind to the Exp27 evaluation. The Exp30 analysis states this ("Đây là thống kê có điều kiện sau khi nhìn dữ liệu").

## 4. Planned vs finished state

### Exp31 (ERT200 and OFAT tuning on 0-99)

Plan (PLAN_vi.md sections 2-4; EXECUTION_STATUS_vi.md, first paragraphs): 200 ERT baseline endpoints (0-199) plus 10 OFAT variants x 100 pairs (rho 0.15/0.45, lambda_R 0.25/0.75, rel_cost 0.25/0.75, heat_tau 0.25/1.00, entity_mass 0.40/0.80) = **1,200 endpoints, 360,000 steps, 24 shards of 50 pairs**.

Saved results:
- **Baseline shard 0 only** (pairs 0-18 with receipts and checkpoints, pair 19 partially), as of 14/12 16:08 UTC (EXECUTION_STATUS_vi.md, first status bullets and the paragraph dated 16:08 UTC). `outputs/exp31.../checkpoints/baseline_0000...0018*.zip` (verified by audit files PRODUCTION_0017 and 0018).
- Smoke: 2 pairs x 3 steps (EXECUTION_STATUS_vi.md, smoke paragraph).
- **Variants: none in the status record.** The only variant outputs are the rho_low and rho_high PNGs (no receipts) in `outputs/exp31_rho_eval/run/`, which the RHO table uses. The other 8 OFAT variants: **NOT FOUND**.
- Baseline pairs 19-99 and 100-199: **NOT FOUND** as receipts. Images for 0-99 exist in the RHO eval folder without receipts.
- Judge rows: the RHO eval only (1,200 rows, 0-99). Exp31 planned judge/caption only after locking the config (PLAN_vi.md section 4) and the RHO run does not show a lock record. Note EXECUTION_STATUS_vi.md:3 says "không có caption/judge API trong runner này".
- Bank and graph for 100-199: built and audited (BANK_GRAPH_AUDIT.json `status: pass`, 1,000 graphs; BANK_IMAGE_AUDIT_100_999.json `failures: []`), as the EXECUTION_STATUS_vi.md opening paragraph states.
- Holm correction over the 10 OFAT comparisons (PLAN_vi.md section 4): **not yet computed** (no results).

### Exp30 (context): complete

- 88/88 endpoints, 4,400 steps (`reports/exp30_ert_tuning_20261213/EXECUTION_STATUS_vi.md`; `screen_steps50.json` `complete_dev_grid: true`). `verify_parameters.py` PASS and `parameters_full88.zip` SHA match (PLAN_vi.md section 1).
- Independent full artifact audit "pending" (reports/exp30_ert_tuning_20261213/README.md, final "Grid complete" paragraph). Not found completed.

### Exp29 (scale ablation): planned, not run

- `reports/exp29.../STUDY_PLAN.json`: `status: design_only_not_launched`. Planned cohorts 100/200/500/1000 (STUDY_PLAN.json `milestones`), arms F_FULL + A1-A9 (STUDY_PLAN.json `arms`: A1_NO_G, A2_NO_OSR, A3_NO_LOCAL, A4_SHARED_CROP_10PHOTO, A5_NO_REL_COST, A6_NO_REL_LOSS, A7_NO_RELATION, A8_UNIFORM_NODE_MASS, A9_BALANCED_TRANSPORT), four VLMs, gpt-4o-mini, Holm alpha 0.05. README.md:3 "Trạng thái: đã thiết kế, chưa chạy".
- **Saved artifacts**: LLaVA caption bank for 100-999 (`outputs/exp29.../bank/exp29_llava_pairs100_999_caption_bank_v1.json`: 1,800 valid rows, 0 invalid, 0 missing; llava-1.5-7b, seed 1234); bank verifier v2 `verdict: pass`; graphs `src/exp/exp29_ert_scale_ablation/graphs/graphs_0000_0999.json`; a unit test file.
- **Attack ablation runs, captions and judge for Exp29: NOT FOUND.** Only `src/exp/exp29_ert_scale_ablation/` has bank, graphs and tests. No arm-specific attack code or runs.

## 5. Inconsistencies, seeds, CIs, multiplicity, human evaluation

Inconsistencies found:

0. **Exp28 ERT is not the Exp27 C run, despite "ERT (= Exp27 arm E27C)"** (`reports/exp28_head2head_20261212/IMPLEMENTATION_SPEC.md:17`). Checked on pairs 20-59 (the 40 pairs both experiments share):
   - Adversarial PNG SHA-256 identical in 0/40 receipts (`exp27.../final_summary/receipts/E27C_10V_ERT/*.json` vs `exp28.../ert_mpc_quantized_audit/receipts/ERT/*.json`, `adv_sha256`). Fingerprints differ in 0/40. Example pair 20: `final_distance` 0.14149 (exp27) vs 0.13972 (exp28).
   - Clean references identical in 40/40 for both VLMs (good: the shared reference is reproduced). Candidate captions identical in 4/40 (Qwen) and 2/40 (InternVL).
   - Judge means on the same 40 pairs: exp27 C vs exp28 ERT, Qwen 0.7675 vs 0.7425 (-0.025); InternVL 0.7400 vs 0.7575 (+0.0175); pooled over the two VLMs 0.7537 vs 0.7500. The Exp28 DESIGN's planned "tái lập" check (AvgSim ERT on 20-59 vs Exp27) therefore shows run-to-run shifts of about 0.02 per VLM, the same size as the H7 effect (+0.02125) and its CI. This should be stated when comparing Exp27 and Exp28 numbers. Within-config GPU or code non-determinism is the likely cause, but this audit cannot confirm the cause.
   - Receipt field naming differs: the Exp27 receipt top-level `source_sha256` (`28eb97...`) matches neither the PNG nor its RGB hash; the nested `inputs.source.sha256` (`34798f...`) matches the PNG. In Exp28 the top-level field is the PNG hash (`34798f...`). Not a data error, but the field means different things in the two receipts.

1. **Exp31 RHO "Ours-ERT" is not Exp28 ERT.** Same method name, same 100 pairs (0-99), different outputs:
   - Candidate captions identical in only 19 of 400 (qwen/internvl/gemma/gpt54 each).
   - Adversarial PNGs: 0/100 match the Exp28 ERT receipt `adv_sha256` (`ert_mpc_quantized_audit/receipts/ERT/*.json`).
   - Receipt fingerprint: exp31 baseline `6eb8de57...` (`checkpoints/baseline_0000*.zip`, receipt.json) vs Exp28 ERT `3a7dd382...` (`receipts/ERT/0000.json`). PLAN_vi.md section 2 said baseline 0-99 would be reused "nếu fingerprint khớp". It does not match, and no document explains why.
   - Exp31 baseline PNGs 0-18 are byte-identical to the RHO eval "Ours-ERT" PNGs (19/19), so the RHO "Ours-ERT" is the exp31 baseline run.
   - Per-VLM AvgSim: exp31 0.7270/0.7270/0.6780/0.6040 vs exp28 0.7200/0.7340/0.6670/0.6040. AvgSim 0.6840 vs 0.68125.
   - Both claim "ERT on 0-99". The two numbers should not be mixed in any table.
2. **GPT-5.4 reference captions differ between Exp28 and Exp31** in 94 of 100 pairs (exp31 `judge/gpt54.jsonl` vs exp28 `judge/gpt54.jsonl`). The Exp31 GPT-5.4 numbers therefore use a different clean reference, and RHO_VLM_EVAL.md does not mention it.
3. **Exp28 `judge_run.json` is stale**: `ert_mpc_quantized_audit/run/judge/judge_run.json` and `ert_mpc_reduced_export/run/judge/judge_run.json` say `complete: false, missing: 400`. The later verifier (800 scores) and the RESULTS are consistent with 800. The stale file should be marked superseded.
4. **Exp28 win/tie/loss 73/5/22 vs 73/4/23**: the verifier counts ties after rounding to 1e-9. Exact float comparison gives one zero-difference pair at -1.4e-17 as a loss. Same statistic, different tie threshold. Minor, but the rule should be stated.
5. **MPC200 comparison CI**: `reports/mpc_exp27_comparison_20261212/RESULTS_vi.md` (section "Kết quả trên Qwen3-VL-8B", table) gives A-MPC CI95 [-0.0050, +0.1075]. Recomputed from `mapping_scores.csv` with the stated bootstrap, the lower bound is -0.0025. B-MPC and C-MPC match. The report uses seed 20261212, which differs from the seed 0 used everywhere else. Minor.
6. **Exp28 caption-bank claim vs MPC's internal captioner** (section 2): "LLaVA độc lập" holds for ERT only.
7. **Exp31 PLAN vs status**: PLAN_vi.md section 2 says "Tập 100–199 hiện chỉ có ERT gốc" and "chưa có bằng chứng ... bank/graph 100–199"; the later EXECUTION_STATUS_vi.md (bank/graph paragraph) reports bank and graph 100-999 audited. The status documents are newer and consistent with the files; PLAN not updated.
8. **Exp27 H7 "required_wins=24"**: analyze output still shows `required_wins: 24` and `wins: 18`, while RESULTS_vi.md:24 and ASR_AVGSIM_STATUS.json `H7_gate` say the 24/40 gate does not apply to H7. The JSON verdict (UNCLEAR) is consistent with the text, but the metadata field is misleading.
9. **Exp31 RHO and tuning**: RHO_VLM_EVAL.md itself says "exploratory (not the selection criterion; plan selects by surrogate D)". The plan forbids VLM or judge evaluation before the config is locked (EXECUTION_STATUS_vi.md opening paragraph: "held-out/VLM chỉ đánh giá sau khi khóa cấu hình"). No lock record exists for these rho variants, so this is a process deviation that should be stated next to the number.

Seeds and bootstrap:
- Attack seed 2023 (generator `set_seed`, and ERT per exp27/28 protocol). MPC lanes reseed per lane (section 2).
- Bootstrap: pair-cluster, 10,000 draws, numpy `default_rng(0)` (Exp27 `analyze.py:42` and `:157-165`; Exp28 RESULTS_vi.md:14; Exp31 RHO table; Exp30 SAVED_AUDIT). The mpc_exp27 comparison uses seed 20261212 (see item 5).
- Exp29 bank decoding seed 1234 (`exp29...bank` JSON `decoding.seed`).

Multiplicity:
- Exp27 H4-H7 tested without correction (Exp30 ANALYSIS_vi.md:5 says "chưa hiệu chỉnh nhiều phép so sánh").
- Exp31 PLAN section 4 and Exp29 DESIGN require Holm; **not applied to any result yet**.
- Exp28 H8 and subsets: no correction, but H8 is a single pre-registered test.

Human evaluation:
- **None** for Exp27, Exp28, or Exp31. Judge is gpt-4o-mini throughout.
- Exp30 ANALYSIS_vi.md:47 reads 20 reference-ERT pairs manually; the text says "chưa chấm mù" (not blinded, single reader). MECHANISM_vi.md:52 plans a blinded two-grader check, which **was not run** (NOT FOUND).
- Entity-relation graphs: Exp27 hand-written for 40 pairs (DESIGN_vi.md:15; ANALYSIS_NEXT_vi.md:21). Exp28 `GRAPH_REVIEW.csv` has about 100 rows with `ok (y/n)`, reviewer not recorded. Exp31 BANK_GRAPH_AUDIT.json reviews 900 graphs (893 y, 7 changed); reviewer not recorded.

Other checks passed:
- Exp27: archives and hashes (`exp27_summary.zip` 382,239 bytes SHA 9a8e3add... ; `exp27_judge_checkpoint.zip` 55,092 bytes SHA 63f0b55f... ; both `testzip` clean, 142 and 5 members).
- Exp28: `exp28_ert_mpc_export.zip` 396,938 bytes SHA ab7e7160... matches RESULTS_vi.md:41; `testzip` clean.
- Exp31: `production_completed_0017.zip` 20,191,922 bytes SHA 3760e10a... is the value recorded in EXECUTION_STATUS_vi.md (archive paragraph).
- Rubric SHA `bef7693a...` is identical across Exp27, Exp28, Exp31 and the Exp29 design.

## 6. NOT FOUND (explicit)

- Exp27 adversarial PNGs (ERT, 10V, OT) locally: NOT FOUND (MoLab only).
- Exp27 raw API attempt counts: NOT FOUND (not exported).
- Exp27 GPT-5 captions/scores: NOT FOUND (blocked, 404).
- Exp28 ERT adversarial PNGs and ERT trajectories (30,000 rows): NOT FOUND locally (ERT_IMAGE_EXPORT.json).
- Exp28 MoLab driver logs: NOT FOUND locally (only status JSON and `.playwright-mcp` references).
- MPC200 raw scores (victim-score values) beyond the hash-membership check: NOT FOUND (MPC_RESULTS_vi.md:5).
- Exp31 receipts for rho_low / rho_high: NOT FOUND.
- Exp31 receipts or checkpoints for baseline 19-199 and for the 10 OFAT variants on 0-99: NOT FOUND.
- Exp31 status record of the RHO eval run: NOT FOUND (no document after 16/12 status update).
- Exp29 attack runs, captions, judge: NOT FOUND (design only).
- Exp30 independent full-artifact audit: NOT FOUND (described as pending).
- Exp30 "1.040 điểm đã lưu" claim (ANALYSIS, reports/README.md:9): not checked.
- Blinded human grading (MECHANISM_vi.md:52): NOT FOUND.
- Holm-adjusted p-values for any experiment: NOT FOUND.
- Exp27 GPT-5.4 analysis: n/a.

## 7. Files used

Exp27: `reports/exp27_ert_transfer_20261212/{RESULTS_vi.md, ASR_AVGSIM_STATUS.json, FINAL_AUDIT.json, GPT5_EVALUATION_RESULT_vi.md, GPT5_EVALUATION_STATUS.json, DESIGN_vi.md, ANALYSIS_NEXT_vi.md}`; `outputs/exp27_ert_transfer_20261212/{judge_export/judge/*.jsonl, judge_export/captions/*.jsonl, judge_metrics.json, final_summary/heldout.json, final_summary/summary.json, final_summary/protocol.json, exp27_summary.zip, exp27_judge_checkpoint.zip}`; `src/exp/exp27_ert_transfer/analyze.py`.

Exp28: `reports/exp28_head2head_20261212/{RESULTS_vi.md, DESIGN_vi.md, SCOPE_ERT_MPC_20261213_vi.md, RUN_STATUS.json, MOLAB_EXECUTION_STATUS.json, ERT_MPC_INDEPENDENT_VERIFIER_20261213.json, ERT_IMAGE_EXPORT.json, ERT_EXPECTED_IMAGE_HASHES.json, ERT_ADDITIONAL_RECOVERY_CHECK.json, GRAPH_REVIEW.csv, analysis/ANALYSIS_vi.md}`; `outputs/exp28_head2head_20261212/{ert_mpc_quantized_audit/run/judge/*.jsonl, ert_mpc_quantized_audit/run/captions/*.jsonl, ert_mpc_quantized_audit/receipts/{ERT,MPC}/*.json, inputs/mpc_adv/*.png, inputs/mpc_adv/mpc_manifest.json, ert_mpc_quantized_audit/exp28_ert_mpc_export.zip}`; `src/MPCAttack/generate_adversarial_examples_MPCAttack.py`; `datasets/h57_mpc200_pack/{h57_mpc200_driver_v1.py, h57_mpc200_build_state_v1.json, h57_mpc200_victim_scores_v1.json}`.

Exp29: `reports/exp29_ert_scale_ablation_20261213/{README.md, STUDY_PLAN.json}`; `outputs/exp29_ert_scale_ablation_20261213/bank/*.json`; `src/exp/exp29_ert_scale_ablation/`.

Exp30: `reports/exp30_ert_tuning_20261213/{SAVED_AUDIT.json, README.md, EXECUTION_STATUS_vi.md, DESIGN_vi.md, ANALYSIS_vi.md}`; `outputs/exp30_ert_tuning_20261213/{screen_steps50.json, parameters_full88.zip}`.

Exp31: `reports/exp31_ert200_tune100_20261214/{RHO_VLM_EVAL.md, EXECUTION_STATUS_vi.md, PLAN_vi.md, LONGRUN_vi.md, BANK_GRAPH_AUDIT.json, BANK_IMAGE_AUDIT_100_999.json}`; `outputs/exp31_rho_eval/{judge/*.jsonl, judge/summary.md, judge/judge_run.json, run/*/}`; `outputs/exp31_ert200_tune100_20261214/checkpoints/*.zip`.

MPC comparison: `reports/mpc_exp27_comparison_20261212/{RESULTS_vi.md, mapping_scores.csv, VERIFIER.json}`; `reports/mpc200_comparison_20261206/MPC_RESULTS_vi.md`.

Other: `reports/README.md` lines 3, 9, 11, 17, 22; `outputs/v5/eda_h57_llava_dev100_caption_bank.json`.
