# Exp28 — continuation contract: ERT versus MPC only

**User revision 2026-12-13: remove PRAF.** Current scientific scope is DESIGN_vi.md and SCOPE_ERT_MPC_20261213_vi.md. The original contract is preserved in IMPLEMENTATION_SPEC_WITH_PRAF_ORIGINAL.md.

Continue from artifacts, not by rerunning attacks: preserve and export old raw status/logs, 100 ERT and 100 MPC images/receipts, 300 captions per VLM, and 800 scores. Validate actual cohort/image hashes/epsilon/complete receipts and per-VLM shared clean-target reference before calling reduced scope complete. Missing/errors remain missing, never score zero. Reuse all valid paid cache; only genuinely missing items may be resumed inside MoLab under the previously authorized protocol. No PRAF repair, attack, caption or judge work remains in scope.

Use a separate pure-data analysis over ERT and MPC only: per-VLM and pooled AvgSim, ASR >=0.5 and >=0.7, 100 pair-cluster bootstrap 10,000 draws seed0, subsets0–19/20–59/60–99, H8 unchanged and H9=N/A. Four VLMs mean400 scores per method. Independent verifier must recompute and audit raw identities/counts/hash/epsilon. Keep the old failed/partial global status as historical evidence and publish a separate reduced-scope status; do not overwrite it with a false success.

Write RESULTS_vi.md, machine-readable comparison, per-pair CSV, durable data-URI ZIP/hash and audit receipt; update reports/README.md with verified results. No extra package is needed for pure analysis. All model-backed work stays in MoLab; no secret values in logs; no duplicate API/model run. The existing single-cell/20-second visible log rules still apply if work remains.

---

## Original three-method contract below — historical, superseded where scope differs

In particular, do not execute the PRAF requirements or use obsolete three-method totals from the following text for this continuation.

Design: DESIGN_vi.md in this folder (frozen). Objective: ERT (= Exp27 arm E27C) vs MPCAttack vs PRAF, same images, eps 16/255,
300 steps, same captioning and judge, one MoLab session.

## 0. Hard limits (copy into every coder/verifier prompt)
- The user's LOCAL machine: never download, cache or load pretrained weights; never run the runner, supervisor, attack, baseline,
  held-out, captioning or judge code locally; never spoof the MoLab guard. Tests with fakes and tiny random configs only.
- No pip install, no network, no secrets, no git commit, no API call. Never print or log keys.
- Write only in src/exp/exp28_head2head/, outputs/exp28_head2head_20261212/, reports/exp28_head2head_20261212/ (verifier JSON).
  Do not modify Exp26/Exp27 code or outputs, src/MPCAttack, src/PRAF-Attack (copy them into the bundle; patches go in the bundle
  as separate files with a recorded diff).
- Another session of the user's may work in this repo; if Exp28 files appear that you did not create, stop and report.

## 1. Cohort and inputs
Pairs 0..99 (100) from outputs/v5/dev100_clean_inputs.zip (224 center-cropped PNGs, same shas as Exp26/27) and the LLaVA bank
outputs/v5/eda_h57_llava_dev100_caption_bank.json. Graphs: pairs 0..19 from src/exp/exp26_cert/graphs.json (check captions), pairs 20..59 from reports/exp27_ert_transfer_20261212/graphs_20_59.json,
pairs 60..99 from reports/exp28_head2head_20261212/graphs_60_99.json (written by the main session; builder validates both like Exp27).
Baselines read the same 224 PNGs (write them into the folder layout each official script expects; record the mapping and shas).

## 2. Methods
- ERT: run src/exp/exp27_ert_transfer attack.py arm E27C_10V_ERT unchanged (copy byte-identical; COPIES_SHA256.json). Diagnostics
  panels every 100 steps to save time (logging only; assert the update is unaffected with a fake-model test).
- MPC: NO attack run (user 2026-12-12). Bundle the 100 saved MPC200 images outputs/exp28_head2head_20261212/inputs/mpc_adv/NNNN.png
  (NNNN = pair id) with mpc_manifest.json; the runner verifies sha256, 224x224 RGB and linf <= 16 against the clean source, then treats
  them as finished receipts. Remove the MPC attack code path, its surrogate prefetch and its progress counters.
- PRAF: src/PRAF-Attack/1_PRAF-Attack.py with config ensemble_5models, epsilon 16, steps 300, everything else default.
(MPC images are reused, see above.) Pin every surrogate repo to a full revision resolved inside MoLab and record it. All outputs: one adv.png per (method, pair),
quantized L-inf <= 16 checked against the clean source, sha recorded in a receipt.

## 3. Schedule
One supervisor (pattern of Exp27: guard, flock, heartbeat, live check before unpack, archive run/ on bundle change, attach loop every
20 s with mo.output.replace, never relaunch on re-run). Stages: prefetch -> smoke (pair 20, 3 steps, ERT and PRAF; finite, linf<=16)
-> attack lanes (3 lanes; interleave methods so every lane finishes both attack methods for its pairs; resume skips complete receipts)
-> held-out (siglip2-base @75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2, so400m @9fdffc58afc957d1a03a25b10dba0329ab15c2a3, clip-l336 @ce19dc91..)
-> captions (Exp27 captions.py protocol: Qwen3-VL-8B @0c351dd0.., InternVL3-8B-hf @259a3b64.., nf4; 100 clean targets + 300 adv per VLM; plus Gemma (section 3c) and GPT-5.4 (section 3b);
inside MoLab only, the runner may install exactly the approved packages of section 3d; anything else missing -> E28_MISSING_PACKAGES, stop that branch) -> judge (approved by the user 2026-12-12; the runner sets E28_JUDGE_APPROVED=1; the script still refuses without it)
(Exp27 judge code path and rubric eval_protocol_v32 sha bef7693a..., gpt-4o-mini, temperature 0) -> analysis -> exports.
Progress table: stage, k/100 runs per attack method (k/200 total), per lane method/pair/step and the method's own loss, held-out status, caption k/400 per VLM,
judge k/1200, log tail, errors.

## 3b. GPT-5.4 captioner (user request 2026-12-12)
Model id exactly "gpt-5.4" through the official OpenAI API with the key already in the MoLab environment (load it the same way the Exp27
judge runner did; never print, log or export it). Reuse the repo CaptionGenerator path that the Exp27 GPT-5 preflight used
(same prompt, image detail high, one sentence, no temperature, store false, the same retry policy, 404 not retried).
Preflight: ONE caption call on the clean target of pair 0 before any bulk call. If it fails, record the HTTP status and error code,
skip the GPT-5.4 branch, never substitute another model, and mark H8/H9 provisional. Cache by identity so a re-run never pays twice.
100 clean-target references + 300 adversarial captions. The judge stays gpt-4o-mini. Tests use a fake client only.

## 3c. Gemma-4-E4B captioner (user request 2026-12-12)
google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c, 100 clean-target references + 300 adversarial captions, same prompt,
greedy, 64 new tokens. Reuse the reader of datasets/h57_mpc200_pack/h57_mpc200_victim_captioner_v1.py and its config-pin override
(h57_mpc200_gemma_override_v1.py, sidecar). Separate venv (transformers 5.20.1, tokenizers 0.23.3, torch 2.11.0 as recorded there);
approved (section 3d), so the runner sets E28_GEMMA_INSTALL_APPROVED=1. If it cannot be built, skip Gemma and mark H8/H9
provisional. Never substitute another model.

## 3d. Approved installs and graphs (user, 2026-12-12)
Approved, MoLab sandbox only: a separate venv with transformers 5.20.1, tokenizers 0.23.3, torch 2.11.0 (plus the dependencies pip
pulls for them) for Gemma; bitsandbytes, accelerate, sentencepiece for the Qwen/InternVL environment. No other package without a new
approval. Graphs stay the existing hand-written-by-AI files (user decision); the user reviews them by hand before launch
(GRAPH_REVIEW.csv). The builder reads the graph JSON files at build time and records their sha256 in the protocol, so an edit after
review only needs a rebuild.

## 4. Analysis (analyze.py) and export
H8, H9 exactly as DESIGN section 3 (AvgSim averaged over the four VLMs per pair, paired by pair, cluster bootstrap 10,000 draws seed 0).
Also: ASR at 0.5 and 0.7 per VLM and pooled; subsets 0..19, 20..59, 60..99; GPT-5.4 alone; H8/H9 are PASS only if the 60..99 delta is also > 0; held-out M over clip-l336 + siglip2 + so400m (no method uses any of them as a surrogate);
reproducibility of ERT on 20..59 vs Exp27 (read Exp27 scores from outputs/exp27_ert_transfer_20261212/judge_export if bundled);
diagnostics: new-texture word rate (regex of ANALYSIS_NEXT P6, list frozen in code) and attribute-mismatch rate (colour words,
number words, quoted text present in the reference but absent or different in the candidate). SUMMARY.md in Vietnamese, short.
Export exp28_summary.zip <= 2 MB INLINE (mo.download with bytes, never lazy) containing summary, scores, captions, receipts,
held-out, protocol, figures; plus full/light zips with path, size, sha256. Runner name h57_ops_cur_zz<UTC from date -u>_exp28.py
(must sort after every existing h57_ops_cur_* in outputs/exp27_ert_transfer_20261212). MoLab root /marimo/exp28_head2head_20261212.

## 5. Tests
Port Exp27 runner/supervisor tests. Add: ERT copy byte-identical and same per-step update as Exp27 on fakes; baseline command lines
equal the spec flags; baseline input folder mapping matches the 224 PNG shas; receipts reject linf > 16; analysis H8/H9 boundaries
with synthetic scores; judge refuses without approval; summary zip <= 2 MB and inline; runner never relaunches on re-run.
