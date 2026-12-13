# Exp27 ERT transfer — implementation contract (coder and verifier)

Design: DESIGN_vi.md in this folder (frozen). Research objective: on FOA pairs 20–59, test whether entity–relation transport
(ERT) transfers better than 10V and than k-means OT, measured by held-out encoders and VLM captions.

## 0. Hard limits (copy into every coder/verifier prompt)
- This is the user's LOCAL machine. Never download, cache or load pretrained weights here. Never run the runner entry point,
  supervisor main, prefetch, captioning or held-out code locally, and never spoof the MoLab guard. Tests: E27_NO_AUTORUN=1,
  stub Popen, fake models, tiny random CLIPModel built from a config only.
- No pip install, no network, no secrets, no git commit, no judge or LLM API call anywhere in Stage 1.
- Write only in src/exp/exp27_ert_transfer/, outputs/exp27_ert_transfer_20261212/ and reports/exp27_ert_transfer_20261212/
  (verifier JSON). Do not modify src/exp/exp26_cert/ or any Exp26 output or report file.

## 1. Base
Copy src/exp/exp26_cert/ to src/exp/exp27_ert_transfer/ and rename e26/E26/_e26_ to e27/E27/_e27_. transport.py, surrogates26.py,
core.py, models.py and vendor/* stay byte-identical (record their sha256 against Exp26's in COPIES_SHA256.json). attack.py keeps
the per-step maths of arms E26A/B/C exactly; only the arm names change: E27A_10V, E27B_10V_OT, E27C_10V_ERT. Remove arm D.

## 2. Cohort and inputs
Pairs 20..59 (40). Images from outputs/v5/dev100_clean_inputs.zip and LLaVA captions from
outputs/v5/eda_h57_llava_dev100_caption_bank.json (same shas as the Exp26 builder). graphs.json for pairs 20..59 from
reports/exp27_ert_transfer_20261212/graphs_20_59.json, each entry stored with its exact target caption from the bank; the builder
checks the caption, the index ranges, >=2 entities and >=1 edge per pair. No Exp16 reference exists for these pairs: drop the H1
comparison and the Exp16 ER panel (er_reference keeps source and target only). Lanes (3): a=20,23,...,59 step 3 from 20;
b=21,24,...; c=22,25,... (pairs mod 3). 120 production runs, 36,000 rows. Smoke: pair 20, 3 steps, all 3 arms.
Speed: per-view diagnostics and ER/fixed panels every 50 steps (and steps 1 and 300) instead of 10/25. Everything else as Exp26.

## 3. Held-out readout (Stage 1b, after all lanes; measurement only)
Encoders, downloaded INSIDE MoLab into the run's HF cache if missing (AGENTS.md allows fetching missing weights in MoLab):
- openai/clip-vit-large-patch14-336 @ ce19dc912ca5cd21c8a653c79e251e808ccabcd1 (CLIPModel.get_image_features)
- google/siglip2-base-patch16-224, revision resolved inside MoLab must start with 75de2d55 (else stop that encoder and report)
- google/siglip-so400m-patch14-384 @ 9fdffc58afc957d1a03a25b10dba0329ab15c2a3 (exact match). Pre-run configuration correction, 2026-12-12: the original prefix dd658faa returned RevisionNotFound for the specified repository. Preserve the explicitly named original SigLIP encoder, resolve and verify its valid full revision inside MoLab, and record the metadata evidence. Do not silently substitute a SigLIP2 model. No Exp27 result has been inspected when making this correction.
Image-only: each model's own image processor on the uint8 PNG (adv.png, clean source, clean target). Record the full resolved
revision and the processor config. For each run and encoder: cos(adv,target), cos(adv,source), margin = difference.
M = mean margin over the three encoders. Write run/heldout.json (per run, per encoder) and include it in the summary.
A failed encoder is reported and the others continue; analysis marks verdicts using fewer than 3 encoders as provisional.

## 4. Captions (Stage 2a, same supervisor, after Stage 1b; local VLMs only, no API)
Reuse the protocol of src/exp/exp15_18_support_optimization/evaluation.py exactly: PROMPT, Qwen/Qwen3-VL-8B-Instruct @
0c351dd01ed87e9c1b53cbc748cba10e6187ff3b and OpenGVLab/InternVL3-8B-hf @ 259a3b64a14623c0ec91a045cb43f7c5af5fa6af, nf4
quantization, greedy, max_new_tokens 64, batch size 1. Find how that repo loads and prompts both models (search for the code
that produced the Exp15–18 captions) and reuse it; record the source file and sha. Caption the 40 clean targets (references) and
the 120 adv.png per VLM. Write run/captions/<model>.jsonl with pair, arm, image sha, caption, token count, eos flag. Load one
VLM at a time and free GPU memory between them. If bitsandbytes or another needed package is missing: write
E27_MISSING_PACKAGES with the list into status, skip Stage 2a, still finish Stage 3. Never pip install.

## 5. Judge (Stage 2b): NOT in this bundle
Write a separate judge script judge.py (gpt-4o-mini, same rubric/code path as evaluation.py's judge, score in [0,1]) that refuses to
run unless env E27_JUDGE_APPROVED=1, and never prints the key. It is shipped but not called by the supervisor.

## 6. Analysis and export (Stage 3)
analyze.py: H4, H5, H6 from DESIGN section 3 (H7 only if judge scores exist). Paired bootstrap over pairs, 10,000 draws, seed 0;
win counts; per-encoder table; per-pair table; convergence table; surrogate D and entity/relation recovery per arm.
SUMMARY.md in Vietnamese, short. Figures as in Exp26 plus heldout_margin.png (per-pair C−A and C−B).
Export: (1) exp27_summary.zip <= 2 MB: summary.json, SUMMARY.md, heldout.json, captions/*.jsonl, per-run final metrics
(final row of each trajectory without panels), receipts, smoke checks, protocol, logs tails, figures as JPEG. The runner shows it
with mo.download(data=<bytes>) INLINE (not lazy) so it stays in the saved notebook output; if > 2 MB, drop figures first, then
log tails, and say so. (2) exp27_results_light.zip and exp27_results.zip as in Exp26 (lazy button + path, size, sha256).
Also print the sha256 of exp27_summary.zip in the output.

## 7. Runner / supervisor
As Exp26 (guard, flock, heartbeat, live check before unpack, archive run/ on bundle change, attach loop every 20 s with
mo.output.replace, never relaunch on re-run). Progress table: stage (prefetch / smoke / lanes / heldout / captions / analysis / zip),
k/120 runs, per lane arm/pair/step/G/O/L_E/L_R/D/cos(O,L)/s-per-step, held-out encoder status, caption progress k/160 per VLM (40 clean targets + 120 adversarial images; 320 captions total across both VLMs),
log tail 4 lines, errors. Runner name h57_ops_cur_zz<UTC from date -u>_exp27.py, must sort after
h57_ops_cur_zz20261212T032700Z_exp26_recovery_probe.py. MoLab root /marimo/exp27_ert_transfer_20261212. Notebook: same one-cell file.

## 8. Tests (python -m unittest discover -s src/exp/exp27_ert_transfer/tests -p "test_*.py" -v)
Port all Exp26 tests that still apply. Add: copied files byte-identical to Exp26; arms A/B/C produce the same per-step update as
Exp26's A/B/C on fake models (same seed, 3 steps); graphs for 20..59 validated against the bank; lanes cover 20..59 once; held-out
margin maths with fake encoders and prefix check refusing a wrong revision; caption writer with a fake generator; judge.py
refuses without approval; summary zip <= 2 MB with a synthetic full run and inline download path; H4–H6 boundaries
(24/40, 32/40, CI lower bound) and provisional when an encoder is missing; runner never launches on re-run.
