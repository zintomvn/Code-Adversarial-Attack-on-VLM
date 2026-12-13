# Exp19 implementation spec (for the coding/verifying agents)

Repo root: `d:/University/Research/Graduation thesis/Experiments/Code-Adversarial-Attack-on-VLM`. Read `SKILL.md`, `AGENTS.md` and `DESIGN_vi.md` (same folder) first. The design is frozen: do not change arms, pairs, decision rules or the loss.

## Hard rules
- No model weights, no pretrained execution, no pip install locally. Local checks use fake encoders on CPU (torch is installed locally).
- No git commit/push. Do not edit existing files outside `src/exp/exp19_step_momentum/`, `reports/exp19_step_momentum_20261211/`, `outputs/exp19_step_momentum_20261211/`.
- No judge/LLM calls. No secrets. Do not try to drive a browser or start an MCP server: none is configured here. The user uploads the runner.

## Code: `src/exp/exp19_step_momentum/`
Base: `src/exp/exp15_18_support_optimization/attack.py` (arm `E16_OSRT_feasible_pixels`). Copy `core.py`, `models.py`, `vendor/historical_ladder.py`, `vendor/ladder.py` byte-identical (record sha256 of each against the original).

`attack.py`:
1. Arms: `E19_a1_m0` (alpha 1, mu 0), `E19_a2_m0` (2, 0), `E19_a1_m09` (1, .9), `E19_a2_m09` (2, .9).
2. Per-step science identical to E16: `SeededCrop(pair,'adv',True)` / `(pair,'target',True)`, gains from `random.Random(ladder.step_seed(pair,step,'photo'))` uniform(.5,1.5) 5x3, scales (.25,.5,1,2,4), no-grad full-forward feeding `model_weights` history then the crop rewards, G = -sum(w*r), O = mean over 3 models of f.o, each /5, fused target .6 image + .4 text per target crop, `orthogonal_source(eps 1e-4)`. `pair` for seeding is the FOA/dev id.
3. Update: if mu==0 direction=sign(g) else `m = mu*m + g/g.abs().mean().clamp_min(1e-20)`; direction=sign(m). `candidate = delta - alpha*direction`, then E16 projection: lower=max(-16,-source), upper=min(16,255-source). Same descent sign as E16.
4. Drop E16's heavy `measure`/`diagnostics` calls. Per-step log row (JSONL, flushed): pair_id, arm, step, elapsed_seconds, raw_losses G/O, grad_l2 G/O/total, cos_G_O, cos_prev (total g vs previous total g), sign_flip_fraction (applied direction vs previous direction, over pixels where both nonzero), zero_grad_fraction, updated_fraction (actual delta change != 0), D (fixed_distance_after, exactly E16 formula), rms, frac_ge15, rms_center112, rms_border16, rms_corner16, linf, mean crop cosine per model, and path_efficiency_25 every 25 steps = mean over pixels of |delta_t - delta_{t-25}| divided by mean over pixels of sum over the window of |actual step|.
5. Frozen panel every 10 steps plus step 1 (no_grad, no effect on RNG or histories): identity full image + 4 crops from `ladder.crop_rectangle(pair, 10_000+k, 'adv', 224, 224)` k=0..3, resized to 224 the same way SeededCrop does; target = fixed full-image fused target; panel_G = -mean over views of sum over models cos; panel_O = mean over views of mean over models cos with the orthogonal source direction for the fixed target. Log panel_G, panel_O, panel_total.
6. End: sharpness for r in {1,2,4}: 4 draws of +-r sign noise (private torch.Generator, seed from step_seed(pair,r*10+d,'exp19_sharp')), image clamped to 0..255, mean panel_total(noisy)-panel_total(clean).
7. Save PNG at steps 100/200/300 (`adv_s100.png`, `adv_s200.png`, `adv.png`; same rounding as E16 `save_image`), `receipt.json` (status, arm, pair, steps, sha256s, captions, elapsed, sharpness), quantized linf <=16 asserted. Resume = skip a pair/arm whose receipt is complete and PNG sha matches; otherwise rename the old trace and restart that run.
8. Guard: refuse pretrained execution unless linux + `/marimo` + cuda. Determinism flags as E16. Arguments: `--pairs`, `--arms`, `--steps` (3 smoke or 300), `--input-dir`, `--output-dir`, `--allow-downloads`. Loop pair outer, arm inner with control first.

`analyze.py` (pure stdlib+numpy; torch-free): reads the run folder, writes `summary.json` and `SUMMARY.md` with a per-pair x arm table and means at step 300 (D, panel_total, G, O, cos_G_O late, sign_flip late, path efficiency 201-300, rms, rms_corner16, frac_ge15, sharpness), paired differences vs `E19_a1_m0`, the DESIGN section 5 verdict per arm (PROMOTE / REJECT / UNCLEAR), and the parity check vs the stored E16 reference. "Late" = steps 201-300. Must work on partial results and say which runs are missing. Also one PNG figure if matplotlib is available (D, panel_total, rms, path efficiency vs step, mean per arm); never fail when it is not.

## Inputs: built by `build_bundle.py`
From `outputs/v5/dev100_clean_inputs.zip` (sha 3e8cda85...17d90) and `outputs/v5/eda_h57_llava_dev100_caption_bank.json` (sha 37397f35...cd0e): for pairs 0,10,11,12,18 and both roles extract the PNG (verify decoded RGB sha256 == bank `crop_rgb_sha256`) and the caption (verify `caption_sha256`). Reference values from `C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/raw_attack_complete/production/E16_OSRT_feasible_pixels/E16_OSRT_feasible_pixels/<pair>/trajectory.jsonl`: G, O, D at steps 1,2,3,50,100,200,300. Write `inputs.json` + `images/`.

## Runner: one self-contained file
`outputs/exp19_step_momentum_20261211/h57_ops_cur_zz<UTC>_exp19.py` (UTC tag as `20261211T....Z`), containing the base64 of the bundle zip (code + inputs) and its sha256. It must work by `exec(open(path).read())` from a marimo cell, with PYTHONSAFEPATH=1 and an inherited cell namespace (no reliance on `__file__`; keep names prefixed `_e19_`). Behaviour:
1. Print `DISPATCH <name>`; verify sha; unpack to `/marimo/exp19_step_momentum_20261211/`.
2. Pre-flight: imports torch, torchvision, transformers, huggingface_hub, numpy, PIL; cuda available; free disk. If a package is missing print `E19_MISSING_PACKAGES <names>` and stop. NEVER pip install.
3. If `status.json` shows a live run (heartbeat file < 180 s old): print the progress table only, do not relaunch. If complete: run analyze, print SUMMARY.md, show result zip path and an mo.download button (marimo import in try/except).
4. Otherwise launch a detached supervisor (`subprocess.Popen(start_new_session=True)`, logs to file, env with PYTHONPATH set to the code dir, HF cache = the first existing candidate that contains `models--openai--clip-vit-base-patch16` among `$HF_HUB_CACHE`, `/marimo/__marimo__/cache/*/hf_cache`, `~/.cache/huggingface/hub`, else a default under `/marimo/exp19_step_momentum_20261211/hf_cache`). Print `E19_LAUNCHED` and how to see progress (run the same cell again).
5. Supervisor: first prefetch the three pinned CLIP snapshots (allow downloads, inside MoLab, only the pinned revisions/files in `vendor/ladder.py`), then 3-step smoke on pair 0 with all 4 arms into a `smoke/` folder (finite losses, linf <= 16; parity of control step-1 G/O vs E16 reference within 1e-3 is recorded, not fatal), then two lanes in parallel: pairs [0,11,18] and [10,12]. Heartbeat + `status.json` every 20 s. When both end: analyze, build `exp19_results.zip` (logs, receipts, PNGs, summary; no weights), write status `complete` or `error` with the failing log tail, and exit so the GPU is free. A lane failure does not kill the other lane.

## Tests: `src/exp/exp19_step_momentum/tests/test_exp19.py` (unittest, CPU, fake encoders)
- control arm vs the ORIGINAL exp15_18 `attack_pair` (E16) with the same fake encoders, 5+ steps: byte-identical final PNG and equal G/O/D.
- momentum update formula, uncovered-pixel behaviour, alpha=2, projection bounds (including source 0 and 255).
- panel/sharpness do not alter the trajectory (RNG and histories untouched).
- resume/skip; analyze on partial and full synthetic data; each verdict branch.
- runner: compiles, bundle sha check, unpack, pre-flight message for missing packages, no relaunch with a live heartbeat (monkeypatch `/marimo` root to a temp dir; never launch real work).

## Verification
An independent Haiku verifier (not the coder) checks code vs DESIGN + this spec, re-runs all tests, tries edge cases, and writes `reports/exp19_step_momentum_20261211/exp19_verifier_v1.json` with pass/fail, findings and sha256 of every bundled file and the runner.
