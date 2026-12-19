# ORERT_Attack implementation report (17/12/2026)

Sections 1-6 describe round 1. Where they differ from the final state (file names, test count, deletions, evaluation models, class name, caption file format) the 'Round 2' and 'Round 3' sections at the end supersede them.

Scope: pure refactor of the arm `E27C_10V_ERT` (ERT200 configuration) into `src/ORERT_Attack/`, MPCAttack layout with FOA-style attack module. Nothing under `src/exp/`, `outputs/`, `reports/exp*` or another `src/` project was modified. No weight, network or API call was used (local machine; surrogates in tests are tiny random CLIPs).

## 1. Final tree

```
src/ORERT_Attack/
├── .gitignore                              api_keys.yaml, ERT/, descriptions_src_tgt/, __pycache__
├── README.md  requirements.txt
├── generate_adversarial_examples_ERT.py    set_seed, to_tensor, ImageFolderWithPaths, build_clip_models, run_attack, get_args, main
├── ERTAttack.py                            photo_gains, adv_rects, target_rects, build_views, target_views, project_update,
│                                           local_mix, build_text, prepare_context, target_directions, distance_to_fixed, attack_pair
├── utils.py                                require_molab, ensure_dir, step_seed, crop_rectangle, unit, orthogonal_source,
│                                           photo, crop, quantized_linf, save_image, rgb_sha256, load_graphs,
│                                           load_caption_bank, check_graph, load_api_keys
├── surrogates/__init__.py
│   └── FeatureExtractors/{__init__,Base,ClipB16,ClipB32,ClipLaion,Ensemble}.py
├── ert_transport/{__init__,structure,solver,losses}.py
├── resources/graphs/graph_bank.json        pairs 0..999 (round 2)
├── resources/captions/caption_bank.json
├── resources/images/.gitignore             (images are not stored; documented path)
├── blackbox_text_generation.py             caption stage (qwen3_vl, internvl)
└── gpt_evaluate.py                         judge stage (gpt-4o-mini)
tests/test_orert_attack.py                 77 CPU tests (round 2; 41 in round 1)
src/ORERT_Attack/tools/build_banks.py   rebuilds the two JSON banks from the text banks (round 2)
```

## 2. Old to new function map

| Exp27 | New |
|---|---|
| `attack.main` + argparse, `COHORT_PAIRS`, `load_inputs`, `check_graphs` | `generate_adversarial_examples_ERT.get_args / main / run_attack`, `utils.check_graph` |
| `attack.attack_pair` (arm `ert`) | `ERTAttack.attack_pair` (returns `adv`, `delta`, norms; saving is done by `run_attack`) |
| `attack.photo_gains / adv_rects / target_rects / build_views / target_views / project_update / local_mix` | same names in `ERTAttack.py` with `n_views, gain_range, scales, crop_scale, seed, epsilon, alpha, rho` as arguments |
| `attack.prepare_context`, text dict built in `attack.main` | `ERTAttack.prepare_context`, `ERTAttack.build_text` |
| `attack.target_directions`, `distance_to_fixed` | same names (D only on logged steps) |
| `attack.photo, crop, quantized_linf, save_image` | `utils.py` |
| `ladder().step_seed / crop_rectangle` (`vendor/historical_ladder.py`) | `utils.step_seed / crop_rectangle` (extra argument `seed`, default 2023) |
| `core.unit / orthogonal_source / gradient_cosine` | `utils.py` |
| `models.Surrogate` + `surrogates26.Surrogate26` (`encode`, `dense`, `text`, `single_text`; `phrases()[0]` merged into `text`) | `FeatureExtractors/Base.BaseFeatureExtractor` |
| `vendor/ladder.CLIP_SNAPSHOTS`, `REPO_ALIASES` | class constants of `ClipB16/ClipB32/ClipLaion` (`REPO, REVISION, FILES, ALIASES`) |
| fusion literals `.6 * image + .4 * text` | `Ensemble.EnsembleFeatureExtractorORERT.fuse` (`lam`, `1 - lam`; the class had an older name until round 3) |
| `transport.build_structure, patch_positions, view_positions, neighbour_lists, Structure, unit` | `ert_transport/structure.py` (`heat_tau`, `entity_mass` arguments; scene mass = `1 - entity_mass`) |
| `transport.feature_cost, sinkhorn, relation_cost, solve_plan` | `ert_transport/solver.py` (`PATCH_EXPONENT_CERT` becomes `patch_exponent(adv_relax, sinkhorn_eps)`; `solve_plan` has no `relation` flag, it is always relational) |
| `transport.local_energy, relation_loss` | `ert_transport/losses.py` |
| `captions.py` (qwen3_vl, internvl) | `blackbox_text_generation.py` |
| `judge.py` + `GPTScorer` of `vendor/eval_protocol_v32.py` | `gpt_evaluate.py` |
| `graphs.json` (20-59), Exp28 graphs (0-99), exp29 graphs | `resources/graphs/graph_bank.json` |
| caption bank dev100 (0-99) + exp29 bank (100-199) | `resources/captions/caption_bank.json` |

Removed (approved): arms A/B (`E27A_10V`, `E27B_10V_OT`), k-means (`spherical_kmeans`, `build_kmeans_structure`, `KMEANS_*`), `kappa_matrix`, `conflict_penalty`, `conflict_mass`, `plan_entropy`, `entity_recovery_vectors`, `CONFLICT_*`, `PATCH_EXPONENT_BALANCED`, token gradients `h_g/h_o`, `er_values`, `write_er_references`, `fixed_panel`, `per_view_pullbacks`, `view_diagnostics`, `coverage_fraction`, `save_grounding`, `trajectory.jsonl`, `ROW_FIELDS`, `build_protocol`, fingerprint/receipt/resume machinery, `load_inputs` hashing, `runner_template`, `supervisor`, `heldout`, `analyze`, `build_bundle`, old judge/captions (replaced), `Surrogate26`, `core.py` FGV2 helpers, `models.Surrogate.image/text(5 captions)`, `caption_centroid`.

## 3. Deviations from the Exp27 code (all outside the update)

1. `D` is computed and `G, O, L_E, L_R` are converted to floats only on logged steps (step 1, every `--log_every`, last step). Old code computed D every step. D never enters the update (test `logging_does_not_change_the_update...`: 4 vs 2 calls, identical image).
2. The old attack asked autograd for the token gradients as extra inputs (for the conflict log). Removed; gradients w.r.t. the views are the same graph, and the test shows the final image is bit-identical.
3. Intermediate images `adv_s100.png`, `adv_s200.png` (`SAVE_STEPS`) are no longer written (they belonged to the logging/diagnostic layer).
4. Inputs: old runs read PNGs from `inputs.json` (sha-checked). New runs read `datasets/.../nips17/<i>.png` and `target_images/1/<i>.jpg` with the MPC transform (Resize shorter side 224 BICUBIC, CenterCrop 224, RGB, float 0..255), selected by numeric id, and `run_attack` raises when the RGB sha256 differs from the caption-bank hash. Locally verified for all 200 sources and 200 targets (`test_image_pixels_equal_the_canonical_bank_hashes_for_pairs_0_to_199`), so the tensors are pixel-identical to the canonical PNGs.
5. `--seed` now also feeds `step_seed` (view/crop/gain streams); default 2023 gives the old streams (test c). The old `SEED` module constant is the default.
6. `solve_plan` takes `adv_relax` and computes the exponent; `ert_transport` functions take the constants as arguments (defaults equal Exp27 values, tested). Defaults are no longer bound at import time (the Exp31 note).
7. `Structure` no longer stores `heat` and `weights` (overlay only). `prepare_context` no longer stores `dense`, `pos_full`, `directions` (panel only) or `kmeans`.
8. Guard: model loading requires linux and CUDA (old: linux, `/marimo`, CUDA); `ERT_ALLOW_NON_MOLAB=1` bypasses. Added `--allow_downloads` (the old `--allow-downloads`), off by default; weights are looked up in the local cache first, as in `models.Surrogate`.
9. `--ensemble` is a `BooleanOptionalAction` (`--no-ensemble` for one backbone). Output file is `<stem>.png`; resume = skip when this file exists.
10. Judge: sequential loop with a local retry (4 attempts, backoff), no shared RPM/TPM limiter and no threads; threshold 0.5 as in MPC `gpt_evaluate.py` (the Exp27 protocol injected 0.3, but Exp27 never used the success flag). Rubric text is byte-identical to the frozen protocol (tested).
11. Captioner: ported prompt, nf4, sdpa/eager fallback, greedy, `max_new_tokens=64`, 256^2..512^2 pixels, truncated/empty caption as error, one image per call. The clean target is captioned on the 224x224 PNG (same pixels as the attack). The shared protocol file is not vendored; its relevant lines are inlined.

## 4. Tests

Command: `python -m unittest discover -s tests -p "test_orert_attack.py" -v`

Result (tail):
```
test_larger_step_budget_obeys_epsilon_and_domain ... ok
test_logging_does_not_change_the_update_and_d_is_computed_only_when_logging ... ok
test_steps_flag_controls_the_loop ... ok
test_three_steps_equal_exp27_arm_c_on_fake_models ... ok

----------------------------------------------------------------------
Ran 41 tests in 17.955s

OK
```
Coverage by item: (a) `DefaultTests` (constants of Exp27 transport/attack/ladder; every flag is read in code; no `range(300)`); (b) `TransportTests` (`build_structure`, `solve_plan` with relation, `local_energy`, `relation_loss`, positions: `torch.equal` on float64); (c) `RandomStreamTests` (`step_seed`, `crop_rectangle`, gains, rects, `project_update`, `local_mix`); (d) `test_three_steps_equal_exp27_arm_c_on_fake_models`: old `attack_pair` (arm `E27C_10V_ERT`) vs new `ERTAttack.attack_pair`, 3 steps, 3 tiny CLIPs, **bitwise equal final image** (`torch.equal`) on CPU; (e) logging test; (f) `JudgeTests` (refuses without `E27_JUDGE_APPROVED=1` for `{}`, `0`, `true`; no key exit 4; key never in stdout/stderr/score files; cache; prompt equals the frozen rubric); (g) `TreeTests` (tree, forbidden names, compile, no hydra/wandb, no images or weights stored). Extra: numeric pairing, duplicate ids, end-to-end `run_attack` with fake models (output names, resume, `--batch_size 2` refused, pixel-hash mismatch refused), surrogate equality with `Surrogate26` (`encode`, `dense`, hook removal), pinned snapshots equal `CLIP_SNAPSHOTS`, MoLab guard.

Not done here (rules): any GPU or pretrained-weight run. The MoLab smoke and parity of the plan (section 5) remain to be run by a subagent; bitwise equality was shown on CPU only.

## 5. Resources

- Graphs: all 200 present (source `src/exp/exp29_ert_scale_ablation/graphs/graphs_0000_0999.json`). Checked: target caption equals the LLaVA bank caption for every pair; entries equal Exp28 (0-99), Exp27 (20-59) and the Exp31 lossless file on `target_caption, entities, edges`. Pair 146 has no edge (`relation_eligible` false; same behaviour as Exp31: `relation_loss` returns 0). **Missing graphs: none. Missing captions: none.**
- Caption bank: pairs 0-99 from `outputs/v5/eda_h57_llava_dev100_caption_bank.json` (sha 37397f35...), pairs 100-199 from `datasets/caption_banks/exp29_llava_pairs100_999_caption_bank_v1.json` (identical to `outputs/exp29_.../bank/`). Each entry stores caption, caption sha256 and the canonical crop RGB sha256. Role: attack anchors only.

## 6. Questions for the user (kept the old behaviour or the safe default)

1. `utils.gradient_cosine` is in the tree you specified but nothing calls it now (it only served the removed diagnostics). Keep or delete?
2. Evaluation covers only `qwen3_vl` and `internvl` (local). Exp28 also used Gemma-4 and GPT-5.4; they are not ported (Gemma needs a separate venv, GPT-5.4 an API path). Add them?
3. Evaluation is targeted only (clean-target caption vs adversarial caption). MPC also scores source vs adversarial (untargeted) and captions the source; omitted because the benchmark rule has one reference. Add?
4. `BACKGROUND_PROMPTS` (4 phrases) stay constants in `ERTAttack.py`, not flags. Expose them?
5. The pinned CLIP files are used with `allow_patterns` only; sha256 values are stored as documentation and are not re-checked at load (as in Exp27). Verify on load?
6. `requirements.txt` uses lower bounds for `transformers`/`huggingface-hub` (Qwen3-VL needs >= 4.57; MPC pins 4.49.0). Confirm the MoLab versions before a long run.
7. The seed flag now also changes the view streams. If you need the old streams with another global seed, pass `--seed 2023`.


---

# Round 2 (17/12/2026)

All work is local and CPU only: no weight, no network, no API call, no real model/attack/caption/judge entry point was run. Allowed write areas only: `src/ORERT_Attack/`, `tests/`, `reports/orert_refactor_20261217/`, `datasets/graph_banks/graph_bank.json`, `datasets/caption_banks/caption_bank.json`. Note: `/datasets/` is git-ignored, so the two `datasets/` files stay local; the tracked copies are in `src/ORERT_Attack/resources/`.

## R2.1 Rename map (every old name with an underscore between OR and ERT becomes ORERT / orert)

| Before | After |
|---|---|
| `src/` folder of the old name | `src/ORERT_Attack/` |
| test file of the old name | `tests/test_orert_attack.py` |
| report folder of the old name | `reports/orert_refactor_20261217/` |
| text in README, PLAN, this report, tests, schema names (`or-ert-*`) | `ORERT_Attack`, `orert`, `orert-graph-bank-v1`, `orert-caption-bank-v1` |

Leftover check (grep and a test, `test_no_leftover_old_project_or_class_names_in_the_tree`): none (round 2 kept one class whose old name contained the substring only inside "Extractor" + underscore + "ert"; round 3 renamed it, see R3.1).

## R2.2 The 7 approved fixes

1. `--input_res` has `choices=[224]` (help: bank hashes and CLIP normaliser are fixed at 224); no dead branch remained.
2. `--batch_size` has `choices=[1]` (the ValueError branch in `run_attack` is removed). `--ensemble` stays `BooleanOptionalAction`; `--no-ensemble` needs exactly one `--clip_backbone` (checked in `get_args` and in `build_clip_models`); the single model is still wrapped by the ensemble class (`EnsembleFeatureExtractorORERT` since round 3), so the `fuse` path is unchanged (test: one-element ensemble gives the same `fuse`). Documented in help and README.
3. `BaseFeatureExtractor.forward(x)` returns `encode(x).global_` (unit global feature), so `ClipB16FeatureExtractor()(x)` works as in MPC.
4. (Superseded by round 3: JSONL records instead of `<file>: "<json string>"` lines, see R3.3.) Captions keep newlines exactly as Exp27 (strip only; no `replace("\n", " ")`). Because the MPC layout is one line per image, each line is `<file>: "<caption as JSON string>"` (lossless; `utils.read_descriptions/append_description`). `prepare_clean_target` computes the rgb sha256 of the 224x224 crop and compares it with `caption_bank.json` before the caption is made (mismatch: fatal `TargetPixelMismatch`, nothing captioned; `null` hash: printed warning, check skipped).
5. `gpt_evaluate.py`: on HTTP 429 the `Retry-After` header (seconds, duration or HTTP date) and `x-ratelimit-reset-*` are honoured (`retry_pause`, ported from `vendor/eval_protocol_v32.py` `SharedJudgeRateLimiter.on_retry` minus the shared limiter; Exp28 `judge.py` itself has no header handling, the Exp27/28 vendor protocol has). Tested with a real `openai.RateLimitError` carrying `retry-after: 11` (sleep >= 11.5).
6. `reports/.../build_resources.py` moved to `src/ORERT_Attack/tools/build_banks.py` and rewritten (text banks to the two JSON banks, CPU, no weights, `--check_only`).
7. `test_every_flag_is_used_by_the_code` is AST based for the three entry points: every `add_argument` flag of `get_args` must be read as `args.<name>` (or `getattr(args, "<name>")`) outside `get_args`; whitelist `UNREAD_FLAG_WHITELIST` is empty.

## R2.3 Approved deletions and explicit parameters

- Deleted: `utils.gradient_cosine`, `Ensemble.forward`, `Ensemble.get_text_features`, `utils.SEED / INPUT_RES / CROP_SCALE`. `step_seed(pair, step, purpose, seed)`, `crop_rectangle(pair, step, role, height, width, scale, seed)`, `crop(image, rect, size)` take everything explicitly; `ERTAttack` passes `args.seed / args.input_res / args.crop_scale`. `Ensemble(lam)` has no default. `get_args()` is the single source of defaults. The equivalence tests against `vendor/historical_ladder.py` pass the old constants explicitly. `BACKGROUND_PROMPTS` stay constants.
- Load-time integrity: `utils.verify_snapshot(snapshot, FILES)` is called in `BaseFeatureExtractor.__init__` before anything is built. Large LFS files: the blob a snapshot link points to is named by its sha256, so the name is compared (the 5 GB LAION weights are never read). Small files: hashed (<= 16 MB). A large file not stored under a sha256 name, a missing file or a different hash raises `SnapshotMismatch`. Tests: fake snapshot in a temp folder (match, changed content, missing file), fake blob names, and that a mismatch stops the load before `CLIPModel.from_pretrained` is called. Only a MoLab run can show that every pin equals the real LFS oid; if one did not, the load fails closed. (superseded by Round 4 R4.1: the 16 MB rule and the refusal were removed.)

## R2.4 JSON banks (pairs 0..999)

Files: `datasets/graph_banks/graph_bank.json`, `datasets/caption_banks/caption_bank.json`, copied byte-identically to `src/ORERT_Attack/resources/graphs/graph_bank.json` and `src/ORERT_Attack/resources/captions/caption_bank.json`. The two 200-sample files are deleted from `resources/` (round 1 copies kept for the comparison test in `reports/orert_refactor_20261217/round1_resources/`). Keys are numeric strings without padding, as the loader already used. Schemas are in the `schema`/`note` fields and in the README. `caption_sha256` is kept next to `rgb_sha256` (superset of the requested schema; the loader still checks it); `relation_eligible` is dropped (it equals `edges != []`).

Edges are parsed from `a -[relation]-> b` by mapping entity names to indices (names must be unique within a pair, else the build fails), in file order; `(khong co)` gives `[]`.

| Check (build time in `build_banks.build`, and as tests) | Result |
|---|---|
| text banks cover 0..999 once each, graph target caption equals caption-bank target caption | 1000/1000 |
| pairs 0..199: entities, edges, target_caption equal the graphs round 1 used (`round1_resources/foa_graphs.json`) | 200/200 equal |
| pairs 0..199: caption, caption_sha256, rgb_sha256 equal the bank round 1 used | 200/200 equal (source and target) |
| pairs 200..999: graph txt target caption == caption txt target == exp29 bank caption | 800/800; the source caption and the target rgb hash also equal the exp29 bank |
| all 1000 graphs equal the frozen `exp29 graphs_0000_0999.json` and the Exp31 lossless file; 0..99 equal Exp28, 20..59 equal Exp27 | 0 differences |
| pairs with both rgb hashes | 1000 (0..99 from the dev100 bank, 100..999 from the exp29 bank), none `null` |
| every pair has >= 2 entities | **no: 19 pairs have 1 entity** (146, 265, 279, 318, 343, 346, 361, 472, 528, 567, 668, 685, 780, 786, 833, 858, 914, 945, 979); entity counts: 1:19, 2:414, 3:467, 4:100 |
| pairs with 0 edges | 20: the 19 above plus 411 (2 entities, no relation); 146 included |

The single-entity graphs are the frozen ones (identical in Exp29/Exp31); nothing was changed. For them `relation_loss` is 0 (Exp31 behaviour).

Loader: `load_graphs/load_caption_bank` require the new `schema`; defaults `--graph_path resources/graphs/graph_bank.json`, `--caption_path resources/captions/caption_bank.json`; `--pair_start 0 --pair_end 200` kept. A requested pair without images raises `FileNotFoundError` ("... lower --pair_end ...") before any model is built; `rgb_sha256: null` skips the pixel check with a printed warning (tests for both).

## R2.5 Evaluation additions (sources)

`--model_name` choices in both scripts: `qwen3_vl`, `internvl`, `gemma4_e4b`, `gpt54` (the Exp28 names).

| Item | Value | Source |
|---|---|---|
| qwen3_vl | `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, nf4, sdpa, greedy, 64 new tokens | `exp28 captions.py MODEL_SETTINGS` (unchanged from round 1) |
| internvl | `OpenGVLab/InternVL3-8B-hf` @ `259a3b64a14623c0ec91a045cb43f7c5af5fa6af`, same decoding | same |
| gemma4_e4b | `google/gemma-4-E4B-it` @ `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, bf16, greedy (`do_sample=False, num_beams=1`), 64 new tokens, one image per call, `local_files_only`, no trust_remote_code; refuses unless processor ids (280 soft tokens, vocab 262144, image/boi/eoi ids 258880/255999/258882), parameter count 7941100832, frozen weights and config sha256 `a8f48abc...1405` match | `exp28 gemma_captioner.py`; the config hash was made with transformers 5.20.1 |
| gpt54 | `gpt-5.4` (no alias fallback), Responses API, `store=False`, `max_output_tokens=2048`, image `detail=high` as a base64 data URL, **no** `reasoning` and **no** `temperature` parameter, timeout 120 s, 5 attempts, random exponential wait 1..30 s, retry on connection/timeout, 408/409/429, >= 500; 404 and other 4xx not retried; client must point to `https://api.openai.com/v1`; first call is a preflight that stops the run on failure (record `gpt54_preflight.json` holds only HTTP status, code, type, param, request id) | `exp28 captions.py` (`make_openai_infer`, `load_openai_generator`, `OPENAI_*`); `GPT5_EVALUATION_PLAN_vi.md` / `GPT5_EVALUATION_RESULT_vi.md` (Exp27 GPT-5 attempt: 404 for `gpt-5-2025-08-07` and `gpt-5`, no substitution; the plan's `reasoning minimal` was dropped by Exp28 because newer GPT-5.x may reject it) |
| prompt | `Describe this image in one concise sentence, no longer than 20 words.` | all of the above |
| judge | `gpt-4o-mini`, rubric and `temperature 0`, `max_tokens 100`, 4 attempts, unchanged | round 1 / vendor protocol |

Rules unchanged: reference = that VLM's own caption of the clean target; the LLaVA bank is never a reference (it is only read for the pixel hashes). `gpt54` captioning needs `ERT_API_CAPTION_APPROVED=1` (exit 3 otherwise; `E27_JUDGE_APPROVED` does not unlock it) and a key from `OPENAI_API_KEY` or `api_keys.yaml` (`gpt-5.4`, `gpt54` or `openai`; exit 4 without); the judge keeps `E27_JUDGE_APPROVED=1`. Keys are never printed (tested). `--success_threshold` is an explicit argparse default of 0.5 with help text, covered by two tests. Tests use fake captioners, a fake OpenAI client and a fake `openai.RateLimitError` only. The constants of the port are compared with `exp28/captions.py` and `gemma_captioner.py` in `test_constants_equal_the_exp28_captioner_code`.

## R2.6 Requirements

- `requirements.txt` (attack): only what the code imports, exact pins that are identical in `src/MPCAttack/requirements.txt` and `src/FOA-Attack/requirements.txt`: `torch==2.6.0, torchvision==0.21.0, numpy==1.26.4, pillow==11.1.0, tqdm==4.67.1, transformers==4.49.0, huggingface-hub==0.28.1, tokenizers==0.21.0, safetensors==0.5.0, accelerate==1.4.0` (a test compares every pin with both files and checks that every third-party import is pinned; `yaml` is imported lazily by the evaluation scripts only).
- `requirements_eval.txt` (evaluation): Qwen3-VL and Gemma-4 cannot load on transformers 4.49.0, so the evaluation uses the MoLab stack of Exp27/28 from `MOLAB_PACKAGE_INSTALL_RECEIPT.json` and `MOLAB_BASE_INSTALL_RECEIPT.json`: `torch==2.11.0, torchvision==0.26.0, transformers==5.20.1, huggingface-hub==2.2.0, numpy==2.4.6, pillow==13.0.0, openai==3.35.0, bitsandbytes==0.51.0, accelerate==1.16.0, sentencepiece==0.2.3`, plus `tokenizers==0.23.3` (Exp28 IMPLEMENTATION_SPEC, Gemma venv) and, absent from the receipts, `tqdm==4.67.1` and `PyYAML==6.0.2` (MPC pins). Split documented in README and here.
- The Exp27/28/31 GPU runs used torch 2.11.0 and transformers 5.20.1 (`TUNING_RUN_STATUS_vi.md`). The pinned attack environment (torch 2.6.0, transformers 4.49.0) can give small numeric differences, so the MoLab parity test must use a tolerance. The bit-identical 3-step test here (CPU, current local torch) is unaffected and still passes.

### Compatibility of the attack code with torch 2.6.0 / transformers 4.49.0 / torchvision 0.21.0 (by reading, nothing was installed)

- `TF.resized_crop(..., antialias=True)` on tensors: `antialias` exists since torchvision 0.17, fine. `transforms.Resize(..., antialias=True)` in the CLIP normaliser: fine.
- `CLIPModel` / `AutoTokenizer` / `snapshot_download(local_files_only, allow_patterns)`: available in transformers 4.49.0 and huggingface-hub 0.28.1. The vision-layer hook accepts both a tuple (4.49) and a tensor (5.x) output; `get_text_features` is handled for both a tensor and an object with `pooler_output`; `dense()` only uses `layer_norm1`, `self_attn.v_proj/out_proj`, `post_layernorm`, which exist in 4.49.
- `torch.meshgrid(indexing=)`, `torch.maximum/minimum`, `torch.logsumexp`, `torch.autograd.grad`, `argparse.BooleanOptionalAction` (Python >= 3.9; README uses 3.10): no API newer than torch 2.6 is used.
- `.bin` weights (B16/B32) load with torch 2.6 and transformers 4.49 (`weights_only` default is satisfied by torch >= 2.6).

Risks: (a) numeric drift described above (CLIP attention kernels, `resized_crop` backward atomics on CUDA); (b) `openai==1.63.0` of MPC/FOA predates the Responses API, which is why the evaluation environment is separate; (c) `verify_snapshot` assumes the HF cache layout (symlink into `blobs/<sha256>`); on a copy without symlinks a large weight file is refused, not hashed; (d) the Gemma config hash is tied to transformers 5.20.1; another version refuses to caption; (e) the test suite was run with the local torch 2.12 / transformers 4.57.6 / openai 2.43, not with the pins. (Risk (c) is superseded by Round 4 R4.1: a copied file is now hashed in streaming blocks.)

## R2.7 Verification (local)

`python -m py_compile` on every file of `src/ORERT_Attack` and the test file: OK. `python -m unittest discover -s tests -p "test_orert_attack.py" -v`, tail:
```
test_larger_step_budget_obeys_epsilon_and_domain ... ok
test_logging_does_not_change_the_update_and_d_is_computed_only_when_logging ... ok
test_steps_flag_controls_the_loop ... ok
test_three_steps_equal_exp27_arm_c_on_fake_models ... ok

----------------------------------------------------------------------
Ran 77 tests in 42.626s

OK
```
The bit-identical 3-step test (`torch.equal` against Exp27 arm C) is unchanged and passes. New tests cover snapshot integrity, the JSON banks, the caption stage with fakes (gating, preflight, hash check, newlines, retry policy, Gemma pins), the judge additions (model names, Retry-After, newlines), the requirements, the flag AST check, the ensemble/input_res/batch_size flags, and the null-hash and absent-image paths.

## R2.8 Questions for the user

1. The ensemble class name contained the substring of the old project name; kept in round 2 (MPC naming). Resolved in round 3: renamed `EnsembleFeatureExtractorORERT` (user decision).
2. The brief expects every pair to have >= 2 entities; 19 pairs have one (list above) and 20 have no edge (the brief expected 146 among others: 146 is one). They are the frozen graphs (equal to Exp29/Exp31), so they were kept. Regenerate those graphs?
3. Caption files keep newlines through `"<json string>"` lines instead of raw text; raw lines cannot hold a newline. Acceptable, or prefer JSONL?
4. Model names follow Exp28 (`gemma4_e4b`, `gpt54`). Shorter aliases (`gemma4`, `gpt5.4`)?
5. `openai==3.35.0` and the Qwen/InternVL transformers version come from the Exp27 receipt (5.20.1); the Exp28 DESIGN says the non-Gemma env was 4.57.1. `requirements_eval.txt` follows the receipt for all four VLMs. Confirm on MoLab with `pip freeze` before a long run.
6. `--ensemble` with one backbone is still accepted (old behaviour); only `--no-ensemble` is strict. Make `--ensemble` require at least two?
7. `/datasets/` is git-ignored: the two JSON files there will not be committed; the copies in `src/ORERT_Attack/resources/` are the tracked ones.
8. The judge approval variable keeps its Exp27 name `E27_JUDGE_APPROVED`; the new GPT-5.4 captioning gate is `ERT_API_CAPTION_APPROVED`. Rename the first for consistency?

## MoLab package

Test package for the MoLab smoke and parity run (local build, CPU only; nothing was run on MoLab): `reports/orert_refactor_20261217/molab/` (notebook `orert_molab_smoke.py`, `compare_parity.py`, `reference_e27c.json`, `RUN_STEPS_vi.md`, `build_bundle.py`, `build_reference.py`) and the git-ignored `outputs/orert_molab_20261217/` (bundle zip and 2 MiB upload parts).

- Bundle `orert_bundle.zip`: 1,531,981 bytes, sha256 `784a95f0451f91c2bf34bb99a3fb426cb9e5e0d5babac6a59c1d921d1c32ca68` (one upload part of 1,531,981 bytes, below 2 MiB; rebuilt in round 5). Rebuilt after the pre-run verification fixes (retry isolation, smoke WARN_NUMERIC band, pid start-time check, guard without environment switch, PIL-less verdict).
- The notebook constant `BUNDLE_SHA256`, `RUN_STEPS_vi.md`, `orert_bundle.zip.sha256` and `parts/PARTS_MANIFEST.json` carry the same value; `build_bundle.py` rewrites the first two on every rebuild.
- `src/ORERT_Attack` is byte-identical inside the bundle (checked by `tests/test_orert_molab_prep.py`).

---

# Round 3 (17/12/2026)

Local, CPU only: no weight, no network, no API call, no MoLab. The ERT algorithm and numerics are unchanged: `test_three_steps_equal_exp27_arm_c_on_fake_models` (bitwise `torch.equal` against Exp27 arm C) still passes. `graph_bank.json` was not touched (user decision 2).

## R3.1 Class rename

`EnsembleFeatureExtractor_ert` became `EnsembleFeatureExtractorORERT` in `surrogates/FeatureExtractors/Ensemble.py`, both `__init__` exports, `generate_adversarial_examples_ERT.py`, the tests, the README tree line, `PLAN_vi.md` and this report. The MoLab files and manifests never contained the class name. Leftover check (`rg -i "or_ert|Extractor_ert"` over the repo without `skills/`, `outputs/`, `.git/`, `__pycache__`, `src/exp/`, `papers/`, `Baseline papers/`): no match; the rebuilt bundle (zip members) has none either. `test_no_leftover_old_project_or_class_names_in_the_tree` builds the old class name by concatenation, so the test file does not contain it.

## R3.2 Graphs

Unchanged (`resources/graphs/graph_bank.json` byte-identical to round 2).

## R3.3 Caption files are JSONL

- Files: `descriptions_src_tgt/target_<model_name>.jsonl` and `<output>/description/adversarial_<model_name>.jsonl` (the judge cache `scores_<model>.jsonl` and table `scores_<model>.txt` keep their names).
- Record: `{"image": <file name>, "caption": <string>, "model": <model id>, "revision": <revision>}`; a clean-target record also has `"rgb_sha256"` (hash of the 224x224 pixels that were captioned). Newlines inside captions are JSON-escaped, so one record is one physical line. Token count and EOS flag were never written (the captioners return the accepted text only), so they are not added; documented in the README.
- `utils.py`: `format_description(image, caption, **metadata)`, `append_description(path, image, caption, **metadata)`, `read_records` (full records), `read_descriptions` (image to caption), `CaptionFileError`. The reader rejects, naming `file:line`: invalid JSON, a non-object, a missing or non-string `image` or `caption`, an empty `image`, a repeated `image`. Blank lines are ignored; a missing file is empty (resume). The old `<file>: "<json>"` lines are rejected as invalid JSON.
- `blackbox_text_generation.py`: writes the records above; exit code 6 (`CAPTION_FILE_EXIT`) on a malformed existing file. The pixel check against the bank before captioning is unchanged.
- `gpt_evaluate.py`: new flag `--caption_path` (default `resources/captions/caption_bank.json`). New `verify_target_hashes`: before any judge call every clean-target record must have an `rgb_sha256` equal to the bank hash of its pair (a pair absent from the bank, a missing hash or a different hash is fatal; a `null` bank hash skips the pair with a warning). Malformed line or hash failure: `CAPTION_FILE_ERROR`, exit 6, no scorer call. `INCOMPLETE_EXIT` stays 5.
- Tests (new or changed): `CaptionFileTests` (round trip with `\n`, `\r\n`, quotes, unicode, trailing newline and metadata, one physical line per record; missing file and blank lines; 8 malformed-line cases with file:line; duplicates; metadata cannot override the required fields), judge tests (malformed and duplicate lines stop with exit 6 and zero scorer calls; wrong, missing, absent-pair and null hash), caption-stage tests (record content incl. `rgb_sha256`, model and revision; an old-format file stops the stage with exit 6).

## R3.4 One backbone with `--ensemble`

`--ensemble` (default on) with `--clip_backbone B16` alone already worked in `get_args` and `build_clip_models` (only `--no-ensemble` is strict); no behaviour change. Help text and README now say it explicitly, with an example. New test `test_single_backbone_with_ensemble_on_builds_a_one_element_ensemble_and_attacks`: default flags plus `--clip_backbone B16` give `ensemble True`, `build_clip_models` (fake extractor) returns `EnsembleFeatureExtractorORERT` of length 1, and a 2-step `attack_pair` with it respects the epsilon bound. The existing test for `--no-ensemble` is unchanged.

## R3.5 Names kept

Model names `gemma4_e4b` and `gpt54` (Exp28). The judge approval variable stays `E27_JUDGE_APPROVED`; the README and the `gpt_evaluate.py` header now explain that it is the approval flag of the Exp27 protocol, kept for compatibility. The GPT-5.4 caption gate is still `ERT_API_CAPTION_APPROVED`.

## R3.6 Verification and rebuilt MoLab bundle

`py_compile` on every `.py` of `src/ORERT_Attack`, the two test files and the MoLab folder: OK. `python -m unittest discover -s tests -p "test_orert_attack.py" -v`: Ran 86 tests, OK (77 in round 2). `-p "test_orert_molab_prep.py" -v`: Ran 34 tests, OK (skipped=1). Bundle rebuilt with `reports/orert_refactor_20261217/molab/build_bundle.py`:

- `orert_bundle.zip`: 1,531,181 bytes (one part, below 2 MiB), sha256 `49efe3aaf68e7fdcd9e144fac8f111e1e386db53b90537057e23aee867432b6f` (recomputed independently with `hashlib`; the concatenation of the parts gives the same hash; 37 members; every `src/ORERT_Attack` member is byte-identical to the working tree). (round 3 value, superseded by Round 4)
- The same value is in the notebook constant `BUNDLE_SHA256`, `RUN_STEPS_vi.md` (with the byte size 1.531.181), `orert_bundle.zip.sha256` and `parts/PARTS_MANIFEST.json`. Notebook `orert_molab_smoke.py` sha256 `c058a173114f26b47f17482a6663d3c6f899df7196bb68f36366c3a5ccfb66c7`.
- The 'MoLab package' section above quotes this same bundle (the round 2 build, 1,528,712 bytes, was replaced).

Not done: any MoLab, GPU, weight, network or API run. The evaluation scripts were exercised with fakes only.



---

# Round 4 (17/12/2026)

Local, CPU only: no weight, no network, no API call, no MoLab. The ERT numerics are unchanged: `test_three_steps_equal_exp27_arm_c_on_fake_models` (bitwise `torch.equal` against Exp27 arm C) still passes.

## R4.1 verify_snapshot (blocking fix)

`utils.verify_snapshot` rule per pinned file: (a) if the resolved blob file name equals the expected sha256, the file is accepted without reading the content; (b) otherwise the content is hashed in streaming 1 MiB blocks (`utils.file_sha256`, any size) and compared with the pin; a mismatch raises `SnapshotMismatch` with the file name, the expected and the actual sha256. A missing file raises `SnapshotMismatch`. The `SMALL_FILE_LIMIT` branch and the 'large file without a sha256 blob name' refusal are removed, so a filesystem without symlinks (the hub copies the file into `snapshots/`) or a different hub/Xet blob naming no longer rejects the correct snapshot. Tests (temp-dir fake snapshots; the old 'large file refused' test was replaced): blob named by the sha is accepted and `file_sha256` is patched to fail if called (no content read); another blob name falls back to hashing; plain copy with correct content passes; plain copy with wrong content fails and the message holds the name, expected and actual hash; missing file; streaming hash of a 5 MiB file (more than two blocks).

## R4.2 Progress line

`attack_pair` builds each progress line as one string and prints it with a single `print(line, flush=True)`, so tqdm or another writer cannot split a `pair:... step:...` line. The format is unchanged (the regex of `compare_parity.py` still matches). Test: with `builtins.print` recorded, every progress call has exactly one positional argument that fully matches the line pattern, and `flush=True`.

## R4.3 No raw exception text

In `blackbox_text_generation.py` the per-file error line is now `Error processing <file>: <ExceptionType>` plus the already filtered `last_error` fields (`http_status` as an integer, `code`, `type`, `param`, `request_id` only when `safe_token` accepts them) as JSON. The raw `str(e)`, which can echo key fragments, is never printed. Test: a captioner raising an error whose text holds an `sk-` style key; the output has the type name and `invalid_api_key`, and neither `sk-` nor the message text.

## R4.4 Documentation

README Requirements and `molab/RUN_STEPS_vi.md` stage S2 now state the known risk (not a prediction): the pinned MPC/FOA stack (python 3.10-era wheels, `numpy==1.26.4`, `torch==2.6.0` cu124) may be unusable on the MoLab image (Python 3.13 seen in earlier logs; a Blackwell sm_120 GPU needs a newer torch build); the notebook decides by the real CUDA kernel probe and labels the environment that produced each result; results from the fallback stack test the code, not the pinned stack. No pin was changed. The README integrity paragraph describes the new `verify_snapshot` rule. `ERT_ALLOW_NON_MOLAB` was not touched (open question to the user).

## R4.5 Verification and rebuilt bundle

`py_compile` on all `.py` of `src/ORERT_Attack`, the two test files and the MoLab folder: OK. `python -m unittest discover -s tests -p "test_orert_attack.py" -v`: Ran 92 tests, OK (86 in round 3). `-p "test_orert_molab_prep.py" -v`: see the tail in the round reply. Bundle rebuilt with `build_bundle.py`:

- `orert_bundle.zip`: 1,531,728 bytes (one part, below 2 MiB), sha256 `00407b0cf71147c89fd49e4ce993745fc97225fe0caaa99285d8da0c0234d09f` (recomputed independently with `hashlib`; the part concatenation gives the same hash; 37 members). Every `src/ORERT_Attack` member is byte-identical to the working tree, except the six test images, which come from `datasets/` by design.
- The same value is in the notebook constant `BUNDLE_SHA256`, `RUN_STEPS_vi.md` (byte size 1.531.728), `orert_bundle.zip.sha256`, `parts/PARTS_MANIFEST.json` and the MoLab package section above. Notebook `orert_molab_smoke.py` sha256 `0fdab5304939e41478806c62ed8b741b824ecc6a4439eee59f661882cf9803c1`.

Not done: any MoLab, GPU, weight, network or API run.


---

# Round 5 (17/12/2026)

Local, CPU only: no weight, no network, no API call, no MoLab. The ERT numerics are unchanged: `test_three_steps_equal_exp27_arm_c_on_fake_models` (bitwise `torch.equal` against Exp27 arm C) still passes.

## R5.1 Interrupted download is retried (`surrogates/FeatureExtractors/Base.py`)

`verify_snapshot(snapshot, self.FILES)` now runs inside the `try` of the `local_files_only` lookup. If the lookup or the verification fails (an interrupted first download leaves the snapshot directory with small files but without the weights), then: with `--allow_downloads` the pinned files are fetched with `snapshot_download(..., allow_patterns=...)` and verified again (a mismatch after a fresh download still raises `SnapshotMismatch`, so a real pin mismatch stays a stop condition); without `--allow_downloads` the original error is re-raised. The two failure texts stay distinct: `<file>: missing in the snapshot <dir>` versus `<file>: expected sha256 ..., actual ...`. Tests (fake snapshot directory, monkeypatched `snapshot_download`): incomplete local snapshot with downloads allowed gives one download then passes; incomplete without `--allow_downloads` raises the missing-file error and never downloads; wrong content after a download raises `SnapshotMismatch`; a complete local snapshot downloads nothing.

## R5.2 `load_api_keys` (`utils.py`)

A malformed `api_keys.yaml` raises `ValueError('api_keys.yaml is not valid YAML')`, raised outside the `except` block so no `YAMLError` is chained (the parser error quotes the offending line, which may contain a key fragment); a non-mapping file raises `ValueError('api_keys.yaml must be a mapping')`. Empty file and absent file still give `{}`. Test: a broken line holding a fake `sk-test-...` value, asserting the text appears neither in the exception string/repr nor anywhere in its `__cause__`/`__context__` chain.

## R5.3 `OpenAICaptioner.caption` (`blackbox_text_generation.py`)

`self.last_error = {}` at the start of every `caption()`, so fields of an earlier API error are not printed with a later non-API error (for example an empty caption). Test: a 401 error followed by an empty-caption `ValueError`; `last_error` is `{}` after the second call.

## R5.4 Documentation

`molab/RUN_STEPS_vi.md` S3 and S4: an interrupted download is retried automatically because the smoke and parity commands carry `--allow_downloads`; a `SnapshotMismatch` after a completed download is a real stop condition (report the file, change neither code nor pin).

## R5.5 Verification and rebuilt bundle

`py_compile` on every `.py` of `src/ORERT_Attack`, the two test files and the MoLab folder: OK. `-p "test_orert_attack.py" -v`: Ran 98 tests, OK (92 in round 4). `-p "test_orert_molab_prep.py" -v`: Ran 34 tests, OK (skipped=1, needs linux /proc and sh). Bundle rebuilt with `build_bundle.py`.

- `orert_bundle.zip`: 1,531,981 bytes (one part, below 2 MiB), sha256 `784a95f0451f91c2bf34bb99a3fb426cb9e5e0d5babac6a59c1d921d1c32ca68` (recomputed independently with `hashlib`; the part concatenation gives the same hash; 37 members). The 30 `src/ORERT_Attack` source members are byte-identical to the working tree; the only other members under that prefix are the 6 test-pair images copied from `datasets/` by design.
- The same value is in the notebook constant `BUNDLE_SHA256`, `RUN_STEPS_vi.md` (byte size 1.531.981), `orert_bundle.zip.sha256` and `parts/PARTS_MANIFEST.json`. Notebook `orert_molab_smoke.py` sha256 `b6edd3a218b613243d86c8a70616f4cf0d0d486d8972a6b5f77b7a995029cb9d`.

Not done: any MoLab, GPU, weight, network or API run.


---

# Round 6 (18/12/2026): Exp27 input layout

Local, CPU only: no weight, no network, no API call, no MoLab, no GPU run. The ERT numerics are unchanged on the CPU: `test_three_steps_equal_exp27_arm_c_on_fake_models` (bitwise `torch.equal` against Exp27 arm C) still passes.

## R6.1 Finding (from a read-only review with GPU evidence from MoLab S6; not re-measured here)

The Exp27 loader (`attack.py` `load_inputs`) builds the source and target as `torch.from_numpy(rgb).permute(2, 0, 1).float()[None]`, strides `(3, 1, 672, 3)` (values in H, W, C order). The ORERT DataLoader path returns contiguous NCHW, strides `(150528, 50176, 224, 1)`; `default_collate` resets the layout even if `to_tensor` has no `.contiguous()`. On CUDA the layout selects the cuDNN (TF32) kernel of the CLIP patch convolution of B16 and LAION g-14 and changes the step-1 numbers by about 1e-4 to 1e-3. Forcing `channels_last` `(150528, 1, 672, 3)` over-corrected: in the old code the target views are NCHW because `resized_crop` of the `(3, 1, 672, 3)` tensor returns NCHW, while the adversarial views stay `(150528, 1, 672, 3)`.

## R6.2 Fix

`generate_adversarial_examples_ERT.py`: new `exp27_layout(batch)` = `batch[0].permute(1, 2, 0).contiguous().permute(2, 0, 1)[None]` (ValueError unless the batch is `[1, 3, H, W]`); `run_attack` uses `img_src = exp27_layout(image_org).to(device)` and `img_tgt = exp27_layout(image_tgt).to(device)`. The `rgb_sha256` gate before it is unchanged (the hash is layout independent: `rgb_sha256` permutes to `(H, W, C)` and calls `.contiguous()`). `to_tensor` stays identical to MPC. No CLI flag (the layout is not a method parameter). README: two sentences before `## Tests`; no new row in the parameter table.

Tests (`tests/test_orert_attack.py`): `test_exp27_layout_matches_the_exp27_loader` (strides `(3, 1, 672, 3)`, float32, `torch.equal` with the Exp27 construction, equal `rgb_sha256`, adversarial views `(150528, 1, 672, 3)` and target views `(150528, 50176, 224, 1)` equal to the old module in strides and values, ValueError for a 2-image batch), `test_run_attack_hands_exp27_layout_to_prepare_context` (mocked models and `prepare_context`; both tensors `(3, 1, 672, 3)`), `test_three_steps_equal_exp27_with_the_exp27_input_layout_on_both_sides` (3-step fake-model old-vs-new equality, both sides with the Exp27 layout). Existing tests unchanged.

## R6.3 Diagnostic and control notebook

`molab_control/diagnose_step1.py`: `--layout {exp27, contiguous, channels_last}`, default (new code) `exp27`, which calls the real `gen.exp27_layout` on the loader batch; `--code old` with `--layout` is an error; `contiguous` and `channels_last` are kept as layout experiments. Meta now records the strides of source, target, target views, views and delta for both code bases; both adapters dump `step1.grad_x_g`, `step1.grad_x_o`, `step1.grad_x_l` (gradients at the views) so that the convolution backward can be separated from the pull-back to the pixels. `compare_control.py dumps` also reports per-quantity `groups` and `divergent_groups`.

`orert_molab_control.py`: S6 now runs `dump_old`, `dump_old_repeat` (old code twice, the noise of this GPU), `dump_orert` (new, Exp27 layout) and, behind a second switch, `dump_contiguous`; comparisons `cmp_old_vs_orert`, `cmp_old_vs_old`, optional `cmp_old_vs_contiguous`. The S6 gate is the confirmation switch, the S2 CUDA check and the unpacked bundle; it no longer needs S5. Operator order in `RUN_STEPS_control_vi.md`: S0, S1 (+ sandbox check), S2, S6, then S3a, S4a, S4b (3 steps), S5; S3d/S4d/S5c (300 steps, pairs 0 and 1) only on request. The document lists the expected outcome (identical in input, text, ctx, target views, tbar, obar, views, features, G, O, the three input gradients, plan, L_E, L_R; `pixel_*`, direction, delta_after, D identical or at the noise level of `cmp_old_vs_old`) and the decision rules A-D. Run-time figures in it are estimates, not measurements. The first dump in a fresh sandbox also downloads the checkpoints.

## R6.4 Bundle

New folder `outputs/orert_molab_control_20261220/` (the 20261218 and 20261219 folders are untouched). `build_control_bundle.py` takes the two changed members of the 17/12 base bundle (`src/ORERT_Attack/generate_adversarial_examples_ERT.py`, `src/ORERT_Attack/README.md`) from the repository and records them in the manifest (`members_overridden_from_repo`, with both hashes); all other base members stay byte-identical.

- `control_bundle.zip`: 2,187,911 bytes, 58 members (57 files and `manifest.json`), sha256 `1698e47d275f8ef9ec6588f7ed2bf102e8c14f0e2da97fc58171135cfd6de894` (recomputed independently with `hashlib`; the two parts concatenate to the same hash).
- The same sha256 is in the notebook constant `BUNDLE_SHA256`, `RUN_STEPS_control_vi.md` (byte size 2.187.911), `control_bundle.zip.sha256`, `parts/PARTS_MANIFEST.json` and `BUILD_REPORT.json`. Notebook `orert_molab_control.py` (uploaded separately) sha256 `e7e8991d05fd75ee5403d839b536c571822dcff65e3ad070d4cd5e66addd2c28`.

## R6.5 Tests run (local, CPU)

`test_orert_attack.py`: Ran 101 tests, OK (98 before this round plus the three new ones). `test_orert_molab_control_prep.py`: Ran 74 tests, OK (skipped=1, needs linux /proc and sh); updated: default new layout `[3, 1, 672, 3]`, `--layout contiguous` `[150528, 50176, 224, 1]`, with the fake CPU models `compare_dumps(old, new)['all_identical']` is True for the default, the new commands and labels, S6 gating without S5, the bundle override of two members, the RUN_STEPS tokens. `test_orert_molab_prep.py`: 34 tests, OK (skipped=1); one edit there: `test_src_is_byte_identical_to_the_working_tree` now skips the two files that this round changed after the 17/12 bundle was built (they are checked in the control bundle test instead).

## R6.6 Not verified

Nothing was run on a GPU after the fix. Whether `exp27_layout` makes step 1 identical to the old code on CUDA (cuDNN kernel choice, TF32), whether `cmp_old_vs_old` shows any noise, and whether the 3-step and 300-step results then agree are open until S6 and S3a-S5 are run on MoLab. The CPU test of identical dumps uses a fake random surrogate and says nothing about the CLIP kernels.

## R6.7 Addendum after two independent reviews (20/12/2026, local, CPU only)

Both reviewers' claims were verified in the files before editing; all of them were correct.

- `compare_control.py` `compare_dumps`: an item present in only one dump (either direction) is now a divergence (`status: missing`, reason `missing in A` or `missing in B`, `identical: False`, enters `divergent_groups`, sets `first_divergent` and `all_identical=False`); a different shape (or a recorded dtype) with equal bytes is no longer counted identical. Before, a missing item was skipped and items only in B were never looked at, so `all_identical` could be True falsely (decision rule A). New tests: missing in B, missing in A (and the reverse), shape mismatch with equal bytes, dtype mismatch, all identical still True.
- S7 cell prints the member names of the results zip (`namelist()`, names only, at most 400 shown) next to size and sha256.
- S6 has a retry button (`retry S6 after a failure (max 2 attempts)`, same gates as S3a: confirmation switch, S2 check, unpacked bundle; the cap of 2 is in `launch_job`).
- `diag_command`: steps are chained with `;`, each dump ends with `|| rc=1`, each comparison runs only if both of its dump files exist (`[ -f a ] && [ -f b ] && ... || rc=1`), the subshell ends with `exit $rc`. A failed `dump_orert` no longer prevents `cmp_old_vs_old`, and the job is still recorded as failed (the exit file holds 1). A shell test with a fake python checks both outcomes.
- `diagnose_step1.py`: the TF32 flags are recorded before the code under test is imported and again after `run_old`/`run_new` (`tf32_after_run`, `tf32_changed_by_code`).
- Labels: S3a (the first CLIP load, S6 when it runs first, downloads the checkpoints), S6 switch (three loads, four with the contiguous dump, estimate up to 10 min), intro (job-state JSON plus /proc start time instead of pid file lock), RUN_STEPS (results zip about 3.6 MB with S6 dumps, 5-5.5 MB with all optional stages, estimates, cap 8 MB).
- RUN_STEPS: `dump_contiguous` must be switched on before the first S6 press (a done job is never relaunched); new decision rule E (divergence in `input.*`, `text.*` or `ctx.*` before the layout-sensitive items: stop and report, no further stage); rules A-D kept; S6 time is an estimate, up to 10 min (each dump reloads 3 CLIPs, about 6.7 GB cache read).
- The `orert_selftest_hook` seam (sys.modules) was removed from the control notebook. The tests did not need it: `run_setup` in `tests/test_orert_molab_control_prep.py` now monkeypatches `pathlib.Path` (subclass mapping the string `/marimo` to the temp base) and `sys.platform` around the one call of the setup cell, so the real guard runs; a test asserts the notebook text has no `orert_selftest_hook` or `sys.modules`. The obsolete smoke notebook `molab/orert_molab_smoke.py` (outside this task's scope) still has the seam; it must not be reused.
- `tests/test_orert_molab_prep.py` `test_src_is_byte_identical_to_the_working_tree`: the blanket skip of the two changed files is replaced by a hash chain (member hash in the 17/12 bundle equals `base_sha256` of the control manifest; the working-tree file equals `bundle_sha256`); the docstring states that the 17/12 bundle and the smoke notebook are obsolete (no `exp27_layout`) and must not be reused.
- Control bundle rebuilt into `outputs/orert_molab_control_20261220/` (old parts removed by the builder, then rewritten): see `BUILD_REPORT.json`; the figures quoted in R6.4 are superseded by the ones there (2,188,323 bytes, 58 members, sha256 `bbcc8cbd7da1dc480cad07bef311ccfaf45c2afdf9cd164f291eb3b95806598d`, recomputed independently and from the concatenated parts). Notebook `BUNDLE_SHA256`, RUN_STEPS (byte size), `.sha256`, `PARTS_MANIFEST.json`, `BUILD_REPORT.json` agree.

Not verified: nothing was run on a GPU or on MoLab; the new `compare_dumps` rules and the `diag_command` shell logic are CPU contract checks only.
