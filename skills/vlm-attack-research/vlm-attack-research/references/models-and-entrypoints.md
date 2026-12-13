# Models, pins and entrypoints

Extracted by a subagent from the repo on 2026-11-28; verify against the file cited before relying on a pin. `DR` = `outputs/dual_model_research_20261113/dataset_reset_20261114`. UNKNOWN means not found, not guessed.

## Model registry
| Role | Model | Pin / setting | Source |
|---|---|---|---|
| Victim A | Qwen/Qwen3-VL-8B-Instruct | rev 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b, transformers 4.57.1 | `DR/h57_victim_caption_runner_v1.py` PINS['qwen'] |
| Victim B | google/gemma-4-E4B-it | rev 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c, transformers 5.14.1 (5.20.1 accepted) | same, PINS['gemma']; `DR/h57_osrt_dta_admission_v1.json` |
| Victim decoding | greedy, bf16, sdpa, max_new_tokens 4096, SEED 1234 | | `DR/h57_victim_caption_runner_v1.py` |
| Construction surrogates (FOA) | openai/clip-vit-base-patch16, clip-vit-base-patch32, laion/CLIP-ViT-G-14-laion2B-s12B-b42K | HF `main`, no pin; S2PA-worker list UNKNOWN (ClipL336 also exists) | `src/FOA-Attack/config/attack_foa_baseline_v1.yaml`, `surrogates/FeatureExtractors/` |
| Held-out standard | google/siglip2-base-patch16-224 | commit 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2 | `DR/h57_osrt_dta_admission_v1.json` |
| Held-out extra | google/siglip2-so400m-patch16-384 (commit dd658faac399427308559e2c3ac1e99cbe43845d); openai/clip-vit-large-patch14-336 (pin UNKNOWN) | | same; `ClipL336.py` |
| Caption bank | llava-hf/llava-1.5-7b-hf | revision UNKNOWN | `DR/h57_osr_worker_v3.py` |
| Diffusion variants | stable-diffusion-v1-5/stable-diffusion-v1-5 | commit 451f4fe16113bff5a5d2269ed5ad43b0592e9a14; img2img, strengths .30/.45/.60/.75, guidance 7.5, 40 steps, fp16, generator seeds 1-4 | `DR/h57_dta_v3_variants_worker_v1.py`, `DR/h57_osrt_dta_pins_v1.json` |
| H57 refiner | Qwen/Qwen3-VL-30B-A3B-Instruct | revision UNKNOWN; J(x)=l(y_t)-0.25 l(y_s) | `reports/h57_method_for_thesis_20261102.md` |
| Judge | gpt-4o-mini-2024-07-18 | temperature 0, `GPTScorer` rubric | `DR/h57_osrt200_judge_model_evidence_v1.json` |

Seeds: FOA 2023; S2PA family RUN_SEED 0, 300 steps; FOA attack env Transformers 4.49.0 vs local-VLM env 4.57.6; kmeans-pytorch pinned to commit f7f36bd1cb4e3a761d73d584866d0a9c6b4d2805 (`src/FOA-Attack/config/README.md`).

## Entrypoints by stage
- **Pair manifest**: `DR/evaluation200_dev100_plus_remaining100_manifest.json` (dev100 ids 0-99 plus 100 frozen from remaining900). Dev clean inputs `DR/dev100_clean_manifest.json`.
- **Construct**: FOA `src/FOA-Attack/generate_adversarial_samples_foa_attack.py`; S2PA family `DR/h57_osr_worker_v3.py` (arms S2PA, S2PA_OSR05, S2PA_OSR10, S2PA_OSRT10, S2PA_PR10); DTA `DR/h57_osrt_dta_worker_v4g.py`; fixed200 driver `DR/h57_osrt200_driver_v1.py`; COV `DR/eda_h57_cov_worker_e31.py`; MPC `src/MPCAttack/generate_adversarial_examples_MPCAttack.py` (commit in `UPSTREAM_COMMIT.txt`).
- **Held-out readouts**: `DR/h57_clip_readout_fresh_osrt10_v1.py`, `DR/h57_clip_readout_tier1_osrt10_v1.py`.
- **Victim captions**: runner `DR/h57_victim_caption_runner_v1.py`; per-run captioners `DR/h57_osrt200_victim_captioner_v1.py`, `DR/h57_osrt_dta_fresh_victim_captioner_v2.py`.
- **Judge and analysis**: `DR/h57_osrt200_victim_scorer_v1.py`, `DR/run_osrt200_judge_and_analyze.sh`, `DR/h57_osrt200_combined_analysis_v1.py`.
- **Admissions and pins**: `DR/h57_osrt200_admission_v1.json`, `DR/h57_osrt_dta_admission_v1.json`, `DR/h57_osrt_dta_pins_v1.json`, `DR/h57_cov_native_comparison_admission.json`.

## Arm definitions (where defined)
S2/PA/OSR/OSRT10/S2PADc and the loss formulas: docstring of `DR/h57_osr_worker_v3.py`. DcF/DgF configs (lambda, anchor, local weights): `ARM_CONFIG` in `DR/h57_osrt_dta_worker_v4g.py`. H57: `reports/h57_method_for_thesis_20261102.md`. COV: `reports/h57_target_driven_coverage_candidate.md`. G3: `baselines_for_comparison` in `DR/h57_osrt200_admission_v1.json`.
