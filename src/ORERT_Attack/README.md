# ORERT Attack: Entity-Relation Transport against Multimodal Large Language Models

This repository contains the implementation of the ERT attack (Entity-Relation Transport on ten spatial views of a
CLIP surrogate ensemble), organised like [MPCAttack](https://github.com/LiYuanBoJNU/MPCAttack) and
[FOA-Attack](https://github.com/jiaxiaojunQAQ/FOA-Attack). It is a code reorganisation of the arm `E27C_10V_ERT` of
Exp27 (the ERT200 configuration): the algorithm, the random streams and the update are unchanged.

Surrogate CLIPs (B16, B32, Laion g-14; one backbone is also valid, e.g. `--clip_backbone B16`) do the optimising. The evaluated VLMs do the measuring: each VLM captions the
clean target image (its own reference) and the adversarial image, and a gpt-4o-mini judge compares the two captions.
The independent LLaVA caption bank is used only for the entity and text anchors of the attack, never as a reference.

```
ORERT_Attack/
├── generate_adversarial_examples_ERT.py   # entry point: get_args, run_attack, main
├── ERTAttack.py                           # per-pair attack: views, ERT local term, update
├── utils.py                               # seeds/crops, tensor helpers, image saving, bank loaders, snapshot check
├── surrogates/FeatureExtractors/          # Base, ClipB16, ClipB32, ClipLaion, Ensemble (EnsembleFeatureExtractorORERT)
├── ert_transport/                         # structure.py, solver.py, losses.py (the method-specific package)
├── resources/                             # graphs/graph_bank.json, captions/caption_bank.json, images/
├── tools/build_banks.py                   # rebuilds the two JSON banks from the text banks (CPU, no weights)
├── blackbox_text_generation.py            # VLM captions of clean targets and adversarial images
├── gpt_evaluate.py                        # gpt-4o-mini judge
├── requirements.txt                       # attack environment (pins of MPCAttack / FOA-Attack)
└── requirements_eval.txt                  # evaluation environment (Qwen3-VL, InternVL3, Gemma-4, GPT-5.4, judge)
```

## Requirements

Two environments, because the pins of MPCAttack / FOA-Attack (`transformers==4.49.0`) cannot load Qwen3-VL or
Gemma-4, which need `transformers` 5.x:

```bash
# attack: exactly the versions of MPCAttack / FOA-Attack (torch 2.6.0, transformers 4.49.0, ...)
conda create -n ORERTAttack python=3.10
conda activate ORERTAttack
pip install -r requirements.txt

# evaluation (captions and judge): the versions of the Exp27 / Exp28 MoLab runs (torch 2.11.0, transformers 5.20.1, ...)
conda create -n ORERTEval python=3.12
conda activate ORERTEval
pip install -r requirements_eval.txt
```

The Exp27/28/31 GPU runs used torch 2.11.0 and transformers 5.20.1. The pinned attack environment (torch 2.6.0,
transformers 4.49.0) can therefore give small numeric differences from the stored Exp27 results (CLIP attention
kernels, `resized_crop` backward on CUDA). Compare with a tolerance, not bit for bit.

CLIP weights are pinned (repository, revision, files) and are loaded **only on a Linux machine with CUDA** (MoLab);
loading refuses elsewhere (set `ERT_ALLOW_NON_MOLAB=1` to bypass this check on your own machine). The sha256 of every
pinned file is compared with the snapshot at load time: if the resolved blob file name equals the pinned sha256 (a
symlinked LFS blob, such as the 5 GB LAION weights) the file is accepted without being read; otherwise (a copied file,
another blob naming) its content is hashed in streaming 1 MiB blocks and compared with the pin. A mismatch raises
`SnapshotMismatch` with the file name, the expected and the actual hash. A missing pinned checkpoint is fetched only
with `--allow_downloads`.

Known risk on MoLab (not a prediction): the pinned stack above (python 3.10-era wheels, `numpy==1.26.4`,
`torch==2.6.0` cu124) may be unusable on the MoLab image. Earlier MoLab logs showed Python 3.13, and a Blackwell
sm_120 GPU needs a newer torch build than 2.6.0 cu124. The MoLab notebook decides by a real CUDA kernel probe and labels
the environment that produced each result. Results from the fallback stack test the code, not the pinned stack. No pin
is changed for this.

## Quick Start

1. **Prepare Data**

   Download the FOA datasets (the same link as MPCAttack/FOA-Attack) and arrange them as

   ```
   resources/images/bigscale/nips17/<i>.png        # source images
   resources/images/target_images/1/<i>.jpg        # target images
   ```

   (or pass `--cle_data_path` / `--tgt_data_path`). Pair `i` is the source and the target with the same numeric file
   name, not the i-th file in sorted order. Images are resized (shorter side 224, bicubic) and centre-cropped to 224.
   The banks cover pairs 0..999; the images may exist for fewer pairs (default `--pair_start 0 --pair_end 200`). A
   requested pair without images raises an error that asks for a smaller `--pair_end`.

   **Banks.** Both are JSON, keys are pair ids without padding (`"0"`, `"146"`), and the schema is also written at the top
   of each file.

   `resources/graphs/graph_bank.json` (`orert-graph-bank-v1`), copy of `datasets/graph_banks/graph_bank.json`:
   ```
   {schema, note, source_files, pairs: {"<id>": {target_caption, entities: [str, ...],
                                                   edges: [[source_idx, target_idx, relation], ...]}}}
   ```
   `resources/captions/caption_bank.json` (`orert-caption-bank-v1`), copy of `datasets/caption_banks/caption_bank.json`:
   ```
   {schema, role: "attack anchors only, never the evaluation reference", note, identity (LLaVA model, revision,
    prompt, decoding), identity_pairs_0_99, source_files,
    pairs: {"<id>": {source: {caption, caption_sha256, rgb_sha256 | null},
                     target: {caption, caption_sha256, rgb_sha256 | null}}}}
   ```
   `rgb_sha256` is the hash of the 224x224 RGB bytes the attack sees. It is checked against the loaded image before a
   pair is attacked, and against the clean target before it is captioned; `null` skips the check with a printed warning.
   All 1000 pairs currently carry both hashes. The graph of a pair is checked against its target caption. 20 pairs have no
   edge (for example 146), 19 of them have a single entity: for those the relation loss is zero and the attack uses the
   entity and scene terms only.

   Rebuild both files (and the copies in `resources/`) from the text banks, from the repository root:
   ```bash
   python src/ORERT_Attack/tools/build_banks.py            # add --check_only to validate without writing
   ```

2. **Generate Adversarial Examples**

    ```bash
    python generate_adversarial_examples_ERT.py --output ./ERT
    ```

   Every parameter below can be changed on the command line, for example
   `python generate_adversarial_examples_ERT.py --output ./ERT_rho45 --rho 0.45 --pair_start 0 --pair_end 20`.
   A single surrogate backbone: `python generate_adversarial_examples_ERT.py --clip_backbone B16` (the default
   `--ensemble` accepts it; `--no-ensemble --clip_backbone B16` is equivalent).
   Images are written to `<output>/img/<folder>/<id>.png`; a pair whose output file exists is skipped (resume).

3. **Evaluation**

   The evaluation is separated into two parts:

   1. generate descriptions of the clean target and of the adversarial images on the target blackbox model
   2. evaluate the Attack Success Rate (ASR) and the similarity score

   For the first part, run (in the evaluation environment):
   ```bash
   python blackbox_text_generation.py --output ./ERT --model_name qwen3_vl
   ```

   > Note1: the captions of the clean targets are written once to `descriptions_src_tgt/target_<model_name>.jsonl` and
   > reused. They are the reference of that same VLM. Each clean target is rebuilt at 224x224 and its pixel hash is
   > checked against `caption_bank.json` before it is captioned. A caption is kept exactly as the VLM wrote it
   > (strip only, newlines included). The adversarial captions go to `<output>/description/adversarial_<model_name>.jsonl`.
   >
   > **Caption file schema (JSONL).** One JSON object per line and per image; a newline inside a caption is JSON-escaped
   > (`\n`), so one record is always one physical line:
   > ```json
   > {"image": "0.png", "caption": "A dog holds a toothbrush.", "model": "Qwen/Qwen3-VL-8B-Instruct", "revision": "0c351dd0...", "rgb_sha256": "..."}
   > ```
   > `image` (file name) and `caption` (string) are required. `model` and `revision` are the pinned model id and revision;
   > `rgb_sha256` (clean-target records only) is the hash of the 224x224 pixels that were captioned. Token counts and EOS
   > flags are not written (the captioners return the accepted text only; a truncated or empty caption is an error, not a
   > record). The readers (`utils.read_records / read_descriptions`) reject, with the file and line number, a line that is
   > not valid JSON, is not an object, lacks a string `image` or `caption`, or repeats an `image`
   > (`blackbox_text_generation.py` exits with code 6, `gpt_evaluate.py` too).

   > Note2: `--model_name` is
   > `qwen3_vl` (Qwen/Qwen3-VL-8B-Instruct, nf4), `internvl` (OpenGVLab/InternVL3-8B-hf, nf4),
   > `gemma4_e4b` (google/gemma-4-E4B-it, bf16, open source, local in MoLab, pins checked at load) or
   > `gpt54` (GPT-5.4 through the OpenAI Responses API, closed source). Revisions are in the header of
   > `blackbox_text_generation.py`.

   > Note3: `gpt54` sends the images to an external service. It runs only with `ERT_API_CAPTION_APPROVED=1`, the key
   > comes from `OPENAI_API_KEY` or `api_keys.yaml` (git-ignored, key `gpt-5.4`), and the first call (the clean target of
   > the first pair) is a preflight: if it fails, the run stops and writes `<output>/description/gpt54_preflight.json`.
   > No other model is substituted.
   > ```bash
   > ERT_API_CAPTION_APPROVED=1 python blackbox_text_generation.py --output ./ERT --model_name gpt54
   > ```

   For the second part, run:
   ```bash
   E27_JUDGE_APPROVED=1 python gpt_evaluate.py --output ./ERT --model_name qwen3_vl
   ```

   > Note: the judge is gpt-4o-mini. It refuses to run unless `E27_JUDGE_APPROVED=1` is set. Provide the key through
   > `OPENAI_API_KEY`, or create `api_keys.yaml` (git-ignored) under the root:
   > ```yaml
   > gpt-4o-mini: "your_api_key"
   > ```
   > The key is never printed. A score is in [0, 1]; the success threshold is **0.5** by default
   > (`--success_threshold`). An HTTP 429 honours the `Retry-After` header before the retry.
   >
   > Before any judge call, `gpt_evaluate.py` re-checks the pixel hash of every clean-target record against
   > `--caption_path` (default `resources/captions/caption_bank.json`): a record without `rgb_sha256`, with a different
   > hash, or for a pair that is not in the bank stops the run (exit code 6) with nothing sent to the judge. A `null` bank
   > hash skips that pair with a printed warning.
   >
   > The variable is called `E27_JUDGE_APPROVED` because it is the approval flag of the Exp27 protocol (the frozen judge
   > rules this code was ported from); the name is kept for compatibility with those scripts and run records.

## Parameters

Defaults are the values used by Exp27 / ERT200. `get_args()` is the single source of the defaults.

| Group | Flag | Default | Meaning |
|---|---|---|---|
| Data | `--cle_data_path` | `resources/images/bigscale` | source images (ImageFolder root) |
| Data | `--tgt_data_path` | `resources/images/target_images` | target images (ImageFolder root) |
| Data | `--graph_path` | `resources/graphs/graph_bank.json` | entity-relation graphs per pair |
| Data | `--caption_path` | `resources/captions/caption_bank.json` | independent LLaVA bank (attack anchors; in the evaluation scripts only its clean-target pixel hashes are used) |
| Data | `--output` | `./ERT` | output folder |
| Data | `--pair_start`, `--pair_end` | 0, 200 | pair ids `pair_start <= i < pair_end` |
| Data | `--batch_size` | 1 | only 1 is accepted (one pair at a time) |
| Model | `--input_res` | 224 | only 224 is accepted (bank pixel hashes and the CLIP normaliser are fixed at 224) |
| Model | `--device` | `cuda:0` | device of the surrogates and the attack |
| Model | `--clip_backbone` | `B16 B32 Laion` | surrogate CLIPs, in this order |
| Model | `--ensemble` / `--no-ensemble` | on | `--ensemble` (default) accepts one or more backbones (`--clip_backbone B16` alone is valid); `--no-ensemble` needs exactly one. A single model is always wrapped by `EnsembleFeatureExtractorORERT` (one-element ensemble), so the attack path is unchanged |
| Model | `--allow_downloads` | off | fetch a missing pinned checkpoint (MoLab) |
| Optim | `--alpha` | 1.0 | step size of the sign update |
| Optim | `--epsilon` | 16 | L-inf budget (0..255 scale) |
| Optim | `--steps` | 300 | iterations per pair |
| Optim | `--seed` | 2023 | seeds the global RNGs and the per-step view streams |
| View | `--n_views` | 10 | views per step |
| View | `--scales` | `0.25 0.5 1 2 4` twice | brightness scale of each view (one value per view) |
| View | `--gain_range` | `0.5 1.5` | per-channel gain range |
| View | `--crop_scale` | `0.5 0.9` | area range of the random crops |
| Fusion | `--lam` | 0.6 | image weight (text weight is 1 - lam) |
| ERT | `--rho` | 0.3 | norm of the local gradient relative to the global one |
| ERT | `--lambda_rel` | 0.5 | weight of the relation loss L_R |
| ERT | `--rel_cost` | 0.5 | weight of the relation cost in the plan |
| ERT | `--rel_rounds` | 2 | relation rounds of the plan |
| ERT | `--heat_tau` | 0.5 | temperature of the entity grounding |
| ERT | `--entity_mass` | 0.6 | mass of the entity nodes (scene mass = 1 - entity_mass) |
| Solver | `--sinkhorn_eps` | 0.1 | entropic regularisation |
| Solver | `--sinkhorn_iters` | 30 | Sinkhorn iterations |
| Solver | `--adv_relax` | 0.5 | relaxation of the patch marginal |
| Misc | `--log_every` | 10 | print G, O, L_E, L_R, D every N steps (step 1 and the last step are always printed) |

The source and target tensors are brought to the Exp27 loader memory layout (`exp27_layout`: the values stay in H, W, C order, strides `(3, 1, 3W, 3)`) before the attack, because the DataLoader collate returns contiguous NCHW. Pixel values, dtype and the caption-bank pixel hash are unchanged; on CUDA the layout only selects the cuDNN kernel of the CLIP patch convolution, which rounds differently under TF32 (measured on MoLab), so using the Exp27 layout keeps the step-1 numerics equal to the Exp27 code.

## Tests

CPU only, no weights, no network:

```bash
python -m unittest discover -s tests -p "test_orert_attack.py" -v
```

## Acknowledgments

We sincerely thank [M-Attack](https://github.com/VILA-Lab/M-Attack), [FOA-Attack](https://github.com/jiaxiaojunQAQ/FOA-Attack)
and [MPCAttack](https://github.com/LiYuanBoJNU/MPCAttack) for their outstanding work.
