# Stage 1–2 caption banks

FINER object/attribute/relation extraction and indexed concept replacement are
available through `--concept_extractor finer_oar`. See
[the FINER guide](README_FINER.md) for diagnostic modes, checkpoints, few-shot
provenance and global CLIP top-K mining. The legacy default described below
remains available until the real-model pilot gate passes.

The CLI defaults to the semantic caption pipeline with equal middle/last text
layers. The optimizer uses MPCAttack InfoNCE with crop averaging. The earlier
[paired loss](README_SEMANTIC_OPTIMIZATION.md) and
[negative bank loss](README_NEGATIVE_LOSS.md) are documented as experiments.
The original Stage 1–2 implementation notes below describe the bank pipeline.

Latest real-model pilot on MoLab (2026-11-08): Qwen3-VL-8B-Instruct completed
10/10 image pairs with K=10 source captions, target captions, semantic negatives
and replacement negatives per pair. Both image-verification stages are removed.
See [the Qwen3-VL-8B pilot report](molab/PILOT_REPORT_QWEN8B_NO_VERIFY_2026-11-08.md).
The [earlier Qwen3-VL-4B report](molab/PILOT_REPORT_2026-11-08.md) is retained
for historical comparison.

`generate_adversarial_examples_MPCAttack.py::run_attack(args)` now prepares the
banks before initializing perturbations. Existing functions are extended at
their integration points; `run_old_attack` remains available.

## Interfaces

Implementation: `caption_pipeline.py`. Every public function/class documents its
inputs, outputs, tensor shapes, retry behavior, and role in the pipeline.

| Interface | Purpose |
| --- | --- |
| `Qwen3VLBackend.generate_json(prompt, images)` | One frozen Qwen3-VL for image and text tasks |
| `CaptionBankGenerator.create_caption_bank(source_image, target_image, prompt, k)` | K unique source captions and K unique target captions |
| `NegativeSampleGenerator.decompose_concepts(positive_caption, prompt, n_limit)` | Literal concept phrases from a positive caption |
| `ConceptSelector.select_concept_words(concepts_list, positive_captions, n)` | Top N concepts using surrogate ablation scores |
| `NegativeSampleGenerator.generate_negative_samples(...)` | K hard negatives and their scores, using `semantic` or `replace` |
| `SurrogateTextEncoder.encode(texts)` | One `[K, D_backbone]` tensor per CLIP backbone |
| `Stage12Pipeline.run(source_image, target_image)` | Full Stage 1–2 result for one image pair |
| `prepare_stage12_batch(...)` | Per-pair results, saved JSON, and mean text features for the old fusion |

`Stage12Result` contains `source_captions`, `target_captions`,
`neg_text_captions`, `concepts_list`, ranked `concept_candidates`,
`negative_scores`, `source_text_vectors`, `target_text_vectors`, and
`neg_text_vectors`. In `run_attack`, `stage12_results` is a list of these results,
one per batch element. Each result contains K captions per bank. The local
`neg_text_captions` variable is therefore `[B][K]`; for one image use
`stage12_results[index].neg_text_captions`, a `list[str]`.

## Selection and validation

- Target captions are positives. Source and target images are captioned
  independently to avoid mixing facts between them. The VLM sees the same
  resized/center-cropped image view used by the attack, in RGB.
- Caption generation uses an image-conditioned prompt and retries invalid or
  duplicate JSON output. There is no separate image-grounding verifier;
  hallucinations remain possible and saved banks need manual quality assessment.
- Concepts must appear literally in the positive caption. Their importance is
  `mean(1 - cosine(f(caption), f(caption_without_concept)))` over matching target
  captions and CLIP backbones. Subject/object priority is measured, not hardcoded.
- `semantic` asks Qwen to suggest semantically incompatible concept replacements
  using source captions, target captions and selected concepts as context.
- `replace` asks Qwen for lexical replacement phrases. Both modes reconstruct
  the negative from the indexed positive and one changed literal span, reject
  unchanged positives and duplicates, and do not verify against the target image.
- Generate up to `K * negative_pool_multiplier` proposals per attempt. Retain
  the K structurally valid negatives with highest mean cosine similarity to the target
  caption bank, weighting backbones equally. This is candidate mining rather
  than continuous text optimization.
- Bounded retries raise a clear error when fewer than K valid examples remain.
  Banks are never silently padded. Source/target dataset lengths must match;
  pairing follows their existing sorted ImageFolder order.

All K embeddings are preserved in memory. The existing image/text fusion uses
the mean over K per backbone. The image InfoNCE objective is unchanged; optional
negative-caption loss uses the individual target and negative vectors (see the
experiment linked above). Layer/token/dimension selection and Stage 6 concept
losses are outside the Stage 1–2 bank implementation.

## Run

Use a project environment containing the original surrogate dependencies and a
Transformers version supporting Qwen3-VL. `requirements.txt` now requires
Transformers 4.57 or newer within 4.x and compatible tokenizers/hub versions,
replacing the copied 4.49.0 pin. An existing environment can upgrade the relevant
dependency with:

```powershell
python -m pip install 'transformers>=4.57,<5'
```

Qwen model/processor handling follows the
[official Transformers documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_vl).
No models are downloaded by the tests. Normal execution loads the specified
Qwen weights and the selected CLIP backbones. `--caption_device` defaults to
`--device` and can place Qwen on another device.

From `src/My-Attack-V4`, first inspect Stage 1–2 only:

```powershell
python generate_adversarial_examples_MPCAttack.py --cle_data_path images/source --tgt_data_path images/target --output ./stage12_output --clip_backbone B16 --caption_model Qwen/Qwen3-VL-8B-Instruct --caption_k 10 --concept_limit 12 --concept_candidates 3 --negative_technique semantic --stage12_only
```

Both data paths must contain ImageFolder class subdirectories, e.g.
`images/source/class/image.png` and `images/target/class/image.png`.
Use `--negative_technique replace` for literal replacement. Omit
`--stage12_only` to continue into the existing image optimizer. Use batch size 1
for the existing optimizer; Stage 1–2 preparation supports larger batches.

JSON is saved under `<output>/caption_banks/<source_stem>_<pair_hash>.json`.
It includes caption banks, concept scores, negative scores, paths, and embedding
shapes. Tensor values remain in `stage12_results` for later stages.

## Verify without model weights

```powershell
python -B test_caption_pipeline.py -v
python -B generate_adversarial_examples_MPCAttack.py --help
```

The 24 tests cover malformed generation, literal concept filtering, duplicate removal,
phrase matching, concept ranking, both negative techniques, hard-negative
ranking, per-image batch alignment, and the actual `run_attack` loop with tiny
CPU model substitutes, including one differentiable optimization step and image
output. These checks do not establish real Qwen generation quality or GPU memory
requirements.
