# Stage 1–2 implementation

Current pilot (2026-11-08): Qwen3-VL-8B-Instruct, K=10, with both separate image
verification stages removed, completed 10/10 MoLab image pairs and 24/24 unit
tests. See `molab/PILOT_REPORT_QWEN8B_NO_VERIFY_2026-11-08.md`. Earlier pilot
findings below are historical and refer to a different configuration.

Scope: add modular caption banks and hard-negative preparation to the existing
`run_attack(args)` without replacing the attack or implementing Stages 3–6.
Target captions are positives; negatives contradict a selected target concept.

- [x] Test caption validation/retries, concept ablation, both negative techniques,
  hard-negative ranking, batch alignment, and malformed model responses.
- [x] Add `caption_pipeline.py`: Qwen3-VL JSON backend, grounded caption bank,
  concept decomposition, CLIP ablation ranking, negative generation and ranking.
- [x] Add small batch/CLI helpers and call them explicitly from `run_attack`.
  Preserve K embeddings; mean only at the existing image/text fusion boundary.
- [x] Save inspectable JSON for each image pair and provide Stage 1–2 only mode.
- [x] Verify unit tests, syntax, changed-file lint, and integration contracts.

Decisions: reuse one frozen Qwen3-VL for vision and text tasks; independently
caption each image to prevent target/source leakage. Use image-conditioned
verification to reduce hallucinations, without claiming a factual guarantee.
Rank concepts by mean per-backbone cosine change after phrase deletion. Generate
more negative candidates than K, reject positives/duplicates/unchanged concepts,
verify contradictions against the target image, and retain the K closest to the
target caption bank in surrogate text space. Fail explicitly if bounded retries
cannot produce K valid captions; never silently pad with duplicates.

Validation limits: a real model smoke test requires compatible Transformers,
model weights, and sufficient memory. Unit tests use deterministic backends and
small tensors, with no downloads. Existing optimization loss stays unchanged;
negative embeddings are prepared for subsequent loss work.

Verification: 17 CPU tests pass, including Stage 1–2 only and one differentiable
step of the actual attack entrypoint using tiny surrogate substitutes. CLI help,
Python AST parsing, and Ruff checks pass for the added pipeline, tests, and
attack entrypoint. No real Qwen/CLIP model inference was run. The current host
lacks original dependencies including numba, omegaconf, and hydra; install the
project dependencies in the experiment environment before a real model run.

Subsequent real-model verification (2026-11-08): ten pairs were tested on Molab
with Qwen3-VL-4B and all three default CLIP backbones. One semantic bank completed,
nine failed with insufficient negatives, and the completed bank revealed invalid
concept edits. See `molab/PILOT_REPORT_2026-11-08.md` for evidence and required
follow-up. This pilot does not validate the algorithm as ready for larger runs.
