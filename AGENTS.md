# Repository Guidelines

# Research rule: 
Main Agent focus on research, NOT monitoring, running, implementing notebook - it's subagent's role. haiku 5.5 xhigh sibagent to verify notebook code with hypothesis/rules, run sanity check, verify before running long time

- Use Orchestra Research skills for literature search and method design. Skip Superpowers skills for this repository.
- Keep all model weights and model-backed runs in MoLab, including smoke tests. Use checkpoints already available in MoLab first. Fetch any missing weights directly inside MoLab. Never download, cache, copy, or export model weights to the local machine. Remove local weight files created for this repository if found.
- State the research objective explicitly in each experiment plan. The benchmark uses the clean target caption as a scoring reference. Each evaluated VLM captions the clean target, and the judge compares that reference with the caption produced by the same VLM on the evaluated image.
- image set: same image pairs as FOA,
Item	Rule
Reference	Each evaluated VLM's own caption of the clean target, used for benchmark scoring
Judge	use gpt-4o-mini; O-Attack’s repo uses GLM-5
Caption bank	Use an independent LLaVA bank for the FOA caption audit. Do not use the evaluated VLM's caption as the caption bank.


EDA clip: on vision + text encoder, feature vector, fusion,... connect EDA clip ideas to solve current problems in pipeline (dffusion, local concept matching and perturbing, background perturbing,...)

Keep the roles separate. The surrogate CLIPs do the optimizing. Held-out encoders do the measuring. Never use the same model for both.

Check existing hypothesis, do NOT run duplicate experiment. Add hypothesis summary to summary file after it's finished.

Run hypotheses, tests in parallel to save time.

## Project Structure & Module Organization


- Start at reports/README.md (reports/README.md).
- `src/FOA-Attack/` contains the FOA baseline, surrogate feature extractors, and versioned YAML configurations.
- `src/SAGA/` is a separate Python project with its own dependency lockfile and attack CLI.
- `notebooks/attacks/`, `notebooks/captioning/`, and `notebooks/evaluation/` contain notebooks and supporting Python scripts.
- `tests/` holds automated checks; `experiments/` holds scoped research implementations and fixtures.
- `docs/`, `notes/`, `papers/`, and `reports/` hold explanations, literature, and findings. Generated images, captions, and scores belong in ignored `outputs/` directories.

## Build, Test, and Development Commands

Run from the repository root unless specified. There is no root build command; keep method-specific environments separate.

- `python -m unittest discover -s tests -p 'test_*.py'` runs the root test suite.
- `python -m unittest discover -s tests -p 'test_cfvlm_negatives.py'` runs a focused caption-policy check.
- From `src/FOA-Attack/`, run `python -m pip install -r requirements.txt` to install baseline dependencies.
- From `src/SAGA/`, run `uv sync --frozen` to install locked dependencies, including development tools; `uv run ruff check .` runs lint checks.
- From `src/SAGA/`, run `CUDA_VISIBLE_DEVICES=0 bash scripts/run_saga.sh` for GPU attack generation after preparing the documented inputs.

For the FOA notebook workflow, follow `src/FOA-Attack/config/README.md` in attack → caption → judge order.

## Coding Style & Naming Conventions

Use four-space Python indentation, `snake_case` functions/modules, and `PascalCase` classes. Match surrounding code and keep notebook orchestration thin. SAGA configures Ruff with a 110-character line length. Use descriptive, versioned experiment/config names; preserve configurations and artifacts associated with reported runs.

## Testing Guidelines

Root tests primarily use standard-library `unittest`, mocks, and temporary fixtures. Name files `test_<feature>.py` and methods `test_<behavior>`. Run relevant checks before broader validation. No repository-wide coverage threshold is configured. Distinguish CPU contract checks from GPU execution and measured attack effectiveness.

