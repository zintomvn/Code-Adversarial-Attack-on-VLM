# Exp30 spatial ERT dev screen

Research objective: screen paired crop translations and ERT local/relation
strengths on FOA20–27 using surrogate fixed-panel D, with entity and relation
recovery reported separately. This is a 50-step development pilot, not a measured
VLM transfer result. No victim or held-out outputs select settings. The independent
LLaVA bank supplies attack text; downstream benchmark scoring uses each evaluated
VLM's own clean-target caption as its reference and gpt-4o-mini as judge.

Seven configurations: `plain` (ten original crops), `paired0` (five anchors repeated
twice), `shift` (five symmetric offset pairs), and four shifted configurations
crossing rho .15/.45 with lambda_rel .25/.75. Controls use rho .30/lambda_rel .50;
relation plan cost remains .50 throughout. All adversarial views have no photo
scaling or gains. Target views remain unchanged. Offset radius is8pixels, capped
symmetrically by available margins; deterministic alternating axis falls back to
the other axis only when its selected axis has no slack. Zero offsets are retained.
Actual shifted rectangles also define the transport coordinates.

Build offline without any models:

```powershell
python -m unittest discover -s tests -p test_exp30_ert_tuning.py -v
python experiments/exp30_ert_tuning_20261213/build_bundle.py
```

Import `outputs/exp30_ert_tuning_20261213/exp30_molab_notebook.py` into a new MoLab
notebook. It verifies and prepares its embedded ZIP, then exposes an explicit
technical smoke button. All weights stay in `/marimo/exp30_model_cache`. No
installation, caption model or paid API is invoked. Each configuration runs in a
fresh subprocess, with a shared deterministic crop stream.

Explicit MoLab CLI after extraction (`ROOT` means the digest-scoped extracted root):

```bash
PYTHONPATH=ROOT/code HF_HOME=/marimo/exp30_model_cache python ROOT/code/run_pilot.py --root ROOT --configs plain --pairs 20 21 --steps 3 --allow-downloads
PYTHONPATH=ROOT/code HF_HOME=/marimo/exp30_model_cache python ROOT/code/run_pilot.py --root ROOT --pairs 20 21 --steps 3
PYTHONPATH=ROOT/code HF_HOME=/marimo/exp30_model_cache python ROOT/code/run_pilot.py --root ROOT --pairs 20 21 22 23 24 25 26 27 --steps 50
```

The launcher validates its release manifest and holds a process lock. Completed
matching tasks reuse their receipt/PNG; incomplete pairs restart from zero and
truncate offsets. Steps3 and50 have separate namespaces. Existing experiments
and historical baselines are never rerun. Logs live in `ROOT/run`; summary script
only ranks a complete7×8 dev grid and reports paired comparisons with both controls.
The launcher never treats a background PID as completion.

Archive/export only `ROOT/run` and the release `MANIFEST.json`; never include the
shared model cache. Verify ZIP CRC and SHA before retaining a local mirror.
Smoke completion does not establish effectiveness, and a full dev ranking does
not establish VLM AvgSim/ASR or held-out transfer.
