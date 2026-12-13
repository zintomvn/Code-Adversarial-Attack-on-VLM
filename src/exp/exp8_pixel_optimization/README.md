# E8–E11: actual pixel-step interference on unchanged cropped E1

Research objective: measure whether the actual sign/projected step locally increases G or O, then test convex step projection and symmetric PCGrad against unchanged E1 and a half-step control. No novelty or ASR improvement is claimed in advance.

All arms retain frozen E1 surrogate encoders, original independent ADV/target crops, five brightness/RGB views, singleton LLaVA caption fusion, original model-weight controller, G weighted model sum and O model mean, mean5 views, beta=1, epsilon=16 and 300 steps. ADV crop is never removed. No new embedding/text/local/OT loss or multi-resolution operator.

| Required config | Actual delta update |
|---|---|
| `E8_OSRT_actual_step_audit` | Exact E1 alpha=1 sign and delta-only projection; diagnostic pairs 0,1 only |
| `E9_OSRT_feasible_step_projection` | Project actual baseline step onto G/O descent halfspaces and step/epsilon box; float64 GPU-native Dykstra, max2000 iterations, normalized-halfspace tolerance1e−7; exact feasible fast path; explicit zero fallback |
| `E10_OSRT_PCGrad_sign` | Symmetric two-objective PCGrad using both original G/O vectors, then sum, sign and delta-only projection |
| `E11_OSRT_half_step` | Exact E1 direction with alpha=.5, movement-size control |

E9 never signs the projected step again. Applied diagnostics check representable delta-next minus delta after dtype cast/add/projection. First-order halfspace feasibility does not guarantee finite-step nonlinear loss decrease. PCGrad likewise does not guarantee descent after sign or box projection. Zero/negative scalar cosine alone does not establish actual-step harm.

Sparse finite-step probes at steps1,10,50,150,299 evaluate the actual next delta on the SAME sampled photo/crop views and target references, with the SAME detached gradient-stage weights. They do not update controller history. This costs five additional image-view forwards per probe (three surrogates each); it does not change the objective or next step. Scalar G is model-sum units; O is model-mean units. Loss/gradient logs are pre-update; full fixed-distance is post-update.

Locked pilot gate, before seeing E8 results: actual harm is normalized `g_k dot d0 / (norm(g_k)*norm(d0)) > 1e-6` for nonzero norms. E9/E10 production requires union G/O harm on at least5% of600 E8 pilot steps AND at least one sparse same-view probe where the corresponding harmed component increases by >1e−5 objective units. This operational threshold is not a literature theorem and never uses judge feedback. If gate fails, do not launch E9/E10; E11 can proceed as the movement control. Save the pilot decision and fallback/solver iteration rates.

All pretrained execution and smoke tests stay in MoLab using existing checkpoints. CPU tests use arithmetic encoders/tensors only. Example smoke:

    python attack.py --molab --allow-downloads --config-id E8_OSRT_actual_step_audit --input-zip /marimo/dev100_clean_inputs.zip --caption-bank /marimo/eda_h57_llava_dev100_caption_bank.json --output-dir /marimo/osrt_exp8_pixel_20261202/smoke/E8 --pairs 0 1 --steps 3
    python verify_run.py --output-dir /marimo/osrt_exp8_pixel_20261202/smoke/E8 --pairs 0 1 --steps 3 --summary /marimo/osrt_exp8_pixel_20261202/smoke_E8_verification.json

After independent arithmetic review and smoke: E8 pairs0,1×300; inspect locked gate before E9/E10 launch; E9/E10/E11 each20×300 only as authorized and gated. Use arm-specific output directories. Completed receipts preserve pairs; interrupted pairs restart from zero and archive the earlier trace. No mid-pair serialized optimizer state is claimed.

Evaluation reuses exact E1 clean-target references and strict historical LocalOT image/caption/score identities; no baseline attack/caption/judge regeneration. Three VLMs are Qwen3-VL, InternVL and GPT-5; judge gpt-4o-mini. Reuse saved E1 rows as comparator. `E1_SOURCE_PROVENANCE.json` preserves original source pins. The code-only builder writes ignored outputs by default; orchestration is separate. Historical source/results are untouched.
