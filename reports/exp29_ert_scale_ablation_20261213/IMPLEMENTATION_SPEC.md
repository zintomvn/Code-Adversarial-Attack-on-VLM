# Exp29 — implementation and verification contract

Status: design only; no GPU or API run has been launched. DESIGN_vi.md is the scientific plan. User-requested Drive root folder ID: `1kT8eW8ekYvLOcMenJJFIGkxN_J_5wfF2`.

## Hard rules

- All pretrained weights and model-backed execution stay inside MoLab, including smoke tests. Never export model weights to local storage or Drive. Local tests use fakes or tiny random configs only.
- Main agent owns research; a builder/executor handles implementation and notebook work, and a separate verifier approves the exact frozen bundle before long runs. Record the actual verifier model; never claim an unavailable Haiku was used.
- Do not execute Exp28's old all-method supervisor. PRAF remains excluded. Exp29 has ten ERT-family configurations only; no implicit MPC rerun or new benchmark baseline.
- Never print keys, OAuth tokens, environment files or resumable-upload session URLs. No secrets in configuration, ZIP, manifest, notebook output or checkpoints.
- Installing new dependencies or connecting an unconfigured account requires applicable user permission. The supplied Drive folder is the authorized destination, but its connection/write/read permissions have not yet been tested.

## Files to implement later

Use scoped `src/exp/exp29_ert_scale_ablation/`, `outputs/exp29_ert_scale_ablation_20261213/`, and this report directory. Suggested modules: protocol, cohort, bank, graphs, attack, checkpoint, remote_store, scheduler, captions, judge, analyze, build_bundle, supervisor, runner_template and tests. Keep shared scientific originals byte-identical in vendor copies; record changes in separate adapters and COPIES_SHA256.json. Preserve Exp26–28 artifacts and reports.

## Input release

1. Enumerate numeric image IDs 0–999 from the original source and target folders; assert exactly one file per ID/role. Never map lexicographic ordinal to pair ID.
2. Apply the existing canonical source/target preprocessing, export RGB PNG224, and compare 0–99 against the existing dev100 archive. Record file and decoded RGB SHA256 for all 2,000 clean images.
3. Obtain the independent LLaVA source/target caption bank for 100–999 on MoLab. Pin model/processor/prompt/settings and validate every caption against its image identity. Do not use Qwen, InternVL, Gemma or GPT-5.4 evaluation captions as the attack bank.
4. Implement one fixed graph extraction protocol and review before release. No invented edges for relation-free captions. Record extraction/review provenance and graph hashes, preserve graph0–99. Count valid entity/relation graphs and declare missing eligibility.
5. Produce one immutable release manifest and gate the run on all required inputs. Smoke-test relation-free cases and caption length/tokenizer limits without silently truncating or replacing content.

## Ten arm definitions

Use IDs from STUDY_PLAN.json. Full is exactly E27C/Exp28 numerical behavior. NoG/NoO retain the original total-base gradient norm for local scaling but remove the selected gradient from the update. SharedCrop keeps ten photo views and ten forwards while sharing per-step crop rectangles. NoRelCost/NoRelLoss/NoRelationBoth operate on the intended independent flags; UniformNodeMass retains the exact node vectors and graph; BalancedTransport changes only patch exponent to1.

All arms share deterministic pair/step crop and photo streams. Seed derivation does not depend on lane, milestone, task order or session. Arm differences do not consume a shared global RNG stream. The Full parity test must compare actual delta, PNG and logged losses against the frozen Exp28 copy. No parameter tuning based on victim or held-out outputs.

## Identity, tasks and exact resume

Task identity hashes input RGB/file identities, graph and bank release, arm flags/constants, source code/bundle, model and processor pins, seed, preprocessing, epsilon, steps and output format. Lane, job chunk and milestone are scheduling metadata, not scientific identity.

State machine:

`PENDING -> LEASED -> RUNNING -> LOCAL_DONE -> UPLOAD_PENDING -> REMOTE_VERIFIED -> COMPLETE_REMOTE`.

Separate resumable partial checkpoints from final completed artifacts. `RUNNING` or a PID alone never means complete. A task is reusable only with complete remote commit, matching identity, matching ZIP and PNG SHA, valid final step300 and quantized L-infinity<=16. Never reuse a caption/judge score for a different PNG hash.

Resume checkpoints every50 steps or at most5 minutes: float32 delta, current/next step, source hash, RNG states, pair/step seed specification, gradient/diagnostic history, moving counters, protocol and runtime identity. Momentum is zero but the schema must declare it. Save tensors only; no modules/state_dict weights. Restore random states after model initialization. A change of library/GPU/runtime requires compatibility verification, not an assumption of byte-identical results.

Continuous versus stop/resume parity must pass at several cut points in fake CPU tests and a model-backed MoLab numeric check before trusting step-level resume. If exact resume fails, restart only that incomplete pair and retain all remotely completed tasks.

## Session scheduler

Milestones100/200/500/1000 are nested. For each new cohort increment: Full first, then every ablation on that increment, evaluation for new items, and publish milestone completeness. Optionally caption Full's remotely committed images earlier without changing method selection. Do not abandon weak arms at later milestones.

Start with at most72 pair-arm tasks per attack session, three lanes. Use measured per-arm P95 remaining time plus initialization/upload drain to admit another task, never only a fixed count. Compute deadline from sandbox allocation time. At10h30 stop dispatch, by11h write/upload all partial state, by11h30 exit. Any unexpected active session/job must be inspected rather than killed. No automatic browser refresh/restart may duplicate a live supervisor.

Drive uploader runs independently of browser output rendering and continues while the notebook is detached. An expired Chrome connection is not a reason to relaunch model jobs. On each new sandbox, restore task state from remote commits, not the previous notebook output.

## Remote store: mandatory launch gate

Prefer MoLab's native Google Drive Remote Storage through its supported fsspec interface. Resolve the user folder ID and permissions; do not invent a POSIX mount path. The adapter contract is put immutable blob, get bytes, list committed task IDs and publish a small commit record. If the native adapter cannot provide the required semantics, document the gap before implementing a Drive API resumable-upload adapter.

Before any production attack, perform a test upload with actual PNG bytes, remote readback SHA/size/CRC verification, then new-sandbox restore and another SHA check. Verify the final PNG itself is present, not merely its receipt or an HTML link. Preserve the probe receipt.

Per completed pair-arm, immediately ZIP `adv.png`, `adv_s100.png`, `adv_s200.png`, receipt, full trajectory, actual protocol and a manifest with member hashes. Save under immutable identity/step/SHA-derived names. Upload the image-containing ZIP; read it back from Drive; verify SHA and CRC; then publish remote commit. Do not acknowledge only an appProperty containing a client-asserted SHA. Use provider checksum metadata as an additional check, not a replacement for the launch restore test and full content verification.

Pause new GPU task dispatch if oldest unacknowledged final artifact exceeds5 minutes, upload fails, or more than3 final pair outputs wait for remote ACK. Preserve local unacknowledged data. Compact five-pair bundles only after each individual artifact is committed, never as the first durable checkpoint. Do not delete remote committed artifacts during the experiment. Download a verified local mirror each session.

## Caption, judge and result persistence

Shared clean-reference cache key includes victim model full pin, prompt/settings, image hash and preprocessing. Each attack-caption key additionally includes its exact final image hash. Judge key includes both caption strings/hashes, model/rubric/settings and source IDs. Save raw usage/response status, not inferred token or EOS metadata.

Run one local VLM per caption job with its pinned environment, then GPT-5.4 API and gpt-4o-mini judge as separate bounded jobs. Never require all evaluation stages to fit one attack session. Preflight one real request before API batches. Authentication/quota errors pause that stage immediately. API outputs flush per row and synchronize no later than20 rows or60 seconds. A request with an unknown remote outcome is reconciled before retry; do not promise exactly-once API charges after abrupt interruption.

Export raw score/caption rows and stage counters after each batch, images immediately after each pair, and summary tables at every milestone. Keep full and partial statuses separate. Native notebook inline data-URI ZIP remains a convenience fallback, not the only durable storage.

## Visible logs

Refresh a bounded notebook table about every20seconds: session ID and allocation age, deadline, milestone, arm, lane/pair, step/300, G/O/L_E/L_R/D, actual update norms, run counts, remote committed counts, upload backlog/oldest age, last verified Drive object ID, caption/judge progress, ETA and failures. Full logs are flushed to artifacts. Show process, local completion and remote completion separately. Do not equate a global `complete` with full study completion if any required arm, model, caption or judge row is missing.

## Required verification

- Cohort numeric mapping, hash checks and all required1,000 input pairs; prior100 parity.
- Full update parity; one-toggle tests for all arms; common-scale NoG/NoO;2x2 relation controls; arm-independent RNG; valid projection/PNG quantization.
- Fail-closed production admission when any required smoke or input/storage check fails; missing/incorrect return code cannot pass using stale files.
- Exact resume interruption tests; seed/session/lane-order invariance; no duplicate tasks on rerun.
- Drive fault injection: disconnect, partial upload, wrong SHA, storage full, duplicated filename/object, stale commit, revoke permission, abrupt kernel loss before/after ACK; verify recovery from a new sandbox and that no final PNG is lost.
- Caption reference sharing and pin/hash matching; judge validation, retry bounds and no failure-to-zero conversion; no paid work duplicated by a normal resume.
- Milestone counts and nested reuse: atN1000 exactly10,000 attacks,44,000 captions and40,000 scores before extended studies, not18,000 attacks.
- Pure-data analysis fixtures for bootstrap, multiple comparisons, missing/provisional denominators and subset reporting.
- Separate builder and verifier receipts bind exact immutable code/input/graph/model config hashes. Any post-verification runtime change invalidates that approval.

This file is an implementation contract, not a claim that the above code or storage connection exists yet.
