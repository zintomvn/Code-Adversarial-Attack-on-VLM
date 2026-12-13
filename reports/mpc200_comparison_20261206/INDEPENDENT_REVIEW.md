# Independent preflight review

Research objective: compare targeted caption AvgSim and ASR for MPC, historical OSRT + Local OT, Exp1, Exp15, Exp16 and H-CG1 A on the same saved MPC200 cohort. This review does not establish attack effectiveness.

The user subsequently removed Exp15. The active scope is MPC, Local OT, Exp1, Exp16 and H-CG1 A: five methods, three VLMs,200 pairs and3000 final judge scores. Earlier six-method evidence remains historical.

## Current recovery restriction

After the MoLab sandbox was reclaimed, the new runtime did not contain the old raw MPC evaluation caches, LLaVA bank, attack checkpoints, source/release receipts or authoritative CG1 budget ledger. The locally preserved handoff summary does not contain the600 raw score rows and cannot reconstruct them.

The GPU admission and persistent-pickle readback recorded below are **historical evidence from the old sandbox**. They established an actual same-sandbox disk roundtrip, not survival across provider reclamation. They do not authorize recovery or continued production in the new sandbox. The five-method scope overlay must remain blocked until authoritative artifacts and the original budget ledger are recovered and independently checked. Do not manufacture an empty CG1 ledger, restore scores from aggregate means, or mark a fresh execution as an exact resume.

Before another long run, checkpoint storage must pass an actual external write/read roundtrip and a recovery check from a fresh kernel or runtime. Existing authenticated Drive or other registered durable storage may provide that route. Missing or unverified artifacts must be reported explicitly.

## Five-method overlay source review

The scheduling-only overlay ZIP is17392bytes with SHA256 `8b0745db68d966f530b90d44f39dd209dd1cea31e3a26de54eba918f475105f5`. All seven Python members match the overlay manifest and compile. It installs outside the original `ROOT/code` tree at `ROOT/scheduling_scope_drop_exp15`; the original orchestration Python files remain byte-identical to the frozen548b source patch. This separation preserves LocalOT's original broad source fingerprint, including its original wrapper hashes.

All25 independent/base CPU checks pass. New scope checks verify five-method3000-score coverage, explicit refusal to launch Exp15, exclusion of retained Exp15 artifacts from active reports, unchanged scientific commands for the remaining methods, no regeneration of completed endpoints, exact old-source preservation, proof-bound scope transition, rejection of changed workers/bank/GPU proof/overlay, and refusal to erase or reset an original CG1 reservation.

Source/CPU admission for this overlay is approved. **Actual application or execution is not approved under the presently missing recovery evidence.** The transition requires the original admitted release, cohort, bank, GPU/readback evidence and authoritative CG1 ledger. The resume entry additionally requires a provider-session-independent external storage restore receipt with matching archive hashes. These requirements must be established by actual artifacts and roundtrip checks, not placeholder JSON.

## Optional loopback bridge review

Eight independent bridge boundary tests pass, bringing the combined `test_mpc200_*.py` checks to33. The tests use a separate ephemeral server and a generated test nonce; no live nonce/configuration was read. They cover real authenticated HTTP POST→GET byte/SHA roundtrip, conflicting-name refusal, wrong Origin/Host/nonce rejection, malformed nonce returning403, digest/name traversal refusal, preflight headers, archive path traversal/aliases, file and directory symlinks, nested archives/model-cache/weight suffixes, oversized attack checkpoints and CRC corruption. The server does not deserialize attack checkpoints locally.

Review identified and fixed directory-symlink validation order, noncanonical path aliases, mismatched CG1 arm paths, Windows raw ZIP filename normalization and non-ASCII nonce error handling. Source/CPU checks pass. The actual MoLab browser probe hung and was abandoned; this is **not** a successful browser backup or provider-independent restore proof. The owner stopped the live bridge process without deleting files. Registered cloud file storage remains an acceptable route if an actual updated-artifact recovery from a new sandbox passes.

## Distinct fresh replacement preparation

The proposed replacement run `mpc200_scope5_recovery_20261206_r2` has a separate input generation/hash, new independent LLaVA/reference realizations and a separate declared budget. It retains the old spent CG1 budget as UNKNOWN and excludes historical summary scores from matched scoring. The saved MPC adversarial image bytes are reused, without regenerating the MPC attack. This is not restoration of the lost raw run.

Twelve independent tests in `tests/test_mpc200_fresh_generation.py` pass. They check deterministic distinct input identity, exact saved MPC byte reuse, source preservation, corruption/order/manifest rejection, five-method3000-score scope, source/storage/input admission, actual-session deadlines, full CG1 construction plus flush margin, and an independent watchdog killing a child even while an external flush blocks. The source review corrected a hard-cap overrun risk from synchronous flushes and expanded admission from controller-only hashes to all declared scientific/scheduling files and the actual image cohort.

Fresh controller source/CPU admission is conditional on final source freeze, independently reviewed storage adapter and actual registered/external storage recovery proof before any initial model phase. A new six-arm GPU/checkpoint/storage review is still required before attack production. The actual provider session start must be preserved across phases; supplying the current time to reset deadlines is not valid session accounting. No new pretrained execution or completed replacement benchmark is established by these CPU checks.

Final fresh source freeze: `fresh_source.zip` is93151887bytes with SHA256 `38233e56e54067e178197d12f63ce36a28d84775194968e951cd8d00e1919499`. This supersedes the earlier9a4d3f package after a README-only addition; the six reviewed Python controller files are unchanged. Independent ZIP inspection confirmed every member of the548b scientific source archive remains byte-identical, the six controller-source hashes match the reviewed local files, all Python members compile, and no pretrained weights or lost historical raw results enter the package. All51 combined CPU contracts pass, including12 fresh-generation/controller tests and six Drive storage tests.

The direct Drive adapter uses the existing authenticated private-folder helper. Reviewed behavior publishes immutable changed-artifact shards, verifies actual download SHA, writes an immutable cumulative state index before updating its latest pointer, and acknowledges the exact reservation request only after readback. Fake-transport tests restore all raw fixture data and the CG1 reservation into a new directory; checksum failure, mixed generation, traversal, conflicts and unknown checkpoints fail. The controller also requires the complete immutable source/cohort ZIP to have an external file ID and matching readback hash before compute. These are source/CPU results; actual OAuth transport, new-sandbox recovery, real source ZIP upload/readback and initial-model admission remain separate evidence requirements.

## Completed CPU and artifact checks

- `python reports/mpc200_comparison_20261206/verify_inputs.py`: passed. All 400 original clean-file hashes match; all 200 saved MPC adversarial PNGs have RGB224 shape and L-infinity at most16 relative to the exact resized/cropped source. Saved original attack command specifies300steps, epsilon16, alpha1. The historical PNG verification stage exited0.
- `python -m unittest discover -s src/exp/exp25_cg1/tests -p 'test_*.py'`: three tests passed. Arithmetic encoders verify B/Z PNG parity with Exp1, exact M interruption/resume and identity rejection, and eta0 bypass for hidden coordinates.
- An additional independent arithmetic fixture ran arm A continuously for two steps and with interruption after the first checkpoint. Delta, PNG bytes, model-weight histories, view panel and encoder counters matched. No pretrained model was instantiated.
- The actual adapted caption evaluator accepted all200 prepared MPC image/receipt identities through `load_runs(...,200,['MPC_original_n200'],300)`. An injected duplicate pair was rejected. Initial MPC caption/judge and independent LLaVA bank stages passed source/CPU admission; model compatibility still requires the first actual MoLab batch. Distinct subprocesses write separate files, and later methods must reuse the common `evaluation/mpc` own-target reference cache.
- `python reports/mpc200_comparison_20261206/verify_local_ot_flow.py`: passed after correcting the AST import allowlist to include `osr_mean_cosine` and `refuse`. The adapter's actual selected historical functions completed three CPU steps on arithmetic feature/loss fixtures, with finite bounded pixels and all five loss histories receiving both full and cropped calls each step. This checks the historical control flow and imported dependencies; the fixture does not establish pretrained features, K-means or OT numerical parity.
- Final source checks compiled all12 orchestration modules, verified the seven smoke method command mappings, and ran the comparison renderer on a complete200-by-three synthetic MPC fixture with scores0.5. The renderer returned ASR≥0.5 of1.0 for that complete fixture and withheld aggregate scores for incomplete methods. Windows required UTF8 output for the report's Unicode symbols; the target runtime is MoLab/Linux.

## Scientific identity findings

The original MPC panel is lexicographically ordered and noncontiguous:0,1,10,100,...,278. A new execution ordinal must be mapped explicitly to its original MPC ID. Ordinal20 is not necessarily image20. Only21 MPC IDs overlap the saved historical dev100 archive; each overlap has exactly matching source and target RGB pixels after short-side224bicubic resize and center crop. Stretching targets to224square breaks this agreement.

Keep historical run metadata seed0 distinct from the augmentation sampler base seed2023. Exp15 changes five crop positions; Exp16 changes feasible-pixel projection. H-CG1 A is the all-model lookahead control implemented in `exp25_cg1/attack.py`; it is distinct from cross-surrogate held-out arm M.

Frozen caption identities are Qwen/Qwen3-VL-8B-Instruct revision0c351dd01ed87e9c1b53cbc748cba10e6187ff3b, OpenGVLab/InternVL3-8B-hf revision259a3b64a14623c0ec91a045cb43f7c5af5fa6af, and gpt-5-2025-08-07. Judge is gpt-4o-mini. Each model's own clean-target caption is the reference, shared across methods only under exact image/model/prompt/protocol identity. The MPC archive's failed Qwen2.5 evaluation cannot supply benchmark scores.

## Admission checks still required for the new runner

- Initial Local OT source review verifies original `make_ladder_classes`/`LadderLoss`, weight0.2, K10, controller reward including OT, OSRTbeta1 and source/target fusion0.6. Final staged code and real-GPU behavior still require review.
- Require independent LLaVA bank provenance and exact RGB/caption hashes; evaluated-model captions cannot populate the bank.
- Review complete staged-source diff and identity/resume checks, especially panel mapping, scientific fingerprint and deterministic evaluator generation.
- MoLab smoke must establish staged Exp1/B/Z parity, finite A/Exp15/Exp16/LocalOT updates, saved PNG bounds, and persistent checkpoint readback. CPU fixture parity alone did not detect the previously recorded real-GPU reduction-order bug.
- Enforce the declared300seconds/image H-CG1 construction cap including startup and consumed time. A budget-exhausted pair must not be labelled a completed300step endpoint.

The reviewed queue waits for400 independent bank captions and local MPC caption jobs, then runs seven short smoke arms including B/Z. Production requires an independent receipt binding both the cohort adapter and the complete prepared code release. The queue may be deployed and run through smoke under this CPU/source admission. This document is not a production GPU approval receipt.

## Scheduling-only MPC evaluation split

Source review approves concurrent local Qwen3-VL/InternVL evaluation under `evaluation/mpc` and isolated GPT-5 evaluation under `evaluation/mpc_api`. Stop and wait for the original MPC evaluator before restarting its canonical output writer. The frozen evaluator validates per-model cache identities, so completed captions and scores remain reusable when selecting a subset of models.

Publish the completed GPT-5 model directory atomically into `evaluation/mpc/gpt5` only after checking coverage of200 adversarial comparisons and their own-target references with exact image/model/prompt/protocol identities; refuse a conflicting existing destination. Count semantic pair coverage, not unique caption/score cache entries: the frozen evaluator deduplicates identical image hashes, so399 caption entries can cover400 target/candidate roles. Rebuild the frozen `build_jobs` contracts, validate captions, require every reference/candidate job successful, check200 unique pair rows, and check each recomputed score identity against its cached judge score. Supervisor readiness, later reference import and the comparison table use these canonical per-model paths. Root-level local-only summaries describe two models, so the split must record combined coverage separately. Use30 judge requests/minute per evaluator process to preserve the previous total60 request/minute budget; record replacement worker PIDs for accurate monitoring.

## Progressive panels

Twelve independent CPU contracts in `tests/test_mpc200_progressive.py` pass for `progressive.py`: partial execution indices preserve the complete200-pair scientific protocol and fingerprint; locked first20/50/100/200 prefixes exclude arbitrary shifted panels; missing, duplicate or incomplete endpoints fail; caption caches retain exact realizations through monotone growth; all six methods and three VLMs must cover the requested prefix for a complete matched report. Existing MPC200 scores are filtered to that same prefix. A20-pair report is explicitly provisional.

An additional orchestration issue was identified after the initial pure contracts: restarting the scheduler at20 after canonical caches have grown to50 would violate the frozen evaluator's cache contract. This is corrected by `pending_milestones`: existing non-MPC evaluation metadata sets a nondecreasing floor, while already reported milestones are skipped. Two additional independent tests cover growth/restart, exclusion of the always200 MPC cache, invalid panel-size refusal and no repeated final200 evaluation.

The two bootstrap tests additionally pass under `PYTHONSAFEPATH=1`, checking a real child importing its own group dependency and the13-file historical dependency inventory. Source review confirms explicit sibling-module resolution in both the supervisor subprocess environment and the attack pipeline entry point. `python -m unittest discover -s tests -p 'test_mpc200_*.py'` therefore passes14 tests. The final progressive/packaging source passes CPU admission; model-backed production remains conditional on the real GPU diagnostic receipt and persistent readback.

Existing seven-arm diagnostic results may be linked to a new wrapper release without repeating model startup only when exact executed worker/imported scientific dependency hashes, inputs, bank, model revisions, scientific arguments and relevant runtime settings match. Retain the actual original smoke receipts and old release identity, record the explicit mapping to the new release, and verify GPU parity, finite updates, saved PNG bounds and persistent archive readback. Any scientific mismatch requires a new smoke run. This is a provenance reconciliation, not a claim that an old diagnostic was executed again.

## Final source packaging freeze

The final source patch is277574bytes with SHA256 `548b1e7e6d7d43a01ab21ed5f401fe4bf498dfdf3832da66bbe917336f5dd36d`. Independent ZIP inspection verified all nine FOA members against the unchanged `FOA_SOURCE_SHA256` inventory, including the original baseline YAML. For each member, packaged bytes equal the historical local source after only CRLF-to-LF normalization; the packaged bytes match the pre-existing frozen hash. The nine-entry packaging receipt records both source and packaged hashes. The source guard and scientific code were not relaxed. This patch passes source/CPU freeze review; the real GPU/durability admission remains a separate receipt.

## Actual GPU and persistence admission

The deployment agent supplied actual final-release evidence for all seven short runs, with no reused diagnostics: Exp1, Exp15, Exp16, LocalOT and CG1A/B/Z each completed pair0 at three steps, with three finite trajectory rows and saved PNG L-infinity3. Exp1/B/Z PNG hashes match exactly: `ebf240e62a3b0fc3faafd93e104d1d8d160a561fbadeb75716b5fbb384d40f8d`.

Independent checkpoint evidence from actual `torch.load` inside MoLab confirms A/B/Z checkpoint step3, finite delta with L-infinity3, arm/pair/fingerprint/release identity, RNG, controller histories and optimizer alpha1/epsilon16/eta1/momentum0. These checkpoints contain attack state, not pretrained weights.

The persistent archive contains190 members and3180540bytes, including all three CG1 checkpoints. ZIP SHA256 is `5f1e1a5a999d1fe7221729fc4e1e3e297f607e51fe5ba7c70c5ea5f46a2b14c0`. Actual nested persistent-pickle readback recovered the same ZIP bytes and passed ZIP integrity checks; pickle SHA256 is `5127a165be4aabb0f3f2799d647fc43a9be6b95e42b04581653b6567450504a3`.

Reviewer `/root/verify_run` explicitly approved atomic production gate publication bound to release SHA256 `299e375c24d892ba380083730a41dd0ab9d6414ae38b5f0c374df0fba1c0aeb2` and cohort-adapter SHA256 `f3d28c3158f5418ec59a0172dcf57ef1bfac3fa297c53e68690d86b22029508f`. The authorized scope is the reviewed progressive20/50/100/200 queue with300-step endpoints and epsilon16. Runtime evidence paths are `smoke/review_evidence.json`, `smoke/independent_checkpoint_evidence.json`, `smoke/persistent_readback_receipt.json` and the resulting `smoke/independent_review.json`.

This admission establishes execution and restoration checks for the short diagnostics. It does not establish attack effectiveness, full200 production completion, or a comparative win.

All pretrained execution and weights must remain inside MoLab. No GPU run or new three-model score was verified by these offline checks.
