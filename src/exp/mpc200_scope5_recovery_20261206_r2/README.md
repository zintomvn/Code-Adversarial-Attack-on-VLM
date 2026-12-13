# Fresh five-method replacement generation

Run ID: `mpc200_scope5_recovery_20261206_r2`. Source preparation and CPU checks
do not authorize or imply that a model run has started. This is a distinct
replacement generation after unavailable raw artifacts; it is not a successful
resume of the old sandbox. Old aggregate MPC scores remain historical and are
never imported into this generation's matched comparison.

`prepare_generation.py` copies the exact verified clean images and original
200 MPC adversarial PNG bytes, adds this generation ID to the input manifest,
and produces a new deterministic input ZIP SHA256. The scientific model/loss
source remains the original `548b1e7e…f5dd36d` archive. The new input SHA and new
independent caption bank give the replacement its own attack fingerprints.

Only MPC, Local OT, Exp1, Exp16 and H-CG1 A are evaluated: 200 pairs ×3 VLMs ×5
methods = 3,000 adversarial judge scores. Each new attack still uses 300 steps,
epsilon16/alpha1, historical sampler2023 and stream seed0. MPC attack itself
is not rerun. The lost independent LLaVA400 bank, own-VLM reference/candidate
captions and raw scores are generated anew on MoLab. Model weights never leave
MoLab. Existing results within this new generation are reused by identity.

`RUN_MANIFEST.json` states that the old CG1 spent budget is **UNKNOWN**. This
generation's distinct proposed allocation is 200 reservations ×300 seconds
including startup, at most 60,000 seconds. It does not reset or erase old-run
reservations. The root research plan must record this allocation before any
model-backed phase; the controller requires the reviewed manifest SHA.

The controller has four explicit phases:

```sh
python fresh_controller/controller.py --root NEW_ROOT --phase initial --session-start-unix ACTUAL_SESSION_START
python fresh_controller/controller.py --root NEW_ROOT --phase prepare --session-start-unix ACTUAL_SESSION_START
python fresh_controller/controller.py --root NEW_ROOT --phase smoke --session-start-unix ACTUAL_SESSION_START
python fresh_controller/controller.py --root NEW_ROOT --phase production --session-start-unix ACTUAL_SESSION_START
```

Before **any** model phase, `external_storage_receipt.json` must establish a
real independent-storage upload and matching restore in a different sandbox
(`status: verified`, `provider_session_independent: true`,
`new_sandbox_restore_verified: true`, matching nonempty `archive_sha256` /
`restored_archive_sha256`). An in-sandbox cache readback cannot pass this gate.
The same receipt must identify the full immutable fresh source/cohort ZIP in
`immutable_source_archive`, with `status: verified`, its real Drive `file_id`,
and matching `sha256` / `readback_sha256`. This static ZIP restores source and
inputs; changed-artifact shards restore subsequent raw results and ledgers.
`fresh_source_review.json` must contain `passed: true`, this `run_id`,
`run_manifest_sha256`, and `declared_sources` equal to the controller's full
code/fresh-scope/controller inventory. The generated `code/caption_eval.py`
is excluded from the initial inventory and included in the post-prepare release.

Production has a separate, new `smoke/independent_review.json`, with `passed`,
this `run_id`, `release_identity_sha256`, `cohort_adapter_sha256` and
`storage_receipt_sha256`. The six actual new GPU smokes are Exp1, Exp16,
LocalOT and CG1 A/B/Z, each pair0 ×3 steps. The reviewer must inspect finite
gradients/losses, saved PNG bounds, exact Exp1/B/Z parity, CG1 checkpoint/RNG,
and real storage restoration. Old admission summaries cannot replace this proof.

The default is one GPU worker based on the historical operational observation
441.096 seconds sequential versus 448.734 seconds parallel for two endpoints.
No full attack is repeated solely to remeasure scheduling. Progressive matched
20/50/100/200 panels reuse finished attacks and monotonically growing caches.

Session winddown is mandatory: compute stops at actual sandbox start +10.5
hours, handoff/flush by +11 hours, before the provider's 12-hour ceiling. No CG1
reservation starts unless its full 300-second cap plus a 120-second flush margin
fits. An independent watchdog kills the child at its deadline even if artifact
flush is waiting. An operationally interrupted non-CG1 endpoint is not complete;
completed pairs remain reusable, partial trace remains diagnostic. The state
becomes `waiting_session_restart`, requiring an explicit next-session handoff.
There is no automatic new-pod machinery.
`PROVIDER_SESSION.json` records the verified actual `sandbox_id` and
`started_unix`; every phase must supply that exact start rather than resetting
the deadline to its own launch time.

`STORAGE_ADAPTER.json` must point to a separately reviewed, actual storage
implementation (`script`, `script_sha256`). The controller invokes it with
`--root`, `--reason`, `--request-id`, `--receipt-path`. It must publish only
allowlisted non-weight state/ledger and raw-artifact shards, then acknowledge
the exact request with `status: verified`, `provider_session_independent: true`,
and equal nonempty `archive_sha256` / `readback_archive_sha256`.

Reservation state is flushed before construction, then at most every60seconds
during a running child and after each job. A browser/agent relay may implement
this contract only when it actually uploads and verifies the archive; the
worker must wait for acknowledgement and cannot claim autonomous backup while
the relay is absent. No `.env`, auth files, Hugging Face cache or pretrained
weights may enter these archives. Use bounded state and raw-artifact shards
under the actual storage provider's file limit; the storage adapter is a
prerequisite, not a fake local-cache substitute.

The included direct `drive_storage.py` adapter uses the repository's original
`baseline_drive_runtime.py` credentials loader: existing private pydata OAuth
cache or the supported credential environment variables. It requires an actual
standard private Drive connection in MoLab; the host Drive plugin's connection
does not automatically authenticate a remote worker. No credentials are
embedded and no Drive sharing permissions are changed.

Configure `DRIVE_BACKUP_CONFIG.json` with `private_folder_id`,
`baseline_runtime` (the bundled helper's absolute path), and its exact
`baseline_runtime_sha256`. Configure `STORAGE_ADAPTER.json` with the adapter's
absolute `script` and `script_sha256`. Every flush uploads only changed
allowlisted non-weight artifacts as immutable ZIP shards bounded to64MiB,
downloads and verifies SHA256, then uploads/verifies an immutable state index
before updating/verifying `state/latest.json`. Both state file IDs are recorded
in the actual flush receipt. Previous valid index versions remain available.

Explicit next-session restoration uses
`drive_storage.restore_from_state(root, drive, state_file_id, expected_sha)`
after restoring the static source/cohort ZIP. It checks generation, paths,
shard/member checksums and conflicts before writing. It does not create a new
session, reset a prior ledger, or silently overwrite different artifacts.
