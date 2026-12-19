# Thin notebook dependency plan

The user authorized removing unrelated cells from the current MoLab notebook.
This cleanup changes the notebook interface only. It does not start models,
regenerate captions, reconnect Drive, reset session deadlines, or edit the frozen
scientific source/package.

Before deletion, export the complete current notebook source and a cell-ID /
source inventory. Keep the backup outside the disposable sandbox when possible.
Preserve current OAuth source and cell ID exactly: re-executing its constructor
would replace the live Flow/PKCE state even though credentials already stored
in `.env` or the private cache remain on disk.

Keep these dependencies:

| Cell or definition | Why it remains |
|---|---|
| Current `n200_ui` / `marimo` import | Existing current dashboard/UI dependency; retain one definition only. |
| Current self-contained OAuth cell | `recovery_ui`, `MPC200DriveConnection`, live `mpc200_drive_connection`, authorization URL and private callback form; leave source/cell ID and instantiated state unchanged. |
| Fresh five-method config | Root `/marimo/__marimo__/cache/mpc200_scope5_recovery_20261206_r2`, five methods, three VLMs, package SHA `38233e56e54067e178197d12f63ce36a28d84775194968e951cd8d00e1919499`, private Drive folder ID. |
| Reviewed source install/verification control, if present | Uses immutable source file ID + SHA; do not retain expired signed download URLs or auto-run its body. The local Drive backup report currently records old source IDs only; do not guess a fresh file ID. |
| Current guarded launch control, if present | Targets `fresh_controller/controller.py` in the fresh root and the actual verified provider start. Preserve source gates; do not execute during cleanup. |
| Current workflow status and bounded worker log | Reads current root's queue, storage and raw score files; no historical output counts. |
| Actual backup/OAuth status | Reads private connection state and verified receipts without printing tokens, environment contents or callback URLs. |

Remove unrelated historical families after the backup: MDIAG diagnostics,
Exp22 setup/recovery, old CG1 B/A/M20 benchmark controllers/dashboards, MPC50
caption evaluation, 98MB chunk transfer/reassembly cells, local-network bridge
probes, registered-storage probes, temporary file scans, stale traceback output,
and duplicated import/config/status or OAuth retry/debug cells. Archive their
source first; keep any helper only if a retained cell actually references it.

CG1 B/Z remain six-arm **fresh GPU admission checks in reviewed source**, not
separate production methods or old notebook dashboards. Their frozen code does
not need to remain expanded into notebook cells. Do not remove their files or
alter source packages while deleting notebook UI cells.

Suggested new cells are in
`notebooks/attacks/mpc200_five_scope_clean_cells.py`. They are paste-in read-only
blocks, not a replacement notebook import. Insert only necessary blocks and
retain the current OAuth cell in place. The template does not instantiate an
OAuth object, call its authorization method, launch a process, or write data.

After deletion, verify no retained name is undefined, no names are defined twice,
the current OAuth object identity/flow identity are unchanged, worker PIDs and
environment are untouched, and the page shows only the five-method workflow.
Refreshing the read-only status cells is allowed; starting compute is outside
this notebook-cleanup action.
