# Five-method continuation after excluding Exp15

Install this overlay at `ROOT/scheduling_scope_drop_exp15`. Never install these
files over `ROOT/code/mpc200_comparison`: original LocalOT fingerprints include
every Python file in that original tree. All original scientific source,
protocols, caption realizations, saved images and checkpoints remain unchanged.
Existing Exp15 artifacts are retained and excluded from scheduling and reports.

Active methods are MPC, Local OT, Exp1, Exp16 and H-CG1 A, with three evaluated
VLMs and 200 pairs: **3,000 final adversarial judge scores**. The fixed first
20/50/100/200 panels and all 300-step endpoints remain unchanged. Completed
remaining-method attacks and cached captions/scores are reused.

This continuation requires actual restoration of the original data and proof.
It refuses to replace missing artifacts with a fresh run bearing the old
identity. `scope_transition.py` verifies the admitted original release,
cohort/bank, original GPU/checkpoint/storage evidence and all original source
bytes, then records an explicit original-release → five-method scheduling
release transition. No new GPU smoke is needed when those exact scientific
bytes and original GPU evidence survive.

Independent recovery must write `ROOT/scope_recovery_receipt.json` after
checking the recovered archive. Required fields:

```json
{
  "status": "verified",
  "cg1_budget_ledger_accounted": true,
  "prior_cg1_production_attempts": 0,
  "cg1_jobs_sha256": {}
}
```

For prior CG1 attempts, the mapping contains each exact restored
`jobs/production_cg1_a_NNNN.json` SHA256; it must account for every prior
reservation. The example with zero attempts is valid only if recovery evidence
establishes that no CG1 production attempt had begun. An interrupted or failed
reservation never receives a fresh automatic construction budget.

After independent review of the overlay, inspect and apply its transition:

```sh
python scheduling_scope_drop_exp15/scope_transition.py --root ROOT
python scheduling_scope_drop_exp15/scope_transition.py --root ROOT --apply
```

After the reclaim incident, long execution also requires a verified backup
outside the provider session. `ROOT/external_storage_receipt.json` must record
`status: verified`, `provider_session_independent: true`,
`roundtrip_restore_verified: true`, and identical nonempty `archive_sha256` /
`restored_archive_sha256` from an actual external-storage restore test. A local
MoLab cache readback alone cannot satisfy this requirement.

Then resume the scoped queue:

```sh
python scheduling_scope_drop_exp15/resume_scope.py --root ROOT --workers 2
```

`--workers 2` enables the existing measured scheduling decision; it does not
force concurrency without a throughput result. Optional `--prepare-cache`
checks/restores pinned surrogate weights inside MoLab before construction
timing. It never regenerates the image cohort, independent caption bank, MPC
captions or scores. No weights are transferred to the local machine.

If original raw artifacts or original admission evidence cannot be recovered,
this continuation remains blocked. A replacement generation must have a new
identity and its own review; this overlay cannot relabel it as the lost run.
