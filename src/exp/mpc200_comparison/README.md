# MPC200 comparison

Research objective: compare saved original MPC, historical OSRT+LocalOT, Exp1,
Exp15, Exp16 and H-CG1 **A** on the exact same 200 saved MPC pairs. A is the
all-model lookahead control, not the cross-surrogate M hypothesis. Keep 300
steps, epsilon16, alpha1, historical sampler seed2023 and stream seed0.

`prepare.py` checks the saved MPC archive and constructs explicit
ordinal→original MPC ID mappings, shared bicubic short-edge224 / center224
images, and verifies all saved MPC PNGs against epsilon16. Ordinals follow the
archive's original lexicographic order (`0,1,10,100,...`), not numeric IDs.
No pretrained model is imported by this preparation.

`caption_bank.py` generates one independent pinned LLaVA caption for each of
400 source/target images on MoLab. An evaluated VLM's caption bank cannot pass
`stage_sources.py` identity validation. Historical 20-pair snapshots are left
unchanged; the auditable staged copy only expands pair gates and input/bank pins.

`launch.py --root ROOT` runs MPC200 caption/judge and independent LLaVA-bank
generation concurrently. The models are Qwen3-VL-8B, InternVL3-8B and GPT-5;
judge is gpt-4o-mini. Weights stay inside MoLab, cache is tried before network.
The private environment aliases OPEN_API_KEY to OPENAI_API_KEY without printing
secrets. Caption models use the frozen model revisions and evaluator prompt.

`supervisor.py --root ROOT --workers 1` queues the complete comparison. It waits
for the independent bank, prepares pinned CLIP checkpoints outside construction
timing, waits for both local MPC-caption model summaries, and runs GPU smoke:
Exp1, Exp15, Exp16, LocalOT, CG1 A, CG1 B and CG1 Z, each pair0 ×3 steps.
B/Z PNGs must equal the original Exp1 PNG byte-for-byte.

Before production an independent reviewer must inspect the actual GPU artifacts
and write `ROOT/smoke/independent_review.json`:

```json
{
  "passed": true,
  "cohort_adapter_sha256": "SHA256 of ROOT/staged/COHORT_ADAPTER.json",
  "release_identity_sha256": "SHA256 of ROOT/release_identity.json"
}
```

The gate refuses any changed scientific or orchestration Python after
preparation. Review should verify finite losses/gradients, correct input/bank
hashes, eps16 PNGs, exact requested steps, CG1 B/Z parity, A checkpoint contents,
and persistent-storage readback. Judge scores never select attack endpoints.

Production advances through the locked first 20, 50, 100 and 200 pair panels.
Each panel finishes all five new attacks and all three VLM evaluations before
the next panel begins. Every attack still runs 300 steps. Completed attacks and
caption/score realizations are reused. Partial indices retain the original
full-200 scientific protocol and fingerprint. Reports and snapshots appear in
`ROOT/provisional/n020`, `n050`, `n100` and `n200`; a smaller panel is explicitly
provisional, and changing scores never stops the locked continuation to 200.

Production runs Exp1/15/16/LocalOT with one worker by default. `--workers 2`
enables a measured scheduling decision: Exp1/Exp16 on pair0 run sequentially,
and on pair1 run concurrently, all at 300 steps and credited to production.
Two workers are selected only for at least 10% measured throughput improvement.
The different pair contents make this an operational throughput estimate;
`ROOT/throughput_decision.json` records that limitation and actual wall times.
No completed attack is regenerated for timing. CG1 A
runs alone with a strict 300-second per-image wall-clock deadline including
startup. All weight downloads finish in the separate preparation phase. A
previous interrupted/failed attempt consumes its reservation and cannot receive
a fresh automatic budget. Budget-exhausted images remain incomplete and the
queue continues with other images.

Each method has a separate output root, protocol/index, receipts and log.
LocalOT imports the original allowlisted historical function bodies via AST;
it uses original FOA extractors and LadderLoss, including the 0.2 local-OT term.
Its trajectories flush each step; completed receipts/index are atomic. CG1
retains its original per-step full checkpoint and original resume checks.

`progressive.py` uses MPC's own-VLM clean-target reference realization as
the common cache for every method; it never substitutes independent LLaVA
captions as benchmark references. After evaluation, `comparison.py` writes
`comparison.json` and `COMPARISON.md`, with per-model coverage and metrics.
Only a method with all 200×3=600 valid scores receives full-cohort aggregate
AvgSim/ASR. Incomplete methods remain clearly identified. Full design requires
3,600 valid adversarial judge scores across six methods.

Logs: `ROOT/logs/*.log`; queue state: `ROOT/queue_status.json`; per-job state:
`ROOT/jobs/*.json`; initial caption/bank state: `ROOT/status.json`.

Local CPU verification includes
`python -m unittest discover -s tests -p 'test_mpc200_*.py'` and
`python reports/mpc200_comparison_20261206/verify_local_ot_flow.py`. The latter check
uses the actual historical extracted control flow with arithmetic fake modules
for three steps; it loads no pretrained model and cannot establish GPU parity
or attack effectiveness.
