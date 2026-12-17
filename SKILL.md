---
name: molab-notebook
description: How to run GPU experiments on MoLab (marimo) using the user's account already signed in to Chrome. Covers browser access, handing work to a subagent, pre-flight, the single-runner-cell rule, waiting, exports and cleanup. Use whenever a task runs, checks or downloads anything on MoLab.
---

# MoLab notebook

- **Account and workspace (user correction, 2026-12-11):** use the user's own MoLab account already signed in to Chrome and their editable workspace. Do not use Thịnh Lê Trường's account or workspace.
- **Exp19 notebook (verified editable in the user's account, 2026-12-11):** https://molab.marimo.io/notebooks/nb_ST3mnHC73tUQAvKzGkhY9b — "Exp19 — step momentum — FOA5 — 20261211", dedicated one-cell dispatcher; configured RTX Pro 6000 Blackwell, 4 CPU, 32 GiB RAM. Recheck current run status before dispatching.
- **Notebook selection:** start from the user's MoLab notebook list in the connected Chrome session and select their editable experiment notebook. Record the confirmed notebook URL in the run status. The historical URL `nb_2RmyLHu8FzpsFVvwuCHtDv` opened a read-only preview owned by Thịnh Lê Trường's Workspace on 2026-12-11; it is not the default target. Historical spare "kltn-runner-lean" `nb_tEQJebtZvLoHHLopWxkLW2` also requires ownership/editability verification; ask before deleting it. Historical GPU configuration: RTX PRO 6000 98 GB, 4 vCPU, 32 GB RAM; verify the selected notebook's actual resources.
- **Work split:** the main agent does research and writes the admission and brief. A background subagent (Haiku 5.5, high) does all MoLab work. A separate verifier subagent checks code before any long step.

## 1. Browser: the user's signed-in Chrome session
- Use the connected Chrome DevTools tools (explicitly approved by the user on 2026-12-11), or an available Playwright MCP connection to the same user session. Do not assume a hard-coded Chrome profile belongs to the user.
- Historical Playwright setup, only when it connects to the user's confirmed session: server `playwright` (local scope, `~/.claude.json`), `npx -y @playwright/mcp@0.0.84 --extension --browser chrome --profile-dir-name "Profile 5"`, with `npm_config_cache=~/.cache/npx-playwright-mcp`, through the "Playwright MCP Bridge" extension. Profile 5 is historical configuration, not an account identity.
- If a historical notebook opens "Preview… fork to edit" or belongs to Thịnh Lê Trường's Workspace, return to the notebook list and look for the user's editable notebook. If the correct account/workspace or notebook cannot be identified, or sign-in is required, stop and ask the user. Never sign in, fork or enter credentials automatically.
- Cells live in the cross-origin frame `*.molab.run`; use frame locators. Keep ONE notebook tab. The session lasts about 30 min; when it lapses, open a new tab, click Take over, and close the stale one.
- Only one driver at a time. Main may take a read-only screenshot to confirm state; it never clicks while an executor is active.
- Screenshots and logs go to `.playwright-mcp/` (the only allowed path).

## 2. Pre-flight (before the first runner call; this is where time was lost)
1. **List every dependency of every step** (stats, gate, lanes, captions, readout): models with revision and per-file sha, pip packages with version or commit, input files with sha. Grep the imports of the whole chain, including transitive ones (e.g. the FOA ladder code imports `kmeans_pytorch`).
2. **Diff that list against `restore_pins_v1.json`** and against what is already approved. Ask the user ONCE, batched in one AskUserQuestion, for everything missing. Package installs always need explicit one-time permission (org policy).
   - Known gaps in `restore_pins_v1.json`: SigLIP2-base `google/siglip2-base-patch16-224@75de2d55` (missing), SO400M `@dd658faa` (listed as `main`, no sha), `kmeans_pytorch` `git+https://github.com/subhadarship/kmeans_pytorch.git@f7f36bd1` with `pip --no-deps`, needs `iter_limit` (listed as a dir only). Approved once each on 2026-11-24. Re-ask for installs.
3. **Check verified scripts for hard-coded pair ranges** (e.g. `range(20,60)`, DEV15 guards) and have the builder generalise them (`--pairs A-B`) BEFORE verification, not after the executor hits them.
4. **Hold-out hygiene:** no held-out encoder (SigLIP2-base, SO400M, CLIP-L) or victim may enter construction (strengths, stage-0). Stage-0 JSONs carry bundle names and shas only.

## 3. Sandbox facts
- `/marimo` persists across sessions; `/tmp` (deps, HF caches about 40 GB) is wiped. Expect a full restore after any gap.
- `HF_TOKEN` and `OPENAI_API_KEY` are set in MoLab's Secrets panel (`.env`). Never print, log or write them. Check them only as booleans (`HF_TOKEN set`, `huggingface_hub.whoami()` succeeds). Judge calls on MoLab need an admission and the user's OK.

## 4. Downloads and dependencies: per step, in parallel
- Keep all checkpoints, downloads, and model-backed execution in MoLab, including smoke tests. Reuse pinned MoLab checkpoints first. Fetch missing weights from within MoLab and keep them there. Export only artifacts that contain no model weights.
- Never gate a step on a whole sequential pre-stage. Each step waits only for ITS OWN models (per-model status or sha-verified snapshot dir).
- Order and parallelise downloads by need: surrogates first (stats, lanes), then held-out encoders (gate), then victims (captions, the largest). Start the big downloads in the background at once.
- Never wait on a PID (`kill -0` loops hang on zombies until timeout). Wait on status files written at completion.
- Chain dependent steps inside ONE runner script (for example install → stats → strengths → pins → launch lanes) to cut browser round trips.
- Gates that only measure (held-out readouts) may run beside the lanes if the admission allows it. Record the verdict before any caption or judge output exists.

## 5. Single runner cell (no cell bloat)
- Never create cells or type into the notebook; the notebook once grew to 590 cells.
- If the user's existing notebooks contain other workflows and no compatible dispatcher, preserve them and import a dedicated thin one-cell `.py` notebook for the requested experiment in the user's workspace. Use the standard runner cell below, verify GPU resources, and record its URL. This avoids adding cells to existing notebooks; importing this experiment notebook is part of the authorized run setup.
- The only cell is `exec(open(sorted(glob('/marimo/h57_ops_cur_*.py'))[-1]).read())`. A guard runner dispatches the newest `h57_ops_cur_zz*.py`. Upload a new `/marimo/h57_ops_cur_zz<UTC>_<tag>.py`, then click run.
- If dispatch prints `NO_JOB_RUNNER`, re-upload the same file under a new timestamp.
- **How to run it** (one `browser_run_code_unsafe` call): `f = page.frames().find(fr => fr.url().includes('molab.run'))`, then `f.locator('input[type=file]').nth(0).setInputFiles(path)` and wait 4 s. Focus the `[role=textbox][contenteditable=true]` element whose text includes `exec(open`, press `Control+Enter`, then `f.waitForFunction` on `DISPATCH <name>` plus a done marker. There is no clickable run button to look for.
- Detached lanes keep running without a runner, but sweep and export only run inside a runner. Reuse the previous executor's runners from `scratchpad/runners/` under a new timestamp.
- **Visible logs (user requirement, 2026-12-11):** when writing or updating experiment code and runners, make progress logs visible in the notebook so the user can check the run directly. File-only logs or a launch/PID message alone are insufficient. Show the current stage (pre-flight, downloads, smoke, attack, analysis/export), timestamp, per-lane pair/arm and step/total, losses when available, completed/total runs, and errors. Flush progress promptly; expose updates at least every 20–30 seconds while work is active, including detached workers and model downloads. A status readout must never launch duplicate work.
- Keep visible output bounded: refresh a compact progress table and a short recent-log tail rather than appending the entire trace to the cell. Save full logs to files and display their paths. Show completion or failure clearly, with a short error tail on failure. Verify that progress actually renders in the notebook before handing off a run; do not rely solely on the agent's chat updates. Never include secrets in logs.
- Save by clicking Save, not the layout button next to it.
- If bloated: back up the source locally with its sha256, then re-import the lean `.py` (Your notebooks → Import → Upload File; set GPU RTX Pro 6000; Apply and restart). Re-upload inputs afterwards.

## 6. Waiting: block, don't poll
- Sandbox side: a `wait_lanes` command sleeps until the processes exit (status files) and prints `LANES_DONE`, `LANES_ERROR` or, after about 22 min, `LANES_WAITING`.
- Browser side: one `frame.waitForFunction(/LANES_(DONE|ERROR|WAITING)/)` with about a 23-min timeout. Return the matched line only, then take over if the session lapsed and wait again.
- While inside a long call the executor cannot read main's messages. Keep each blocking browser call at about 10 min or less (the 23-min waits outlived the ~30-min session and wedged the Playwright connection on 2026-11-24), re-check the page is connected between calls, and update the state JSON between calls.
- **Wedged Playwright** (even `browser_tabs list` hangs for more than 2 min): stop the executor, ask the user to run `/mcp` → reconnect `playwright`, reopen the notebook (the reconnect starts a fresh tab), then start a new executor that checks the live sandbox first. Sandbox processes keep running meanwhile.

## 7. Exports
- `mo.download` lands in `~/Downloads` (Playwright download events don't fire). **Correction (2026-11-25):** in the runner the mo.download buttons did not render at all, so use the base64 + Blob path in section 11. Move the file into the run's `D/*_downloads_v*/`, verify sha256 against the sandbox, record it in the state JSON. Ask the user before deleting the `~/Downloads` copy (the sandbox blocks `~/Downloads`).
- Export each run the moment it completes. Never re-upload a file already present with the right sha.

## 8. Verification gate
A verifier (Haiku, high, local only) checks code against the admission: pairs, models and revisions, decoding, frozen rule, approvals. It runs tests and edge cases, hashes files, and writes `<run>_verifier_v1.json` with `pass` or `fail`, blocking only on result-affecting issues. The executor may set up and run numeric preconditions, but launches long steps only after `pass` and never edits verified files.

## 9. Self-healing ladder (stop after the ladder fails 3 times)
Reload + Take over → new tab + Take over + close the old one → screenshot and click the matching control (dialog, AI-fix bar → "Revert change", "Connecting…") → restart the kernel (`/marimo` persists) → check the cell source is exactly the runner line → retry `setInputFiles` after a reload. Running lanes continue; never relaunch them.

## 10. Storage
- Sandbox: after a stage's bundle is downloaded and its sha matches, delete its bulky intermediates and old runners (keep the latest few). Keep the model caches the next stage needs.
- Local: keep the verified bundles plus the analysis and state JSONs. Use the scratchpad for extraction.

## 11. Experiences (2026-11-24 to 2026-11-26, OSRT10 200-pair run and MPC prep)
- **Long sleeps look like a stuck agent.** The executor sat in `page.waitForTimeout(570000)` for 9–9.5 min at a time (18:19–18:28Z, 18:32–18:42Z, 18:42–18:51Z on 2026-11-25). Its transcript showed nothing, and the user saw a hang. Rules: no `waitForTimeout` as a sleep; block on `waitForFunction` against a status marker; in a poll loop, check at most every 60 s and print one status line each time.
- **Export without mo.download buttons:** read the file in the page as base64 and save it with a Blob download (`a.download = name; a.click()`). Chrome asks once to allow "multiple downloads" for the site: ask the user to click Allow, then carry on. Chrome blocks a second automatic download, so use one archive per round. Split archives over about 250 KB into parts, and record a sha256 per part plus the whole file.
- **Never retype base64 by hand.** A hand-copied base64 string gave sha mismatches. Decode with a script that reads the exported text, and check the sha before recording anything.
- **Check the file list after any `/tmp` wipe.** The FOA source tree was incomplete after the wipe, and the first gate crashed on a missing file. Upload the pinned source files, then verify the list before the first real run.
- **Notebook output bloat stalls the runner.** A 41 KB output cell stopped the runner from dispatching. One authorised tab reload and a manual run of the stuck cell's own play button fixed it. Keep runner output to a few summary lines, and write details to files.
- **Judge on MoLab:** approved 2026-11-25 ('judge run on molab with key in env'). Run it with the key the sandbox already has, under the admission's cap. Never print or write the key.
- **Executor context grows fast.** After about 40 min of polling, one executor's requests re-read about 600k cached tokens. Checkpoint the full state into the state JSON (lane status, sandbox tab and runner state, every export sha, judged blocks, next steps). Keep tool outputs short (sha lines and counts, not logs). A fresh executor can then take over from the JSON.
- **Timestamps in state files:** the executor once wrote a wrong launch time. Take every timestamp from `date -u` at the moment of writing.
- **Sandbox Python is 3.13 only.** The upstream MPCAttack `config_schema.py` (dataclass mutable defaults) fails at import on 3.11+. Keep the upstream source byte-identical and import a patched copy placed earlier on `sys.path`. Record the copy's sha and diff, and confirm the attack path never reads from it.
- **git clone is blocked** in the sandbox for nested `.git` writes. Download the tarball at the pinned commit with `gh api` and extract it. Record the tarball sha256 and the commit.
- **Cross-environment comparisons are not byte-identical.** The stored v3 PNG differed from v4 on the same pair (sha f6b25fbc vs 5420aa11) because the sandbox torch and transformers versions differed and GPU runs are nondeterministic. Compare against a same-session repeat run of v3 before concluding that code changed. Report the environment shift.

- **Runner file names must sort AFTER every earlier runner (2026-11-26).** The cell re-dispatches the newest file by name. Four uploads named `..._zz20261126T0600Z_chk5/zchk5/wait5` all re-ran the old `..._T0600Z_wait4.py` and printed nothing new, which looked like a stuck notebook for about 25 min. A copy named `..._zz20261126T0700Z_chk6.py` dispatched at once. Always use a strictly later UTC tag than the last runner (check `ls /tmp/claude-501/h57_ops_cur_zz*`), and confirm the printed `DISPATCH <name>` line is the new file before waiting.
- **Wait scripts: treat lane receipt status `complete` as OK.** A wait script that accepted only ok/done/sealed/success printed `LANES_ERROR` with bad=4 for four finished lanes.
- **The "Reconnected / Showing fix / Revert change" text in the cell is not a blocker.** `Revert change` could not even be clicked (covered by the cell). The real cause of the silence was the runner name sort order above.

## Never
- Use `page.waitForTimeout` as a sleep for more than about 60 s.
- Print `frame.url()`, iframe `src`, cookies or storage (the frame URL embeds a session token; find the frame with `.includes('molab.run')`). After an exposure, take over in a new tab.
- Read `.env` or secrets, route around blocked hosts, use mirrors, or download models locally.
- Install or download anything outside the approved list. Make judge or LLM calls without an admission.
