# Exp26 CERT — implementation contract (coder and verifier)

Design: DESIGN_vi.md (20-pair user revision, 2026-12-12; original preserved in IMPLEMENTATION_SPEC_5PAIR_ORIGINAL.md). Research objective: on 20 historical FOA pairs (IDs 0–19), test whether 10 spatial views, entity–relation transport
and a first-order conflict cost optimise loss and gradient better than Exp16. No caption, judge or LLM call.

## 0. Safety limits (hard)
- This is the user's LOCAL machine. Never download, cache or load pretrained weights here. Never run the runner entry point,
  supervisor main(), prefetch, load_surrogates or snapshot_download locally, and never spoof the MoLab guard so that they could run.
  (An earlier coder started a real CLIP download by executing a runner locally.) Tests: E26_NO_AUTORUN=1, stub Popen, inject fakes.
- A tiny randomly initialised CLIPModel(CLIPConfig(...)) built in memory from a config is allowed in tests (no download).
- No pip install, no network, no secrets, no git commit, no deletion of files this experiment did not create.
- The user explicitly authorizes upload and attack execution on MoLab. A dedicated executor uses the user's signed-in Chrome account per root SKILL.md; a separate verifier must PASS before production. Never use Thịnh Lê Trường's workspace.
- Write only in src/exp/exp26_cert/, outputs/exp26_cert_20261212/ and reports/exp26_cert_20261212/; append the completed hypothesis summary to reports/README.md only after results exist.

## 1. Files
Start from src/exp/exp19_step_momentum/ (verified; its supervisor and runner_template already have: MoLab guard, flock single instance,
heartbeat thread, live check by heartbeat or /proc cmdline, unpack only after the live check, results zip even on failure). Copy and adapt.
Copy core.py, models.py, vendor/{ladder,historical_ladder}.py byte-identically from src/exp/exp15_18_support_optimization.

src/exp/exp26_cert/: attack.py, transport.py (solver + losses, pure torch), surrogates26.py, graphs.json, analyze.py, heldout.py,
supervisor.py, runner_template.py, build_bundle.py, tests/test_exp26.py.
outputs/exp26_cert_20261212/: inputs/, exp26_bundle.zip, BUILD_MANIFEST.json, h57_ops_cur_zz<UTC>_exp26.py, exp26_molab_notebook.py.
MoLab root: /marimo/exp26_cert_20261212. All names e26 / E26_ / _e26_. <UTC> from `date -u`, must sort after 20261211T160000Z.

## 2. Arms (order fixed) and constants
E26A_10V (no local) ; E26B_10V_OT ; E26C_10V_ERT ; E26D_10V_CERT. Pairs 0–19 inclusive. Lanes a=[0,2,4,6,8,10,12,14,16,18], b=[1,3,5,7,9,11,13,15,17,19]. 80 production runs, 24,000 trajectory rows. 300 steps
(3-step smoke, pair 0, all arms). alpha=1 pixel, no momentum, eps 16, Exp16 feasible-pixel projection (lower=max(-16,-src), upper=min(16,255-src)).
N_VIEWS=10, SCALES=(.25,.5,1,2,4)*2, RHO_LOCAL=.3, LAMBDA_REL=.5, ENTITY_MASS=.6, SINKHORN_EPS=.1, SINKHORN_ITERS=30,
ADV_RELAX=.5, REL_COST=.5, CONFLICT_COST=1., HEAT_TAU=.5, REL_ROUNDS=2, KMEANS_K=10.

## 3. Views (all arms identical; depend on pair and step only, never on arm)
- photo first, then crop, as Exp16: view_v = resized_crop(photo(source+delta, SCALES[v], gains[v]), rect_v, 224, BILINEAR, antialias=True).
- gains: rng=random.Random(step_seed(pair, step, 'photo')); 10 draws of three uniform(.5,1.5); the first five equal Exp16's.
- adv rect_v = crop_rectangle(pair, step, 'adv' if v==0 else f'adv_v{v}'); v=0 equals Exp16's rectangle.
- target rects likewise with 'target' / f'target_v{v}'. Per model: tbar = unit(mean over v of unit(.6*img(target_crop_v)+.4*text_target)).
  obar = orthogonal_source(source_fused, tbar, 1e-4). No gradient. One target and one direction shared by all 10 views.
- Model weights are uniform (1 each). Exp16's dynamic weights were 1.00±0.03, so its extra full-photo history forward is dropped. Record this.
- step is 0-based for seeds, as in Exp16.
- G = -sum_m mean_v <f_mv, tbar_m> ; O = mean_m mean_v <f_mv, obar_m> (same scale as Exp16). Base loss G+O.

## 4. Surrogate wrapper (surrogates26.py)
Wraps models.Surrogate. encode(x[V,3,224,224] in 0..255) -> (unit global [V,D], H [V,N,d]): H = patch tokens (CLS dropped) at the OUTPUT of
vision encoder block L-1 (input of the last block), captured by a forward hook on vision_model.encoder.layers[-2]; take output[0] if tuple.
H must be the very tensor used by the last block, so torch.autograd.grad(G, H_full) is nonzero: hook the full [V,1+N,d] tensor,
differentiate with respect to the full tensor, then slice [:,1:]. (Final-layer patch tokens have ZERO gradient for the pooled CLS output; do not use them.)
dense(H_full) for grounding (MaskCLIP): last=layers[-1]; x=last.layer_norm1(H_full); x=last.self_attn.out_proj(last.self_attn.v_proj(x));
x=visual_projection(post_layernorm(x)); unit; drop CLS. text(list[str]) -> unit [n,D]. grid side = sqrt(N). Everything float32. Remove hooks safely.
Works with transformers 5.x in MoLab (5.20.1) and any local 5.x version.

## 5. Target structure (once per pair and model; no gradient; transport.py)
centre c_m = half of (mean of clean-target tokens H + mean of clean-source tokens H), each over patches of the FULL uncropped, unphotographed image.
n(x)=unit(x-c_m). Positions are patch centres in [0,1]^2 as (y,x).
Entity nodes from graphs.json: heat_e(j)=cos(dense_j, text("a photo of "+phrase_e)) - cos(dense_j, g) where g=unit(mean of text of
["a photo of something","a photo of the background","a blurry photo","a photo of a texture"]); z-score over patches j; w_e=softmax(z/HEAT_TAU).
z_e = unit(sum_j w_ej H_j - c); q_e = sum_j w_ej pos_j. Scene nodes: 4 = 2x2 quadrant means of H (patch centre <.5 or >=.5), same normalisation.
Marginal b: entities share ENTITY_MASS equally, the 4 scene nodes share the rest equally.
Arm B instead: spherical k-means K=10 on n(H_target) (seeded generator 2023, k-means++ init, 50 iterations, empty cluster -> farthest point), b uniform.
Save heatmap overlays run/grounding/pair_XXXX.png: target image plus one column per entity, one row per model.

graphs.json (frozen before execution; from the independent LLaVA target captions for all 20 pairs; indices refer to entities). Preserve the original five graphs below, extend the other 15 by manually extracting only caption-supported entities/attributes/relations, and record provenance. Do not invent absent relations or claim automatic extraction:
 0: entities ["a dog","a toothbrush"]; edges [[1,0,"in the mouth of"]]
10: ["a blue boat","a marina","other boats"]; [[0,1,"docked in"],[0,2,"with"]]
11: ["a train","a railway track","mountains"]; [[0,1,"traveling down"],[1,2,"in"]]
12: ["two white horses","red feathers","a carriage"]; [[1,0,"on the heads of"],[0,2,"harnessed to"]]
18: ["a woman","a birthday cake"]; [[0,1,"cutting"]]
The builder checks that the exact target caption in inputs.json matches the caption stored in graphs.json for all 20 pairs, and that images, caption hashes, graph indices and all required Exp16 references validate. Graphs and method constants are in the run fingerprint. Missing or invalid recovery is reported, never silently treated as improvement.

## 6. Plan T (no gradient), per model, batched over V views
a=n(H_adv) [V,N,d]; patch positions mapped to full-image coordinates through rect_v: y=(top+(row+.5)/side*h)/224, x likewise. Patch marginal 1/N.
C_feat = 1 - a z^T. C0 = C_feat / mean(C_feat), mean per view.
Arm B: C=C0, balanced Sinkhorn (exponent 1).
Arms C and D: T from C; then REL_ROUNDS times: column barycentres p_k = sum_i T_ik pos_i / sum_i T_ik; for an entity e with >=1 neighbour f in
the undirected edge set: pred_f = p_f + (q_e - q_f); C_rel(i,e) = mean_f |pos_i - pred_f|^2; other nodes 0; C = C0 + REL_COST*C_rel/(mean of C_rel over entity
columns + 1e-6) + (arm D) CONFLICT_COST*P; solve again. The first T of arm D already includes P.
P (arm D): h^G = dG/dH, h^O = dO/dH at the adversarial tokens (patch part). d_ik = z_k - (a_i.z_k) a_i. kappa^X_ik = cos(d_ik, -h^X_i).
P_raw = max(relu(-kappa^G/std(kappa^G)), relu(-kappa^O/std(kappa^O))) clamped to 3, std over (i,k) per view; P = P_raw/(mean P_raw + 1e-6) per view.
Do not materialise [V,N,K,d]: d.h = z_k.h_i - (a_i.z_k)(a_i.h_i); |d|^2 = 1-(a_i.z_k)^2. Guard zeros.
Sinkhorn in log domain, SINKHORN_ITERS iterations, patch side exponent ADV_RELAX/(ADV_RELAX+EPS) (balanced: 1), node side exponent 1;
the LAST update is the node side, so column sums equal b exactly (test 1e-5). T sums to 1.
Also compute kappa in arms B and C for logging only (it must not change T).

## 7. Local loss (T fixed; gradient through a only)
L_E = mean_m mean_v sum_ik T_ik (1 - a_i.z_k).
Arms C,D: zhat_k = unit(sum_i T_ik a_i); L_R = mean_m mean_v mean_edges [1 - cos(zhat_e - zhat_f, z_e - z_f)]; L = L_E + LAMBDA_REL*L_R. Arm B: L = L_E.
Pixel update: g = gG + gO + RHO_LOCAL*||gG+gO||/||gL|| * gL (arm A: gG+gO). Nonfinite -> raise. delta <- projection of delta - sign(g).
Efficiency: views=build_views(delta); x=views.detach().requires_grad_(); encode x once per model; separate autograd.grad of G and of O with respect to
[x, H_full of each model], then L with respect to x; pull back with autograd.grad(views, delta, grad_outputs=...). Batch the 10 views in one forward.

## 8. Logging: trajectory.jsonl, one line per step, flushed
Every step: pair_id, arm, step(1-based), fingerprint, elapsed_seconds, G, O, L_E, L_R, D (exactly Exp16's fixed_distance_after: full image, fixed target
unit(.6*img(target)+.4*text), mean over models), norms gG gO gL, cos_GO, cos_GL, cos_OL, cos_baseL, cos_prev (total gradient), sign_flip_fraction,
updated_fraction, path_efficiency_25, rms, frac_ge15, linf, transport {entropy, conflict_mass_G = mean T-mass with kappa^G<0, conflict_mass_O}.
Arm A: local fields null.
Every 10 steps and step 1: per-view pulled-back total gradients (10): mean pairwise cosine, fraction negative; coordinate cancellation
1 - sum|sum_v g_v|/sum sum_v|g_v|; coverage fraction of the union of the crops.
Every 25 steps, step 1 and step 300: ER panel and fixed-view panel.
 ER panel (identical for EVERY arm): full adversarial image, entity-relation nodes, T as arm C (no P). Per entity cos(zhat_e,z_e), per edge
 cos(zhat_e-zhat_f, z_e-z_f), each averaged over models. Also evaluated once for the clean source, the clean target and Exp16's stored adv.png
 -> er_reference.json. Recovery = (adv-source)/(target-source) per entity/edge; null if the denominator <.05; then mean over entities / over edges.
 Fixed-view panel: 5 views (full image + 4 frozen crops), as in Exp19's panel_values: panel_G, panel_O.
Save adv_s100.png, adv_s200.png, adv.png, receipt.json (hashes, linf, quantized linf <=16). All diagnostics: no effect on delta, RNG or the update.
Resume: complete receipt with the same fingerprint -> skip; else restart that run. Protocol/fingerprint must not contain pairs, lane or arms list.

## 9. Inputs
As Exp19's build_bundle (same zips, hashes and LLaVA bank) plus Exp16 reference: adv.png and the trajectory rows at steps 1,50,100,150,200,250,300 from
C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/raw_attack_complete/production/E16_OSRT_feasible_pixels/E16_OSRT_feasible_pixels/<pair:04d>/.

## 10. heldout.py (optional readout, never in optimisation, failure never fails the run)
Local-cache only (local_files_only=True, never download): openai/clip-vit-large-patch14-336 @ ce19dc912ca5cd21c8a653c79e251e808ccabcd1 and
google/siglip2-base-patch16-224 (a cached snapshot whose folder starts with 75de2d55). For adv.png of every run and Exp16's: cos(adv,target image),
cos(adv,source image), margin. Absent -> {"status":"not_cached"}. Runs after both lanes finish.

## 11. analyze.py (numpy + optional matplotlib; works on partial data)
summary.json, SUMMARY.md (Vietnamese, short: one table per question), figures: loss_curves.png (G, O, L, D per arm, mean of pairs, Exp16 D points),
gradient_curves.png (cos_GO, cos_GL, cos_OL, norms, view conflict), entity_recovery.png (per pair bars incl. Exp16). Matplotlib Agg.
Verdicts with DESIGN section 5's rules: H1 (A vs Exp16's D), H2, H3: PASS / FAIL / UNCLEAR (neither), provisional if fewer than 20 valid pairs for that hypothesis. 1e-9 tolerance. The 80% requirement becomes 16/20; preserve all numerical effect thresholds. H3 requires entity and relation improvements on at least 16 pairs each, counted separately as in the original analyzer; report missing eligibility, never lower 16 because recovery is undefined. No automatic caption/judge launch.
Also "đã hội tụ": |D300-D250|<.003 per arm; loss gain in the last 100 steps; fraction of the last 100 steps in which D rises.
Paired bootstrap interval over pairs for the H1–H3 differences (2,000 draws, seed 0), labelled with actual n (20 when complete), never a hard-coded 5.

## 12. Runner: user uploads ONE file and runs the cell. Visible logs are mandatory (SKILL.md section 5)
Cell: exec(open(sorted(glob('/marimo/h57_ops_cur_*.py'))[-1]).read()). exp26_molab_notebook.py is a one-cell marimo notebook with exactly that.
Entry: DISPATCH -> guard -> status -> live? attach : complete? show results : preflight -> unpack -> launch detached supervisor -> attach.
attach loop: refresh every 20 s IN PLACE with mo.output.replace(mo.md(...)) (marimo missing or API error: print one short line per refresh) until complete/error:
 stage, UTC time, elapsed, heartbeat age; "runs complete k/80"; per lane: arm, pair, step/300, G, O, L_E, L_R, D, cos(O,L), seconds per step, estimated finish;
 last 4 log lines; errors. Bounded size. KeyboardInterrupt leaves the supervisor running; rerunning the cell re-attaches and never relaunches.
On complete: SUMMARY.md, the three figures, grounding images and an mo.download button for exp26_results.zip; also print its path.
During prefetch show which model is downloading/cached. Packages missing -> E26_MISSING_PACKAGES and stop. Never pip install.
Supervisor: prefetch the three pinned CLIPs inside MoLab (HF cache logic as Exp19) -> smoke (finite, linf<=16, exactly 3 rows per arm, and for arm D a nonzero
h^G and h^O) -> two lanes -> heldout -> analysis -> exp26_results.zip (no weights) -> done. Exits by itself. No judge or captions.

## 13. Tests (python -m unittest discover -s src/exp/exp26_cert/tests -p "test_*.py" -v; no -I)
Views: first five gains and rect 0 equal Exp16's; 10 distinct rects; arm independence. Base loss: with fake models, G and O of arm A equal a direct independent
computation. Sinkhorn: column sums, total mass, balanced case vs. brute-force LP-like check on 3x3, no NaN at extreme costs. Conflict: toy where one node opposes
h^O -> arm D moves mass away from it relative to arm C; kappa matches a naive loop; T of C unchanged by kappa logging. Relations: a toy layout where the
relative-position cost picks the correctly arranged patch. Gradient of L: finite differences with T fixed (float64). Tiny random CLIPModel: hook gives nonzero
dG/dH, last-layer patch tokens give zero; dense shape. Local strength: ||scaled gL|| = .3||gG+gO||. Diagnostics on/off -> identical delta. E2E 3 steps x 4 arms with fakes:
all fields, linf<=16, all finite. analyze: verdict boundaries, partial data. Runner/supervisor: port Exp19's tests (guard, no relaunch, order, zip on failure, LF, sha).
