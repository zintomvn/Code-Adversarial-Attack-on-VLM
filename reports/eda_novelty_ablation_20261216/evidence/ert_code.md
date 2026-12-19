# ERT as implemented (src/exp/exp28_head2head): formulas, constants, file:line

## Verification status (read this first)

Method: a Haiku reader wrote the audit below; I then re-opened the code and checked the load-bearing lines myself. All references are to `src/exp/exp28_head2head/` unless noted.

Verified by me against the files (line numbers confirmed):
- `transport.py` read in full (all constants at :18-35; heat/z-score/softmax/node construction :81-102; Sinkhorn :159-170; relation cost :173-190; plan solve :193-204; L_E :243-245; L_R :248-258).
- `attack.py` :36-62 (arm specs, constants, background prompts), :94-142 (gains, rectangles, views, projection), :171-210 (context, fixed/source_fused, target averaging), :266-272 (local_mix), :323-345, :360-430 (loop: losses, gradients, local mix, sign update), :600-640 (text prompts `"a photo of {e}"`, 4 background prompts).
- `core.py` :1-25 (`unit`, `orthogonal_source`), `surrogates26.py` (whole), `vendor/historical_ladder.py` :120-156 (seed and crop sampler).
- `cmp` of `attack.py, transport.py, core.py, models.py, surrogates26.py, vendor/historical_ladder.py, vendor/ladder.py` between `exp27_ert_transfer` and `exp28_head2head`: all byte-identical; `exp1_osrt_no_ot/core.py` is byte-identical to exp28's `core.py`.
- Doc statements D3, theory 3.3 (heat with one background text), L_O weight 1/3: re-read in `reports/exp27_ert_transfer_20261212/theory/ert.md:138-141, 197-201, 312-314`.
- Exp1 comparison rows checked at: `exp1_osrt_no_ot/attack.py:20` (5 scales), `:44-55` (dynamic weights x3), `:63-64` (delta-only clamp), `:147-151` (5 gains, orthogonal_source), `:182` (`local_ot=False`).

Not re-verified by me (taken from the Haiku audit; treat as probable, not certain): the diagnostics/"computed but unused" table (a), the doc-vs-code rows D1-D2, D4-D15 beyond the lines named above, the graphs.json statistics (entity counts per pair, edge counts, the ~40 entity strings with colour/number words), exact line cites inside `build_bundle.py`, `protocol.py`, `supervisor.py`, `ert_launch.py`, and the `vendor/ladder.py` revision hashes (the dict I saw at ladder.py ~79-100 shows the same three snapshot SHAs).

Additional facts I confirmed that the audit below states less plainly:
1. Local-loss tokens are `layers[-2]` outputs, i.e. the input to the last vision block (`surrogates26.py:18, 30-45`). The local loss `L_E + 0.5 L_R` therefore backpropagates from patch tokens at the penultimate layer; the global loss goes through the full model to the pooled CLS projection (`surrogates26.py:44`). The code comment at `surrogates26.py:3-6` says final-layer patch tokens give zero gradient to the pooled CLS output, which is why that hook point was chosen.
2. The three-way relaxation: only the adversarial-patch side is KL-relaxed (exponent 0.5/(0.5+0.1)=0.8333 applied to the `f` update, `transport.py:168`); the node side `g` update has exponent 1 (`:169`), so node column sums equal the node masses exactly. Plan is detached before the loss (`attack.py:399, 404`).
3. Sign of effect: delta update is `delta - sign(total)` (`attack.py:426-428`); `loss_g` and `loss_o` are expressed as costs to minimise (`:375-376`).
4. Entity text for the heatmap is `"a photo of {entity}"` where `entity` is the free-text string in graphs.json, which may include attributes/counts ("two white horses"); background is the unit-normalised mean embedding of four fixed prompts (`attack.py:56-57, 624-626`). The theory doc describes one background text; the code uses four (discrepancy D5, confirmed).
5. MPCAttack official code, for comparison (not ERT): random initial delta `16/255*randn`, one `RandomResizedCrop(scale=[0.5,0.9])` on the adversarial image only, MI-FGSM momentum 0.9 without gradient normalisation, clip delta to eps only (`src/MPCAttack/generate_adversarial_examples_MPCAttack.py:104, 128, 173, 196-199, 246`). ERT's crop scale range (0.5, 0.9) equals MPC's default.

Open question the code cannot answer: whether `L_G` summed over 3 surrogates versus `L_O` averaged (weight 1/3) is intended in the paper formulation; the theory doc says so explicitly (`ert.md:199-201`).

---

# ERT attack as implemented in src/exp/exp28_head2head (read-only audit)

Repo root: `d:/University/Research/Graduation thesis/Experiments/Code-Adversarial-Attack-on-VLM`
Code root: `src/exp/exp28_head2head/` (abbreviated `E28/`). Citations are `file:line` and every line was read with `cat -n` / `grep -n`.
Nothing was executed, no model was loaded, no API was called. Only reads, `diff -q`, `sha256sum`, and a pure-Python JSON read of graphs.json (stdlib, no torch).

Research objective (E28 scope, `E28/protocol.py:3-9`, `reports/exp28_head2head_20261212/DESIGN_vi.md:5`): ERT (arm E27C_10V_ERT) vs MPC on FOA 0..99, eps 16, 300 steps. Surrogates (3 CLIP) optimise; held-out encoders and VLM captions measure. The clean target caption is only a scoring reference (`E28/attack.py:5-8`).

Arm definition in the code: `ARM_SPECS['E27C_10V_ERT'] = dict(local='ert', ...)` (`E28/attack.py:39-43`). Only this arm is run by E28 (`E28/ert_launch.py:3`, `E28/protocol.py:121-126`).

Terms used below:
- **OSR / OSRT / g_O**: the orthogonal-source term `L_O` and its pixel gradient `gO` (`E28/attack.py:376`, `:386`).
- **10V**: 10 spatial views per step (`E28/attack.py:46`).
- **rho**: `RHO_LOCAL` = 0.3, the local gradient scale (`E28/transport.py:31`).

---

## 0. Where the ERT constants live (how they are passed)

| Item | Value | Where defined | Overridable at runtime? |
|---|---|---|---|
| ENTITY_MASS / SCENE_MASS | 0.6 / 0.4 | `E28/transport.py:18-19` | No (module constant) |
| HEAT_TAU | 0.5 | `E28/transport.py:20` | No |
| SINKHORN_EPS | 0.1 | `E28/transport.py:21` | No |
| SINKHORN_ITERS | 30 | `E28/transport.py:22` | No |
| ADV_RELAX | 0.5 | `E28/transport.py:23` | No |
| REL_COST | 0.5 | `E28/transport.py:24` | No |
| CONFLICT_COST / CONFLICT_CLAMP | 1.0 / 3.0 | `E28/transport.py:25`, `:32` | No; never used in the ERT arm (see 1-C below) |
| REL_ROUNDS | 2 | `E28/transport.py:26` | No |
| KMEANS_K / SEED / ITERS | 10 / 2023 / 50 | `E28/transport.py:27-29` | No (arm B only) |
| LAMBDA_REL | 0.5 | `E28/transport.py:30` | No |
| RHO_LOCAL | 0.3 | `E28/transport.py:31` | No |
| PATCH_EXPONENT_CERT | 0.5/(0.5+0.1) = 0.8333 | `E28/transport.py:33` | No |
| N_VIEWS / SCALES | 10 / (0.25,0.5,1,2,4)*2 | `E28/attack.py:46-47` | No |
| EPSILON / INPUT_RES | 16 / 224 | `E28/attack.py:48-49` | No |
| CROP_SCALE / CROP_RATIO / SEED | (0.5,0.9) / (3/4,4/3) / 2023 | `E28/vendor/historical_ladder.py:27`, `:33-34` | No |
| steps | default 300 | `E28/attack.py:582` | Yes: `--steps`, but only 3 or 300 allowed (`E28/attack.py:587-588`) |
| FINAL_STEPS | 300 | `E28/protocol.py:23`, `E28/supervisor.py:33`, `E28/runner_template.py:37` | Passed as `--steps` (`E28/protocol.py:121-126`, `E28/supervisor.py:160-161`, `:376`) |
| pairs / arms / lane / device | CLI | `E28/attack.py:578-585`; `E28/protocol.py:124-126` | Yes, via CLI |

- `E28/ert_launch.py` loads `attack.py` as-is (`:21-27`) and widens three module globals before `main()` (`:16-18`, `:30-34`): `COHORT_PAIRS` 20..59 to 0..99, `DIAG_EVERY` 50 to 100, `PANEL_EVERY` 50 to 100. The docstring says the update is unaffected (`:5-9`).
- `E28/protocol.py` contains no ERT maths constants. It only carries `ERT_ARM='E27C_10V_ERT'` (`:21`), `EPSILON=16` (`:22`), `FINAL_STEPS` (`:23`), `SMOKE_STEPS` (`:25`) and the command builder `ert_command` (`:121-126`).
- `E28/methods.py` has no ERT constants. `finalize_ert` (`:154-173`) only adds linf fields to receipts. `smoke_check` (`:196-199`) only reads the trajectory.
- `E28/runner_template.py` has no ERT constants. The only one is `_e28_FINAL_STEPS = 300` (`:37`).
- The `protocol.json` written by `attack.py` records the constants (`E28/attack.py:551-573`, local dict at `:561-566`). It does not read them from any file.
- `E28/attack.py:38` `SCHEMA = 'exp27-ert-v1'` (the schema name is still the Exp27 one).
- `momentum=0.0` and `alpha=1.0` are recorded only (`E28/attack.py:560`). No momentum code exists.
- `args.diagnostics = True` is forced in main (`E28/attack.py:592`), so diagnostics cannot be turned off.

---

## 1. Source-image views and augmentation

**Formula.** For step t (0-based) and view v = 0..9, the view is
`view_v = resize224_bilinear_antialias( crop_{R_v}( clamp_{0,255}( (x_s + delta) * g_{v,c} * s_v ) ) )`
with c = R,G,B.
- `x_s + delta` is the photo copy first, then the crop (`E28/attack.py:109-124`).
- `s_v = SCALES[v]`, so s = (0.25, 0.5, 1, 2, 4, 0.25, 0.5, 1, 2, 4) (`E28/attack.py:47`, `:120-124`).
- Gains `g_{v,c} ~ U(0.5, 1.5)` i.i.d., 10x3 draws per step from `random.Random(step_seed(pair, step, 'photo'))` (`E28/attack.py:94-97`; seed function `E28/vendor/historical_ladder.py:126-129`, SHA-256 of `"2023:{pair:04d}:{step}:{purpose}"`).
- Crop rectangle `R_v = crop_rectangle(pair, step, 'adv' if v==0 else f'adv_v{v}')` (`E28/attack.py:100-102`). Sampler (`E28/vendor/historical_ladder.py:132-156`): area fraction U(0.5, 0.9) (`:33`, `:144`), aspect log-uniform in [3/4, 4/3] (`:34`, `:145`), 10 tries (`:143`), centre fallback (`:150-156`). Seeded per (pair, step, role) from a private `random.Random` (`:140`).
- Resize: `torchvision.transforms.functional.resized_crop(..., [224,224], BILINEAR, antialias=True)` (`E28/attack.py:113-117`).
- Views depend only on (pair, step), not on the arm (`E28/attack.py:120`, docstring `:121`).
- Surrogate pre-processing after the view: Resize(224, bicubic) + CenterCrop(224) + CLIP mean/std (`E28/models.py:35-38`). The input is already 224, so this is a no-op in size.

**Number of views.** 10 forward views per step (`E28/attack.py:46`, `:371`). Only one view set is used for the gradient. There is no separate gradient-view subset (unlike Exp1, see (d)).

**Flips.** NOT FOUND. Grep for `flip|hflip|RandomHorizontalFlip|mirror` over `E28/*.py` and `E28/vendor/*.py` returns only `sign_flip` diagnostic names (`E28/attack.py:62, 435-440, 468`).

**Other augmentation.** None besides scale, RGB gain, and crop.

**Target views (used for target averaging only).** `target_rects`: `crop_rectangle(pair, step, 'target' if v==0 else f'target_v{v}')` (`E28/attack.py:105-106`). `target_views` only crops the clean target with those rectangles and does NOT apply photo scale or gain (`E28/attack.py:127-128`).

**Discrepancy note.** See (b)-D2 for doc-vs-code on the RGB gains.

---

## 2. Target-view averaging (tbar, obar)

Computed once per step, under `no_grad`, shared by all views (`E28/attack.py:199-210`):
1. `views_T = target_views(clean_target, pair, step)`, 10 crops (`E28/attack.py:202`, `:127-128`).
2. For each surrogate m: `F_mv = encode(views_T).global_` (unit, `E28/attack.py:205`; `E28/surrogates26.py:44`).
3. `fused_mv = unit( 0.6 * F_mv + 0.4 * t_m )`, where `t_m = unit(get_text_features(LLaVA target caption))` (`E28/attack.py:206`; text from `E28/attack.py:622` and `E28/surrogates26.py:61-68`).
4. `tbar_m = unit( mean_v fused_mv )` (`E28/attack.py:207-208`).
5. `obar_m = orthogonal_source(source_fused_m, tbar_m, eps=1e-4)` (`E28/attack.py:209`).

Notes:
- The mean is over the 10 target views of the fused vectors, which are themselves unit-normalised (`unit` is `core.py:8-9`), and then the mean is unit-normalised again.
- The clean target full image is NOT used in tbar. It is used only in `fixed` (see item 3).

---

## 3. Image-caption fusion target (0.6 / 0.4)

Yes, 0.6 image and 0.4 text. Used in three places in E28:

| Use | Formula | Code |
|---|---|---|
| Per-step target, 10 views (loss side) | `unit(0.6*img_view + 0.4*txt_target)` then mean over views, unit | `E28/attack.py:206-207` |
| Source anchor (loss side, for O) | `source_fused = unit(0.6*img(clean source full) + 0.4*txt_source)` | `E28/attack.py:183` |
| Clean target full image (diagnostic only) | `fixed = unit(0.6*img(clean target full) + 0.4*txt_target)` | `E28/attack.py:182` |

- **Text.** Both captions are the independent LLaVA bank captions: `caption` for role target/source (`E28/build_bundle.py:227-243`, `E28/attack.py:526`, `:622-623`). Not any VLM caption.
- **Text encoder.** Each surrogate's own `get_text_features`, pooled output, then unit (`E28/surrogates26.py:61-68`; the `text_projection` is inside CLIP's `get_text_features`). Tokeniser is the surrogate's own (`E28/surrogates26.py:64`).
- **Image encoder.** Each surrogate's `visual_projection(pooler_output)`, then unit (`E28/surrogates26.py:44`; parallel path `E28/models.py:44-46`).
- **Normalisation.** `unit` = `F.normalize(x.float(), eps=1e-8)` (`E28/core.py:8-9`), applied to the 0.6/0.4 combination (not before it). Both the image and text inputs are already unit vectors.
- **Naming trap.** The 0.6/0.4 in `ENTITY_MASS/SCENE_MASS` (`E28/transport.py:18-19`) is a different parameter. It sets node masses, not the fusion weights.

---

## 4. Global loss (L_G, L_O)

Computed from the 10 adversarial views (`E28/attack.py:371-376`), on the pooled global CLIP feature only (`E28/surrogates26.py:44`):

- `L_G = - sum_{m=1..3} mean_v <F_mv, tbar_m>` (`E28/attack.py:375`). Sum over surrogates with weight 1 each, no 1/|M|.
- `L_O = (1/3) * sum_{m} mean_v <F_mv, obar_m>` (`E28/attack.py:376`). The `/count` with count = 3 (`E28/attack.py:367`).
- Weights are uniform. No dynamic model weights (`E28/attack.py:570`, `weights='uniform (Exp16 dynamic weights ... replaced by 1 ...)'`).
- Update direction: `delta <- delta - sign(total)`, so L_G is minimised (cosine to target goes up) and L_O is minimised (the component along obar goes down).
- The asymmetry is real: L_G is a sum over 3, L_O is a mean over 3, so the scalar weight of L_O relative to L_G is 1/3 (also stated in `reports/exp27_ert_transfer_20261212/theory/ert.md:199-201`, which I read).

---

## 5. OSR term g_O

**What it is.** `g_O = d L_O / d delta` (pixel space) (`E28/attack.py:386`). It is the pullback through the 10 views of the gradient of L_O w.r.t. the adversarial views.

**Layer / tokens.** The loss uses only the pooled global feature `unit(visual_projection(pooler_output))` (`E28/surrogates26.py:44`). It does not use patch tokens. The gradient w.r.t. hook tokens `e.full` is also computed (`E28/attack.py:379`, `:384`), but only for logging (`h_o`, see (a)).

**Reference / anchor.** `obar_m = unit(s_m - (s_m . tbar_m) tbar_m)` with s_m = `source_fused_m` (`E28/core.py:18-22`, called at `E28/attack.py:209`). The anchor is the clean-source fused feature (`E28/attack.py:183`, fixed per pair). The direction is re-projected every step against the current `tbar_m`. If the residual norm is <= 1e-4, obar is zero (`E28/core.py:21-22`).

**Combination with g_G.** `base = gG + gO` is a plain sum of the two pixel gradients (`E28/attack.py:387`). No projection, no orthogonalisation of gO against gG, no normalisation of gO. Only the local term is rescaled (item 12).

**Scale.** The raw gradient scales are not normalised. L_G is a sum over 3 surrogates and L_O is a mean over 3 (item 4).

---

## 6. Entity localisation heatmap

Per surrogate m, per pair (once, under `no_grad`; `E28/attack.py:185-190`, `E28/attack.py:622-626`):
- Dense patch features `D` from MaskCLIP-style value path on the clean target full tokens (`E28/surrogates26.py:47-54`; `dense = model.dense(enc_target.full)[0]`, `E28/attack.py:185`). N = side^2 patches.
- Entity text: `e_text = unit(get_text_features("a photo of {entity}"))` (`E28/attack.py:624`, `E28/models.py:82-94`).
- Background text: `bg = unit( mean of 4 prompts )`, prompts = `('a photo of something', 'a photo of the background', 'a blurry photo', 'a photo of a texture')` (`E28/attack.py:56-57`, `:626`).
- `heat[i,e] = D_i . e_text_e - D_i . bg` (`E28/transport.py:86`).
- z-score over patches per entity: `(heat - mean_i) / max(std_i, 1e-6)` (`E28/transport.py:87-89`, population std).
- `w_ie = softmax_i( z_ie / tau )` with tau = HEAT_TAU = 0.5 (`E28/transport.py:90`, `:20`). Softmax over patches, so each entity column sums to 1.
- Entity vectors and positions: `z_e = unit( sum_i w_ie H_i - c )` (`E28/transport.py:92`) and `q_e = sum_i w_ie pos_i` (`E28/transport.py:93`). `H_i` = clean-target patch tokens (layers[-2] output, CLS dropped), `pos_i` = patch centre in [0,1]^2 (`E28/transport.py:42-46`).
- Heatmap is stored only for overlays (`E28/transport.py:77`, `:102`; `E28/attack.py:296-318`, `:629-633`).

**Background discrepancy:** see (b)-D7.

---

## 7. Entity / scene node construction and graphs.json

**Data (verified by a stdlib JSON read of `E28/graphs.json`, pairs 0..99).**
- Schema `exp28-graphs-v2` (`E28/graphs.json` header). Each pair: `target_caption`, `entities` (list of strings), `edges` (list of `[i, j, relation_text]`) (`E28/graphs.json` pairs; the builder reads them at `E28/build_bundle.py:193-198`).
- Entities per pair: 2 (56 pairs), 3 (40 pairs), 4 (4 pairs). Edges per pair: 1 (56), 2 (40), 3 (4). No pair has 0 edges. No edge has i == j or an out-of-range index. No duplicate entity strings.
- About 40 entity strings include colour, number, or size words (regex count by me). Examples: pair 12 `"two white horses"`, `"red feathers"`; pair 10 `"a blue boat"`. So attributes are carried inside the entity string.
- Pair 11 keeps two entities that are exceptions to the explicitness rule: `"a railway track"` and `"mountains"` (`E28/protocol.py:39-49`).

**Node construction (per surrogate, `E28/transport.py:81-102`).**
- Entity nodes: one per graph entity, from heat (item 6). Count E = len(entities).
- Scene nodes: 4 fixed quadrants of the target patch grid, split by `pos_y < 0.5` and `pos_x < 0.5` (`E28/transport.py:94-96`). Node vector `unit(mean of clean-target tokens in quadrant - c)` (`E28/transport.py:97`). Scene nodes are not in the graph and have no edges.
- Node count K = E + 4 (6 to 8 nodes per pair).
- Node marginal b: each entity 0.6/E, each scene node 0.1 (`E28/transport.py:99-100`). Scene nodes are not connected by any relation term.

**Use of relation labels.** The third element of each edge (the relation text, e.g. "sitting in") is NOT used anywhere in the attack:
- `edges = [tuple(e[:2]) for e in graph['edges']]` (`E28/attack.py:176`) drops it.
- `build_structure` receives only 2-tuples (`E28/attack.py:189-190`, `E28/transport.py:102`).
- `relation_loss` uses ordered `(first, second)` pairs (`E28/transport.py:248-258`), but the cosine `1 - cos(zhat_f - zhat_s, z_f - z_s)` is invariant if both differences are reversed. Neighbour lists are symmetric (`E28/transport.py:59-64`). So edge direction is also effectively unused.
- Relation labels are stored only, in graphs.json.

---

## 8. Token centering (c)

`c_m = 0.5 * ( mean_i H^tgt_i + mean_i H^src_i )` (`E28/transport.py:85`), where `H` = patch tokens (CLS dropped, `E28/surrogates26.py:45`) of the **full clean target** and the **full clean source** (not views, not photo-augmented). Computed once per pair per surrogate (`E28/attack.py:186-187`, `:189`). The same formula is used for the k-means structure (`E28/transport.py:146`), which is not used for ERT.

Adversarial vectors: `a_i = unit(H^adv_i - c)` (`E28/attack.py:393-398`, `E28/transport.py:33`).

---

## 9. Entity loss L_E

- Plan `T` (detached) per view, per surrogate: `T = Sinkhorn(C)` (item 11), with C = relation-augmented cost (item 10).
- Per surrogate and view: `L_E,m,v = sum_{i,k} T_ikv * (1 - a_iv . z_k)` (`E28/transport.py:243-245`). The plan is constant (`E28/attack.py:399` uses `plans[i].detach()`).
- `L_E = (1/3) * sum_m mean_v L_E,m,v` (`E28/attack.py:399-400`; `.mean()` over views then `/count`).
- Gradient path: through `a_grad = unit(H^adv - c)` (`E28/attack.py:396-398`), then pixels via `views` (item 13 path, `E28/attack.py:408-409`).
- Because T is detached and z is fixed, the gradient is `d L_E / d a_i = - sum_k T_ik z_k` (projected onto the tangent by the unit op) through the hook tokens.

---

## 10. Relation cost and L_R

**Relation cost (inside Sinkhorn, `E28/transport.py:173-190`).**
- Barycentre of node f's mass: `p_f = sum_i T_if pos_i / sum_i T_if` (`E28/transport.py:177-179`). `pos_i` = adversarial patch centres in full-image coords via `view_positions` (`E28/transport.py:49-56`, `E28/attack.py:332`).
- For entity e with neighbours N(e): `C_rel(i, e) = (1/|N(e)|) * sum_{f in N(e)} || pos_i - (p_f + q_e - q_f) ||^2` (`E28/transport.py:181-188`).
- Scene columns and entities without neighbours get 0 (`E28/transport.py:176`, `:181-183`).
- Normalised per view: `C_rel / (mean over (i, entity columns) of C_rel + 1e-6)` (`E28/transport.py:189-190`).

**Plan with relation (`E28/transport.py:193-204`).**
- `T0 = Sinkhorn(C0)`, then `REL_ROUNDS = 2` times: `C_rel(T)`, then `T = Sinkhorn(C0 + REL_COST * C_rel)` (`E28/transport.py:199-203`). Three Sinkhorn solves in total.
- `C0 = (1 - a z^T) / mean over (patches, nodes)` per view (`E28/transport.py:152-156`). No conflict term: `conflict=None` in every call (`E28/attack.py:337`, `:339`; `E28/transport.py:197-198`).

**L_R (`E28/transport.py:248-258`, `E28/attack.py:404-407`).**
- `zhat_k = unit( sum_i T_ik a_i )` per view (`E28/transport.py:252`), T detached, a with gradient.
- `L_R = (1/3) * sum_m mean_v mean_{(e,f) in edges} [ 1 - cos(zhat_e - zhat_f, z_e - z_f) ]` (`E28/transport.py:253-258`; `E28/attack.py:404-406`). Edges are the graph entity pairs only.
- L = L_E + LAMBDA_REL * L_R with LAMBDA_REL = 0.5 (`E28/attack.py:407`, `E28/transport.py:30`).

---

## 11. Sinkhorn

- Implementation: log domain, fixed iterations, no convergence test (`E28/transport.py:159-170`).
- eps = SINKHORN_EPS = 0.1 (`E28/transport.py:21`). Iterations = 30 (`E28/transport.py:22`, `:167`).
- Patch marginal: uniform `log a = -log N` (`E28/transport.py:163`).
- **Unbalanced relaxation on the patch side only.** The f-update is `f = p * eps * (log a - LSE_k((g_k - C)/eps))` (`E28/transport.py:168`), with p = PATCH_EXPONENT_CERT = ADV_RELAX/(ADV_RELAX + SINKHORN_EPS) = 0.5/0.6 = 0.8333 (`E28/transport.py:23`, `:33`). This is a KL-type relaxation (the "tau" of standard unbalanced OT appears as ADV_RELAX = 0.5). The code does not contain the names `tau`, `rho_kl` or `rho` for this quantity. NOT FOUND for those names.
- Node marginal b: exact. The g-update is `g = eps * (log b - LSE_i((f_i - C)/eps))` with exponent 1 (`E28/transport.py:169`, `log_b` at `:164`).
- Output plan: `T = exp((f + g - C)/eps)` (`E28/transport.py:170`). Column sums equal b exactly; total mass per view is 1 (since sum b = 1); row sums are not constrained.
- Cost: C0 (item 10) plus REL_COST * C_rel when relation=True (`E28/transport.py:198`, `:203`). No conflict cost.
- Balanced variant (arm B only, not ERT): patch exponent 1 (`E28/transport.py:34`, `:337`).

---

## 12. Gradient combination with rho (local gradient scaling)

- `base = gG + gO` in pixel space (`E28/attack.py:387`).
- `gL` = pixel gradient of `L = L_E + 0.5 L_R` (`E28/attack.py:408-409`): `grad_x_l = dL/dx` (`:408`), then `pixel_l = VJP(views, delta, grad_x_l)` (`:409`).
- `total = base + RHO * ||base|| / ||gL|| * gL` with RHO = 0.3 (`E28/attack.py:266-272` `local_mix`, `:410`; `E28/transport.py:31`). The local part has norm exactly 0.3 * ||gG + gO|| at every step.
- If `||gL|| = 0`, the local term is off and `total = base` (`E28/attack.py:270-271`).
- Normalisation: a per-step scalar rescale to match norms. No projection, no orthogonalisation, no EMA. Norms are over the full flattened pixel tensor (3x224x224).
- `local_scale` is computed (`E28/attack.py:411`) but only used by diagnostics (`:418-420`).
- Note the doc wording "chuẩn của nó luôn bằng 30% gradient toàn cục" (theory/ert.md:314, see (b)-D3).

---

## 13. Pixel update and projection

- Direction: `direction = sign(total)` (`E28/attack.py:426`). Sign, not Adam (no Adam anywhere in E28/ERT).
- Projection and update: `delta <- clip(delta - direction, lo, hi)` with `lo = max(-16, -source)`, `hi = min(16, 255 - source)` (`E28/attack.py:138-142`, `:428`). This enforces both eps-ball and the valid image domain.
- Step size: 1 pixel level per step (alpha = 1.0, `E28/attack.py:560`; theory/ert.md:337 "bước sign(g) kích thước 1/255"). Units are 0..255 pixels, so 1.0 = 1/255 in [0,1] scale.
- Momentum: 0 (`E28/attack.py:560`). Not implemented.
- Init: `delta = 0` (`E28/attack.py:360`).
- Iterations: 300 in production (`E28/protocol.py:23`, `E28/supervisor.py:376`), 3 smoke (`E28/protocol.py:25`, `E28/attack.py:587-588`).
- Epsilon: 16 pixel levels (`E28/attack.py:48`, `:490-491` linf check, `:492-494` quantised check).
- Zero-gradient pixels stay put (sign 0, `E28/attack.py:426`).
- Final image: `save_image(source + delta)` adds 0.5, clamps, casts to byte (`E28/attack.py:154-159`, `:495`).
- Finite checks: `E28/attack.py:414-415`. Domain check `:487-488`.

---

## 14. Number and identity of surrogates

Three CLIP surrogates (ERT). They are the same three as the ERT design (`E28/DESIGN_vi.md:17`, read: "ERT dùng ba CLIP như Exp27"):
1. `openai/clip-vit-base-patch16` @ `57c216476eefef5ab752ec549e440a49ae4ae5f3` (`E28/vendor/ladder.py:79-80`).
2. `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (`E28/vendor/ladder.py:89`).
3. `laion/CLIP-ViT-g-14-laion2B-s12B-b42K` @ `4b0305adc6802b2632e11cbe6606a9bdd43d35c9` (`E28/vendor/ladder.py:98`).

Loader: `models.load_surrogates` (`E28/models.py:97-100`) reads `baseline().CLIP_SNAPSHOTS` (`E28/models.py:10-15`, `:98`). Wrapper: `surrogates26.wrap` (`E28/surrogates26.py:71-72`). Hook layer = `encoder.layers[-2]` (`E28/surrogates26.py:18`, `:30-36`).

Held-out encoders (measurement only, never in the attack): siglip2-base, SigLIP so400m, CLIP-L/14-336 (`E28/protocol.py:65-71`). None is loaded in `attack.py`.

Note: `E28/protocol.py:54-60` lists 5 PRAF/MPC surrogates (including InternVL3-1B and DINOv2); ERT does not use them.

---

## (a) Computed but not used in the final loss or update

| Quantity | Code | Effect on update |
|---|---|---|
| `kappa_g`, `kappa_o` (tangent cos of conflict) | `E28/attack.py:334-335`; `E28/transport.py:207-219` | None. Used only for `conflict_mass_G/O` logs (`:343-344`) |
| `conflict_mass`, `plan_entropy`, `h_norm_G/O` | `E28/attack.py:342-346`; `E28/transport.py:232-240` | Logs only |
| `h_g`, `h_o` (gradients w.r.t. hook tokens) | `E28/attack.py:378-384` | Only feed kappa (logs). Extra autograd calls |
| `conflict_penalty` (CERT conflict cost) | `E28/transport.py:222-229` | Never called in E28. `solve_plan` branch with `conflict` is never entered (`:197`) |
| `CONFLICT_COST`, `CONFLICT_CLAMP` | `E28/transport.py:25`, `:32`; recorded in `E28/attack.py:564` | Never used in the ERT arm |
| `kmeans` structure | built for every pair, `E28/attack.py:191`, stored `:194`; used only if kind == 'ot' (`:330`, `:397`) | Computed but unused in ERT (wasted spherical k-means, 50 iters, CPU float64, `E28/transport.py:105-141`) |
| `fixed` (clean-target global) | `E28/attack.py:182` | Used only for `distance_to_fixed` D (`:431`, `:216-218`) and `fixed_panel` (`:250-263`) |
| `directions` (orthogonal of source vs fixed) | `E28/attack.py:184` | Only `fixed_panel` O term (`:259-260`) |
| `distance` D | `E28/attack.py:431` | Logged only |
| `er_values`, `write_er_references`, `fixed_panel` | `E28/attack.py:221-263` | Logs only (diagnostic panels) |
| `per_view_pullbacks`, `view_diagnostics` | `E28/attack.py:275-293`, `:417-422` | Logs only (no RNG, no update change) |
| `local_scale` | `E28/attack.py:411`, `:420` | Only diagnostics |
| `crop_cos`, `cos_*`, `sign_flip`, `path_efficiency`, `rms`, `linf` | `E28/attack.py:435-476` | Logs only |
| `heat`, `weights` in Structure | `E28/transport.py:77-78`, `:102` | `weights` is used for z and q (used). `heat` stored for overlays only |
| Grounding overlays | `E28/attack.py:296-318`, `:629-633` | Logs only |
| `pos_full` | `E28/attack.py:195`, used in `er_values` (`:229`) | Diagnostic only |
| `entity_recovery_vectors` | `E28/transport.py:261-269` | Diagnostic only |
| `core.py` functions not imported by attack.py: `project_delta`, `calibrated_attention`, `target_anchors`, `anchor_loss`, `fact_weights`, `project_fg_gradient`, `GradientBalance`, `counterfactual_update`, `dynamic_weights`, `caption_centroid` | `E28/core.py:30-36`, `:39-41`, `:44-172`; import at `E28/attack.py:33` imports only `unit, orthogonal_source, gradient_cosine` | Dead code in the ERT path |
| `models.Surrogate.image`, `models.Surrogate.text` (5-caption centroid) | `E28/models.py:40-79` | Not called by `surrogates26.py` (which uses `base.model`, `base.normalizer`, `base.tokenizer`, `base.phrases`) |
| `momentum=0.0`, `alpha=1.0` | `E28/attack.py:560` | Recorded only |

---

## (b) Discrepancies between code and documents

Doc sources read: `reports/exp28_head2head_20261212/DESIGN_vi.md` and `IMPLEMENTATION_SPEC.md`; `reports/exp27_ert_transfer_20261212/DESIGN_vi.md`, `IMPLEMENTATION_SPEC.md` and `theory/ert.md`; `reports/exp26_cert_20261212/DESIGN_vi.md` (also `IMPLEMENTATION_SPEC.md`, because `transport.py:3` cites it). The Vietnamese text is quoted verbatim where used.

| # | Topic | Doc says | Code does | Citations |
|---|---|---|---|---|
| D1 | Formula for the local cost | Exp26 DESIGN: `C = C_giống + 0,5·C_bố cục + C_conflict` | ERT arm: `C = C0 + 0.5*C_rel` only. No conflict term (`conflict=None`). The `C_conflict` term is CERT (arm D), which Exp27 removed. Not a bug, because Exp27 says "Bỏ CERT" (`reports/exp27.../DESIGN_vi.md:13`) and "Remove arm D" (`IMPLEMENTATION_SPEC.md:17`) | exp26 `DESIGN_vi.md:26`; `E28/transport.py:197-198`; `E28/attack.py:325` |
| D2 | Photometric gains | Exp26 DESIGN: `10 view = 5 mức sáng × 2, mỗi view một crop riêng`. No mention of RGB gains | Code also applies per-view RGB gain U(0.5,1.5) x3 (`E28/attack.py:94-97`, `:109-110`). The theory doc mentions gains (`theory/ert.md:174`), Exp26 does not | exp26 `DESIGN_vi.md:56`; `E28/attack.py:94-97` |
| D3 | Local rescale wording | theory/ert.md 3.8: `Gradient cục bộ được co giãn để chuẩn của nó luôn bằng 30% gradient toàn cục` | Local norm = 0.3 * ||gG + gO|| (the sum of G and O), not 0.3 * ||gG|| | theory `ert.md:314`; `E28/attack.py:266-272`, `:410` |
| D4 | Units of eps and alpha | theory table: `ε, α, số bước | 16/255, 1/255, 300` | Code uses 16 and 1 in 0..255 pixel levels (same physical value, different unit) | theory `ert.md:396`; `E28/attack.py:48`, `:560`, `:428` |
| D5 | Background text for heatmap | theory 3.3: `heat = dense·text(e) − dense·text(background)` (one background text) | Background = unit(mean of 4 prompts) | theory `ert.md:140`; `E28/attack.py:56-57`, `:626` |
| D6 | Diagnostics cadence | exp27 IMPL §2: diagnostics and panels every 50 steps (`reports/exp27.../IMPLEMENTATION_SPEC.md:26`). exp28 IMPL §2: every 100 (`reports/exp28.../IMPLEMENTATION_SPEC.md:37`) | `DIAG_EVERY=50`, `PANEL_EVERY=50` in the exp27 file. exp28 overrides them to 100 at runtime | `E28/attack.py:54-55`; `E28/ert_launch.py:17-18`, `:32-33` |
| D7 | "Byte-identical / unchanged attack.py" | exp28 IMPL §2: `attack.py ... unchanged (copy byte-identical)` | File hash matches (see (c)), but runtime globals are overwritten (`COHORT_PAIRS`, `DIAG_EVERY`, `PANEL_EVERY`). The docstring discloses it. Wording is true at file level only | `E28/ert_launch.py:5-9`, `:30-34`; exp28 `IMPLEMENTATION_SPEC.md:36` |
| D8 | Graph explicitness rule | exp27 DESIGN_vi.md:15: only what the caption states explicitly ("chỉ lấy thứ caption nói rõ"); exp27 IMPL:23 checks >=2 entities and >=1 edge. The explicitness check is in `build_bundle.py:162-169` | Pair 11 has two entities that the rule would reject (`'a railway track'`, `'mountains'`); exempted by hand in `protocol.py` | exp27 `reports/exp27.../DESIGN_vi.md:15`, `IMPLEMENTATION_SPEC.md:23`; `E28/build_bundle.py:162-169`; `E28/protocol.py:39-49` |
| D9 | Relation labels | theory 3.3 (line 136) and exp26 DESIGN:82: relation is only spatial and feature-difference, labels not used | Consistent: labels dropped at `E28/attack.py:176` | theory `ert.md:136`; exp26 `DESIGN_vi.md:82` |
| D10 | Attributes in nodes | exp26 DESIGN:23: `Nút = entity kèm attribute` | Consistent: attributes are inside entity strings (e.g. `"two white horses"` pair 12). No separate attribute node | exp26 `DESIGN_vi.md:23`; `E28/graphs.json` |
| D11 | Sinkhorn naming | theory 3.6: `số mũ 0,5/(0,5+0,1) ≈ 0,83` | Consistent. Name in code is ADV_RELAX (`E28/transport.py:23`); no tau/rho_kl name | theory `ert.md:208`; `E28/transport.py:23`, `:33` |
| D12 | Entity mass wording | exp26 DESIGN:23 and theory 3.3: 60% entity, 40% scene | Consistent (`E28/transport.py:18-19`, `:99-100`). Note the same numbers also appear as fusion 0.6/0.4 (`E28/attack.py:206`), a different parameter | exp26 `DESIGN_vi.md:23`; theory `ert.md:143` |
| D13 | L_O weight | theory 3.5: explicit that L_O has weight 1/3 of L_G | Consistent (`E28/attack.py:375-376`) | theory `ert.md:199-201` |
| D14 | Patch side marginal | exp26 IMPL §6 (line 78): node side exponent 1, patch side ADV_RELAX/(ADV_RELAX+EPS) | Consistent (`E28/transport.py:163-170`) | exp26 `IMPLEMENTATION_SPEC.md:78`; `E28/transport.py:168-169` |
| D15 | Target averaging | exp26 IMPL §3 (line 35): `tbar = unit(mean over v of unit(.6*img+.4*text))` | Consistent (`E28/attack.py:205-208`) | exp26 `IMPLEMENTATION_SPEC.md:35` |

Items with no discrepancy: views (scales, crops), target crops, 0.6/0.4 fusion, L_G/L_O form, Sinkhorn constants, relation cost and L_R, rho = 0.3 and norm matching, projection, 3 surrogates. These match theory/ert.md sections 3.1-3.8 and the Exp26/27/28 DESIGN and IMPLEMENTATION_SPEC files.

---

## (c) Exp27 vs Exp28 copies

Command: `diff -q` and `sha256sum` (run in `src/exp/`). No output from `diff -q` for the five files (identical).

| File | exp28 vs exp27 | sha256 (first 12 hex) |
|---|---|---|
| `attack.py` | identical | `50b5dd89d394` |
| `transport.py` | identical | `4c929c6b6cea` |
| `core.py` | identical | `a970375514e0` |
| `models.py` | identical | `ffb2418d1ced` |
| `surrogates26.py` | identical | `acd40c8aa7da` |
| `vendor/historical_ladder.py` | identical (also identical to exp1) | `0aaae3f032fc` |
| `vendor/ladder.py` | identical | identical prefix |
| `graphs.json` | **differs** (exp28: 100 pairs, schema `exp28-graphs-v2`; exp27: 40 pairs 20..59, schema `exp27-graphs-v1`) | n/a |

- For pairs 20..59, the `entities` and `edges` in exp28 `graphs.json` are identical to exp27 `graphs.json` (checked by Python, 0 differences). `exp28 graphs[0..19]` equals `src/exp/exp26_cert/graphs.json` (0 differences).
- The exp28 `ert_launch.py` runs the unchanged `attack.py` with three widened module globals (item 0). The ERT arm in E28 is therefore exp27's code with a different pair range and different logging cadence.

---

## (d) OSR / OSRT in exp1_osrt_no_ot vs exp28

Exp1 file: `src/exp/exp1_osrt_no_ot/attack.py`. Its `core.py` is identical to exp28 (`sha256 a970375514e0...`). Its `vendor/historical_ladder.py` is identical to exp28's.

| Aspect | exp1 (OSRT without OT) | exp28 ERT |
|---|---|---|
| Photometric scales | (0.25,0.5,1,2,4), 5 views (`E1/attack.py:20`, `:155`) | 10 views with scales doubled (`E28/attack.py:46-47`) |
| Gains | `rng.uniform(.5,1.5)` x3 for 5 views (`E1/attack.py:146-147`) | same stream, 10 views; first 5 identical (`E28/attack.py:94-97`) |
| Source crop | one shared `'adv'` rectangle per step for all 5 views (`E1/attack.py:136`, `:161`; `SeededCrop` at `E1/vendor/historical_ladder.py:174-191`) | 10 rectangles, `'adv'` and `'adv_v{v}'` (`E28/attack.py:100-102`) |
| Target anchor per step | one target crop, `fused` from it (`E1/attack.py:149-150`) | mean over 10 target crops (`E28/attack.py:199-209`) |
| Target anchor init | `fixed` from full target (`E1/attack.py:143`) | `fixed` from full target (`E28/attack.py:182`) |
| Source anchor | `source_fused` from clean source (`E1/attack.py:254`) | same (`E28/attack.py:183`) |
| O direction | `orthogonal_source(source_fused, fused_step)` per step (`E1/attack.py:151`) | `orthogonal_source(source_fused, tbar)` per step (`E28/attack.py:209`) |
| G weighting | dynamic model weights, softmax of ratio, times 3, with a history (`E1/attack.py:44-55`, `:164-165`) | uniform, weight 1 each (`E28/attack.py:375`, `:570`) |
| O loss | `sum((f*o))/3` (`E1/attack.py:166`) | `(1/3)*sum mean_v` (`E28/attack.py:376`) |
| Gradient accumulation | per view, divided by 5 (`E1/attack.py:167-169`) | mean over views inside the loss |
| Combination | `G + O`, no projection (`E1/attack.py:175`) | `G + O` plus rho * local term (`E28/attack.py:387`, `:410`) |
| Local term | none (`local_ot=False`, `E1/attack.py:182`) | L_E + 0.5 L_R (`E28/attack.py:399-407`) |
| Update | `(delta - sign(g)).clamp(-16,16)`, image clamped only in photo/save (`E1/attack.py:62-64`, `:179`) | `clip(delta - sign(total), max(-16,-src), min(16,255-src))` (`E28/attack.py:138-142`, `:428`) |
| Full forward for weights | extra full-image forward per copy updates weight history (`E1/attack.py:158-160`) | none |
| Steps / eps / alpha | 300 / 16 / 1 (`E1/attack.py:217` protocol) | 300 / 16 / 1 (`E28/attack.py:560`) |

Summary for g_O: the OSR formula (`orthogonal_source`, `epsilon=1e-4`) and the sign of the update are the same. The differences are in the target anchor (one crop vs 10), the number of source views (5 vs 10, with one shared crop vs 10 crops), the G weighting (dynamic vs uniform), and the local term and the image-domain projection (ERT only). E1 has no entity, relation, or Sinkhorn term.

---

## Notes on verification

- All formulas were checked against the code as read (line numbers above). No code was run.
- Items marked NOT FOUND: horizontal flips (any file in E28), `tau`/`rho_kl` names for the Sinkhorn relaxation, momentum implementation.
- The graph statistics come from a plain-Python JSON read (no torch, no model).
