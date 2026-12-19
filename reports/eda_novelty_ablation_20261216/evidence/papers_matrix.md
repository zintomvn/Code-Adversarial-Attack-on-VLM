# Papers matrix: what prior transfer-attack papers already do, set against ERT components

Scope: `papers/*.md` (DFRA-Attack, IAU-FOA_2026, MPCAttack, O-Attack, PRAF-Attack, SPARK) and `Baseline papers/*.pdf` (AttackVLM, SGA, AdvDiffVLM, Chain of Attack, AnyAttack, One Perturbation is Enough = C-PGC, X-Transfer, FOA-Attack, M-Attack, M-Attack-v2, MPCAttack). PDFs were converted with `pdftotext -layout` into the session scratchpad; line cites "txt N" refer to those extractions, "L N" to `papers/*.md` lines. No novelty verdicts are given here, only facts.

## 0. How this file was produced and what was verified

- Per-paper notes (Part B below) were extracted by Haiku readers, then I re-opened the primary text for every claim marked **[V]** below. Claims without [V] come from the Haiku notes only and carry their original citations.
- Keyword sweeps over all 11 PDF extractions and all 6 md files (my own grep): `scene graph` = 0 hits in all 17 texts; `Sinkhorn` appears only in FOA-Attack (PDF) among PDFs and in none of the md files; `unbalanced` appears only in IAU-FOA_2026.md (3 hits); `orthogonal` appears in the PDFs only in M-Attack-v2 (near-orthogonal crop gradients, an observation) and in O-Attack.md only as a CKA invariance remark (L89); `subspace`: C-PGC (one rhetorical sentence), M-Attack-v2 (one descriptive phrase), O-Attack.md (describes another paper); `conflict`: only PRAF-Attack.md L366 (a note on its own sign inconsistency). `noun(s)`: only a M-Attack sentence about victim outputs (txt 264) plus incidental substring hits; `entit`: only incidental substring hits (e.g. the word "identity") and reference titles, no method content.
- Caveat on sources: `papers/IAU-FOA_2026.md` is a condensed extraction written by the repo owner (its L6 says results are "author-reported, not independently reproduced"); `papers/PRAF-Attack.md` L6 and `papers/SPARK.md` L5 call themselves condensed syntheses; `papers/O-Attack.md` and `papers/MPCAttack.md` keep several equations and all main result tables as page images, so those numbers are not in the text. Several PDF tables are column-garbled in extraction (flagged "[verify PDF]" in the notes). Quote against the original PDFs before putting any number in the paper. Some md papers carry arXiv ids and model names (GPT-5.4, Claude-4.6, GPT-6.1 Sol, Qwen-3.8-27B) that are in the files as given; I did not check them against any external source.

## 1. Facts most relevant to overlap with ERT components

Each line: ERT component, then what the papers do, with the primary-source cite I opened. "Not found" means absent from the text I searched, not proof of absence in the original PDF where the md/pdf is garbled.

1. **Image+caption fusion 0.6/0.4 as target.** ERT: `unit(0.6*img + 0.4*txt)` per target view (`src/exp/exp28_head2head/attack.py:206`). MPCAttack official code does `lam*img + (1-lam)*text` with `--lam` default 0.6, separately for source and target and per CLIP encoder, then concatenates with InternVL3-1B and DINOv2 features (`src/MPCAttack/generate_adversarial_examples_MPCAttack.py:151-152, 257`). The paper states weighted integration with factor lambda, lambda=0.6 (MPCAttack PDF Eq. 4, txt 190-197, 448-450). **[V]** Chain of Attack fuses image and caption embeddings the same way, `F = lambda*E_v(I) + (1-lambda)*E_t(T)`, for clean, reference and adversarial examples (CoA PDF Eq. 5-6, txt 253-266; I re-read the extraction). Differences: MPC/CoA text comes from an MLLM/captioner on the images (MPC: InternVL3-1B, code lines 122-123); ERT text comes from an independent LLaVA bank (`attack.py:622-623`). CoA regenerates the adversarial caption each step; MPC does not.
2. **Source repulsion / source-aware term (cf. OSR).** ERT's L_O is the pixel-gradient term of `<f, o>` where `o` is the unit residual of the fused clean-source feature after removing its component along the target direction (`core.py:18-22`, `attack.py:209, 376`). Papers with a source-negative term: MPCAttack Eq. 6 (positive target, negative source, tau, omega; text "maximizing the distance between z_adv and z_s", `papers/MPCAttack.md` L168; code `utils.py:19-33` info_nce_loss) **[V]**; CoA TCM, a margin loss that pulls toward the reference and pushes from the clean example (PDF Eq. 7, txt 335-352) **[V]**; O-Attack Eq. 7 text term = similarity to target caption minus similarity to source caption (`papers/O-Attack.md` L217-221) **[V]**; SGA negated cosine repulsion (Eq. 1-3, txt 236-256, Haiku note). Orthogonal-residual/out-of-plane decomposition of the source feature relative to the target: not found in any of the 17 texts (grep above).
3. **Photometric multi-view with gradient averaging.** ERT: 5 intensity scales (0.25,0.5,1,2,4) x2 copies, per-view RGB gain U(0.5,1.5), a separate seeded crop per view, mean over 10 views (`attack.py:46-47, 94-124`). IAU-FOA_2026 (VIA, Sec. III-C): scales `2^k`, h=2 so 0.25/0.5/1/2/4, channel gains `U(1-s_beta, 1+s_beta)` with s_beta=0.5 (range 0.5-1.5), one gain vector per scale, "Average gradients across valid views" (`papers/IAU-FOA_2026.md` L41-49, 172-174) **[V]**. Its Table VI compares DI, SIM, Admix, SSA, SIA and VIA with 5 copies (L216-224). Spatial multi-view with averaged gradients: M-Attack-v2 K=10 crops, `g <- g + (1/Km) grad` (PDF Alg. 1, Eq. 4, txt 186-198, 335-380) **[V]**; O-Attack K semantic views per iteration (K=10 best, Table 7) aggregated at loss level (`papers/O-Attack.md` L180, Eq. 9-10); FOA, M-Attack, MPCAttack use a single crop per iteration with no view-gradient averaging (FOA Alg. 1 txt 930-990 **[V]**, MPC Alg. 1 txt 722-750 **[V]**). Target-side view averaging: M-Attack-v2 averages over P=2 auxiliary targets with mild transforms, not over crops of one target; ERT averages 10 target crops of the same target (`attack.py:127-128, 199-210`). SGA/C-PGC use 5 scales + Gaussian noise (set-level guidance).
4. **Local alignment via transport to cluster/node targets.** FOA-Attack: k-means (n = 3 then 5 centres) on adversarial and target patch tokens, cost `1 - <.,.>`, entropic Sinkhorn eps=0.1, uniform marginals, `L_fin = sum C pi` (Eqs. 3-9, txt 264-340; Alg. 1 line 7-11) **[V]**. IAU-FOA_2026: K-means K=10, cost `1-cos`, uniform masses 1/K, adaptive unbalanced OT with KL penalty rho=0.2, eps_ot=0.1, per-cluster confidence-modulated exponents `phi_i = rho_i/(rho_i+eps)`, plan detached, `J = L_g + lambda_l L_l` with lambda_l=2.0 (`papers/IAU-FOA_2026.md` L65-130, 156-170) **[V]**. ERT: nodes are target-entity vectors (heat-weighted patch means) plus 4 quadrant nodes with masses 0.6/E and 0.1 each; unbalanced only on the adversarial-patch side with fixed exponent 0.5/(0.5+0.1)=0.833 (`transport.py:99-100, 159-170, 33`); node marginal exact; plan detached (`attack.py:399`). So: Sinkhorn with eps=0.1 and a KL-relaxed adversarial side with a plan held fixed are both in IAU-FOA; the confidence-adaptive exponent and K-means nodes are IAU-FOA's, entity/scene nodes and relation cost are not found in it.
5. **Entities / target parsing / scene graph / relations.** Only CoA parses target text (GPT-4 prompt "Extract the keywords/information from the following sentence (save verbs and objects)", PDF Sec. 3.2, txt 245-249) **[V]**; the extracted string is only re-encoded by the text encoder, with no link to image regions. M-Attack and M-Attack-v2 use hand-annotated target keywords for evaluation (KMR), not in the attack. AdvDiffVLM's Grad-CAM mask uses the clean image's ground-truth class label (txt 387-388). No paper in the 17 builds entity nodes, a scene graph, or localises target entities in patch space with text prompts (grep for scene graph, MaskCLIP, heatmap, grounding across texts: only AttackVLM Grad-CAM visualisations, which are interpretation not method).
6. **"Relation" between regions.** DFRA-Attack: Gram matrices of visible region features `R = P P^T` and attention-map alignment, `S_rel = -||R_adv - R_tar||_F^2`, `S_attn` (Eqs. 6-9, `papers/DFRA-Attack.md` L107-133) **[V]**; unlabeled, image-only, over saliency-masked visible regions. ERT's L_R compares transported-node difference vectors with target entity difference vectors for graph edges (`transport.py:248-258`) and a relation cost term on patch barycentres (`transport.py:173-190`). Relation labels from the graph are not used by ERT (see ert_code.md section 7).
7. **Gradient handling between global and local terms.** Fixed scalars in every paper found: FOA `lambda=0.2` (Eq. 10), IAU-FOA `lambda_l=2.0`, PRAF `lambda_cls=0.5, lambda_patch=1.5`, DFRA `lambda_sem, lambda_rel, lambda_attn` (Eqs. 9-10), SPARK same as PRAF. Norm-matched rescale of the local gradient to a fraction (0.3) of the global-plus-OSR gradient (`attack.py:266-272`): not found in any paper. MPCAttack Alg. 1 normalises one loss gradient and uses momentum (paper: `g = mu*g + grad/||grad||`; official code `momentum = momentum*0.9 + grad`, no normalisation, `generate_adversarial_examples_MPCAttack.py:196-198`) **[V]**. Gradient projection/conflict removal between loss terms: not found. M-Attack-v2 diagnoses near-orthogonal consecutive-crop gradients and fixes them by crop averaging and patch momentum, not by projection (Thm 3.1, txt 36-38, 93-94, 205-233).
8. **Pixel projection.** ERT clips `delta` to `[max(-16,-x), min(16,255-x)]` each step, sign update, alpha 1, no momentum, zero init (`attack.py:138-142, 360, 426-428`). FOA: sign, `Clip(delta, -eps, eps)`, zero init, 300 steps, alpha 1/255 (Alg. 1 line 21 **[V]**); MPCAttack: random init, MI-FGSM-style momentum, clip delta to eps only (code lines 128, 196-199 **[V]**; the final image is clamped to [0,1] after the loop, line ~206); O-Attack: Adam, project onto eps ball and `Pi_[0,1]`; M-Attack-v2: Adam from clean image, clip.
9. **Surrogates.** ERT: 3 CLIP (B/16, B/32, LAION g/14). FOA, M-Attack, O-Attack: same 3 CLIP. M-Attack-v2: 4-model PE+ set incl. CLIP-G/14, B/16, B/32 (txt 444-446). IAU-FOA, PRAF, MPC: those 3 CLIP + InternVL3-1B + DINOv2 (5). SPARK: 3 (CLIP B/16, LAION B/32, DINOv2).
10. **Judges and statistics in the papers.** Judge LLM named: DFRA GPT-4o; IAU-FOA GPT-4o; MPCAttack "e.g., GPT-4o-mini" (PDF txt 306-307; md L182); SPARK Qwen-3.8-27B; O-Attack, PRAF, FOA, M-Attack, M-Attack-v2 do not name the GPTScore LLM (M-Attack-v2 "follows M-Attack exactly"). ASR comparator: `>0.5` (O-Attack, PRAF text), `>=0.5` (SPARK, PRAF Fig. 1), M-Attack and M-Attack-v2 use 0.3 as the success threshold. CIs: none of the 17 report confidence intervals for the main results (SPARK: McNemar + paired t + Holm over 42 tests, 3,000 pairs/VLM; M-Attack-v2 human study mean +- std over user groups; AdvDiffVLM std over 3 repeats; SGA +- unexplained). DFRA's checklist explicitly says no error bars.

## 2. Matrix (ten items)

Legend: "none" = not found in the text read. PDF paper names abbreviate as in the task. Numbers in parentheses are equation/section/table numbers or line cites; details are in Part B.

### 2a. Items 1-3 (target, local pairing, entities)

| Paper | (1) Alignment target | (2) Local/patch alignment and pair choice | (3) Entities / parsing / relations |
|---|---|---|---|
| AttackVLM (2023) | MF-it image vs target-caption text embedding (Eq. 1); MF-ii image vs SD-generated target image (Eq. 2); no fusion | none; global embeddings | none (caption used whole) |
| SGA (2023) | cross-modal image-text, set-level (Eq. 1-3), 5 scales x ~5 captions; no fusion | none | none |
| AdvDiffVLM (2024) | CLIP cos to SD-generated target image (Eq. 2, 5-7), 4 CLIP surrogates weighted | Grad-CAM random spatial mask on clean image (GT class label), not alignment | none |
| Chain of Attack (2024) | MAE: lambda-weighted image+caption fusion (Eq. 5-6), TCM margin loss (Eq. 7), single CLIP B/16 | none | GPT-4 keyword extraction of target text only (Sec. 3.2) |
| AnyAttack (2025) | clean image's own CLIP embedding (self-supervised), no text | none (in-batch negatives, K=5 shuffle) | none |
| C-PGC (2025) | text-conditioned generator; InfoNCE image-text + image-image distance (Eq. 3-5) | none (farthest-text positives) | none |
| X-Transfer (2025) | untargeted: clean-image embedding; targeted: text (Eq. 3-4); k encoders averaged (Eq. 5) | none (UCB over encoders) | none |
| FOA-Attack (2025) | image only; global cos + local OT (Eq. 2-10), dynamic weights (Eq. 11-13) | k-means centres (3 then 5), Sinkhorn eps 0.1, 1/n marginals, balanced (Eq. 3-9) | none |
| M-Attack (2025) | image only, CLIP ensemble, local-local crop matching (Eq. 2, 5) | random crop both sides [0.5,1.0]; OT only in App. B proof sketch | keywords for evaluation only |
| M-Attack-v2 (2026) | image only; primary target + P=2 retrieved auxiliary targets | K=10 source crops, mild target transform; no OT | keywords for evaluation only |
| MPCAttack (CVPR 2026) | CLIP image+text fused (lambda 0.6) + InternVL3-1B + DINOv2, concatenated; contrastive with source negative (Eq. 4-6) | none (global) | none (caption encoded whole) |
| DFRA-Attack | image only: global cos, region soft matching, Gram + attention relations (Eq. 2, 5-9) | saliency-guided shared mask, softmax correspondence over visible regions | none; "relational" = feature Gram matrices |
| IAU-FOA_2026 | image only; global + local (J = L_g + 2.0 L_l) | K-means K=10 + adaptive unbalanced OT (rho 0.2, eps 0.1) | none |
| O-Attack | CLIP CLS/EOS late-layer anchors; image term + (target caption - source caption) text term (Eq. 7, 10) | none | none (word-level caption mixing) |
| PRAF-Attack | image only, 5 encoders, intermediate layers | same-index top-60% patch cosine (Eq. 5-6); explicitly "not OT" (L145) | none |
| SPARK | image only (generator trained with PRAF loss) | same as PRAF | none |

### 2b. Items 4-6 (gradient/subspace, views, feasible set)

| Paper | (4) Orthogonal/residual/projection/conflict/normalisation | (5) Multi-view and gradient averaging | (6) Projection, optimizer, step, eps, iters |
|---|---|---|---|
| AttackVLM | none; sign gradient, embedding L2 norm | none for transfer; query step averages N=100 random probes (Eq. 4) | eps 8 l_inf, 100-step PGD, step 1 pixel, delta0=0 |
| SGA | none; negated-cosine repulsion | scales 0.5-1.5 + Gaussian noise, sum over scales/captions | PGD eps 2/255, step 0.5/255, 10 iters |
| AdvDiffVLM | none; adaptive loss-ratio ensemble weights (Eq. 8) | none; weighted surrogate gradients | unrestricted; gradient clipping; DDIM 200 steps, N=10 |
| Chain of Attack | none; margin contrastive | none | eps 8, 100-step PGD, step 1, delta0 uniform |
| AnyAttack | none | K=5 shuffled batches only | generator, eps 16/255 |
| C-PGC | none; lambda between two losses | 5 scales + Gaussian noise | generator, eps 12/255, clip |
| X-Transfer | none; loss mean over k encoders | none | eps 12/255, step 0.5/255, sign + project |
| FOA-Attack | none; loss-level dynamic weights | one crop pair per iteration | sign, eps 16/255, alpha 1/255, 300, delta0=0 |
| M-Attack | none; uniform weights | one crop pair per iteration | I-FGSM, eps 16, alpha 1 (0.75 Claude), 300 |
| M-Attack-v2 | observation: near-orthogonal crop gradients (Thm 3.1), fixed by averaging | K=10 crops averaged; P=2 aux targets | Adam, alpha 1.275, eps 16, 300, init clean image |
| MPCAttack | gradient normalisation + momentum in paper Alg. 1; code momentum 0.9 only | one crop per iteration | sign, eps 16/255, 1/255, 300, random init, clip eps only |
| DFRA-Attack | none; fixed scalars | masking views only | eps 16/255; optimizer, step, iterations not stated |
| IAU-FOA_2026 | none; plan detached; dynamic ensemble weights | VIA 5 scales + RGB gains, gradient averaged over views | PGD sign, eps 16/255, 1/255, 300, delta0=0 |
| O-Attack | none; variance penalty over layer-view scores | K=10 crops + caption mixing, loss-level moments | Adam, project eps + [0,1], eps 16/255, 300 |
| PRAF-Attack | none; layer selection by gradient cosine (selection, not projection) | none described (random crop of M-Attack inherited, unspecified) | sign, eps 16/255, 1/255, 300 (printed update has + sign inconsistency) |
| SPARK | none | random crop (unspecified) | tanh-bounded generator; PRAF 300-600 steps as warm-start target |

### 2c. Items 7-10 (setup, ablations, headline, statistics)

| Paper | (7) Surrogates / victims / judge / data | (8) Ablation rows (numbers in Part B) | (9) Headline and stated limitations | (10) Statistics |
|---|---|---|---|---|
| AttackVLM | CLIP etc.; BLIP,UniDiffuser,Img2Prompt,BLIP-2,LLaVA,MiniGPT-4; CLIP score, no judge; 50K ImageNet | budget split transfer/query (figure) | targeted responses; digital-only limitation | no CI/seed; no human eval |
| SGA | ALBEF,TCL,CLIP; retrieval R@1 ASR | scales, captions, iterative (Tables 14-17) | +9.78 to +30.21 pts ALBEF->TCL | "+-" unexplained |
| AdvDiffVLM | 4 CLIP; 5 open + 4 commercial VLMs; keyword rule | Table IV, VIII, figures | 5-10x faster | std over 3 repeats |
| Chain of Attack | CLIP B/16; ViECap, SmallCap, UniDiffuser, LLaVA; GPT-4 0/0.5/1 judge | Table 2 (MAE, CoA, TCM) | 98.4% / 94.2% targeted ASR | none |
| AnyAttack | CLIP B/32 + 2 aux; LAION-400M pretrain; 5 open + Gemini/GPT-4o-mini | figure only | +15-19 pts retrieval | none |
| C-PGC | 6 VLP models; retrieval, VG, VE, IC | Table 4 (garbled), text deltas | ~90% white-box ASR | none |
| X-Transfer | 16-64 CLIP; 9 CLIP + 4 VLM victims | Table 1 (N=1,16,32,64), sampling | Large avg 75.6 vs 50.8 | none |
| FOA-Attack | 3 CLIP; 6 open + 5 closed + 3 reasoning; GPTScore LLM unnamed; 1000 pairs, ablations on 100 | Table 4 | GPT-4o 75.1%, GPT-4.1 77.3% | single run |
| M-Attack | 3 CLIP; GPT-4.x/o1/Claude/Gemini; 100 images; GPT-4o keyword match | Fig. 9, Tables 3, 6, 8-10 | >90% on GPT-4.5/4o/o1 | no error bars; 20% manual KMR check |
| M-Attack-v2 | PE+ 4-model; Claude 4, Gemini 2.5, GPT-5; 100 images (+1K appendix) | Table 4 (component marks lost) | Claude 8->30%, Gemini 83->97%, GPT-5 98->100% | seed 2023; human study |
| MPCAttack | CLIP + InternVL3-1B + DINOv2; 4 open + 4 closed; 1000 NIPS | Fig. 5-6 (bars), Tables 9-10 | text figures do not reconcile with Table 1/3 extraction | none |
| DFRA-Attack | K encoders (unnamed); 6 open + 4 closed + 3 reasoning; GPT-4o; 100 pairs | Table 4: 0.40->0.70 ASR (Gemini-2.0-Flash) | Qwen2.5-VL-7B 0.75 vs M-Attack 0.51 | no error bars (checklist) |
| IAU-FOA_2026 | 3 CLIP + InternVL3-1B + DINOv2; GPT-4o; 1000 pairs/victim | Table V: -VIA -18.0 pp, -local OT -16.3 pp, balanced OT -4.3 pp | open-source 0.863 vs MPC 0.785 | none; not independently reproduced |
| O-Attack | 3 CLIP; 10 frontier + 14 MLLMs; judge unnamed | Tables 5-8 (text-quoted) | GPT-5.4 29.1% -> 77.2% | none |
| PRAF-Attack | 5 encoders; judge unnamed | Table 4: w/o AILS -18.6 pp | open-source 87.72 vs MPC 79.87 | none |
| SPARK | 3 encoders; Qwen-3.8-27B | Tables 2, 3, 7-10 | +SPARK warm-start gains | McNemar + paired t + Holm |

---

## Part B. Per-paper notes with citations (as extracted; Part 1 verification marks apply)

The five blocks below are the Haiku extraction files, reproduced unchanged except for this wrapper. Sections: C1 = DFRA-Attack, IAU-FOA_2026, MPCAttack (md); C2 = O-Attack, PRAF-Attack, SPARK (md); D1 = AttackVLM, SGA, AdvDiffVLM, Chain of Attack (PDF); D2 = AnyAttack, C-PGC, X-Transfer (PDF); D3 = MPCAttack (PDF), FOA-Attack, M-Attack, M-Attack-v2 (PDF).

Known issues in these notes found during my check: (i) D3 states FOA's marginals as "1/n" at txt 303-307, but the extraction there shows `= 1` constraints with the marginal symbols dropped; the 1/n factors are in the Sinkhorn updates (Eq. 7), so "uniform 1/n" is inferred, verify the PDF. (ii) D3 notes for MPCAttack Alg. 1 include a gradient normalisation `grad/||grad||`, which the official code (`generate_adversarial_examples_MPCAttack.py:196`) does not do. (iii) MPCAttack's text headline numbers (63.33%, 29.54%) do not match the extracted tables; treat as unverified.


### C1 block

# C1 paper-reading notes: DFRA-Attack, IAU-FOA (2026), MPCAttack

Scope: full read of the three files in `papers/` (line numbers are file lines). Quotes are verbatim. "not found in text" means the file was read in full and the keyword list (entity, noun, scene graph, caption parsing, relation, orthogonal, residual, projection, subspace, conflict, Sinkhorn, unbalanced, mass, k-means, optimal transport, crop, augment, average, sign, step size, iteration, seed, confidence interval, human) gave no matching method content. Numbers in paper tables rendered as images in `MPCAttack.md` are not available in the extracted text, and that is stated where it matters.

---

## 1. DFRA-Attack (`papers/DFRA-Attack.md`, NeurIPS 2026 submission)

1. **Alignment target.** Image features at three levels: global image-level cosine (Eq. 2, L65-68), region features of visible regions (Eq. 5, L95-101), and visible-region feature Gram matrices plus last-layer attention maps (Eqs. 6-9, L107-133). Text is not used in the objective. Abstract L15: "semantic-aware alignment employs saliency-guided shared masking ... relational-aware alignment further captures relations among visible regions by aligning feature relational matrices and attention interaction patterns."
2. **Local pairing.** No hard correspondence. Eq. 5 (L98) sums `w_ij^k <P_tar,i, P_adv,j>`, and "The soft correspondence weight w_ij^k is obtained by applying a softmax to pairwise cosine similarities" (L101). The softmax axis and temperature are not stated. Masked regions are removed before pairing: "After excluding masked regions, we denote the retained feature representations by..." (L93). Crop, k-means, OT, Sinkhorn, balanced/unbalanced transport: not found in text. The only cropping mention is for M-Attack: "M-Attack suffers from localized but blocky artifacts due to its unconstrained random cropping strategy" (L203) and "independent or stochastic local views" (L43). OT appears only as a reference title (L308, OT-Attack [18]).
3. **Entities/nouns/scene graph/caption parsing/region relations.** Not found in text. Region relations are only the feature Gram matrix (Eq. 6, L110) and attention maps (Eq. 8, L121-124). KMR (L161, L247-251) matches "manually annotated target keywords" at evaluation time only, not in the attack objective.
4. **Orthogonal/residual/subspace; gradient projection; conflict handling; normalisation.** Orthogonal, residual, subspace, projection, conflict: not found in text. Normalisation: the global term is cosine (L65-71); Eq. 7 (L110, L116) uses raw Gram matrices `R = P P^T` with no normalisation stated, so the term is scale-dependent. Loss balancing is by fixed scalars only: `S^k = S_glb + λ_sem S_sem + S_rel-aware` (Eq. 10, L142), `S_rel-aware = λ_rel S_rel + λ_attn S_attn` (Eq. 9, L130). Adaptive or gradient-based weighting: not found in text.
5. **Source/target multi-view augmentation and gradient averaging.** The only views are the shared masked views (Eqs. 3-4, L79-90; Eq. 11, L150-153). "Finally, the alignment scores from multiple surrogate encoders are aggregated" (L153), with aggregation rule not specified. Gradient averaging across views: not found in text. Augmentations other than masking: not found in text.
6. **Feasible set, optimizer, step, epsilon, iterations.** Feasible set: `||δ||_inf <= ε` (Eq. 1, L54). ε = 16/255 (L159). Optimizer, step size, total iteration count, and projection step: not found in text (searched §3.4, §4.1, §4.4, App. B, App. C, checklist). Two-stage schedule: shared masking for `t < T`, full image after `T` (Eq. 11, L150-153); the value of `T` is not given. Mask ratio: "ρ_t denotes the mask ratio at iteration t" (L150), with a constant 0.10 chosen (L227, L233). Whether ρ_t varies with t is not specified. After the mask is removed, how "visible regions" are defined is not specified (L153).
7. **Surrogates, victims, judge, data size, metrics.**
   - Surrogates: "an ensemble of K surrogate visual encoders" (L59). Names: not found in text.
   - Victims, open-source (Table 1, L165-171): Qwen2.5-VL-3B, Qwen2.5-VL-7B, LLaVA-1.5-7B, LLaVA-1.6-7B, Gemma3-4B, Gemma3-12B.
   - Victims, closed-source (Table 2, L181-187): Claude Sonnet 4.5, Gemini-2.0-Flash, GPT-4o, GPT-4.1.
   - Victims, reasoning (Table 3, L193-199): GPT-o3, Gemini-2.5-Pro, Claude-4.5-thinking.
   - Judge: "GPT-4o scores the semantic similarity" (L161), threshold 0.5. Victim captioning prompt: not found in text.
   - Data: "100 semantically distinct source-target image pairs from the NIPS 2017 ... and the MSCOCO validation set" (L159); 224x224. App. C uses 1,000 images (L438).
   - Metrics: ASR, AvgSim, KMR with α/β/γ thresholds 0.25/0.50/1.00 (L161).
8. **Ablation tables.**
   - Table 4, alignment components, Gemini-2.0-Flash, 100 pairs (L213-220): Baseline 0.40 ASR / 0.390 AvgSim; w Semantic-aware 0.58 / 0.459; w Relation-aware 0.59 / 0.445; full 0.70 / 0.532. The Baseline row matches the M-Attack Gemini-2.0-Flash row in Table 2 (L186), but the text does not say they are the same.
   - Table 5, mask ratio (L222-229): 0.05 → 0.65/0.519; 0.10 → 0.70/0.532; 0.15 → 0.65/0.517; 0.20 → 0.63/0.510.
   - Fig. 4 (L239): mean token cosine 0.290 without shared masking, 0.524 with.
   - Table B.1 λ_attn (L384-391): 0.05 → 0.60/0.489; 0.10 → 0.62/0.492; 0.15 → 0.70/0.532; 0.20 → 0.64/0.495.
   - Table B.2 λ_rel (L393-400): 0.4 → 0.61/0.498; 0.5 → 0.70/0.532; 0.6 → 0.68/0.526; 0.7 → 0.60/0.500.
   - Table B.3 λ_sem (L402-409): 0.4 → 0.59/0.488; 0.8 → 0.69/0.518; 1.2 → 0.70/0.532; 1.6 → 0.60/0.495.
   - Table B.4 relational components (L415-421): Attention only 0.66/0.523; Feature relation only 0.68/0.521; both 0.70/0.532.
   - Table B.5 ε (L427-434): ε=2 → 0.02/0.020; 4 → 0.06/0.098; 8 → 0.27/0.303; 16 → 0.70/0.532.
   - Table 7, FOA+DFRA (L255-260): GPT-4o FOA 0.74/0.589 vs FOA+DFRA 0.88/0.658; Gemini-2.0-Flash FOA 0.63/0.499 vs FOA+DFRA 0.71/0.531. This is an add-on to FOA, not an ablation of DFRA.
   - No ablation of the two-stage schedule (mask-only vs. full-only vs. two-stage): not found in text.
9. **Headline and limitations.**
   - Table 1, Qwen2.5-VL-7B: DFRA 0.75 / 0.579 vs. M-Attack 0.51 / 0.453. LLaVA-1.5-7B: 0.86 / 0.671 vs. 0.65 / 0.571.
   - Table 2, GPT-4o: 0.81 / 0.606 vs. 0.64 / 0.517. GPT-4.1: 0.88 / 0.624 vs. 0.69 / 0.540. Claude Sonnet 4.5: 0.13 / 0.184 vs. 0.03 / 0.072.
   - App. C, 1,000 images (L444-445): GPT-4o 0.85 / 0.625; Claude Sonnet 4.5 0.16 / 0.192.
   - Limitations (App. D, L449-451): finite pair set; dependence on surrogate choice; digital ℓ∞ only; "may still introduce evaluator bias" (LLM judge).
10. **Statistics.** No CIs or error bars: "We do not report error bars, confidence intervals, or statistical significance tests" (checklist item 7, L509-511). Seeds: not found in text. Human evaluation: not found in text (checklist item 14, L561-567, marked N/A).

---

## 2. IAU-FOA 2026 (`papers/IAU-FOA_2026.md`)

This file is a condensed extraction written by the repo owner from the arXiv paper, not the original text. Its section numbers are the original paper's, and the file's own line numbers are cited.

1. **Alignment target.** Image only. Global CLS-type embedding (L14, L23-25, L55-59) plus patch-token clusters (L63-67). "Visual-Invariance-Augmented Feature Optimal Alignment" (L3). The objective has no text term. Text-feature terms: not found in text.
2. **Local pairing.** Standard Euclidean K-means on patch rows, K clusters per side (Sec. III-E, L65-67). Uniform reference masses: "a_i^adv = a_j^t = 1/K" (L69-71), not proportional to cluster size. Cost `C_m(i,j) = 1 - S_m(i,j)` with `S = cos` between centroids (L73-75). Adversarial clusters are rows, target clusters are columns (L77). Pairing is a soft plan: adaptive unbalanced OT (Sec. III-F, L81-124). Entropic kernel `K = exp(-(1-S)/ε_ot)` (L87). Confidence `r_i = max(0, max_j S_ij)`, normalized by mean (L89-91). Adaptive KL exponents `ρ_i^a = ρ[(1-γ)+γ r̂_i]` (L95). Sinkhorn-style scaling updates with exponents φ (L117-120). Plan `P̃ = P*/sum(P*)` (L124). Balanced OT is the comparison (L79, L228). Paper compares: balanced OT 0.823, plain UOT 0.820, adaptive UOT 0.860 (L228, three commercial targets).
3. **Entities/nouns/scene graph/caption parsing/region relations.** Not found in text. Relations between regions: none beyond cluster-to-cluster coupling in the plan.
4. **Orthogonal/residual/subspace; gradient projection; conflict; normalisation.**
   - Orthogonal, residual, subspace, conflict: not found in text.
   - Normalisation: ℓ2 on global embeddings (L55); ensemble weights sum to M (L146); score ratio `q = A^(k)/A^(k-1)` (L140).
   - Gradient handling: transport plan and confidence modulation computed without gradient (L130); the normalized plan is held fixed (L130); target features without gradient (L130; Algorithm S1). "The penalties are used to determine the transport plan, not added to the outer alignment loss" (L113). Ensemble weights fixed during backprop (L146).
   - Loss combination: `J_m = L_g + λ_l L_l` (L128), with `λ_l = 2.0` (L166). Global/local weighting is fixed, not adaptive. The adaptive part is the dynamic ensemble weight `ω = M·softmax(q/τ_w)` (L144).
5. **Multi-view augmentation and gradient averaging.** VIA (Sec. III-C, L41-49): intensity scales `S = {2^k : k = -h..h}` (L45), `h=2`, so scales 0.25/0.5/1/2/4 (L172-173); channel gains `β_c ~ U(1-s_β, 1+s_β)`, `s_β = 0.5` (L174); "Enumerate the intensity scales and independently sample a gain vector per scale. Average gradients across valid views before the outer update" (L49). Also L150: "gradient averaging across valid views". Five copies used in Table VI (L221, L224). Note: the augmentation is applied to `x_adv` in the objective (L36: `L(T(x_adv), x_tar)`); the target view schedule is an input (L39). "The paper does not provide an explicit transformed-pixel clipping rule" (L49).
6. **Feasible set, optimizer, step, epsilon, iterations.** Zero-initialized δ, projected sign-gradient descent within ℓ∞ (L150). ε = 16/255 (L162). α = 1/255 (L163). 300 outer iterations (L164). Algorithm S1 projects to the budget (L152). Feasible box with image-value constraints is discussed in Appendix S1 (L152). Spatial view preparation: "treated as an input schedule, not fully specified" (L152). Transport solver: max 100 rounds, stop at `K^-1||v^{l+1}-v^l||_1 < 1e-2` (L152).
7. **Surrogates, victims, judge, dataset size, metrics.**
   - Surrogates: CLIP ViT-B/16, ViT-B/32, ViT-G/14 (LAION-2B), InternVL3-1B, DINOv2 (L161).
   - Victims: "six open-source MLLMs", "six commercial MLLMs", "five additional commercial MLLMs" (L187-189). Names: not found in text.
   - Judge: GPT-4o, 0-1 scale, main subject focus (L177; Appendix S6 referenced at L177).
   - Captioning prompt: "same image-description prompt (maximum 25 words)" (L177). Exact text: not found in text.
   - Data: NIPS 2017 sources, 224x224x3; random MS COCO val targets (L158-159). Main benchmark: 1,000 pairs per victim (L160). Component analyses: 100 pairs per model (L181, L195).
   - Metrics: ASR = fraction with GPTScore ≥ 0.5; AvgSim = mean GPTScore (L177).
8. **Ablation tables.**
   - Table V (L193-205), 100 pairs/model, six commercial targets:
     - Full: ASR 0.855, AvgSim 0.659.
     - Without local OT (global only): 0.692 / 0.543 (-16.3 pp).
     - Balanced OT instead of adaptive UOT: 0.812 / 0.635 (-4.3 pp).
     - Without VIA: 0.675 / 0.551 (-18.0 pp).
     - Equal ensemble weights: 0.800 / 0.646 (-5.5 pp).
   - Table VI (L216-224), augmentation: None 0.675/0.5510; DI (1 copy) 0.708/0.5700; SIM (5) 0.803/0.6280; Admix (5) 0.818/0.6340; SSA (5) 0.685/0.5547; SIA (5) 0.817/0.6320; VIA (5) 0.855/0.6590.
   - Ensemble-weight controls (L226): equal 0.800; random 0.817; score-proportional 0.832; dynamic 0.855 (mean ASR, six targets).
   - Transport controls (L228): no OT 0.703; balanced 0.823; plain UOT 0.820; adaptive UOT 0.860 (three targets).
   - Parameter sweeps, not ablations (L207-212): ρ (0.1-0.4), λ_l (1-4), K (6-16), iterations (100/200/300/400/500 → 0.695/0.855/0.825/0.845 mean ASR at 100/300/400/500).
9. **Headline and limitations.**
   - Headline (L187-189), IAU-FOA vs MPCAttack (same paper's comparison): open-source six: 0.863 / 0.685 vs 0.785 / 0.623; commercial six: 0.750 / 0.600 vs 0.589 / 0.493; commercial additional five: 0.667 / 0.542 vs 0.452 / 0.408. "The authors report that IAU-FOA outperforms compared baselines on both metrics" (L191). AdvDiffVLM uses a different norm (L191).
   - Limitations (L232-237): conditional analysis only (L232); approximate, detached transport solver (L233); missing details on spatial view schedule, K-means init, empty clusters (L234); PSNR/SSIM on three examples only, 30.9 dB / 0.769 (L235); post-hoc association with clean CLIP similarity (L236); findings specific to this setup (L237).
10. **Statistics.** CIs: not found in text. Seeds: not found in text. Human evaluation: not found in text. Results are "author-reported, not independently reproduced" (L6).

---

## 3. MPCAttack (`papers/MPCAttack.md`, arXiv:2603.04846v3)

1. **Alignment target.** Fused image + text features from the cross-modal model, with three surrogate paradigms.
   - Three image encoders: `f_cI` (CLIP), `f_m` (InternVL3), `f_v` (DINOv2) (L114). Eq. 2 (image, L128).
   - Text: the multimodal understanding model's text generator `f_mg` produces "target description and source description" (L133). These are encoded by the CLIP text encoder `f_cT` (L133). Eq. 3 (image, L136).
   - Fusion: "weighted integration ... joint feature representations" (L141-147), Eq. 4 (image, L147). λ "controlling the balance between visual and textual contributions" (L152). Eq. 5 concatenation of ℓ2-normalized features (L152-168).
   - Objective: "minimizes the distance between zadv and zt while maximizing the distance between zadv and zs" (L168). Eq. 6 (image, L171). Temperature τ and balance ω (L176).
2. **Local/patch alignment and pair choice.** Not found in text. Alignment is global (L168-179). Crop, k-means, OT, Sinkhorn: not found in text.
3. **Entities/nouns/scene graph/caption parsing/region relations.** Entities, nouns, scene graph, caption parsing: not found in text. Captions are generated by the MLLM (L133), but there is no parsing step. Region relations: not found in text.
4. **Orthogonal/residual/subspace; gradient projection; conflict; normalisation.**
   - Orthogonal, residual, subspace, gradient projection: not found in text.
   - Normalisation: each feature ℓ2-normalized "to maintain scale consistency across paradigms" (L168).
   - Adaptive weighting: "adaptively balances the importance of different paradigm representations" (L152 and L179 wording); no weight formula is given beyond λ (L152) and ω (L176).
   - Conflict: "Such optimization can lead to redundant gradient directions" (L384) is a claim about baselines. The method's "coordinated gradient alignment" (L384) has no formula in the text.
5. **Multi-view augmentation and gradient averaging.** Not found in text. The only "augment" word refers to M-Attack's image augmentations as related work (L76). Random initialisation: "we first randomly initialize an adversarial perturbation δ" (L114). Gradient averaging: not found in text.
6. **Feasible set, optimizer, step, epsilon, iterations.** Algorithm 1 is an image (L324). Text line L329: "δ_{n+1} = Clip(δ_n + α · sign(g_{n+1}), −ϵ, ϵ)" (inside the Algorithm text extraction, Supp. Sec. 7). ε = 16/255, step 1/255, 300 iterations (L224). The g definition, momentum, and clip-to-valid-pixel handling: not found in text.
7. **Surrogates, victims, judge, dataset size, metrics.**
   - Surrogates (L224): CLIP (cross-modal), InternVL3-1B (multimodal understanding), DINOv2 (self-supervised). Ablation swaps: SigLIP2 for CLIP, InternVL3-2B, DINOv3 (L250, L258). Ablation swap results are in the figure, not in text. Surrogate-model assignment: L224.
   - Victims, open-source (L208): Qwen2.5-VL-7B, InternVL3-8B, LLaVA-1.5-7B, GLM-4.1V-9B-Thinking.
   - Victims, closed-source (L208-209): GPT-4o, GPT-5, Claude-3.5, Gemini-2.0.
   - Judge (L182): "an evaluation model (e.g., GPT-4o-mini)". Same victim model generates descriptions (L182, L224). Prompt: "Describe this image in one concise sentence, no longer than 20 words." (L224).
   - Data: 1,000 ImageNet/NIPS 2017 images (L202). Flickr30K: 1,000 images with human captions as references (L205, L321). MME: 1,187 images, yes/no questions, only "yes" questions used (L321, L335).
   - Metrics: ASR and AvgSim (L232); targeted success if similarity > 0.5 (L227); untargeted success if similarity < 0.5 (L227).
   - Baselines (L224): AnyAttack, CoA, X-Transfer, M-Attack, FOA-Attack.
8. **Ablation tables.**
   - Fig. 5 (L249-250): removing any paradigm or MPCO reduces ASR and AvgSim. "excluding the cross-modal alignment paradigm leads to the most significant degradation." Bar values are in the figure, not in extracted text.
   - Fig. 6 (L252-259): λ sweep on open-source models. λ=1 (image only) is not optimal. Values not in extracted text.
   - Table 9 (L377-384): Multi-Paradigm added to M-Attack and FOA-Attack, improves both; still below MPCAttack. Table values: not in extracted text.
   - Table 10 (L389-390): τ and ω sweep. "Moderate values (e.g., τ=0.2–0.4)" and "ω=2–3". Values not in extracted text.
   - Table 8 (L372): DiffPure and additive-noise robustness. Values not in extracted text.
9. **Headline and limitations.**
   - Headline (L233): targeted open-source ASR 63.33%, untargeted 92.10%. Flickr30K targeted 29.54% vs. FOA-Attack 15.41%; untargeted 63.99% (L233). MME: average ASR +5.90% targeted, +9.29% untargeted over FOA (L363). Closed-source MME: +5.35% targeted, +6.22% untargeted (L363). Closed-source main-table values: in images only.
   - Limitations: not found in text. The paper has no limitations section, and the file contains no NeurIPS checklist (end of file L420). The text notes low Flickr30K ASR because each image has five captions (L233).
10. **Statistics.** CIs, seeds, error bars, significance tests: not found in text. Human evaluation: not found in text. Hardware: single NVIDIA RTX 3090 (L224).

---

## Cross-paper facts relevant to the pipeline

- Judge: DFRA and IAU use GPT-4o (DFRA L161; IAU L177). MPCAttack uses GPT-4o-mini (L182). The project rule says gpt-4o-mini.
- Ensemble and sign-gradient: IAU and MPCAttack both use ε=16/255, step 1/255, 300 iterations (IAU L162-164; MPCAttack L224). DFRA gives only ε (L159).
- None of the three papers reports CIs, seeds, or human evaluation in the text read.

### C2 block

# C2 paper reading: O-Attack, PRAF-Attack, SPARK

Read-only extraction. Line numbers are file lines in `papers/*.md` (repo root `d:/University/Research/Graduation thesis/Experiments/Code-Adversarial-Attack-on-VLM`). Quotes are verbatim from those files.

Source caveats (apply to every paper below):
- `papers/PRAF-Attack.md` L6 says it is "a technical synthesis, not a verbatim transcription; reported findings have not been independently reproduced."
- `papers/SPARK.md` L5 says "prose is condensed"; results "not independently validated."
- `papers/O-Attack.md` L10: many tables/algorithms/equations are embedded as page images (e.g. Table 1 L186, Tables 5-8 L384, Algorithm 1 L698, Appendix E prompt L893). Numbers quoted below come from the body text only, not from those images.
- "not found in text" = searched the whole file with grep (keywords listed per paper) and read every section.

---

## Paper A: O-Attack (`papers/O-Attack.md`, 913 lines; Nie et al., arXiv:2609.33833v1)

### 1. Alignment target
- Image features at visual CLS token and text features at text EOS token, from late surrogate layers: "let hv m,ℓ(x) ∈Rdv m be the visual CLS token after transformer block ℓ, and let ht m,ℓ(c) ∈Rdt m be the corresponding textual end-of-sequence (EOS) token" (L141).
- Both projected to the shared space with final LayerNorm + projection (Eq. 3, L157-162).
- Loss combines two terms: visual term r^v (adversarial image vs target image, Eq. 7 first line, L212-215) and text-guided term r^t (adversarial image vs target caption minus source caption, Eq. 7 second/third line, L217-221). "The visual score attracts the perturbed image toward the target image, while the text score favors the target caption over the source caption" (L227).
- Multi-encoder: three surrogates, "Each surrogate receives equal weight regardless of its number of anchor layers" (L275). Final objective Eq. 10 (L278-281): `L_t = -μ_v + λ_v σ_v^2 + α(-μ_t + λ_t σ_t^2)`.
- Note: the paper's "semantic space" is late-layer features, not only final-layer ("Stage I uses CKA trajectories to anchor a stable region of late visual and textual layers", L118).

### 2. Local/patch alignment and pair selection
- **Not found in text.** Searched for patch, crop-to-region, k-means, optimal transport, Sinkhorn, unbalanced, mass, cost matrix. The only OT mention is in related work describing FOA-Attack, not O-Attack (L72: "FOA-Attack [2] extends this approach with patch-tokenlevel optimal transport").
- Layer selection (Sec. 4.2) is not pair selection: anchor set is a "contiguous late-layer anchor set S_m^a = {ℓ_m^a,..., L_m^a}" chosen offline by CKA trajectory against the final layer (L156; Eq. 2 at L142-153). Fixed ranges given at L338: "final 15 visual and 5 textual blocks of CLIP-G/14, and the final 4 visual and 2 textual blocks of both CLIP-B/16 and CLIP-B/32."
- Within-encoder only: "This within-encoder diagnostic complements the cross-modal analysis in Section 3; it does not itself establish alignment between modalities." (L156).
- CKA is a linear-CKA on centered features (Eq. 2, L142-153; Eq. 1 is an image at L92 — formula not extracted to text).

### 3. Use of target-image entities, nouns, scene graph, caption parsing, region relations
- Entities/nouns/scene graph/relations between regions: **not found in text** (grep: entit, noun, scene graph, relation -> only qualitative "Object and relation transfer" in Appendix B, L783, describing outputs, not a method component).
- Captions: "We construct source and target caption banks, Cs and Ct, containing N GPT-generated descriptions of each image" (L124); "five diverse captions generated by a large language model" (L321).
- Caption mixing is word-level, not parsed: "a random fraction β ∼U(0, 1) determines a prefix of the first caption and a complementary suffix of the second, with both word counts rounded down" (L180, continued L189-191).

### 4. Orthogonal / residual / subspace decomposition; gradient projection, conflict handling, normalisation
- Orthogonal/residual/subspace decomposition of embeddings: **not found in text**. The only "orthogonal" mention (L89) is a property of linear CKA: "Linear CKA is invariant to orthogonal transformations and isotropic rescaling" (used for analysis, not for the attack). Subspace word at L72 describes VCP-Attack, not O-Attack.
- Gradient projection / gradient conflict handling: **not found in text**.
- Normalisation: each feature is L2-normalised: "Norm(w) = w/∥w∥2 for nonzero w" (L162). Text anchors averaged then renormalised (Eq. 6, L197-209).
- Between global and local terms: no separate global term; anchor layers are averaged (Eq. 8, L227-233: "we first average scores over visual anchor layers").
- Variance penalty is a dispersion measure, not a conflict term: "The variance measures dispersion of the layer-averaged scores; it does not directly penalize differences between individual layers" (L275). Empirical moments: Eq. 9 (L236-272).

### 5. Source/target multi-view augmentation and gradient averaging
- K views per iteration: "At each iteration, we construct K semantic views using image augmentation and caption mixing" (L180). Crops: "independently sampled crop–resize transforms Ak, Bk produce ˜xk adv = Ak(xs + δ) and ˜xk t = Bk(xt)" (L180). The same augmented inputs are evaluated by all surrogates (L180).
- Target crops and source crops are both augmented; the target-side view uses B_k (L180).
- Gradient averaging across views: **not stated explicitly**. Aggregation is at the loss level: the empirical moments over the MK model-view pairs (Eq. 9, L236-272), then the sampled loss L_t (Eq. 10, L278-281). Dependence: "Shared views and per-iteration dropout probabilities also mean that the MK scores need not be independent" (L275).
- Crop number K ablation: K = 3 to 10 (Table 7, L389).

### 6. Feasible set / pixel projection, optimizer, step, epsilon, iterations
- Feasible set: ℓ∞ ball, pixel clipping: "The returned adversarial image is xadv = Π[0,1]d(xs + δ)" (L124), "∥δ∥∞≤ϵ" (L124).
- Projection at every step: "Starting from δ0 = 0, we take an Adam step on Lt and project the perturbation onto [−ϵ, ϵ]d at each iteration" (L310).
- Optimizer: Adam (L310). Learning rate: **not found in text** (Algorithm 1 is an image, L698).
- Epsilon: 16/255 default (L338); budget sweep 8/255, 12/255, 16/255 (Table 2, L347).
- Iterations: T = 300 (L338).
- Dropout cap schedule (p_start, p_end): (0.10, 0.15) for CLIP-G/14 and (0.05, 0.10) for CLIP-B/16 and CLIP-B/32 (L338). Schedule Eq. 4 (L171); sampling Eq. 5 (L177).

### 7. Surrogate list, victim models, judge, dataset size, metrics
- Surrogates (L338): "CLIP ViT-B/16, ViT-B/32, and ViT-g-14-laion2B-s12B-b42K." Extra: CLIP-B/32(l) in Table 6 (L378).
- Victims: 10 frontier commercial MLLMs + 14 widely used MLLMs (L319-321; full list in Appendix D, L867-878 — the list itself is an image at L873). Frontier models named in text: GPT-5.4, Claude-4.6, Gemini-3.1 (L34, L51). Six frontier models for Table 2 (L347) and for Table 5 (L378).
- Dataset: 1,000 NIPS 2017 source images, 1,000 MSCOCO val targets (L319); 300 source + 300 target images from VQA v2.0 (L321); UnsafeBench (L322).
- Judge: "we adopt an LLM-as-a-judge protocol [97] to compute GPTScore [98]: the victim MLLM generates captions for the adversarial and target images, and GPTScore measures their semantic similarity using a fixed evaluation prompt" (L338). **Judge model identity: not found in text.** Prompt is an image (Appendix E, L893).
- Metrics: ASR = "percentage of samples with GPTScore above 0.5" (L338; strict `si > τ`, Eq. 28, L852); AvgSim = mean GPTScore (L338). VQA: soft accuracy (Acc*) and Exact Match (EM) (L338). UnsafeBench: "attack success denotes a groundtruth unsafe image being incorrectly classified as safe" (L338).
- Baselines: AnyAttack, COA, M-Attack, FOA-Attack, M-Attack-V2, MPCAttack (L322).

### 8. Ablation tables (numbers from body text; full tables are images)
- Table 5 (CSA/PSS/SCO), six frontier MLLMs, L378: full = 81.4% avg ASR; removing PSS = 71.2%; removing textual guidance from CSA = 64.2%; SCO-only = 59.8%.
- Table 6 (surrogate count), L378 and L389: three surrogates = 81.4%; adding CLIP-B/32(l) = 82.2%; matched four-surrogate M-Attack-V2 = 69.2%. Text says "Performance decreases gradually to 74.9%, 70.3%, and 60.0% as the ensemble is reduced to two or one surrogate." The mapping of these three numbers to configurations is **not stated explicitly**. Single surrogate still "above FOA-Attack with three surrogates (46.2%)" (L389).
- Table 7 (crop count K=3..10), L389: average ASR 71.7% at K=3, 81.4% at K=10; K=10 "approximately 245 seconds per image" (L389). K=3 = 71.7% vs MPCAttack 69.7% "using three instead of six surrogate models" (L389).
- Table 8 (dropout cap schedule), L392: progressive schedule = 81.4% ASR, 0.673 AvgSim; alternative increasing/decreasing schedules = 72.7%–75.8%.
- Table 4 (VQAv2 prompts), L353: six-model average Acc* 60.7% (clean) -> 16.1% (O-Attack); EM 50.3% -> 12.1%; beats MPCAttack by 5.9 pp Acc* and 4.9 pp EM (L369).
- Table 2 (budget), L347: O-Attack 47.7 / 67.3 / 81.4 at 8/12/16 vs strongest baselines 34.3 / 60.2 / 69.7.

### 9. Headline result and stated limitations
- Abstract (L18): GPT-5.4 29.1% -> 77.2%, Claude-4.6 42.8% -> 81.6%, Gemini-3.1 38.2% -> 80.9% vs M-Attack (same surrogates).
- Table 1 (aggregate, body text L346-347): 10 frontier models avg ASR 77.1%, AvgSim 0.648 vs strongest baseline 65.5% / 0.583 (+11.6 pp, +0.065). 14 widely used models: 81.7% / 0.689 vs 71.5% / 0.628.
- UnsafeBench (L372): detection rate 76.3% -> 9.1% on GPT-5.5; 65.7% -> 1.0% on Claude Opus 4.8.
- Limitations: no limitations section found. Sections searched: Intro (L32-63), Sec. 5 (L313-392), Sec. 6 (L398-402), Appendices A-G (L458-913). Self-stated scope limits found: "they do not constitute a guarantee of attack success on an arbitrary unseen MLLM" (L686); "is not a uniform guarantee for perturbations selected using those views" (L488); "they do not provide a threshold sweep for every method or every model" (L862); "The observed attack rates characterize the evaluated models and settings; they do not establish that every unseen model or application is equally vulnerable" (L911).
- Reasoning-effort: "increasing reasoning effort alone offers no reliable defense" (L369); evidence on GPT-5.5 and Claude Opus 4.8 only (Fig. 5, image).

### 10. Statistics
- CIs: not found in text. Searched: confidence, CI, error bar, std.
- Seeds: not reported. Appendix F (L904) lists "random seeds" as needed for reproduction but gives none.
- Repeat runs / significance tests: not found in text.
- Human evaluation: not found in text. Imperceptibility is asserted (L18, L51) and shown only qualitatively (Fig. 8, L364-372; Appendix B).

Nits noted in the file (for the thesis, not for this paper's claims):
- L338 points to "Appendix E and Appendix C" for thresholds; Appendix E is the scoring prompt, thresholds are in Appendix C (L832-862).
- L596 contains a broken citation "[?]" in Appendix A.4.
- Reference list says the number of GPT captions is "N" (L124) but body text says five (L321).

---

## Paper B: PRAF-Attack (`papers/PRAF-Attack.md`, 394 lines; Wang et al., arXiv:2605.09902v1)

### 1. Alignment target
- Image-only. Objective: "make the visual semantics inferred from x_adv align with those of x_tgt" (L18). Loss terms are all image-feature cosines: Eq. 1 global CLS (L86), Eq. 3 patch-mean gradient proxy (L110), Eq. 7 intermediate CLS (L157), Eq. 6 patch (L150).
- Text/caption is not in any training equation (Eqs. 1-8, L85-170). Captions are used only in evaluation (L236).
- Multi-encoder / multi-paradigm: five-encoder ensemble (L217-224): "CLIP ViT-B/16 ... CLIP ViT-B/32 ... CLIP ViT-G/14 ... InternVL3-1B vision encoder ... DINOv2-base". Section 9.7 (L309-313) adds a controlled comparison (ensemble composition is a confounder).

### 2. Local/patch alignment and pair selection
- Same-index patch cosine: "compute the cosine similarity of spatial tokens at the same patch index in the adversarial and refined target images" (L129-133): `s_p = cos(z_p(x_adv), z_p(x̃_tgt))`.
- Top-K mask: K = floor(γP), γ = 0.6 (Eq. 5, L135-143; config L211). Patch loss Eq. 6 (L149-152): `1 - (1/floor(γP)) Σ M(p) s_p`.
- Explicit contrast with OT: "This is same-position patch filtering, not an all-to-all patch correspondence or optimal-transport assignment." (L145). OT is cited as the expensive alternative in the table at L26: "optimal transport is expensive".
- Mask is recomputed each iteration from current features (L145).
- Balanced/unbalanced transport, Sinkhorn, k-means, crop-based regions: **not found in text**.
- Top-K vs Bottom-K: Top-K better, "especially at lower retention ratios" (L277).
- Patch ratio sweep γ = 0.1..1.0 (L272-275), best around 0.6; γ=1 "suboptimal" (L273).

### 3. Target-image entities, nouns, scene graph, caption parsing, region relations
- **Not found in text.** Searched: entity, noun, scene graph, relation, caption parsing. Regions are only spatial patch indices (L40-41, L129-133). No caption-parsing or region-relation component appears in Sections 3.1-3.4 (L50-172) or Algorithm 1 (L174-195).

### 4. Orthogonal / residual / subspace decomposition; gradient projection / conflict / normalisation
- Orthogonal/residual/subspace decomposition: **not found in text**. "residual" at L348 refers to remaining JPEG/DiffPure vulnerability, not a residual decomposition.
- Gradient projection / conflict handling: **not found in text**.
- Layer selection gradient consistency (AILS): Eq. 2 reference gradient at δ=0 against original target (L94-99); Eq. 3 patch-mean gradient proxy (L110); Eq. 4 cosine `S_grad(n,l)` (L116-119). Ranking by descending S_grad, default ranks 1, 3, 5 (L121). Eq. 4 is a selection score, not a projection or conflict resolver.
- Global vs intermediate: "L_total = L_global + L_inter" (boxed, L169). Eq. 8 sums over selected layers (L164-166); L172 says "Equation (8) sums, rather than averages, over selected layers. Equation (1) averages over surrogate models."
- Normalisation: cosine similarity in all loss terms (Eqs. 1, 3, 6, 7). Eq. 4 is undefined for zero-norm gradients (L371). Eq. 6 undefined for floor(γP) = 0 (L371).
- Loss weights: λ_cls = 0.5, λ_patch = 1.5 (L212-213); sweep Table 5 (L289-297).

### 5. Source/target multi-view augmentation and gradient averaging
- Augmentation: "builds on the ensemble and random cropping augmentation of M-Attack" (L20). Crop distribution, placement in Algorithm 1: not specified (L227, L372).
- Gradient averaging across views: **not found in text**. Ensemble averaging is in Eq. 1 (L86: `(1/N) Σ_n cos(...)`).
- Algorithm (L176-186): one update per iteration from L_total; no multi-view averaging is described.

### 6. Feasible-set projection, optimizer, step, epsilon, iterations
- Update (printed, L191): `δ_t ← Clip_[-ε,ε]{δ_{t-1} + η sign(∇_δ L_total)}`, then `x_adv = Clip(x_cle + δ_t, 0, 1)` (L192).
- Source inconsistency (L195, L366): the update is `+` sign (ascent) while the text describes minimisation of `1 - cos`. Paper does not resolve it. Preserved as printed.
- Optimizer: sign-gradient step, no momentum or Adam mentioned in the text.
- Defaults (L201-215): ℓ∞, ε = 16/255, η = 1/255, T = 300, M = 3 stages, R = {56, 112, 224}, nearest-neighbour PRP interpolation, ranks 1, 3, 5, γ = 0.6, λ_cls = 0.5, λ_patch = 1.5, zero init, NVIDIA A100 40 GB.
- Stage schedule m(t) = min(floor((t-1)M/T)+1, M) (L72). PRP: `x̃_tgt^(m) = NNUp(NNDown(x_tgt))` from the original target each stage (L63-67).
- Sensitivity (Figure 8, L301-307): step η in {0.5..1.5}/255, ε in {4..64}/255, T in {100..800}; exact values not tabulated.

### 7. Surrogate list, victims, judge, dataset size, metrics
- Surrogates (L221-225): CLIP ViT-B/16, CLIP ViT-B/32, CLIP ViT-G/14 (LAION), InternVL3-1B vision encoder, DINOv2-base. Multi-paradigm set (L217).
- Victims: open-source models (six in the main benchmark, L319-324) and six closed-source models (L329, not named in the file). Ablations use five MLLMs (L252, L234). Appendix F defense: four open-source MLLMs (L346-350).
- MiniCPM-o-4.5 labelled 9B in Sec 4.1 and 8B in tables (L373).
- Dataset: 1,000 NIPS 2017 clean images paired with 1,000 MSCOCO val targets (L233). Appendix C ablations: 100 samples (L235).
- Judge: LLM-as-judge with GPTScore in [0,1] (L237). Judge model: "not explicitly identified in Appendix A" (L246).
- Caption prompt: "Describe this image in one concise sentence, no longer than 20 words." (L236).
- Metrics: ASR(τ) = (100/D) Σ 1[q_i > τ] (L242), AvgSim = mean q_i (L243). Main τ = 0.5 with ">" in text, but Figure 1 uses "≥" (L246, L374).

### 8. Ablation tables
- Table 4 (component ablation, five MLLMs, 100 pairs), L254-259: Full 81.40 / 0.627; w/o PRP 77.60 / 0.611 (-3.80 pp, -0.016); w/o AILS 62.80 / 0.521 (-18.60 pp, -0.106); w/o APLO 76.20 / 0.608 (-5.20 pp, -0.019).
- Fig. 4 (L265-268): one through five PRP stages; three-stage with AILS best. Layer-selection comparison (Rank-1,3,5 best) — values in figure only.
- Fig. 6 (L272-279): patch ratio sweep. Prose: "peak of approximately 92.5% ASR at γ=0.6 with PRP", flagged as not reconciled with Table 5's 93.75% (L279).
- Fig. 7 (L281-284): nine interpolation combinations; NN-NN best; values in figure only.
- Table 5 (intermediate-loss weights, L289-297), fixed λ_cls + λ_patch = 2: (0.0, 2.0) 91.75 / 0.7225; (0.5, 1.5) 93.75 / 0.7330; (1.0, 1.0) 89.75 / 0.6953; (1.5, 0.5) 88.00 / 0.6833; (2.0, 0.0) 86.75 / 0.6515.
- Table 15 / Table 14 (ensemble, L309-313): improvements for earlier baselines under unified ensemble; numbers not given in the file.
- Appendix F defence table (L350-354): no defence 88.58 / 0.6881; JPEG 70.08 / 0.5617; DiffPure 42.73 / 0.3845 (not an ablation).

### 9. Headline result and stated limitations
- Main open-source benchmark, 1,000 pairs, τ = 0.5 (L319-327), mean ASR across six models / mean AvgSim: M-Attack 56.32 / 0.4662; FOA 60.43 / 0.4954; M-Attack-v2 74.42 / 0.5789; MPCAttack 79.87 / 0.6118; PRAF-Attack 87.72 / 0.6779. File notes these are means of per-model entries, which are omitted (L329).
- Runtime (L333-344): PRAF 109.32 s vs M-Attack 105.42 s (+3.90 s, about 3.7%); FOA 245.28 s; MPCAttack 85.02 s (faster than M-Attack, contrary to general claim, L344).
- Limitations (Appendix I, L362): dense complex text targets and high-contrast textures interfere with PRP; "adaptive downsampling conditioned on image semantic complexity" proposed as future work, no solution given.
- Ambiguities listed in L364-374 (sign convention, stage-dependent selection inputs, Eq. 4/6 edge cases, random crop undocumented, MiniCPM size, ASR comparator).

### 10. Statistics
- CIs: not found in text.
- Seeds: not specified (L227: "seed ... precision, or batching details" unresolved).
- Repeated runs / significance tests: not found in text.
- Human evaluation: not found in text.

---

## Paper C: SPARK (`papers/SPARK.md`, 343 lines; Shahgir et al., arXiv:2611.33414v1)

### 1. Alignment target
- Image-only feature alignment. Problem (Eq. 1, L17-21): `max_δ (1/M) Σ_i sim(E_i(x_s+δ), E_i(x_t))`.
- Target conditioning vector: "Concatenate global representations of the target image: z_t = [E_1(x_t), ..., E_M(x_t)]" (L31-33).
- Training loss (L73) combines image-image terms: `L_PRAF = -S_global + 0.5 L_CLS + 1.5 L_patch` (table L75-79).
- No text encoder or caption term in the training objective (L73-89; grep: caption appears only in evaluation L153, L154).
- Multi-encoder: M = 3 frozen encoders: "CLIP ViT-B/16 (OpenAI)", "LAION OpenCLIP ViT-B/32", "DINOv2 ViT-B/14" (L126-128). Five-encoder eval ensemble without retraining (L130).

### 2. Local/patch alignment and pair selection
- Patch term: "Cosine distance between corresponding spatial patch tokens at selected intermediate layers" (L79). "Patch alignment averages over the 60% of corresponding patches with highest cosine similarity" (L81).
- Pair selection: same patch index correspondence plus top-60% by cosine (L81). Not OT.
- Intermediate layers per image pair by "alignment of their input gradients with the final-layer gradient, following PRAFAttack" (L82). "The paper does not provide a more detailed layer-selection algorithm" (L83).
- k-means, Sinkhorn, OT, balanced/unbalanced, cost definition beyond cosine: **not found in text**.

### 3. Target-image entities, nouns, scene graph, caption parsing, region relations
- **Not found in text.** Searched: entity, noun, scene graph, relation, parsing. Captions are generated only for judging (L153: "Generate separate short captions for target and perturbed images").

### 4. Orthogonal / residual / subspace decomposition; gradient projection / conflict / normalisation
- Orthogonal/subspace decomposition of embeddings: **not found in text**.
- "Residual": the generator update is an additive residual in unconstrained state space: "the network predicts a residual update in unconstrained state space" (L43-45, Eq. 2: `h^(k+1) = h^(k) + G_θ(x_s, z_t, tanh(h^(k)), k)`). This is an additive update, not an orthogonal or subspace decomposition.
- Gradient projection / conflict handling: **not found in text**. Gradient flow: "gradients propagate through the frozen surrogate encoders and the unrolled generator" (L91).
- Loss weights fixed: -1.0 for S_global, 0.5 CLS, 1.5 patch (L75-79).
- Step supervision: all K outputs weighted equally, `(1/K) Σ_k` (Eq. 5, L87-89).

### 5. Source/target multi-view augmentation and gradient averaging
- Random crop: "A_k is a randomly sampled image crop" (L91). Crop distribution: not specified (L146).
- Gradient averaging across views or augmentations: **not found in text**. Averaging is over the K refinement outputs (L89).
- Target features precomputed once and cached (L91; Appendix 9.1).
- M-Attack-V2 uses "ten source crops and augments the primary and two retrieved target images per iteration" (L198) — baseline description only.

### 6. Feasible-set projection, optimizer, step, epsilon, iterations
- Bounded parameterization: `δ^(k+1) = ε tanh(h^(k+1))` (Eq. 3, L47-49). "The tanh parameterization enforces the perturbation's ℓ∞ constraint without explicit projection" (L51).
- Initialization: `δ^(0) ~ U(-ε, ε)`, `h^(0) = arctanh(δ^(0)/ε)` (L41).
- ε = 16/255 main, 8/255 additional (L24, L136-137).
- Refinement depth K = 4 default; other native depths 1, 2, 6 (L63, L138-139).
- Training: batch size 32, 256K iterations, 8.192M samples (L140-142). Optimizer, learning rate/schedule, precision: **not specified** (L146).
- Downstream gradient baseline: 300 steps, extended to 600 for convergence (L144).
- Downstream step size: not stated in this file. (The PRAF file gives η = 1/255, `papers/PRAF-Attack.md` L205.)

### 7. Surrogate list, victims, judge, dataset size, metrics
- Surrogates: M = 3 (L124-128), see 1 above.
- Data: ImageNet-train / ImageNet-val (L112). 800 ID classes / 200 OOD classes (L113-114). Training pairs 50,400 (L116). ID validation 1,000 pairs; ID test 1,000; OOD test 1,000; ObjectNet 1,000 (L117-120).
- Victims: six open-source black-box VLMs: Gemma 4 12B, Qwen3-VL 8B, InternVL3.5 8B, GLM-4.6V Flash, Kimi-VL A3B, Phi-4-reasoning-vision 15B (L150). Three frontier VLMs: GPT-6.1 Sol, Claude Opus 5.5, Gemini 4 Argon (L151).
- Judge: "Qwen-3.8-27B. GPTScore s in [0,1] measures semantic similarity" (L154). Alternative judge GPT-6.1 Terra (L334).
- Metrics: ASR = (100/N) Σ 1[s_n ≥ 0.5]; AvgScore = mean s_n (L156). Note comparator `≥` here; the PRAF file (L242) and O-Attack (L338, Appendix C Eq. 28) use `>`.
- Caption prompt: one concise sentence, at most 20 words (L153).

### 8. Ablation tables
- Table 2 (generator depth K, standalone, with compute), L187-196: K=1 42.2 / 31.6 / 14.2 (ID/OOD/ObjectNet ASR); K=2 47.7 / 35.3 / 15.4; K=4 53.4 / 40.8 / 19.9; K=6 54.9 / 42.8 / 20.7.
- Table 3 (ensemble mismatch: 3-encoder SPARK -> 5-encoder PRAF, 300 steps), L220-224: open-source random -> SPARK: ID 72.6 -> 76.2, OOD 69.5 -> 74.3, ObjectNet 53.6 -> 59.6; frontier: ID 48.8 -> 53.2, OOD 45.6 -> 51.5, ObjectNet 30.2 -> 34.3.
- Table 7 (loss and supervision), L259-265: K=4 PRAF all-steps 53.4 / 0.484 (ID); K=4 PRAF final-only 52.2 / 0.481; K=4 InfoNCE all-steps 41.6 / 0.431; K=6 PRAF all-steps 54.9 / 0.497; K=6 PRAF final-only 52.5 / 0.482. InfoNCE vs PRAF: -11.8 pp ID at K=4 (L267).
- Table 8 (architecture), L273-279: K=1 default 9.8M params, 161.0 GFLOPs, ID 42.2; K=1 no Transformer 6.4M, 153.5, ID 31.2 (-11.0 pp); K=1 2x width 35.5M, 366.9, ID 43.7; K=4 tied 9.8M, 373.1, ID 53.4; K=4 separate 39.1M, 373.1, ID 50.8. The no-Transformer row is a K=1 comparison, not a K=4 removal (L285).
- Table 9 (budget transfer to 8/255), L291-300: final rescaled 2.6 / 1.4 / 3.6; final clipped 3.8 / 2.4 / 3.9; initial and every intermediate clipped (trained at 16) 5.3 / 3.6 / 4.6; native 8/255 training 22.1 / 15.7 / 8.9; PRAF 300 steps 22.5 / 19.5 / 19.3; PRAF + SPARK 300 steps 25.4 / 22.6 / 22.0; PRAF 600 steps 25.0 / 22.6 / 22.6; PRAF + SPARK 600 steps 26.8 / 23.3 / 23.8 (ID / OOD / ObjectNet ASR).
- Table 10 (inference unrolling beyond T=4), L312-323: native K=4 ID 53.22; native K=6 54.93; clamp K=24 54.27; interpolate K=16 54.38 (ID). Gains "modest and saturate around K=16" (L326).
- Table 1 (initialization, 300 steps) and Table 2 are also in section 7 above.

### 9. Headline result and stated limitations
- Table 1 (L166-173), ID / OOD / ObjectNet ASR: M-Attack-V2 random 50.5 / 49.7 / 30.7 -> +SPARK 65.8 / 64.5 / 45.4; MPCAttack random 48.5 / 44.7 / 31.6 -> +SPARK 59.9 / 57.8 / 40.9; PRAFAttack random 61.6 / 58.8 / 43.0 -> +SPARK 69.0 / 66.6 / 52.0.
- Standalone (K=4, L195): ID 53.4 ASR vs 61.6 for 300-step random PRAF. Convergence (L204-209): 50 steps SPARK-init 63.4 vs 300-step random 61.6 (ID).
- Compute (L230-251): inference ~0.37 TFLOPs/image at K=4; 57.0 TFLOPs/image for 3-encoder PRAF 300 steps; break-even estimate ~22,000 images (L249) with the stated caveat that it is "not a universal break-even point or a measured latency result."
- Limitations stated (L335-337): standalone ObjectNet generalisation "substantially weaker" than ID; "Surrogate feature-alignment loss alone does not reliably measure black-box transfer" (L336); "Compute figures are FLOPs, not actual elapsed time" (L337). Warm-start vs standalone should be distinguished (L335).
- Paper-level limitation section: not found in text as a separate heading. Searched Sections 1-6 and Appendix 10 caveats (L330-337); Section 11 (L339-343) is scope/omissions of this extraction, not the paper's limitations.

### 10. Statistics
- Paired significance (L333): "exact two-sided McNemar test for ASR, paired t-test for GPTScore, Holm correction over 42 tests," on "3,000 image pairs per VLM." "Most improvements are significant; at 600 steps / three surrogates, InternVL3.5 and Phi-4 ASR improvements do not meet corrected 0.05 significance, and Phi-4 GPTScore does not either."
- Confidence intervals: not found in text.
- Seeds: not specified (L146).
- Repeated runs: not found in text.
- Human evaluation: not found in text.

---

## Cross-paper notes for the pipeline (relevant to the research rules)
- ASR comparator differs: O-Attack `> 0.5` (L338), PRAF `> 0.5` in text but `≥` in Fig. 1 (L246, L374), SPARK `≥ 0.5` (L156). Compare numbers only under one stated comparator.
- Judge differs: O-Attack unnamed (L338), PRAF unnamed (L246), SPARK Qwen-3.8-27B (L154). None uses gpt-4o-mini. None names an independent caption bank for the judge; O-Attack's caption banks are GPT-generated and used for optimization (L124), not for judging.
- The three papers only optimise image-to-image or image-to-caption-text similarities on surrogate CLIP/DINOv2/InternVL encoders; none of them uses a caption-parsing or entity-level local alignment (items 2-3 above).

### D1 block

# D1: Prior transfer-attack papers on VLMs, paper-reading record

Source texts: `C:/Users/Mario/AppData/Local/Temp/claude/s/142336773608/scratchpad/txt/` (pdftotext -layout). "L###" = line number in that txt file. Section/Eq/Table numbers are the paper's own. Quotes are verbatim as extracted; Greek symbols (epsilon, lambda, alpha, tau) are often dropped in the extraction, so formulas are paraphrased where the symbol is lost and this is flagged.

Papers:
- A. Zhao et al., "On Evaluating Adversarial Robustness of Large VLMs" (AttackVLM, NeurIPS 2023). File `_2023__AttackVLM.txt`.
- B. Lu et al., "Set-level Guidance Attack" (SGA, arXiv 2307.14061, 2023). File `_2023__SGA_-_Set-level_Guidance_Attack.txt`.
- C. Guo et al., "Efficient Generation of Targeted and Transferable Adversarial Examples for VLMs via Diffusion Models" (AdvDiffVLM, IEEE TIFS, arXiv 2404.10335). File `_2024__AdvDiffVLM.txt`.
- D. Xie et al., "Chain of Attack" (CoA, CVPR 2024). File `_2024__Chain_of_Attack.txt`.

Coverage note: all four txt files were read in full. The CoA txt ends at the reference list (L733); no CoA appendix text is present in the extraction, although the main text refers to an appendix (L475, L499). AdvDiffVLM txt ends at the references (L974).

---

## Paper A. AttackVLM (Zhao et al., 2023)

### 1. Alignment target
- Transfer, MF-it (matching image-text features, Sec 3.2, Eq. (1), L387-391): "it is natural to match the features of ctar and xadv on surrogate models" with objective `arg max f(xadv)^T g(ctar)` (L391), where f = image encoder, g = text encoder.
- Transfer, MF-ii (image-image, Sec 3.2, Eq. (2), L400-435): uses a text-to-image generator h (Stable Diffusion, DALL-E, Midjourney) to produce h(ctar), then maximizes `f(xadv)^T f(h(ctar))` (L435). Rationale: "recent research suggests that VLMs may behave like bags-of-words ... therefore may not be dependable for optimizing cross-modality similarity" (L400-402).
- Query, MF-tt (text-text, Sec 3.3, Eq. (3), L450-455): `arg max g(p(xadv; cin))^T g(ctar)` on the victim's text output.
- Fusion of image and text: not found in text. The three objectives are separate; the final method is a sequential combination MF-ii then MF-tt (L531-533).
- Multi-encoder: Table 1 reports white-box CLIP RN50, CLIP ViT-B/32, BLIP ViT, BLIP-2 ViT, ALBEF ViT separately (L422-430). Table 2 evaluates with five CLIP text encoders and averages them ("Ensemble", L493-495).

### 2. Local/patch alignment and pair selection
- Not found in text. All objectives use a single global image embedding and a single target text or target image. No crop, k-means, OT, Sinkhorn, or balanced/unbalanced matching.
- Patch-level relevance is used only as post-hoc interpretation (GradCAM on image patches, Sec 4.3, L708-714). Keywords: patch, crop, k-means, OT, Sinkhorn, balanced.

### 3. Target-image entities, nouns, scene graph, caption parsing, region relations
- Not found in text. The target caption c_tar is used as a whole sentence sampled from MS-COCO: "we randomly select a targeted text ctar from MS-COCO captions for each clean image" (L647-648). Keywords: entity, noun, scene graph, relation, parsing: no method use. Only related-work mention "entity" does not concern this method.

### 4. Orthogonal/residual/subspace decomposition; gradient projection/conflict/normalisation
- Not found in text: orthogonal, residual, subspace, conflict, projection onto subspace.
- Embedding normalisation is present: Algorithm 1 steps 5-6 compute `e1 = f(h(ctar))/f(h(ctar)).norm()` and `e2 = f(xadv)/f(xadv).norm()` (appendix Alg. 1, L1264-1266).
- Sign-gradient update with clamp (Alg. 1, L1268: "Update delta = clamp(delta + grad.sign(), min=-eps, max=eps)"). Gradient is sign-normalised, not projected.

### 5. Source/target multi-view augmentation; gradient averaging
- Input augmentation: not found in text.
- Query-based gradient averaging over random perturbations: Eq. (4), L468-471, RGF estimator `(1/N) sum_n [ ... ] * delta_n` with N=100 queries (L476, L598-599). This is averaging over random Gaussian probes, not over views.
- Ensemble of surrogates for the transfer step: not found in text (the MF-it/MF-ii surrogates are separate experiments, Table 1).

### 6. Feasible set / projection, optimizer, step, epsilon, iterations
- Feasible set: l_inf ball of radius eps in pixel space [0,255]: "We set ε = 8 and use ℓ∞ constraint by default" (Sec 4.1, L594-596; symbols partly dropped). Pixel clamp to [0,255] (L597, App A L1234).
- Transfer optimizer: PGD, "We use 100-step PGD to optimize transfer-based attacks" (Sec 4.1, L597-598). Eq. (1) solved by "projected gradient descent (PGD) [48]" (L398-399).
- App A (L1234-1237): "For each PGD attacking step, we set the step size as 1, which means we change the pixel value by 1 (for each pixel) at each step... The adversarial perturbation is initialized as δ = 0."
- Query step: "In each step of query-based attacks, we set query times N = 100 in Eq. (4) and update the adversarial images by 8-steps PGD using the estimated gradient" (L598-600).
- Saved as PNG to avoid compression loss (App A, L1239-1240).

### 7. Surrogate list, victim models, judge, dataset size, metrics
- Surrogates: CLIP (RN50, ViT-B/32 in Table 1), BLIP (ViT), BLIP-2 (ViT), ALBEF (ViT) (Table 1, L422-430). For transfer experiments: "Pretrained image/text encoders such as CLIP are used as surrogate models" (Table 2 caption, L489-490). App A says ViT-B/32 or ViT-L/14 CLIP visual encoder (L1254).
- Victims (Table 2, L493-529): BLIP (224M, res 384), UniDiffuser (1.4B, res 224), Img2Prompt (1.7B, 384), BLIP-2 (3.7B, 224), LLaVA (13.3B, 224), MiniGPT-4 (14.1B, 224). Figure 1-3 also show BLIP-2, UniDiffuser, MiniGPT-4, LLaVA.
- Judge: none. Metric is CLIP score (cosine between CLIP text encoder of the response and c_tar), with five encoders (RN50, RN101, ViT-B/16, ViT-B/32, ViT-L/14) and an ensemble average (Table 2 caption, L485-488). No ASR is reported.
- Dataset size: "We take 50K clean images x_cle from the ImageNet-1K validation set" (Table 1 text, L646-647). Table 2 sample size: not stated in text.
- Other metrics: LPIPS for perturbation size (Fig. 6 text, L563, L675-677).

### 8. Ablation tables
- Table 1 (white-box surrogates, L408-430): header order is clean x_cle, h(ctar), adversarial MF-ii and MF-it, then time MF-ii and MF-it. For CLIP ViT-B/32 the printed row is "0.142 0.313 0.302 0.570 0.592 0.588", i.e., clean 0.142, h(ctar) 0.313, adv MF-ii 0.302, adv MF-it 0.570, time 0.592 / 0.588 (column order inferred from the header, L422-424). Quote from text: "MF-ii induces a similar CLIP score compared to the generated image h(ctar), while MF-it induces a even higher CLIP score" (L413-415).
- Fig. 7 (L609-634): split of budget between transfer t and query q with t+q=8; numbers are in the figure, not in the text. Not found in text as numbers. Text claim: "a proper combination of transfer/query based attack strategy achieves the best performance" (L633-634).
- Fig. 6 (L563): epsilon vs LPIPS, stated values: "= 2, LPIPS = 0.013 ... = 4, LPIPS = 0.019 ... = 8, LPIPS = 0.054 ... = 16, LPIPS = 0.116 ... = 64, LPIPS = 0.158" (eps mapping per L675).
- Table 2 ablation row "MF-it / MF-ii / MF-ii+MF-tt" (L493-529): see item 9.
- Appendix C.1 (L1380-1391): Gaussian noise sensitivity; qualitative, no table.

### 9. Headline result and stated limitations
- Headline: "Surprisingly, these transfer-based attacks can already induce targeted responses with a high success rate" (L118-119). Table 2 BLIP-2 ensemble CLIP score (L515-518): clean 0.452, MF-it 0.483, MF-ii 0.543, MF-ii+MF-tt 0.638. Text: "MF-it performs worse than MF-ii, which suggests overfitting when optimizing directly on the cross-modality similarity" (L656-657).
- Stated limitations: "Our work focuses primarily on the digital world, with the assumption that input images feed directly into the models" (Sec 5, L737-738). Physical-world attacks left to future work (L740-742).
- Appendix C.2 failure cases (L1392-1396); "increasing the steps for adversarial attack ... could effectively address this issue" (Fig. 16 caption, L2035-2037).

### 10. Statistics
- CIs: not found in text. Keywords: confidence, interval, std, standard deviation (only in the noise-sensitivity experiment, L1382).
- Seeds: not found in text.
- Repetition: App B Table 3 lists "Table 1 (Repeated 3 times)" and "Table 2 (Repeated 3 times)" (L1316-1317) but no variance is reported in the tables.
- Human evaluation: none. "providing quantitative evaluations free of human labor" (L197-198).

---

## Paper B. Set-level Guidance Attack (SGA; Lu et al., 2023)

### 1. Alignment target
- Image-text cross-modal similarity, Eq. (1) text-side and Eq. (2)-(3) (Sec 4.2-4.3, L236-256): the objectives use the unimodal embeddings `f_T(t_i)·f_I(v)` (L236-238) and `f_I(g(v, s_i))` (L243-246), and `f_T(t)·f_I(v)` (L255-256).
- Fused VLP models: the multimodal encoder f_M is defined (L218-219) but not used in Eq. (1)-(3). Not found in text: an objective that scores f_M(e_v, e_t).
- Fusion of image and text embeddings into one vector: not found in text.
- Multi-encoder: ALBEF (fused), TCL (fused), CLIP-ViT, CLIP-CNN (aligned) are evaluated separately (Sec 5.1, L304-315). The attack loss uses one source model at a time.
- Quote on the set-level alignment idea: "we enlarge the input to a set level of images and captions" (L262-263).

### 2. Local/patch alignment and pair selection
- Not found in text: crop, k-means, OT, Sinkhorn, balanced/unbalanced.
- Pair selection is set-level, not local: "we select the most matching caption pairs from the dataset of each image v to form an augmented caption set" (L263-265). Criterion for "most matching" is not defined in text beyond "most matching"; Algorithm 1 builds the caption set as "t = {t1, ..., tM} ⊂ D" (App C, L1118-1119).
- Patch tokens: mentioned only as background on ViT (L392-399), not used by the method.

### 3. Target-image entities, nouns, scene graph, caption parsing, region relations
- Not found in text. Keywords: entity (only in reference "Flickr30k entities", L556), noun, scene graph, relation (only in the general sense "semantic relationships", none in method). No parsing of target captions.

### 4. Orthogonal/residual/subspace decomposition; gradient projection/conflict/normalisation
- Not found in text: orthogonal, residual (only reference), subspace, conflict, projection (except PGD), normalisation of gradients.
- Repulsion term (not a projection): "SGA iteratively pushes supplemental information away between two modalities with another modality as supervision to disrupt the interactions" (L57-60). Implemented by negated cosine: `-f_T(t_i)·f_I(v)` in Eq. (1)-(3) (L236-256).
- "the resultant adversarial examples can perceive the gradients originated from multiple guidance" (L227-228).

### 5. Source/target multi-view augmentation; gradient averaging
- Image multi-view: scale set S = {0.50, 0.75, 1.00, 1.25, 1.50} with bicubic resize (Sec 5.1, L321-323) plus Gaussian noise: Algorithm 1 "vi = resize(v, si) + 0.05 · N(0,1)" (App C, L1131-1135, symbols as extracted).
- Caption multi-view: caption set of size about five (Sec 5.1, L325-326; Table 17 for M).
- Aggregation: Eq. (2) is a sum over the scaled image set and over the caption set (L243-246; Alg. 1 steps L1141-1147). Gradient averaging is not described explicitly; text uses "the scale-invariant property of deep learning models [23]" (L251-253) as motivation.
- Multi-scale set augmentation per Eq. (2) is set-level alignment-preserving augmentation (Sec 4.3, L249-261).

### 6. Feasible set / projection, optimizer, step, epsilon, iterations
- Optimizer: PGD for image: "we employ PGD [25] with perturbation bound v = 2/255, step size = 0.5/255, and iteration steps T = 10" (Sec 5.1, L317-319). The eps symbol is dropped in extraction; the value 2/255 is as printed.
- Text: "BERT-Attack [20] with perturbation bound t = 1 and length of word list W = 10" (L320-321).
- Algorithm 1 uses K iterations (App C, L1112, L1141) with no numeric default stated in the text.
- Iterative strategy: text-image-text (t-i-t) pipeline; reversing does not change much (App B.4, L996-1001).

### 7. Surrogate list, victim models, judge, dataset size, metrics
- Surrogates / victims: ALBEF, TCL, CLIP-ViT (ViT-B/16), CLIP-CNN (ResNet-101) (Sec 5.1, L304-315). Each is used as source and target in Table 2/3.
- Cross-task: image captioning (source ALBEF, target BLIP, MS-COCO, Table 4, L400-405); visual grounding (source and target ALBEF, RefCOCO+, Table 5, L422-427).
- Datasets: Flickr30K has "31,783 images, each with five corresponding captions"; MS-COCO "123,287 images"; Karpathy split (L279-283). Number of attacked test images: not stated in text.
- Judge: none (no LLM or human judge).
- Metric: ASR of R@1: "ASR evaluates the percentage of attacks that only produce successful adversarial examples" (L330-331).

### 8. Ablation tables
- Table 2 (L288-297, Flickr30K, source ALBEF): integrating transfer-based image attacks. Example values: SGA TCL TR R@1 45.42, IR R@1 55.25; Co-Attack TCL TR R@1 15.21, IR 29.49; SGA ALBEF white-box 97.24/97.28; Co-Attack+MI TCL TR 25.40 / IR 38.69 (row printed "Co-Attack + MI 64.86 75.26 25.40 38.69 24.91 37.11 26.31 38.97"; text L315-317 confirms "only maintaining 25.40% ASR in transferability (ALBEF to TCL)").
- Table 3 (L344-385): source x target grid; SGA rows e.g. "ALBEF ... SGA 97.24±0.22 97.28±0.15" and "TCL SGA 48.91±0.74 98.37±0.08 98.81±0.07" (rows partly garbled; mapping of ± values per cell is partly ambiguous).
- Table 4 (L400-405, MS-COCO, image captioning): Baseline BLEU-4 39.7, CIDEr 133.3; Co-Attack BLEU-4 37.4, CIDEr 116.0; SGA row partly garbled; text: "our SGA improves the BLEU score by up to 2.6% and the CIDEr score by up to 9.5%" (L463-465).
- Fig. 5 (L444-461): number of scales and number of captions; numbers in figure only. Text: "peaking when the scale range is set to [0.50, 1.50] with a step of 0.25" (L450-453).
- App B.4 Table 15 (iterative strategy, L1458-1466): printed rows "t-i-t / i-t-i: 45.42 24.93 16.48 55.25 36.01 27.25", "t-i-t-i-t: 45.84 26.43 18.24 56.45 36.39 27.60", one unlabeled: "48.37 26.63 19.44 57.19 38.08 28.72". Row labels are garbled.
- App B.4 Table 16 (image scale set, L1468-1477): "[0.50,0.75,1.00,1.25,1.50]: 44.57 22.70 14.63 / 54.55 34.36 26.22"; "[0.25,...,1.75]: 45.94 24.82 16.13 / 55.21 35.99 27.15"; "[0.75,1.00,1.25]: 34.04 13.17 8.62 / 44.12 25.95 19.25". Metrics are I2T R@1/5/10 and T2I R@1/5/10.
- App B.4 Table 17 (caption set size, L1479-1489): M=2: 40.04 18.99 12.53 / 51.14 30.93 23.17; M=3: 45.52 22.51 15.13 / 54.69 33.45 25.28; M=4: 45.84 23.82 15.43 / 54.67 34.69 26.58; M=5: 46.05 25.03 16.23 / 55.16 35.66 27.13 (the M=5 row is printed; an unlabeled row 45.94 24.82 16.13 / 55.21 35.99 27.15 also appears).
- Table 14 (L1456-1457): unimodal-input variants (image only, text only, both).

### 9. Headline result and stated limitations
- Headline (abstract, L35-38): "On image-text retrieval, SGA significantly enhances the attack success rate for transfer attacks from ALBEF to TCL by a large margin (at least 9.78% and up to 30.21%), compared to the state-of-the-art."
- Cross-task: image captioning "up to 2.6%" BLEU and "up to 9.5%" CIDEr (L463-465).
- Stated limitations: no limitations section found in text. Keywords: limitation (L194, L197, L250, L252 refer to prior-method limitations, not to SGA's own). Conclusion (L474-484) has no limitation statement.

### 10. Statistics
- CIs: not found in text (keywords: confidence, interval, bootstrap).
- Seeds / number of runs: not found in text (keywords: seed, repeat, runs). Table 3, 12, 13 show "±" values (e.g., "97.24±0.22", L355) but the text does not state what they are or how many runs were used.
- Human evaluation: none.

---

## Paper C. AdvDiffVLM (Guo et al., 2024)

### 1. Alignment target
- Problem (Sec III.B, Eq. (1), L155-157): `max CS(g(f(x_adv; c_in)), g(c_tar))` subject to `D(x, x_adv) <= eps` (text-target through the victim output, gray/black box).
- Image-image variant used for the method (Eq. (2), L172): `max CS(phi(x_adv), phi(x_tar))`, where x_tar is an image generated by Stable Diffusion from c_tar (L174-178).
- Score-matching target (Eq. (5), L305-307): the score is `log p_f(c_tar | x_t)`, approximated by a surrogate CLIP cosine between the denoised latent and the target image (Eq. (6)-(7), L272-293). Text: "we use the CLIP model as the surrogate model to estimate the gradient" (L263).
- Fusion of image and text: not found in text.
- Multi-encoder: four CLIP visual encoders (ResNet-50, ResNet-101, ViT-B/16, ViT-B/32) as surrogate set; weighted sum in Eq. (7) with weights from Eq. (8) (L287-298, L307-310). Text: "We find that gradient estimation using only a single surrogate model is inaccurate" (L285-287).

### 2. Local/patch alignment and pair selection
- Not found in text: OT, Sinkhorn, k-means, balanced/unbalanced, pair matching between patches.
- Spatial mask (GCMG, Sec IV.C, L376-394): GradCAM on the image "with respect to ground-truth label y" (L387-388); CAM clipped to [0.3, 0.7] and normalized to a probability matrix P (L390-391); "sample according to the P to obtain the coordinate (x, y), and then set the k x k area around (x, y) to be 1" (L392-394). This is a random spatial mask, not an alignment.

### 3. Target-image entities, nouns, scene graph, caption parsing, region relations
- Not found in text. Keywords: entity, noun, scene graph, relation, parsing: no use. The target is the whole caption c_tar (MS-COCO) plus an SD image (L447-450).
- Note: the mask uses the ground-truth class label y of the classification image (L387-388), which is not a target-image entity.

### 4. Orthogonal/residual/subspace decomposition; gradient projection/conflict/normalisation
- Not found in text: orthogonal, residual decomposition, subspace, gradient projection, conflict.
- Adaptive ensemble weights (Eq. (8), L305-318): `w_i(t) = N_m * exp(L_j(t+1)/L_j(t+2)) / sum_j ...` (softmax-style normalisation of surrogate loss ratios with temperature; symbol tau dropped). Text: "we reduce the weight of surrogate models with fast-changing losses to ensure that gradient estimations of different surrogate models are updated simultaneously" (L314-319).
- Gradient clipping: "we set the perturbation threshold ε, and then clip the adversarial gradient to ensure the naturalness" (L359-361; Alg. 1 step 10, L361).
- Mask-based latent mixing (Eq. (9), L400-402): `x^t = m ⊙ x_t + (1 - m) ⊙ x~_t`.

### 5. Source/target multi-view augmentation; gradient averaging
- Input augmentation: not found in text. Keywords: augment, view, transform: none for this method (SSA/SIA appear only as baselines, L203-205, L219-220).
- Ensemble gradient: Algorithm 1 step 9 `g = grad(x^t) (sum_i w_i * CS_i(...))` (L349-356): a weighted average of surrogate gradients with weights summing to one through the normalisation in Eq. (8).
- Outer iteration: "iterate N times to embed more target semantics into it" (L409-410), N=10.

### 6. Feasible set / projection, optimizer, step, epsilon, iterations
- Method is unrestricted: no l_p ball projection in Algorithm 1. Eq. (1) states `D(x, x_adv) <= eps` for the formulation (L157), but the method's constraint is through gradient clipping (Alg. 1 step 10) and the GCMG mask.
- Diffusion sampling: "We adapt LDM [4] with DDIM sampler [56] (using T = 200 diffusion steps)" (L429-430). Algorithm 1 has inner loop t = T..1 and outer N iterations (L335-370).
- Hyperparameters (L434-436): "s = 35, [symbol] = 0.0025, t = 0.2, k = 8, [symbol] = 2 and N = 10" (symbol names dropped in extraction; the 0.0025 threshold is attached to a symbol Algorithm 1 uses for gradient clipping, but the symbol mapping is inferred, not stated).
- Baselines: l_inf eps = 16/255, NI = 300 iterations, MI-FGSM mu = 1 (L209-215).
- Iterations for AdvDiffVLM: "Our method converges to a flat trend when NI = 200 (N = 10), whereas other methods achieve convergence at NI = 300" (L571-573).
- Hardware: "Tesla A100 GPU with 40GB memory" (L435-436).

### 7. Surrogate list, victim models, judge, dataset size, metrics
- Surrogates: CLIP ResNet-50, ResNet-101, ViT-B/16, ViT-B/32 (L429-432). Victims (Table I, L425-431): UniDiffuser (gray box, uses ViT-B/32), BLIP-2 (OPT-2.7b), MiniGPT-4 (Vicuna 7B), LLaVA (Vicuna, llava-v1.5-7b), Img2LLM (img2prompt vqa base).
- Commercial victims (Table III, L512-519): GPT-4V, Gemini, Copilot, ERNIE Bot.
- Dataset: "NeurIPS'17 adversarial competition dataset" for clean images (L444-446). "we select 1,000 text descriptions from the captions of the MS-COCO dataset as our adversarial target texts and then use Stable Diffusion to generate 1,000 adversarial targeted images" (L447-450). Commercial: "100 images ... and 100 text descriptions" (L515-517).
- Judge: no LLM or human judge. ASR rule: "an attack is deemed successful solely if the image description includes the target semantic main object" (L419-421). Who applies the rule (human or automatic) is not stated in text.
- Metrics: CLIP_tar (ViT-B/32 text encoder, L416-418); ASR; SSIM, FID, LPIPS, BRISQUE (L421-424).

### 8. Ablation tables
- Table IV (single surrogate ViT-B/32, L542-545): SSA-Ens Unidiffuser 0.7356 / BLIP2 0.5024 / LLaVA 0.5522 / Img2LLM 0.5363; SIA-Ens 0.7473 / 0.5330 / 0.5923 / 0.5393; AdvDiffuser_adaptive 0.6930 / 0.5011 / 0.5238 / 0.5297; AdvDiffVLM 0.6982 / 0.5279 / 0.5793 / 0.5402 (CLIP_tar).
- Table VIII (GCMG on/off, L712-713): w/o mask SSIM 0.7129, LPIPS 0.2687, FID 111.9, BRISQUE 16.92; Ours SSIM 0.7188, LPIPS 0.2358, FID 96.1, BRISQUE 16.80.
- Text on GCMG trade-off: "the use of the GCMG module results in a slight decrease in the transferability and robustness" (L717-719).
- Fig. 11 (AEGE single vs ens vs adaptive; w/o mask): numbers in figure only. Not found in text as numbers. Text: "the performance of the adaptive ensemble method is enhanced compared to the basic ensemble method" (L740-742).
- Fig. 12 (CAM range [0,1], [0,0.3], [0.7,1], [0.2,0.8], [0.3,0.7], [0.4,0.6]): numbers in figure. Chosen [0.3, 0.7] (L743-744). CAM method comparison: "variations in CLIP and LPIPS values within 0.001" (L769-771).
- Fig. 13 (inner-loop s, t, k, eps): figure only; text: "Increasing values for parameters s, t, and [eps] enhance transferability but diminish the visual quality" (L757-761).
- Fig. 14 (N from 1 to 12): figure only; text: transferability saturates at N = 6, 6, 8, 10 for BLIP2, MiniGPT-4, Img2LLM, LLaVA (L777-779).
- Table V (defenses, CLIP_tar with reduction; L591-615) and Table VI (DiffPure, L623-644) are also ablation-like. Table VI AdvDiffVLM ASR: Unidiffuser 22.4%, BLIP2 10.2%, MiniGPT-4 12.6%, LLaVA 18.0%, Img2LLM 10.5%; SIA-CWA ASR 5.8% / 2.6% / 2.2% / 4.0% / 1.5%.

### 9. Headline result and stated limitations
- Headline (abstract, L33-35): "generates adversarial examples 5x to 10x faster than state-of-the-art (SOTA) transfer-based adversarial attacks while maintaining higher quality adversarial examples."
- Table II AdvDiffVLM CLIP_tar / ASR (L507): Unidiffuser 0.7502 / 100.0%; BLIP2 0.6435 / 66.7%; MiniGPT-4 0.6145 / 58.6%; LLaVA 0.7206 / 91.2%; Img2LLM 0.6521 / 43.8%.
- Commercial: "Our method outperforms SIA-CWA in terms of attack success rate" (L517-519). Table III extraction is partly garbled (GPT-4V cell for AdvDiffVLM not legible; SIA-CWA 37% / 12% / 25% / 58%).
- DiffPure: "We can break the SOTA defense method Diffpure with an attack success rate of more than 10% in a completely black-box scenario" (L682-684).
- Stated limitations: no limitations section found in text. Keywords: limitation appears only about prior methods (L128, L220-226). The impact statement (L800-808) discusses misuse risk, not method limits.

### 10. Statistics
- Repetition: "we repeat each experiment three times and report the standard deviation" (L462-464). Table II has "±" values (e.g., "0.7502±0.0072", L507).
- CIs: not found in text.
- Seeds: not found in text.
- Human evaluation: none.
- Time column of Table II: not reliably mapped to rows in extraction; text claims 5x-10x speedup (L458-461).

---

## Paper D. Chain of Attack (CoA; Xie et al., CVPR 2024)

### 1. Alignment target
- Modality-aware embedding (MAE), Eq. (5) and Eq. (6) (Sec 3.2, L253-266): `F = lambda * E_v(I) + (1 - lambda) * E_t(T)` for the clean pair and `F_ref` for the target pair; for the adversarial example, `F_adv = lambda * E_v(I_adv) + (1 - lambda) * E_t(T_adv)` (L256). Lambda is "a modality-balancing hyperparameter" (L265).
- Image-only and text-only target: "Previous transfer-based attacking strategies only use the uni-modality target to guide the learning of image perturbation" (L267-269).
- Fusion: yes (MAE, above). The fused embedding is a weighted sum, not a learned fusion module.
- Multi-encoder: single surrogate CLIP ViT-B/16 vision and text encoders (L478-479); ClipCap as the image-to-text model (L479-480).

### 2. Local/patch alignment and pair selection
- Not found in text: crop, patch, k-means, OT, Sinkhorn, balanced/unbalanced.
- Global alignment only: Targeted Contrastive Matching (TCM) on fused embeddings (Eq. (7), L335-352).

### 3. Target-image entities, nouns, scene graph, caption parsing, region relations
- Yes (target-side caption parsing): "We query an LLM (e.g., GPT-4) with the prompt 'Extract the keywords/information from the following sentence (save verbs and objects): {text}.'" (L245-247). Example: "The little girl is taking tennis lesson to learn how to play." becomes "A little girl taking tennis lesson." (L247-249). "the generation of clean text, target image, and refined target text can be done during the data pre-processing" (L249-251).
- Motivation: "the sampled target reference contains some abundant information that is not directly associated with the visual content in the corresponding image" (L203-205).
- Ambiguity: Eq. (4) writes `I_ref = M_T2I(T_ref)` (L194-198); the text does not say whether the refined text or the original caption is used for the SD target image.
- Not found in text: scene graph, region relations, noun phrase grounding.
- Related-work mention of entities (ViECap, L109-111) is not this method.

### 4. Orthogonal/residual/subspace decomposition; gradient projection/conflict/normalisation
- Not found in text: orthogonal, residual decomposition, subspace, gradient conflict, gradient projection.
- Margin-based contrastive loss on fused embeddings (Eq. (7), L343-352): "TCM maximizes the similarity between the current adversarial example and the target reference example, while minimizing the similarity between the current adversarial example and the original clean example across both vision and text modalities" (L338-342). Hyperparameter symbols (alpha, gamma) are partly dropped in extraction.
- No normalisation or projection described beyond the l_inf ball.

### 5. Source/target multi-view augmentation; gradient averaging
- Not found in text: augment, multi-view, scale, crop, gradient averaging.
- Chain of attack: iterative regeneration of the adversarial caption each step (L259-262, L263-266). "a new caption that describes the current adversarial image is generated, hence the modality-aware embedding is updated" (L260-262). Iteration count: not found in text.

### 6. Feasible set / projection, optimizer, step, epsilon, iterations
- Init: "initialize the image perturbation delta_0 such that delta_0 ~ Uniform(-eps, eps)" (L247-248; symbols dropped).
- Feasible set: box constraint `||I - I_adv||_inf <= eps` (Eq. (2), L170-172).
- Optimizer: "projected gradient descent [33] is adopted" with Eq. (8) `delta_{t+1} = Proj_{||delta||<=eps}(delta_t + alpha * grad L(delta_t))` (L354-361; alpha and sign partly dropped).
- Experimental setting: "we set the perturbation budget eps = 8 unless otherwise specified" (L481-482). "The objective is optimized using 100-step PGD [33] with [symbol] = 1" (L484-485; step-size symbol dropped, value 1 as printed). Other hyperparameters "selected by grid search" (L485-486).
- Budget table (Table 3, L530-541): eps 8/255, 16/255, 32/255.

### 7. Surrogate list, victim models, judge, dataset size, metrics
- Surrogate: CLIP ViT-B/16 vision and text encoders (L478-479).
- Victims (L494-496): ViECap, SmallCap, UniDiffuser, LLaVA-1.5 7B and 13B. "All parameters of the victim VLMs are frozen, and the victim VLMs are invoked only once for response generation" (L496-498).
- Judge: GPT-4 as an LLM judge with a 0 / 0.5 / 1 rubric (Eq. (9), L432-440; prompt in Fig. 4, L271-281). "we query an LLM (e.g., GPT-4) to serve as the human judge" (L357-359). Judge model is named only as "e.g., GPT-4"; text does not confirm which model produced the reported numbers.
- Dataset: ImageNet-1K validation images as clean images (L446-447); one target text per image sampled from MS-COCO following Zhao et al. (L447-449). Dataset size (N): not stated in main text.
- Metrics: CLIP score with five CLIP text encoders plus ensemble (L503-507); LLM-based ASR: "Target" (score 1 only) and "Fool" (score 0.5 or 1) columns (Table 1 header, L364-366; L432-445).
- Appendix: cited for further details (L475, L499-500) but not present in the txt file.

### 8. Ablation tables
- Table 2 (Unidiffuser, L452-461), components: Baseline (MF-ii), +MAE, +MAE+CoA (w/o TCM), +MAE+CoA (w/ TCM). The extraction is column-garbled; the printed ensemble CLIP values are, in row order, "40.2" (+MAE), "70.0" (w/o TCM), "71.3" (w/ TCM) with ASR "Target/Fool" 94.2 / 98.9 for the final row (L457-464). Row labels in this table are partly garbled; the component ordering is the paper's.
- Text: "all the proposed components improve the attack performance" (L497-498).
- Table 3 (budget, ensemble CLIP, L530-541): rows printed as SmallCap 82.3 / 82.4 / 82.5; UniDiffuser 67.2 / 67.4 / 68.0; LLaVA-7B 75.2 / 75.4 / 75.7; LLaVA-13B 48.7 / 48.7 / 49.3; one unlabeled row 45.8 / 45.8 / 46.0 (the ViECap row label has no printed numbers; row mapping is not certain).
- Fig. 5(b) (L525-528): effect of eps on Unidiffuser captions; qualitative.

### 9. Headline result and stated limitations
- Headline (L479-483): "CoA respectively gets 98.4% and 94.2% targeted ASR on ViECap [19] and Unidiffuser [4], while the second-best results are 76.6% and 90.0%, respectively."
- CLIP score gains (L508-510): "CoA respectively gains 6.9%, 2.1%, 7.4%, 7.5%, and 1.1% relative performance boosts over the second-best results" (five values, text says "each victim model" but the five values correspond to the five CLIP text encoders by position).
- Efficiency (Fig. 1, L545-556): "our method can achieve superior performance and is comparable to or even outperforms query-based strategy in some cases with much lower computational cost."
- Stated limitations: no limitations section found in text. Conclusion (L545-557) has no limitation statement. Keywords searched: limitation, limit, future, fail: only general future-work phrasing (L77, L556-557).

### 10. Statistics
- CIs: not found in text.
- Seeds / repeated runs: not found in text.
- Error bars: not found in tables (single values printed).
- Human evaluation: none performed by the authors. LLM judge replaces human judgement (L357-359). No agreement check between LLM judge and humans reported in text.

---

## Cross-paper observations relevant to the pipeline (for research use)

- Only AdvDiffVLM uses an explicit weighted multi-encoder surrogate ensemble (Eq. (7)-(8)). SGA trains against one source model at a time (ALBEF, TCL, CLIP-ViT, CLIP-CNN evaluated separately). CoA uses a single CLIP ViT-B/16 surrogate. AttackVLM evaluates with five CLIP text encoders but attacks individual surrogates per experiment.
- No paper in this set uses patch/region-level matching, OT/Sinkhorn, entity/scene-graph target parsing, orthogonal/subspace decomposition, or gradient-conflict projection. CoA is the only one that parses target-side text (GPT-4 keyword extraction, L245-247).
- AttackVLM and CoA use a single fixed surrogate pair; neither provides CIs or seeds. AdvDiffVLM and SGA report "±" or "repeat three times" statements without a stated seed policy.
- Judges differ: AttackVLM uses CLIP score only; CoA uses GPT-4 LLM judge with a 0/0.5/1 rubric; AdvDiffVLM uses a keyword/main-object rule with the rater not named; SGA uses retrieval R@1.

### D2 block

# D2: Transfer-attack paper audit (AnyAttack, C-PGC / "One Perturbation is Enough", X-Transfer)

Sources: plain-text extractions in `C:/Users/Mario/AppData/Local/Temp/claude/s/142336773608/scratchpad/txt/`
- A = `_2025-CVPR__AnyAttack.txt` (AnyAttack, CVPR 2025, arXiv:2410.05346v3)
- B = `_2025-ICCV__One_Perturbation_is_Enough.txt` (C-PGC, ICCV 2025, arXiv:2406.05491v4)
- C = `_2025-ICML__X-Transfer_Attacks.txt` (X-Transfer, ICML 2025, arXiv:2505.05528v3)

Citation format: PDF section/equation/table number, then `txt L###` (line in the .txt file).

Caveats from the extraction:
- Several symbols are dropped by pdftotext (δ, ≠, ≤, λ, α, and exponents such as "2-4" or "0.52"). Where a quote depends on a dropped symbol, the text says so.
- Table column/row labels are misaligned in several tables (noted per item). Numbers for those tables are cited only where the body text states them.
- Keyword grep (all three files): entity, entities, noun, scene graph, relation(ship), orthogonal, residual, projection, subspace, conflict, Sinkhorn, optimal transport, mass, k-means, cluster, crop, patch, local, region, grad, normali[sz]ation, momentum, augment, shuffle, seed, confidence interval, CI, std, ±, human, user study, limitation, Gaussian.

---

## Paper A. AnyAttack: Towards Large-scale Self-supervised Adversarial Attacks on VLMs (CVPR 2025)

### 1. Alignment target
- Self-supervised: the target is the clean image's own frozen CLIP ViT-B/32 image embedding. No text, no captions. Sec 3.2, L167-168: "the adversarial noise δ is designed to align with the original image x within the surrogate model's embedding space".
- Sec 3.1, L101-103 (threat model): "transfer-based black-box attacks ... fully accessible pre-trained surrogate model fs".
- Sec 3.2, L184 (δ symbol dropped in extraction; intended form E(x_r + δ) = E(x)): "E(xr + ) = E(x)".
- L90-92 (related work): "our method distinguishes itself by being self-supervised and independent of any text-based guidance."
- Table 1 caption, L141-143: "The existing strategies rely on explicit target supervision, whereas our AnyAttack is unsupervised."
- Pre-training loss L_Pre (Eq. 2, L209): positives are the i-th adversarial/original pair; the temperature-scaled cosine InfoNCE uses image-image pairs only (L199-201).
- Fine-tuning losses: L_Bi (Eq. 4, L190-198), bidirectional image-image contrastive between z_adv and z; L_Cos (L200-205), "It requires z_i(adv) to match z_i, so we employ cosine similarity".
- Fusion of image+text: not found. Multi-encoder: only as ensemble surrogate (L178-180): "we incorporate auxiliary models alongside the encoder E, forming an ensemble surrogate." Aux = ViT-B/16 (ImageNet-1K from scratch) and ViT-L/14 EVA (L364-366).

### 2. Local/patch alignment and pair selection
- Not found. Alignment is between global normalized embeddings: L172-175, "we extract their embeddings using a frozen image encoder E ... normalized embeddings z".
- Pair selection (Eq. 2 and K-augmentation): positives = i-th adversarial/original pair; negatives = all other j in the mini-batch (L199-205).
- K-augmentation, Sec 3.2, L186-193: "duplicates both adversarial noises δ and the original images x K times, forming K mini-batches. For each mini-batch, the order of the adversarial noises remains consistent, while the order of the original images is shuffled within the mini-batch."
- Keywords not found: crop (only related-work input-augmentation citation "cropping [24]" at L106), k-means, OT, Sinkhorn, mass, balanced/unbalanced.

### 3. Target-image entities, nouns, scene graph, caption parsing, region relations
- Not found: entity, noun, scene graph, caption parsing, region relation.
- The only "relationship" in the text is in the commercial-VLM evaluation prompt (L389-391): "Evaluate the relationship between the given image and text" (an evaluation prompt, not a method component).

### 4. Orthogonal/residual/subspace decomposition; gradient projection/conflict/normalisation
- Not found: orthogonal, residual, subspace, projection, conflict, gradient projection.
- Only gradient mention: L206, "gradients accumulated to update F" (accumulation over the pair terms of L_Pre; no conflict handling described).
- Normalisation: embeddings are 2-normalized (L214, "where z_i and z_i(adv) are the 2-normalized embeddings").
- Temperature schedule, Eq. 3 (L227-231): τ(t) decays from τ0 to τ_final over T steps. The formula is garbled in extraction (L229-231); values: τ0 = 1, τ_final = 0.07, T = 10,000 (L368-369). Purpose stated at L217-219: "enabling the model to dynamically adjust the hardness of negative samples during training."

### 5. Source/target multi-view augmentation and gradient averaging
- Multi-view: only the K-augmentation above (K = 5, L367: "The factor K was set to 5"). No resize/crop/flip/noise view augmentation found.
- Gradient averaging: not found. Ensemble combination (loss averaging vs gradient averaging vs embedding averaging) with auxiliary models is not specified (L178-180 gives no rule).

### 6. Feasible set / pixel projection, optimizer, step, epsilon, iterations
- ε: L∞ bound, L352-356: "perturbations constrained by the ℓ∞ norm ... set to 16/255".
- Projection mechanism for the decoder output: not found (no clipping/projection step described).
- Generator: decoder F maps normalized embedding z to δ = F(z) (L177-179); attack is a single decoder forward pass. No per-image optimization loop described (inference: from the efficiency paragraph L458-463, which compares generation of 1,000 adversarial images).
- Pre-training (L356-360): "pre-trained the decoder for 520,000 steps on the LAION-400M dataset, using a batch size of 600 per GPU on three NVIDIA A100 80GB GPUs. The optimizer used was AdamW, with an initial learning rate of 1e-4, which was adjusted using cosine annealing."
- Fine-tuning (L362-363): "fine-tuned the decoder for 20 epochs using the same optimizer, initial learning rate, and cosine annealing schedule."
- Image-level attack step count at test time: not applicable (feed-forward).

### 7. Surrogates, victims, judge, dataset size, metrics
- Surrogate (training): frozen CLIP ViT-B/32 image encoder (L172-173) plus aux ViT-B/16 and ViT-L/14 EVA (L364-366).
- Pre-training data: LAION-400M (L59-61, L356-357). Downstream: MSCOCO, Flickr30K, SNLI-VE (L284-286).
- Downstream size: "For each task, we selected the top 1,000 images" (L289-290). Random clean images: top 1,000 ImageNet-1K validation images (L290-293). Commercial test: 100 MSCOCO images (L385-386).
- Victims (open): CLIP, BLIP, BLIP2, InstructBLIP, MiniGPT-4 (L76-78; L286-287). Retrieval table covers CLIP ViT-B/16, ViT-B/32, ViT-L/14 (Table 2, L237-248).
- Victims (commercial): Google Gemini 1.5 Flash and OpenAI GPT-4o mini via API (L388-390). Claude Sonnet and Microsoft Copilot: qualitative only, via web interfaces (L400-404; Fig. 3, L332-345).
- Judge: no separate judge model. For commercial VLMs the prompt asks the VLM to choose among "A) The text is highly relevant to the image. B) The text is partially relevant ... C) The text is not relevant" (L390-394). Tab. 5 reports the share of "highly and partially relevant" answers (L394-395). Who produces that label is only implied by the prompt; not stated further.
- Metrics: ASR (L347-354): retrieval recall between adversarial images and ground-truth text; classification accuracy of adversarial image/description pairs; captioning SPICE, BLEU-1/4, METEOR, ROUGE-L, CIDEr (Table 4, L296-298).

### 8. Ablation tables
- Ablation (Sec 4.6, L411-456) is a figure only (Fig. 4, L436-440). No numeric ablation table; the text gives directional claims:
  - "Fine-tuning a pre-trained model achieves the highest performance, while training from scratch yields significantly worse results" (L447-450).
  - "The inclusion of auxiliary models consistently improves performance" (L450-452).
  - "The bidirectional contrastive loss (LBi) consistently outperforms the cosine similarity loss (LCos)" (L453-455).
- Aux gain stated in text (L389-392): "+6.455%, 13.75%, and 15.875% on ViT-B/16, ViT-B/32, and ViT-L/14" for AnyAttack w/ Aux vs AnyAttack.
- Table 2 column alignment is unreliable in extraction (L237-275); cite text, not cells.
- Efficiency (Fig. 5, L458-463): 1,000 adversarial images, batch 250, one A100; values not in text.

### 9. Headline result and stated limitations
- Headline retrieval (L380-384): AnyAttack-Bi w/ Aux "surpassing the best-performing baseline by 15.02%, 18.44%, and 18.54% on ViT-B/16, ViT-B/32, and ViT-L/14, respectively."
- Multimodal classification SNLI-VE (L405-407): AnyAttack-Cos w/ Aux "surpassing the strongest baseline, SASD-WS-MSE, by 20.0%" (Table 3: 44.8 vs 24.8, L286-287 and L302-303).
- Commercial (Table 5, L358-367): ASR on Gemini / GPT: AnyAttack-Cos w/ Aux 31 / 38; best baseline SASD-WS-Cos 5 / 28; AttackVLM 0-2.
- Captioning MiniGPT-4 (Table 4, L301-304): AnyAttack-Cos w/ Aux CIDEr 20.3 vs SU-Cos 5.3.
- Limitations: no limitations section found (keyword "limitation" appears only in intro, L21 and L55, and L449). Closest stated future work, L465-467: "Future work should focus on developing resilient VLMs and exploring potential mitigation strategies against such targeted attacks."

### 10. Statistics
- CIs: not found. Seeds: not found. Repeated runs: not found. Human evaluation: not found (commercial evaluation uses VLM answers, L389-395).
- Point values only in Tables 2-5.

---

## Paper B. One Perturbation is Enough: Universal Adversarial Perturbations against VLP Models (C-PGC, ICCV 2025)

### 1. Alignment target
- Generator conditioned on the text: "v = G_w(z_v; f_T(t))" (Sec 3.3, L213-214). Cross-attention: Q = h_t W_q, K = e_t W_k, V = e_t W_v, Eq. 2 (L223-226), with e_t = f_T(t) (L220-222: "The obtained textual embeddings e_t encoded by f_T(·) are then incorporated into our generator").
- Unimodal loss L_Dis (Eq. 4, L236-238): "L_Dis = − Σ ||f_I(v_i^adv) − f_I(v_j)||²" (negative squared Euclidean distance between adversarial and clean image embeddings).
- Multimodal loss L_CL (Eq. 3, L266-283): InfoNCE-style with s(v,t) = exp(sim(f_I(v), f_T(t))/τ), "sim(·,·) represents the cosine similarity" (L283-284).
- Fusion: the target is both image and text embeddings in two separate losses (combined as L_CL + λ L_Dis, Eq. 5, L251-257). Multi-encoder: no; a single surrogate VLP model (Algorithm 1, L653-660: "f_I, f_T: image encoder and text encoder of the surrogate VLP model").
- Limitation stated by authors (Sec G, L921-924): "it does not consider interactions between v and t during the optimization."

### 2. Local/patch alignment and pair selection
- Not found: local, patch, region-level alignment (keyword "local" appears only in the visual-grounding definition, L134-135, and reference titles).
- Pair selection: negatives t_neg = originally matched texts (L247-249: "leverage the originally matched texts as negative samples"). Positives t_pos = text set with largest feature distance from the image: L258-261: "we randomly sample a batch of text sets from D_s and select the text set with the largest feature distances from the current image v as positive samples" (farthest selection; in Algorithm 1 L668-670).
- Text attack: word selection by masked-word distance (L302-310): "for each word w_i within a given sentence, we compute the distance between the embeddings of the original sentence and the w_i-masked version"; "choose the single word exerting the highest feature distance as the target for replacement."
- Keywords not found: k-means, optimal transport, Sinkhorn, mass, balanced/unbalanced.

### 3. Target-image entities, nouns, scene graph, caption parsing, region relations
- Not found: entity, noun, POS, NER, scene graph, caption parsing, region relation.
- "Flickr30k entities" appears only as a reference title (L558-559).
- Word-importance selection (item 2) is masked-embedding distance, not linguistic parsing.

### 4. Orthogonal/residual/subspace; gradient projection/conflict/normalisation
- Not found: orthogonal, residual, projection, gradient conflict/projection.
- "subspace" appears once, rhetorically, L878-879: "push the adversarial image out of its original subspace and relocate it to an incorrect feature area" (no subspace method).
- Balancing: λ between L_CL and L_Dis (Eq. 5, L257: "λ is the pre-defined hyperparameter to balance the contributions of L_CL and L_Dis"). Value of λ = 0.1 (L461-462, symbol dropped: "= 0.1 achieves superior performance").
- Normalisation: cosine similarity in s(v,t) (L283-284), τ = 0.1 (L695). Euclidean distance (not normalized) in L_Dis.

### 5. Source/target multi-view augmentation and gradient averaging
- Multi-view (set-level guidance, after SGA [29]): L262-264: "we utilize data augmentations that resize the clean v into diverse scales and apply random Gaussian noise to acquire a more diverse image set v̄ = {v_1, …, v_N} for set-level guidance."
- Scales and noise (L355-357): "resize the original images into five scales {0.5, 0.75, 1, 1.25, 1.5}, and apply Gaussian noise N(0, 0.5²)" (exponent rendered "0.52" in extraction).
- Adversarial set: L300-303, "process v_adv with the same augmentation operation to obtain the adversarial image set v̄_adv."
- Gradient averaging: not found. Eq. 3 and Eq. 4 use summations; the reduction across set elements is not stated.

### 6. Feasible-set/pixel projection, optimizer, step, epsilon, iterations
- ℓ∞ budget (L353-354): "limit the perturbation budgets δ_v to 12/255 and δ_t to 1."
- Projection of generator output (Algorithm 1, L664): "v = Clip_v(G_w(z_v; f_T(t))), v_adv = v + δ_v". Constraint in Eq. 5 (L255): G_w(z_v; f_T(t)) ≤ ε_v (symbol dropped in extraction).
- Text budget: single word (L157-159, L308-310).
- Optimizer: "generator is trained over 40 epochs with the Adam optimizer at a learning rate of 2-4" (L696-697). The exponent is lost in extraction (presumably 2e-4; not verifiable from text).
- Noise input: z_v is a 3×3 matrix (L689), and z_t dimension depends on hidden size (L690-692).
- Training loop (Algorithm 1, L662-675): "for i = 0 to K do ... Randomly sample an image-text pair (v, t) ∈ D_s" (one pair per iteration). K not given numerically.
- Resolution/steps per image: not applicable (generator).

### 7. Surrogates, victims, judge, dataset size, metrics
- Source models (ITR, IR/TR): ALBEF, TCL, X-VLM, CLIP-ViT, CLIP-CNN, BLIP (L332-334; Table 1 source rows, L366-392). Victims for ITR: same six (black-box transfer).
- VG (Table 2, L397-404): sources and victims ALBEF, TCL, X-VLM (L336-339).
- VE: ALBEF and TCL (L339-340, App C L656-657; Fig. 6 L672-676). Fig. 9 uses BLIP as victim (L949-951).
- IC: L359-361 says "We use ALBEF, TCL, and BLIP as source models and attack the commonly used captioning model BLIP"; Table 3 caption (L406-407) says "The surrogate is BLIP." Inconsistency between text and caption.
- Training data: 30,000 randomly sampled images and captions for Flickr30K and MSCOCO (L680-681). SNLI-VE 29,783 and RefCOCO+ 16,992 training images (L682-684).
- Test set: Karpathy split (L349-351), disjoint from generator training (L351-352). Test-set sizes not stated in extraction. BERTScore on 5,000 Flickr30K pairs (L951).
- Judge: none (automatic metrics). ASR: "the proportion of successful adversarial samples within the originally correctly predicted pairs" (L303-306); R@1 for ITR (L305-306). IC: BLEU, METEOR, ROUGE-L, CIDEr, SPICE (L417-419). Text similarity: BERTScore P/R/F1 (L905-909; Table 10).

### 8. Ablation tables
- Table 4 (L424-435): row labels are misaligned in extraction (C-PGC_Dis row carries the values that match the full-model row of Table 9). Do not attribute cell values to variants. Use text statements instead:
  - Removing L_CL: "a 27.12% ASR drop occurs in TR tasks when transferring from ALBEF to TCL" (L417-419).
  - Adding L_Dis: "Especially in white-box scenarios, L_Dis brings a 10.59% increase in the ASR of TR tasks on ALBEF" (L423-424).
  - Random positives (C-PGC_Rand): "an average improvement of 25.96% in white-box ASR and 4.95% in black-box ASR" for farthest selection (L469-471).
  - Removing cross-attention (C-PGC_CA): "a notable 9.78% average decrease across six target models" (L481-482).
- Loss alternatives, Table 9 (L865-877): rows L_Cos / L_MSE with/without L_Dis, L_CL alone. Extraction row labels are misaligned; text (L884-897) says L_CL "consistently brings significant ASR improvements."
- Budget sensitivity: Fig. 5 (L463-472): "when ε_v = 4/255, C-PGC's performance is severely compromised"; improvement slows from 12/255 to 16/255 (L471-472).
- Cross-domain (Table 6, L738-754): Flickr30K→MSCOCO and reverse; text: "the domain gap indeed has a negative effect on attack performance" (L759-760).
- Defenses (Table 8, L849-865; text L770-788, L879-887): NRP+LT "a decent choice to alleviate the threat" (L879-881); DiffPure "its ability is greatly reduced in V+L scenarios" (L881-887).
- Alignment destruction: relative distance Eq. 6 (L944-946), Table 11 (L961-980).

### 9. Headline result and stated limitations
- Headline (L312-316): "With only a single pair of perturbations, we reach a noteworthy average white-box ASR of nearly 90% on two large datasets in terms of both TR and IR tasks."
- Black-box (L329-331): "e.g., 72.51% from ALBEF to CLIPCNN for IR tasks". Black-box gain over ETU on Flickr30K: "average improvement of 17.76%" (L333-335).
- Stated limitations/future work: no interaction between v and t (L921-927); text perturbation single-word and semantic-similarity room to improve (L928-937).
- Authors' limitation of defenses: DiffPure ineffective in V+L (L881-887).

### 10. Statistics
- CIs: not found. Seeds: not found. Repeated runs: not found. Human evaluation: not found.
- Single-run point estimates throughout (Tables 1-11). Keywords "std", "±", "confidence", "seed", "human" not found in the body text.

---

## Paper C. X-Transfer Attacks: Towards Super Transferable Adversarial Attacks on CLIP (ICML 2025)

### 1. Alignment target
- Untargeted objective, Eq. 3 (L173): "arg min E(x)~D sim(f_I(x), f_I(x+δ))": aligns the adversarial embedding with the clean CLIP image embedding (image-only).
- Targeted objective, Eq. 4 (L182): "arg max E(x)~D sim(f_I(x), f_T(t_adv))" (uses a text target, TUAP; App C.7).
- Multi-encoder: Eq. 5 (L209): L = (1/k) Σ_{i=1}^{k} L(f_i, δ, x) over k selected surrogate encoders.
- Loss vs embedding averaging: L233-236: "we chose to average the loss rather than the embedding, as this approach avoids assumptions of a uniform ambient dimension in the embedding space."
- Fusion of image and text in the training loss: not found (text only used in targeted variant).

### 2. Local/patch alignment and pair selection
- Not found: local/patch alignment, crop, k-means, OT, Sinkhorn.
- Pair selection: random batch "x = sample(D) { Random sample a batch of images}" (Algorithm 1, L192).
- Encoder selection: UCB (Eq. 6, L247-249: UCB = R_i + sqrt(2 ln n / n_i)); top-k: "F_K = TopK(Û, k, S)" (Algorithm 1, L196-198). Selection is over encoders, not image/patch pairs.
- Note: "local features" at L160-161 describes ETU in related work, not X-Transfer.

### 3. Target-image entities, nouns, scene graph, caption parsing, region relations
- Not found. The interpretive semantic analysis (L494-514; L1854-1877) is post-hoc and does not use entities or parsing.

### 4. Orthogonal/residual/subspace; gradient projection/conflict; normalisation
- Not found: orthogonal, residual, subspace, gradient conflict, gradient projection (keyword "projection" appears only as the Algorithm 1 clip, below).
- Update rule (Algorithm 1, L212-214): "δ = δ − α·sign(∇L(δ))" and "δ = project(δ, −ε, ε)" (extraction renders symbols partially: "= - sign(L())", "= project(, -, )").
- Reward normalisation: moving average of per-encoder losses, "R_i = (1 − m)·R_i + m·L_i" (Algorithm 1, L203). Momentum m is an input (value not in text).
- Loss-based normalisation across encoders: not found beyond the 1/k average (item 1).

### 5. Source/target multi-view augmentation and gradient averaging
- Multi-view augmentation: not found (no transform of the surrogate or adversarial images described; "augment" appears only in reference titles and L1236 for the search space).
- Gradient averaging: not found by name. The ensemble loss is averaged over the k selected encoders (Eq. 5, L209). Since the gradient of a mean is the mean of gradients, this is equivalent to averaging per-encoder gradients (inference, not stated in text).

### 6. Feasible set / pixel projection, optimizer, step, epsilon, iterations
- ℓ∞ ball: ε = 12/255 (L310-311, App C.1 L1117-1118). Resolution 224×224 (L1120).
- Step size α = 0.5/255 (L311-312, App C.1 L1118).
- Update: sign-gradient step plus projection onto the ε-ball (Algorithm 1, L212-214). Optimizer for ℓ∞: not named (sign update, not Adam); Adam is used for ℓ2 and patch (App C.1 L1123-1124: "We use Adam ... The learning rate is set to 0.05, and no weight decay is used").
- Iterations: Algorithm 1 "for step = 1 to j" (L190), j not given numerically. App C.1 (L1124-1125): "we perform the optimisation for 1 epoch on the surrogate dataset (ImageNet). The batch size is set to 1024."
- Ensemble size k: 4 (Base), 8 (Mid), 16 (Large) (L307-309; App C.1 L1116-1117).
- Patch and ℓ2 (App B, Eq. 7-9, L1061-1092): patch Eq. 7 "x' = m ⊙ δ + (1 − m) ⊙ x", objective Eq. 8 with L1 mask penalty and TV loss; ℓ2 Eq. 9 with penalty c·||δ||₂. Patch hyperparameters: 3.0e-5, 2.0e-5, 1.0e-5 (Base/Mid/Large) and β = 70 (L1120-1121); c = 0.025, 0.02, 0.015 for ℓ2 (L1121-1122). Coefficient symbols partly dropped in extraction.

### 7. Surrogate list, victims, judge, dataset size, metrics
- Surrogate search spaces: Base (N=16: RN50/RN101 variants, ConvNext-Base variants, ViT-B, ViT-L; Table 8, L1244-1276); Mid (N=32; Table 9, L1287-1331); Large (N=64; Table 10, L1359-1488). Main text: L293-304.
- Surrogate dataset: ImageNet (L306-307); MSCOCO alternative (Table 12, L1649-1657).
- Victim CLIP encoders (9, L285-289; Table 5 L1140-1159): OpenAI RN50, RN101, ViT-B/16, ViT-B/32, ViT-L/14; ViT-B/16-SigLIP; EVA02-E/14; ViT-H/14-CLIPA; ViT-bigG/14 (MetaCLIP).
- Victim VLMs (L289-295; App C.1 L1160-1166; Table 6 L1168-1176): OpenFlamingo-3B (ViT-L/14, MPT-1B), LLaVA-7B v1.5 (Vicuna-7B), MiniGPT-4 v2 (Llama2-7B-chat, ViT-G/14 EVA-CLIP), BLIP2 (OPT-6.7B). Text (L1162-1164) names MiniGPT4-v2.
- Datasets: zero-shot C-10, C-100, Food, GTSRB, ImageNet, Cars, STL10, SUN397 (L324-325); retrieval MSCOCO and Flickr-30K (L282-283); OK-VQA, VizWiz (L283-285). Test-set sizes: not stated in main text; MSCOCO has 3,900 images for TUAP retrieval (App C.7, L1697).
- Judge: none. Metrics: non-targeted ASR = (s_clean − s_adv)/s_clean with s = task metric (accuracy, R@1, CIDEr, VQA accuracy) (L268-270); IR/TR R@1 (Table 1). Captioning CIDEr and VQA accuracy for VLMs (L392-394).
- Naming: Table 1 row "C-GPC" (L344-346) is the C-PGC baseline (typo in paper).

### 8. Ablation tables
- Table 1 (L319-357, MSCOCO retrieval and zero-shot, avg over 9 victims). Component rows:
  - X-Transfer Vanilla (N=1): Avg 48.4, TR@1 42.3, IR@1 34.5 (L354-355).
  - Base (N=16): Avg 69.2, TR@1 63.7, IR@1 58.8 (L355).
  - Mid (N=32): Avg 73.6, TR@1 70.1, IR@1 65.7 (L356).
  - Large (N=64): Avg 75.6, TR@1 71.8, IR@1 65.8 (L357).
- Table 2 (L400-422 MSCOCO row shown; CIDEr/VQA): OF-3B MSCOCO: GD-UAP 10.5, ETU 22.9, X-Transfer Vanilla 34.1, Base 39.6, Mid 47.1, Large 53.3 (L400). Other rows in same table.
- Sampling-strategy ablation (L529-534; zero-shot): random 66.9%, ε-greedy (ε = 0.5) 69.0%, UCB 69.2%. Text: "the reward metric is the primary driver behind X-Transfer's success, while the choice of sampling strategy has a comparatively smaller impact" (L537-539).
- Standard vs efficient scaling (Fig. 2a, L381-384, L474-476): "even k = 1 achieves performance comparable to the best possible result."
- Cost, Table 3 (L455-468; values as parsed): GPU-days Standard 8.0; X-Transfer k=1 0.3, k=4 2.3, k=8 2.5, k=12 7.6, k=16 8.0.
- ETU loss vs generic loss (Table 11, L1630-1639): ETU+X-Transfer Base Avg 48.2, TR@1 41.6, IR@1 32.1; X-Transfer Base Avg 69.2 (text L1598-1599: "our generic adversarial objective function is essential").
- Surrogate dataset (Table 12, L1651-1657): ImageNet Avg 69.2 vs MSCOCO Avg 65.4.
- Patch/ℓ2 (Table 13, L1668-1678): two blocks; extraction does not say which block is ℓ2 and which is patch; Avg values Base 74.0 / Mid 82.9 / Large 89.7 (first block) and 49.9 / 55.9 / 96.0 (second block).
- Adversarial-trained encoders (Table 16, L1802-1816): ℓ∞ FARE 13.4, TeCoA 6.6; ℓ2 FARE 58.3, TeCoA 27.0; patch FARE 96.2, TeCoA 95.8 (avg).

### 9. Headline result and stated limitations
- Headline (L365-369): "X-Transfer achieves state-of-the-art super transferability." Table 1: Large avg 75.6 vs best baseline Meta-UAP Ensemble avg 50.8 (L338).
- VLM (Table 2, L400): MSCOCO OF-3B, Large 53.3 vs ETU 22.9.
- Stated limitation (closest): L358-360, "X-Transfer was not explicitly designed to deceive large VLMs" (the paper frames VLM results as a result, not a limitation).
- Speculative claims (flagged by authors as hypotheses): L507-508 "We hypothesise that this phenomenon is linked to CLIP's concept-blending capability"; L1871-1877 "We speculate that building-like patterns are particularly adversarial".
- No dedicated limitations section found.

### 10. Statistics
- CIs: not found. Seeds: not found. Human evaluation: not found (qualitative examples only, Figs. 3, 9, 10).
- ± values appear in Table 15 (L1742-1751): caption "averaged across 10 different target descriptions"; the ± definition is not in the extraction except for TUAP IR rank.
- TUAP IR rank: "we repeat the retrieval process 50 times for each attack type, victim model, and target text sentence. The results are reported as the mean and standard deviation of the IR Rank" (App C.7, L1697-1699).
- Main Table 1 and Table 2: single values, no CIs.

### D3 block

# D3: Prior transfer-attack papers on VLMs, what they already do

Source: plain-text extractions in `C:/Users/Mario/AppData/Local/Temp/claude/s/142336773608/scratchpad/txt/` (pdftotext -layout). "txt N" = line number in that .txt file. "§" / "Eq." / "Alg." / "Table" = PDF numbering. Quotes are verbatim from the extraction; where the extraction garbles a symbol, the garbled form is marked, and "[verify PDF]" flags anything that needs checking against the PDF. Full files were read; the grep keyword lists are given per item.

Keyword set used for "not found" checks (Grep over each .txt, case-insensitive): entit, noun, scene graph, relation, orthogonal, residual, projection, subspace, conflict, Sinkhorn, optimal transport, mass, unbalanced, balanced, k-means/kmeans, cluster, seed, confidence interval, bootstrap, error bar, standard deviation, human, normali[sz], GPT-4o-mini, GLM, dynamic, limitation, future work, user study, participant, temperature, crop, augment, pair, reverse order.

---

## 1. MPCAttack: Multi-Paradigm Collaborative Adversarial Attack (CVPR 2026, arXiv:2603.04846)

Source file: `_2026-CVPR__MPCAttack_Multi-Paradigm_Collaborative_Adversarial_Attack_Against_Multi-Modal_Large.txt`

**(1) Alignment target.** Multi-encoder plus caption, fused per paradigm.
- Image features from three encoders, one per paradigm: cross-modal CLIP `f_cI`, multimodal-understanding InternVL3 `f_m`, visual SSL DINOv2 `f_v`. Sec. 3.2, Eq. (2), txt 157–161 and 190.
- Caption path: "we input the xt and xs into the text generator of the multi-modal understanding model fmg ... generating the target description and source description", encoded by CLIP text encoder `f_cT`. Sec. 3.2, Eq. (3), txt 205–210 and 215.
- Per-paradigm fusion of image and text: "z^c_s = λ·z^{cI}_s + (1-λ)·z^{cT}_s" (Eq. 4), txt 190–192. Text: "where λ is a weighting factor controlling the balance between visual and textual contributions" (txt 196–197).
- Concatenation of L2-normalised paradigm features (Eq. 5), txt 212–216 and 292: "each extracted feature is 2-normalized to maintain scale consistency across paradigms."
- Multi-encoder / multi-paradigm: yes (the paper's core claim).

**(2) Local / patch alignment.** Not found in text.
- Alignment is on pooled features: "MPCO performs contrastive matching on the aggregated features to achieve global-level collaborative optimization of adversarial representations" (txt 292–295).
- No patch tokens, crops-as-pairs, k-means, OT or Sinkhorn.
- Keywords not found: k-means, cluster, Sinkhorn, optimal transport, mass, unbalanced, balanced, patch-level.

**(3) Target entities, nouns, scene graph, caption parsing, region relations.** Not found in text.
- The generated caption is passed whole to the CLIP text encoder (Eq. 3). No parsing into entities or nouns.
- Keyword hits were only generic ("abstract semantic relations", txt 81; "global semantic relationships", txt 94) and the Flickr30K reference (txt 604).
- Keywords not found (as entity, noun, scene graph, relation): none applied to target-image structure.

**(4) Orthogonal / residual / subspace decomposition; gradient projection, conflict handling, normalisation between losses.**
- Decomposition / orthogonal / residual / subspace / projection / conflict: not found.
- Multi-loss balancing: there is a single loss (Eq. 6), not several. Quote: "L = -log [exp(sim(z_adv,z_t)/ω·τ)] / [exp(sim(z_adv,z_t)/τ) + exp(sim(z_adv,z_s)/τ)]" (txt 303). The extraction is garbled, and the numerator carries "ω·τ" while the denominator's positive term carries "τ" [verify PDF]. Text: "contrastive matching minimizes the distance between zadv and zt while maximizing the distance between zadv and zs" (txt 296–298).
- The abstract claims adaptivity: "MPCO adaptively balances the importance of different paradigm representations" (txt 32–34). No weighting mechanism is described beyond Eq. (5) normalisation and λ.
- Gradient handling: Algorithm 1 (supp., txt 744): "g_{n+1} = μ · g_n + ∇L / ‖∇L‖" (symbols garbled: "gn+1 = � � gn + L L"; norm type not recoverable [verify PDF]). Momentum factor μ is listed in Alg. 1 input (txt 725). This is momentum plus gradient normalisation, not conflict handling.
- Keywords not found: orthogonal, residual, projection, subspace, conflict.

**(5) Source/target multi-view augmentation; gradient averaging.**
- One augmentation only, on the source side: "3: x̂_adv = T(x_adv^n); // Perform random crop" (Alg. 1, txt 737).
- Target and source are not augmented in Alg. 1 step 4: "Get multi-paradigm aggregated features z_adv, z_s, z_t from x̂_adv^n, x_s, x_t" (txt 739–740).
- No gradient averaging over views. Averaging across paradigms is implicit in the concatenation (Eq. 5), not in gradients.
- Keywords not found: averag (gradient), multi-crop, ensemble-over-views.

**(6) Feasible set / projection, optimiser, step, ε, iterations.**
- ℓ∞ with ε = 16/255, step 1/255, 300 iterations: "The perturbation budget is set to ε = 16/255 under the ℓ∞-norm constraint, with an attack step size of 1/255 and a total of 300 optimization iterations." (Sec. 4.1, txt 446–448).
- Random initialisation: "we first randomly initialize an adversarial perturbation" (Sec. 3.2, txt 155); Alg. 1 line 1 ("random noise δ_0", txt 731).
- Update: momentum (txt 744), then "n+1 = Clip(n + α · sign(g_{n+1}), −ε, ε)" (txt 747).
- Projection is element-wise Clip only.
- Other hyperparameters (symbols dropped in extraction): "The weighting factor λ is set to 0.6, the temperature coefficient τ for L is set to 0.2, and the balance coefficient ω is set to 2" (txt 448–450).

**(7) Surrogates, victims, judge, dataset size, metrics.**
- Surrogates (Sec. 4.1 txt 442–443; supp. Table 5 txt 804–813): CLIP (main: clip-vit-base-patch16, clip-vit-base-patch32, CLIP-ViT-G-14-laion2B), InternVL3-1B (main; ablation InternVL3-2B), DINOv2-base (main; ablation DINOv3-base).
- Victims (txt 392–400): open-source Qwen2.5-VL-7B, InternVL3-8B, LLaVA-1.5-7B, GLM-4.1V-9B-Thinking; closed-source GPT-4o, GPT-5, Claude-3.5, Gemini-2.0. Supp. Figure 8 also shows Claude-4.5 / Gemini-2.5-flash responses (txt 1029–1091).
- Judge: same victim model writes captions; similarity by GPTScore-style prompt (txt 453–458). Judge LLM: "passed to an evaluation model (e.g., GPT-4o-mini)" (txt 306–307). Prompt template: supp. Fig. 7 (txt 779–802).
- Datasets: ImageNet, 1,000 images from NIPS-2017 subset (txt 395–396; supp. txt 733–735). Flickr30K, "We select 1,000 images and their corresponding captions as source–target pairs" (txt 384–385). MME, 1,187 images (supp. txt 754).
- Victim prompt: "Describe this image in one concise sentence, no longer than 20 words." (txt 435–436).
- Metrics: ASR and AvgSim (Table 1–4). Targeted success: "similarity ... exceeds threshold (0.5)" (txt 407–409). Untargeted success: "falls below threshold (0.5)" (txt 410–412).
- Pair construction: "during the generation of adversarial examples, we sequentially select source images and select target images in reverse order" (supp., txt 744–746).

**(8) Ablation tables.**
- Fig. 5 (txt 459–500; numbers not in text): component bars w/o multimodal understanding, w/o visual self-supervised, w/o cross-modal alignment, w/o MPCO. Text: "excluding the cross-modal alignment paradigm leads to the most significant degradation" (txt 519–521); "Removing MPCO also markedly weakens performance, particularly on ... GLM-4.1V-9B-Thinking" (txt 523–525); "Replacing CLIP with SigLIP2 decreases transferability" (txt 528–529).
- Fig. 6 (λ sweep, txt 471–503): "λ = 1 (image-only features) does not attain optimal performance" (txt 497–499).
- Supp. Table 9 (txt 934–966): M-Attack and FOA-Attack with and without Multi-Paradigm. Row-to-label mapping is garbled in the extraction; numbers not reliably assignable [verify PDF].
- Supp. Table 10 (txt 967–1023): τ ∈ {0.05..0.5} and ω ∈ {0.5..5} grid; partially garbled. Text: "Moderate values (e.g., τ = 0.2–0.4)" and "(e.g., ω = 2–3)" (supp. txt 862–870).

**(9) Headline result and stated limitations.**
- Abstract: "consistently outperforms state-of-the-art methods in both targeted and untargeted attacks on open-source and closed-source MLLMs" (txt 33–38).
- Open-source text claim (txt 425–429): "it achieves an ASR of 63.33% in the targeted setting ... In the untargeted scenario ... ASR to 92.10%". This does not reconcile with Table 1 extraction, where the MPCAttack targeted row reads avg 0.18 (txt 228–230, 0.1/0.2/0.1/0.3). 63.33 and 92.10 sit in untargeted/CoA cells. Treat the headline as unverified [verify PDF Table 1].
- Flickr30K (txt 439–442): "targeted ASR of 29.54%, significantly surpassing FOA-Attack (15.41%) ... untargeted setting ... 63.99%". Table 3 average targeted for MPCAttack is 1.87 (txt 320). Inconsistent [verify PDF Table 3].
- Stated limitations: "not found in text". The only "limitation" hit is about baselines (txt 838).

**(10) Statistics.**
- Compute: "All experiments are conducted on a single NVIDIA RTX 3090 GPU." (txt 451–452).
- Seeds, CIs, error bars, repeats: not found.
- Human evaluation: not found.
- Keywords not found: seed, confidence interval, error bar, standard deviation, user study, participant.

---

## 2. FOA-Attack: Feature Optimal Alignment (NeurIPS 2025, arXiv:2505.21494)

Source file: `_2025-NeurIPS__FOA-Attack.txt`

**(1) Alignment target.** Image-only, multi-encoder. No captions or text.
- Global: cosine loss on [CLS]. Eq. (2), txt 253–254: "L_coa = 1 − cos(X, Y) = 1 − ⟨X,Y⟩ / (‖X‖·‖Y‖)".
- Local: patch-token distribution aligned by OT (Eqs. 3–9).
- Total per encoder, Eq. (10), txt 345: "L = L_coa + λ · L_fin".
- Ensemble over encoders, Eq. (11), txt 356–358: "L = Σ_i W_i · L_i".
- Abstract (txt 15–31): "global feature loss based on cosine similarity" + "local clustering optimal transport loss" + "dynamic ensemble model weighting strategy".

**(2) Local / patch alignment.** Full detail below.
- Patch features: "X_loc = f_loc(x_adv) ∈ R^{m×d}, Y_loc = f_loc(x_tar)" (Eq. 3, txt 264–266).
- Pair selection by clustering: K-means with n centres on each side, Eq. (4), txt 273: "X_clu = KMeans(X_loc, n), Y_clu = KMeans(Y_loc, n)". Progressive centre counts "3 and 5" (txt 347–349): "we adopt a progressive strategy that increases the number of cluster centers if the attack fails".
- Cost: "c(X_clu^a, Y_clu^b) = 1 − ⟨X_clu^a, Y_clu^b⟩" (Eq. 5, txt 315). Cost matrix C_ab (Eq. 6, txt 321).
- Solver: "The Sinkhorn algorithm [11] is employed" (txt 317). Regularisation "ε > 0 ... (default: ε = 0.1)" (txt 332).
- Marginals: "min Σ_{a,b} C_ab π_ab, s.t. Σ_a π_ab = 1/n ; Σ_b π_ab = 1/n ; π ≥ 0" (txt 303–307). Scaling updates u_a = (1/n) Σ_b exp(−C_ab/ε) v_b^{−1}, v_b = (1/n) Σ_a exp(−C_ab/ε) u_a^{−1} (Eq. 7, txt 325–328). Plan π = diag(u) exp(−C/ε) diag(v) (Eq. 8, txt 334).
- Result: this is balanced entropic OT with uniform 1/n marginals. The word "balanced" is not used for it. Unbalanced OT: not found.
- Loss: "L_fin = Σ_{a,b} C_ab · π_ab" (Eq. 9, txt 339).
- All-to-all pairing among the n centres (cost matrix over all a, b). No pair subsampling described.
- Appendix A, Alg. 1 lines 948–953 (txt 948–953) repeats the same K-means + Sinkhorn per iteration per encoder.

**(3) Target entities, nouns, scene graph, relations.** Not found in text.
- Keywords not found: entit, noun, scene graph, relation.
- The paper does not parse captions or target-image objects.

**(4) Orthogonal / residual / subspace; gradient projection, conflict, normalisation.**
- Orthogonal, residual, subspace, projection, conflict: not found.
- Dynamic ensemble weighting is loss-level, not gradient-level.
  - Learning speed, Eq. (12), txt 389–390: "S_i(T) = L_i^T / L_i^{T−1}".
  - Weights, Eq. (13), txt 395: "W_i = W_init · t · exp(S_i(T)/T) / Σ_j exp(S_j(T)/T)".
  - "Multiplying by the number of surrogate models t scales the weights to fluctuate around 1.0" (txt 400–402). "The temperature coefficient T further adjusts the relative differences between task weights" (txt 402–403).
  - "we assign a lower weight to objectives with higher learning speeds" (txt 384–385).
- Gradient handling: Alg. 1 line 20 (App. A, txt 982): "g_i = (1/m) ∇_{x̂} Σ_j W_j · L_j". No conflict handling, no normalisation of gradients beyond sign.

**(5) Source / target multi-view augmentation; gradient averaging.**
- One random crop per iteration, applied to both source and target: "x̂_i^a = T(x_i^adv), x̂^t = T(x_tar)" and "// Perform random crop" (App. A, txt 938–940).
- No averaging of gradients across views.
- Averaging is across encoders via W_j (txt 982).

**(6) Feasible set / projection; optimiser, step, ε, iterations.**
- ℓ∞, ε = 16/255, step 1/255, 300 iterations: "The perturbation budget is set to ε = 16/255 under the ℓ∞ norm. The attack step size is set to 1/255. The number of attack iterations is set to 300." (Sec. 4.1, txt 438–446; text as extracted).
- Initialisation: "x_adv^0 = x_nat + δ_0 (δ_0 = 0)" (App. A, Alg. 1 line 1, txt 935).
- Update: "δ_{i+1} = Clip(δ_i + α · sign(g_i), −ε, ε)" (App. A, txt 985). Sign-gradient iterative update; no momentum.
- Other hyperparameters: temperature T = 1.0 and λ = 0.2 selected (Fig. 3, txt 462–470); "setting T = 1.0 achieves the best trade-off".

**(7) Surrogates, victims, judge, dataset size, metrics.**
- Surrogates (txt 438–439): "three CLIP variants, which include ViT-B/16, ViT-B/32, and ViT-g-14-laion2B-s12B-b42K". Only CLIP image encoders.
- Victims (txt 441–445): "six open-source models (Qwen2.5-VL-3B/7B, LLaVa-1.5/1.6-7B, Gemma-3-4B/12B)"; "five closed-source models (Claude-3.5/3.7, GPT-4o/4.1, Gemini-2.0)"; "three reasoning-oriented closed-source models (GPT-o3, Claude-3.7-thinking, Gemini-2.0-flash-thinking-exp)" (txt 441–445).
- Victim prompt: "Describe this image." (txt 445).
- Judge (txt 453–456): "we use the same target MLLM to generate captions for both adversarial examples and target images, then assess their similarity using GPTScore." The LLM used for GPTScore is not named. "GPT-4o-mini" not found.
- Success threshold (txt 454–455): "similarity score exceeds 0.5 ... the same subject".
- Datasets (txt 410–412): 1,000 NIPS-2017 clean images at 224×224; "randomly select 1,000 images from the MSCOCO validation set [34] as target images". Pair construction rule not stated (keyword "pair" not found).
- Subsets: 100 random images for reasoning, ablation, KMR (txt 529–531, 555–557, 594, 638).
- Metrics: ASR, AvgSim (txt 457); KMR_a/b/c (Table 5, txt 586–600, with keywords from M-Attack).
- Threshold sweeps 0.3–0.9 in App. B (txt 1037–1194).

**(8) Ablation tables.**
- Table 4 (txt 555–570), columns Claude-3.5 (ASR, AvgSim) and GPT-4o (ASR, AvgSim):
  - M-Attack: 10.0/0.13 and 73.0/0.56.
  - FOA-Attack: 16.0/0.18 and 81.0/0.62.
  - w/o global alignment: 14.0/0.17 and 78.0/0.60.
  - w/o local alignment: 12.0/0.15 and 76.0/0.58.
  - w/o dynamic loss weighting: 13.0/0.17 and 79.0/0.61.
  - Text: "Excluding local alignment leads to a more significant degradation, especially in AvgSim" (txt 572–576).
- Table 6 (txt 630–650): centres vs. time and ASR. Row labels are garbled. Times 113 / 217 / 315 / 410 min. Claude ASR 12 / 16 / 17 / 18; GPT-4o ASR 76 / 81 / 83 / 84. The main setting [3,5] matches the 217-min row with 16.0/81.0 [label-to-row alignment inferred, verify PDF].
- Fig. 3 (txt 462–470, 484): T and λ sweeps; no table values.
- Table 7 and Table 8 (App. B, txt 1087–1091 and 1097–1116): threshold 0.3 / 0.7 / 0.8 / 0.9 tables. Text claim "95.3% ASR and 0.66 AvgSim on LLaVA-1.6-7B" (txt 1039–1040). Table 7 puts 95.3 under LLaVA-1.5 and 0.66 under LLaVA-1.6 (93.0). Text/table mismatch [verify PDF]. Same issue for threshold 0.7 (txt 1087–1088).
- Defences (App. D, txt 1234–1246, Tables 15–16 at txt 1259–1309).

**(9) Headline result and stated limitations.**
- Closed-source ASR (txt 522–526): "FOA-Attack yields 75.1% and 77.3% ASR on GPT-4o and GPT-4.1, outperforming M-Attack by 14.8% and 16.5% ... On Gemini-2.0, FOA-Attack achieves a remarkable 53.4% ASR". Claude-3.5: FOA 11.9% (Table 2 row, txt 517).
- Reasoning (Table 3, txt 543–551): GPT-o3 81.0 vs. 67.0 (M-Attack).
- KMR (Table 5, txt 602–622): FOA GPT-4o KMR_a 92.0, KMR_b 76.0, KMR_c 27.0.
- Stated limitation (App. F, txt 1315–1318): "it introduces additional computations, such as local OT loss, which decrease the efficiency of generating adversarial examples."

**(10) Statistics.**
- Single run per configuration; no seeds, CIs, error bars (keywords not found: seed, confidence interval, error bar, standard deviation, bootstrap).
- Human evaluation: not found (keywords: human, user study, participant).
- Ablations run on 100 images (txt 555–557).

---

## 3. M-Attack: "A Frustratingly Simple Yet Highly Effective Attack Baseline" (NeurIPS 2025, arXiv:2503.10635)

Source file: `_2025-NeurIPS__M-Attack.txt`

**(1) Alignment target.** Image-only, ensemble of CLIP image encoders.
- Cosine between a cropped source embedding and a cropped target embedding: Eq. (2), txt 313: "M_{T_s,T_t} = CS(f(x̂_s^i), f(x̂_t^i))".
- Ensemble Eq. (5), txt 402: "M = E_{f_j} CS(f_j(x̂_s^i), f_j(x̂_t^i))".
- No text or caption. Target may be local or global: "the target image can operate at both local and global levels" (footnote 1, txt 350–351).

**(2) Local / patch alignment and pair choice.**
- Random crops with scale in [L, H]: "the crop scale ranges between L and H (L = 0.5 and H = 1.0 in our experiments)" (txt 347–348).
- Per-iteration crop: "x̂_s^i = T_s(X_s^i), x̂_t^i = T_t(X_t^i)" (Alg. 1, txt 363).
- Pair choice: "Our source–target image training pairs are randomly sampled." (txt 433–434).
- Ablation: "We evaluate four matching strategies: Local–Global, Local–Local (our approach), Global–Local (crop target image only), and Global–Global (no cropping)." (txt 551–554).
- OT appears only in the theory appendix, not the algorithm. Prop. B.1 (App. B, txt 1427–1449): "Local-to-Local Transport Yields Lower Alignment Cost"; "Intuitively, f(z_i^S), f(z_j^T) indicates the amount of mass transported from source patch x̂_i^s to target patch x̂_j^t." Proof sketch only (txt 1451–1476).
- Not found in algorithm: Sinkhorn, k-means, cluster, unbalanced, cost matrix, marginals.

**(3) Target entities, nouns, scene graph, relations.**
- Keyword labels per target image, used only for evaluation: "manually labeling multiple semantic keywords for each image (e.g., 'kid, eating, cake' for an image showing a kid eating cake)" (txt 469–471). Matching is by GPT-4o (txt 474–476). Not used in the attack.
- Analysis of victim outputs: "vague descriptions as cases where the model uses terms like 'blurry' or 'abstract' ... instead of concrete semantic nouns" (txt 263–264).
- Scene graph, relation between regions: not found.

**(4) Orthogonal / residual / subspace; gradient projection, conflict, normalisation.**
- Not found: orthogonal, residual, subspace, projection, conflict, balanced, dynamic.
- Ensemble weighting is uniform: "we present a practical implementation that uses a uniformly weighted ensemble with I-FGSM" (txt 417–419).
- Gradient: plain mean across ensemble losses, Alg. 1 line 6 (txt 369): "g_i = (1/m) ∇_{x̂_s} Σ_j L(f_j(x̂_s), f_j(x̂_t))". No normalisation (sign only).

**(5) Multi-view augmentation; gradient averaging.**
- One crop pair per iteration (txt 363). No gradient averaging across crops.
- Target-side crop removal (LCT ablation): "Removing LCT has only a marginal impact." (Fig. 9 caption, txt 611–613).
- Other augmentations as ablation (Fig. 10, txt 555–558): "shear, random rotation, and color jitter ... color jitter and global-level matching that do not retain the local area ... yield significantly lower ASR."

**(6) Feasible set / projection; optimiser, step, ε, iterations.**
- ℓ∞, "ε = 16", 300 steps: "we set the perturbation budget as ε = 16 ... and total optimization step to be 300. α is set to 0.75 for Claude-3.5 in Tab. 2, 3 and α = 1 elsewhere" (txt 460–462). Text writes "ε = 16" without "/255" [pixel scale not stated; verify].
- Update: I-FGSM sign step with Clip: "i_{l+1} = Clip(i_l + α · sign(g_i), −ε, ε)" (Alg. 1, txt 372).
- Step-size sweep (App. D.3, txt 1552–1578) and optimiser variants MI-FGSM and PGD-ADAM (App. E, txt 1583–1589; Algs. 2–3 txt 1597–1659).
- ε sweep: Table 3 (txt 497–523), ε ∈ {4, 8, 16}.

**(7) Surrogates, victims, judge, dataset size, metrics.**
- Surrogates (txt 436–438): "three CLIP variants ... ViT-B/16, ViT-B/32, and ViT-g-14-laion2B-s12B-b42K".
- Victims (txt 428–430): "GPT-4.5, GPT-4o, o1, Claude-3.5-sonnet, Claude-3.7-sonnet, and Gemini-2.0-flash/thinking". Open-source BLIP-2 in appendix (txt 452–453).
- Prompt for captioning: keywords + GPTScore. "We first caption both source and target images through the same commercial LVLM, then compute similarity with GPTScore [11]" (txt 530–532).
- Judge LLM for GPTScore: not named. GPT-4o for keyword matching (txt 474–476).
- Success threshold: "An attack succeeds when the similarity score exceeds 0.3" (txt 532–533).
- Datasets: 100 NIPS-2017 images resized to 224×224 (txt 430–431); 1K-image evaluation in App. G.1 (txt 1767–1788, "For enhanced statistical reliability", txt 432–433).
- Metrics: ASR and KMR_a/b/c (thresholds 0.25, 0.5, 1.0; txt 470–473).

**(8) Ablation tables.**
- Table 2 (txt 478–491), ε = 16 main row for M-Attack: GPT-4o KMR_a/b/c 0.82 / 0.54 / 0.13, ASR 0.95; Gemini-2.0 0.75 / 0.53 / 0.11, ASR 0.78; Claude-3.5 0.31 / 0.18 / 0.03, ASR 0.29.
- Table 3 (ε ablation, txt 497–523), M-Attack row:
  - ε = 4: GPT-4o ASR 0.26; Gemini ASR 0.11; Claude ASR 0.01.
  - ε = 8: GPT-4o ASR 0.82; Gemini ASR 0.46; Claude ASR 0.05.
  - ε = 16: GPT-4o ASR 0.95; Gemini ASR 0.78; Claude ASR 0.29.
- Fig. 9 (txt 611–617): LTL, w/o LCT, w/o LCS, w/o ENS, Vanilla. Text: "removing the ensemble results in a 40% reduction in KMR and ASR results" (txt 619–620).
- Table 6 (App. D.1, txt 1501–1505), sub-model removal, GPT-4o ASR: all 0.95; w/o B/32 0.91; w/o B/16 0.85; w/o laion 0.66. Gemini: all 0.78; w/o B/32 0.81; w/o B/16 0.76; w/o laion 0.39. Claude: all 0.26; w/o B/32 0.03; w/o B/16 0.17; w/o laion 0.17 (reading the table literally; column order as extracted).
- Table 8 (App. D.2, txt 1524–1546), crop scale: [0.1, 0.4] is sub-optimal; [0.5, 0.9] and [0.5, 1.0] "more balanced and generally better result" (txt 1548–1549).
- Table 9 (App. D.3, txt 1560–1578), step size: α = 1: GPT-4o ASR 0.95, Gemini 0.78, Claude 0.26. α = 0.75: GPT-4o 0.94, Gemini 0.77, Claude 0.29.
- Table 10 (App. E, txt 1661–1667): I-FGSM 0.95 / 0.78 / 0.29; MI-FGSM 0.93 / 0.91 / 0.20; PGD-ADAM 0.95 / 0.86 / 0.28 (GPT-4o / Gemini / Claude ASR).
- Table 4 and 5 (txt 647–655), reasoning and latest models: GPT-o1 ASR 0.94; Claude-3.7-thinking 0.35; Gemini-2.0-flash-thinking 0.81; GPT-4.5 0.95; Claude-3.7 0.37.
- Fig. 8 (txt 657–660): "200 extra steps improve results by 10% on both Gemini and Claude. On GPT-4o, ASR increases to near 100%."
- Table 19 (App. G.6, txt 1934–1947): KL divergence of perturbation from uniform: baseline 0.012, w/o local crop 0.014, ours 0.038. GPT-4o ASR 0.10 → 0.95.

**(9) Headline result and stated limitations.**
- Abstract (txt 59–61): "Our approach achieves success rates exceeding 90% on GPT-4.5, 4o, and o1."
- Table 2 GPT-4o ASR 0.95; Gemini 0.78; Claude-3.5 0.29.
- Stated limitations (App. C, txt 1478–1484): "As newer and potentially more robust models are released, we cannot fully guarantee that our current approach will maintain the same high level of effectiveness."

**(10) Statistics.**
- Checklist Q7 (txt 1059–1067): error bars answered "No". "We configure the LLM with temperature = 0 to ensure the generalizability and robustness of the results."
- Human check of KMR: "We verify the approach's robustness by manually reviewing 20% of the outputs and checking the consistency." (txt 527–528).
- Seeds, CIs, error bars: not found.
- Human perceptual evaluation: not found (only human bias in the KMR motivation, txt 469).
- Query-budget results (App. G.5, Table 18, txt 1912–1932): single-query main results; 3 and 5 queries reported, no error bars.

---

## 4. M-Attack-V2: "Pushing the Frontier of Black-Box LVLM Attacks via Fine-Grained Detail Targeting" (arXiv:2602.17645, 2026)

Source file: `_2026__M-Attack-v2.txt`

**(1) Alignment target.** Image-only, ensemble of image encoders, plus auxiliary target images.
- Primary target and auxiliary set: "P auxiliary images {X_aux^p} as an auxiliary set" (txt 191–193). Auxiliary images retrieved from COCO train by CLIP-B/16 similarity (txt 341–343); App. A.3 Eq. (15), txt 899–906: "top-P nearest neighbors according to cosine similarity".
- Loss: cosine similarity with ATA interpolation: "β ∈ [0, 1] interpolates between the original target and its auxiliary neighbors. β = 0 reduces to M-Attack local-local matching with single target" (txt 223–225). The exact weight in App. A Alg. 2 line 10 is garbled [verify PDF].
- No text or caption.

**(2) Local / patch alignment and pair choice.**
- Source side: local crop pairs as in M-Attack, with multi-crop averaging (MCA) of K crops per iteration (Eq. 4, txt 193–198). "Multi-Crop Alignment is an unbiased Monte-Carlo estimator" (txt 201–203).
- Target side: "the mild random transformation includes random resized crop ([0.9, 1.0]), random horizontal flip (p = 0.5), and random rotation (±15)" (txt 347–349).
- Asymmetric framing: "We reformulate local matching as an asymmetric expectation over source transformations and target semantics" (abstract, txt 25–27); Eq. (3) at txt 169–170.
- Not found: k-means, cluster, OT, Sinkhorn, unbalanced, marginals.

**(3) Target entities, nouns, scene graph, relations.** Not found.
- Keywords used for evaluation only: "human-annotated keywords" (txt 383–384), matching threshold "follows M-Attack exactly" (txt 385).
- Qualitative only: attention maps "focus on the main object" (txt 449–450; Fig. 5, txt 422–425). Used to motivate PE+ model selection, not in optimisation.
- Relations between regions: not found.

**(4) Orthogonal / residual / subspace; gradient projection, conflict, normalisation.**
- Observation of near-orthogonal gradients (not a method): "two consecutive local crops share nearly orthogonal gradients" (txt 36–38); Fig. 2b, txt 133–140. "crop-level matching yields high-variance, near-orthogonal gradients" (txt 93–94).
- Variance bound, Theorem 3.1, Eq. (5) (txt 205–218), restated in App. A.1, Eq. (13) (txt 810–813): "Var(ĝ^K) ≤ (1/K)σ² + ((K−1)/K)·ρ̄·σ²" (reconstructed from garbled extraction [verify PDF]).
- "subspace": "creating a low-variance embedding subspace" (txt 68–69). Descriptive; no projection.
- Patch momentum, Eq. (8) (txt 315–326): "m_i(k) = (1−μ1) Σ_j μ1^j 1{k ∈ M_{i−j}} g_{i−j}(k)". Pixel-indexed replay of historical crop gradients.
- Adam second moment on the gradient (txt 303–304): "v_r = β2·v_{r−1} + (1−β2)·g_r²".
- Not found: orthogonal projection, residual decomposition, gradient-conflict removal, multi-loss weights.

**(5) Source/target multi-view augmentation; gradient averaging.**
- Source: K = 10 crops per iteration, gradients averaged, Alg. 1 lines 4–11 (txt 337–379). "M-Attack-V2 evaluates K local crops and, for each crop, forwards P auxiliary examples" (App. H, txt 1408–1409).
- Target: P = 2 auxiliary images, each under mild transform (txt 347–349).
- Momentum: μ1 = 0.9, Adam β2 = 0.99 (txt 355).
- Note: App. H timing uses K = 2, P = 2 (txt 1420–1422). App. F.1 says transferability "peaks around K = 10–20" (txt 1093–1094).

**(6) Feasible set / projection; optimiser, step, ε, iterations.**
- ℓ∞, ε = 16, 300 steps (txt 351–352).
- Step: "α = 1.275, β1 = 0.9, β2 = 0.99 for momentum, K = 10, P = 2, and β = 0.3 for MCA and ATA" (txt 355–356; symbol garbled in extraction). Baselines use α = 1.0, α = 0.75 for Claude (txt 353–354).
- Optimiser (main, Alg. 2): PGD with Adam, "X_adv ← clip(X_clean, X_adv + α · m̂ / (√v̂ + δ))" (App. E, txt 872). Projection is element-wise clip to X_clean ± ε.
- MI-FGSM variant (Alg. 3, txt 947–952): "X_adv ← clip(X_adv + α · sign(μ̄))".
- Initialisation: "X_adv ← X_clean" (Alg. 1 line 1, txt 337; Alg. 2 line 1, txt 838). Starts from clean image, not random.
- Note: main text says PGD with Adam (txt 313–314).

**(7) Surrogates, victims, judge, dataset size, metrics.**
- Surrogate candidate pool: CLIP-B/16, B/32, L/14, G/14, CLIP-B/32, CLIP-H/14, CLIP-BG/14; DINOv2 S/B/L; BLIP-2 (txt 387–393).
- Final surrogate PE+ (txt 444–446): "CLIP-G/14, CLIP-B/16, CLIP-B/32, and CLIP-B/32". Table 8 caption (txt 1098–1099) matches.
- Victims (txt 394–396): "GPT-4o/o3/5, Claude-3.7/4.0 (extended), and Gemini-2.5-Pro". Open-source Qwen-2.5-VL and LLaVA-1.5 (Table 2, txt 427–441). Cross-domain PatternNet and ChestMNIST (App. G.4, txt 1193–1208).
- Judge: M-Attack protocol. Keyword matching via human-annotated keywords (txt 382–385); ASR via GPTScore-style similarity, threshold 0.3 (App. C, txt 968–972). The judge LLM is not named in V2 text; it "follows M-Attack exactly" (txt 385).
- Datasets: 100 NIPS-2017 images (txt 341–342) for main; 1K images for statistics (App. G.1, txt 1152–1155; Table 11, txt 1323–1343).

**(8) Ablation tables.**
- Table 3 (txt 463–477): pairwise embedding transferability over 1K images, values per surrogate pair; used to select models.
- Table 4 (txt 479–503): component removal (MCA / ATA / PM) on Gemini 2.5-Pro and Claude 3.7-extended. First row (full model as read): Gemini ASR 0.97, Claude ASR 0.67. Second row: Gemini 0.92, Claude 0.66. Check-mark columns are lost in extraction, so which component is off in each row is not recoverable [verify PDF]. Text: "activating MCA or ATA alone delivers 5% gains on average" (txt 538–540); "removing PM yields only a minor drop" (txt 521–523).
- Table 5 (txt 505–509): GPT-o3 KMR_a/b/c 0.91 / 0.71 / 0.23; ASR 0.98.
- Table 6 (appendix, txt 1037–1071; ε sweep): ε = 4 / 8 / 16 for AttackVLM, SSA-CWA, AnyAttack, M-Attack, M-Attack-V2 on GPT-4o / Claude 3.7 / Gemini 2.5. M-Attack-V2 ε = 16 GPT-4o ASR 0.99, Claude 0.67, Gemini 0.97.
- Table 7 (App. D, txt 1073–1082): two-model surrogate pairs. Pair 4 (G/14, L14) ASR: GPT-4o 0.94, Claude 0.06, Gemini 0.92. Pair 3 (L32, B/32): GPT-4o 0.79, Claude 0.70, Gemini 0.59.
- Table 8 (App. D, txt 1098–1116): four-model ensemble swaps; PE+ row GPT-4o ASR 0.99, Claude 0.67, Gemini 0.97.
- Fig. 6 (txt 513–519): steps 100–500. "our method converges faster, approaching optimal results within 300 steps, whereas M-Attack requires an additional 200 steps" (txt 452–453).
- App. E.1 step-size (txt 1029–1032): "Our M-Attack-V2 prefer step size at 1.275, since it adopts ADAM as optimizer."
- Table 10 (txt 1293–1321): caption says "perturbation budget", row labels 0.25 / 0.50 / 1.00 / 1.275 suggest step size. Caption/row mismatch [verify PDF].
- Table 17 (App. G.5, txt 1458–1478): defences JPEG (Q = 75), DiffPure t = 25 and t = 75.

**(9) Headline result and stated limitations.**
- Headline (intro, txt 42–47; txt 84–86): "boosting success rates on Claude-4.0 (...) from 8%→30%, Gemini-2.5-Pro (...) from 83%→97%, and GPT-5 (...) from 98%→100%".
- Table 1 (txt 402–420): M-Attack-V2 GPT-5 ASR 1.00; Claude 4.0-thinking ASR 0.30; Gemini 2.5-Pro ASR 0.97. Baseline M-Attack: 0.98 / 0.08 / 0.83.
- Stated limitations (App. C, txt 1480–1484): "As newer and potentially more robust models are released, we cannot fully guarantee that our current approach will maintain the same high level of effectiveness. Future work will be needed to adapt and evaluate our attack under shifting model architectures and defense mechanisms."

**(10) Statistics.**
- Seed: "The experiment's seed is 2023." (App. C, txt 970).
- Temperature: "The temperatures of all LLMs are set to 0." (txt 971).
- 1K-image evaluation (App. G.1, Table 11, txt 1323–1343); no CIs reported.
- Human perceptual study (App. G.6, txt 1217–1274): 50-image and 40-image protocols, 10 user groups / 10 participants. Table 15 (txt 1397–1403): adversarial images identified as perturbed "42 ± 1.7" at ε = 16 and "27.4 ± 1.6" at ε = 8; originals "98 ± 1.6" and "93.1 ± 2.3". Table 16 (txt 1447–1452): AnyAttack 84 ± 4.47, SSA-CWA 54 ± 8.49, M-Attack-V1 30 ± 10.1, M-Attack-V2 32 ± 8.0. Mean ± std across user groups (txt 1398–1399).
- Keywords not found in V2: CI, bootstrap, significance test.
- Computation: "On a single NVIDIA RTX 4090 GPU ... SSA-CWA: 545.80 ± 4.21 s per image; M-Attack-V1: 22.04 ± 0.11 s; M-Attack-V2 (with K = 2, P = 2): 24.13 ± 0.84 s." (App. H, txt 1412–1421).

---

## Cross-paper notes (for the D3 question)

- Caption / text alignment: only MPCAttack uses captions (generated by InternVL3 and encoded by CLIP text encoder). FOA, M-Attack and M-Attack-V2 are image-only.
- Patch / local OT: FOA-Attack only (K-means centres + Sinkhorn balanced OT, uniform 1/n marginals). M-Attack has an OT proposition in App. B, not in its algorithm. MPCAttack and M-Attack-V2 have no OT.
- Gradient denoising / orthogonality: M-Attack-V2 identifies near-orthogonal crop gradients and fixes them by averaging (MCA), not projection. No paper among the four uses orthogonal or residual decomposition, subspace projection, or gradient-conflict projection.
- Loss weighting: FOA-Attack uses learned-speed ensemble weights (Eq. 11–13). MPCAttack relies on a single contrastive loss and normalisation. M-Attack uses uniform weights.
- Entities / scene graph: none of the four parses target-image entities. M-Attack and M-Attack-V2 use human-annotated keywords for evaluation only.
- Statistics: none of the four reports CIs, multiple seeds, or significance tests. M-Attack-V2 is the only one with a human study (mean ± std over user groups, Tables 15–16).
- Judge: MPCAttack names GPT-4o-mini as an example evaluation model (txt 306–307). FOA-Attack and M-Attack do not name a GPTScore LLM; M-Attack uses GPT-4o for keyword matching.
- Several headline numbers in MPCAttack (text vs. Table 1 and Table 3) do not reconcile with the extraction. Verify against the PDF before quoting.
