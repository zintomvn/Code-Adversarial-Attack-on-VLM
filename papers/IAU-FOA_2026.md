# IAU-FOA (2026) — Method and Optimization Context

**Paper:** Visual-Invariance-Augmented Feature Optimal Alignment for Transferable Adversarial Attacks against Closed-Source MLLMs  
**Authors:** Xiaojun Jia et al.  
**Source:** arXiv:2610.06977v1, 4 October 2026 (metadata as printed in the supplied PDF).  
**Scope:** Condensed technical extraction from Sections III–IV and Appendix S2–S6. Equations retain the paper's notation where practical. Related work, proofs, repeated motivation, qualitative examples, and most per-model tables are omitted. Results are author-reported, not independently reproduced.

## 1. Problem and core contributions

IAU-FOA extends FOA from balanced local feature alignment to confidence-adaptive unbalanced transport, combined with photometric augmentation and dynamic surrogate weighting. It studies targeted transfer in a black-box MLLM captioning setting: the victim's parameters and gradients are inaccessible; only surrogate visual encoders are used for optimization.

Four components:

- Global feature alignment: cosine distance between global image representations (e.g., CLS tokens).
- Local feature alignment: cluster patch tokens to reduce redundancy, then match local patterns using optimal transport (OT).
- Adaptive unbalanced OT (UOT): relax marginal preservation for poorly matched adversarial-side clusters, rather than forcing all clusters to match.
- Visual-invariance augmentation (VIA) and dynamic ensemble weighting: use photometric views and score-ratio-based encoder weights to reduce dependence on a single surrogate or rendering.

## 2. Problem formulation (Sec. III-A/B, Eqs. 1–5)

Let $\mathcal F=\{f_m\}_{m=1}^{M}$ be the surrogate encoder ensemble. For encoder $m$:

$$f_m(x)=[z_m^g(x);Z_m^p(x)]\in\mathbb R^{(N_m+1)\times d_m}$$

- $z_m^g(x)\in\mathbb R^{d_m}$: global embedding.
- $Z_m^p(x)\in\mathbb R^{N_m\times d_m}$: patch-token matrix.
- $N_m$: number of patch tokens; $d_m$: feature dimension.
- $x_s,x_{tar}$: clean source and target images.
- $x_{adv}=x_s+\delta$, with $\|\delta\|_\infty\le\epsilon$.

The aggregate objective minimizes feature distances over the ensemble and transformed source views:

$$
\min_{\|\delta\|_\infty\le\epsilon}
\frac{1}{|\mathcal B|}\sum_{T\in\mathcal B}\sum_{m=1}^M
\omega_m^{(k(T))}\left[\mathcal L_g^m(T(x_{adv}),x_{tar})+\lambda_l\mathcal L_l^m(T(x_{adv}),x_{tar})\right].
$$

$\mathcal B$ is the set of transformed views at the current iteration. The objective-evaluation index $k(T)$ advances for each view, not merely for each outer iteration. Weights are fixed during backpropagation. The target view can vary with the prepared spatial view schedule; spatial preprocessing is suppressed in the mathematical notation.

## 3. Visual-Invariance Augmentation (VIA) (Sec. III-C, Eqs. 6–9)

VIA combines differentiable global intensity rescaling and RGB channel-wise gains. It models exposure and illumination-color variation without changing spatial content.

$$\mathcal S=\{2^k:k=-h,\ldots,h\},\qquad T(x;s,\beta)=\beta\odot(sx)$$

$$[T(x;s,\beta)]_{u,v,c}=s\beta_c x_{u,v,c},\qquad \beta_c\sim\mathcal U(1-s_\beta,1+s_\beta).$$

The global scale is shared by all pixels and channels; each sampled channel gain is shared by all pixels of that channel. Enumerate the intensity scales and independently sample a gain vector per scale. Average gradients across valid views before the outer update. $s_\beta=0$ disables channel-wise adjustment. The paper does not provide an explicit transformed-pixel clipping rule in Eqs. 7–9.

## 4. Global feature alignment (Sec. III-D, Eqs. 10–11)

Normalize each global representation:

$$\hat z_m^g(x)=\frac{z_m^g(x)}{\|z_m^g(x)\|_2}.$$

With $X_m=\hat z_m^g(x_{adv})$ and $Y_m=\hat z_m^g(x_{tar})$:

$$\mathcal L_g^m=1-\cos(X_m,Y_m).$$

For each objective evaluation, replace $x_{adv}$ with the current augmented view $x^c$. Minimizing the loss increases coarse semantic alignment.

## 5. Clustered local feature alignment (Sec. III-E, Eqs. 12–16)

Extract the patch matrices $X_m^{loc}=Z_m^p(x^c)$ and $Y_m^{loc}=Z_m^p(x_{tar}^c)$. Independently apply standard Euclidean K-means to the rows:

$$X_m^{clu}=\operatorname{KMeans}(X_m^{loc},K),\qquad Y_m^{clu}=\operatorname{KMeans}(Y_m^{loc},K).$$

Both centroid matrices have shape $K\times d_m$. The reference masses are uniform, not proportional to cluster sizes:

$$a_i^{adv}=a_j^t=1/K.$$

Construct pairwise cosine similarity and cost matrices ($K\times K$):

$$S_m(i,j)=\cos(x_{m,i}^{clu},y_{m,j}^{clu}),\qquad C_m(i,j)=1-S_m(i,j).$$

Convention: rows are adversarial clusters and columns are target clusters (the authors note that the implementation stores the transpose).

Balanced OT minimizes $\langle P,C\rangle$ subject to $P\mathbf1=a^{adv}$, $P^\top\mathbf1=a^t$, and $P\ge0$. Exact marginals can force unreliable correspondences, especially for background or ambiguous local patterns. Adaptive UOT replaces those constraints with penalties.

## 6. Adaptive Unbalanced Optimal Transport (Sec. III-F, Eqs. 17–25)

### 6.1 Kernel and confidence

Use the entropic kernel

$$\mathcal K_m(i,j)=\exp\left(-\frac{1-S_m(i,j)}{\epsilon_{ot}}\right).$$

Estimate adversarial-side cluster confidence from its best target counterpart, clipping negative similarities to zero:

$$r_i=\max(0,\max_j S_m(i,j)),\qquad \hat r_i=\frac{r_i}{\frac1K\sum_{k=1}^K r_k+\eta}.$$

The base marginal KL weight is $\rho$. Set the target-side exponent and adversarial-side adaptive exponents:

$$\phi=\frac{\rho}{\rho+\epsilon_{ot}},\quad \rho_i^a=\rho[(1-\gamma)+\gamma\hat r_i],\quad \phi_i^a=\frac{\rho_i^a}{\rho_i^a+\epsilon_{ot}}.$$

- $\gamma=0$: plain UOT (same penalty for all clusters).
- $\gamma=1$: full confidence adaptation, used by the paper.
- High confidence ($\hat r_i>1$): stronger marginal preservation; low confidence ($\hat r_i<1$): weaker preservation.
- If all raw confidences vanish, $\hat r_i=0$; with $\gamma=1$, adversarial penalties vanish while target penalties remain unchanged.
- Increasing all marginal penalties toward infinity approaches balanced entropic OT; with $\gamma=1$, zero-confidence rows remain unpenalized even as $\rho$ grows.

### 6.2 Transport objective

For fixed similarities and confidence coefficients, the transport problem is

$$
\min_{P\ge0}\sum_{ij}P_{ij}C_{ij}+\epsilon_{ot}\sum_{ij}P_{ij}(\log P_{ij}-1)
+\sum_i\rho_i^a d((P\mathbf1)_i\mid a_i^{adv})
+\rho\sum_j d((P^\top\mathbf1)_j\mid a_j^t),
$$

where $d(x\mid y)=x\log(x/y)-x+y$ is generalized scalar KL divergence, with the usual zero-mass convention. The penalties are used to determine the transport plan, not added to the outer alignment loss.

### 6.3 Numerical transport plan

Initialize $u=v=\mathbf1$. The paper uses a target-side scaling update followed by an adversarial-side scaling update, with scalar target exponent $\phi$ and vector adversarial exponent $\phi^a$ (Eq. 22):

$$v^{(\ell+1)}=\left(a^t\oslash(\mathcal K_m^\top u^{(\ell)})\right)^{\circ\phi},$$
$$u^{(\ell+1)}=\left(a^{adv}\oslash(\mathcal K_m v^{(\ell+1)})\right)^{\circ\phi^a}.$$

Here $\oslash$ and $\circ$ indicate elementwise division and exponentiation, respectively. The numerical plan and normalized plan are

$$P_m^*=\operatorname{diag}(u)\mathcal K_m\operatorname{diag}(v),\qquad \tilde P_m=\frac{P_m^*}{\sum_{ij}P_m^*(i,j)+\eta}.$$

### 6.4 Outer local loss and gradient handling

$$\mathcal L_l^m=\sum_{ij}\tilde P_m(i,j)(1-S_m(i,j)),\qquad J_m=\mathcal L_g^m+\lambda_l\mathcal L_l^m.$$

Transport plans and confidence modulation are computed without gradient tracking. The normalized plan weights the pairwise cosine-similarity gradients and is held fixed in differentiation. The target features are also computed without gradient tracking (Algorithm S1). The entropy and KL terms are not part of $J_m$.

## 7. Dynamic ensemble weighting (Sec. III-G, Eqs. 26–29)

The per-encoder distance loss $J_m$ and alignment similarity score $A_m^{(k)}$ are distinct:

$$A_m^{(k)}=\cos(\hat z_m^g(x^c),\hat z_m^g(x_{tar}^c))+\lambda_l\sum_{ij}\tilde P_m(i,j)S_m(i,j).$$

The paper computes the current-to-previous similarity-score ratio:

$$q_m^{(k)}=\frac{A_m^{(k)}}{A_m^{(k-1)}+\eta},\qquad A_m^{(0)}=A_m^{(1)}.$$

The ensemble weights and objective are

$$\omega_m^{(k)}=M\frac{\exp(q_m^{(k)}/\tau_w)}{\sum_{n=1}^M\exp(q_n^{(k)}/\tau_w)},\qquad J^c=\sum_m\omega_m^{(k)}J_m.$$

The weights sum to $M$, not one, and are held fixed during backpropagation. Score history is updated after every objective evaluation, including successive augmented views within a single outer iteration. The interpretation that larger ratios indicate stronger relative increases requires positive prior scores well above $\eta$; the paper does not establish the same interpretation for negative or near-zero scores.

## 8. Optimization procedure (Appendix S4, Algorithm S1)

The paper uses zero-initialized perturbations, a prepared schedule of source transformations and corresponding target views, per-view ensemble objectives, gradient averaging across valid views, and projected sign-gradient descent within the $\ell_\infty$ constraint.

The outer iteration and inner evaluation indices are distinct. For each supplied view, the global/local objective and transport plan are evaluated per encoder, then the score history and ensemble weights are updated. The numerical transport solve has a maximum of 100 rounds and stops when $K^{-1}\|v^{(\ell+1)}-v^{(\ell)}\|_1<10^{-2}$. The paper specifies projection of the perturbation to the budget in Algorithm S1; Appendix S1 separately discusses a feasible box including image-value constraints. Spatial view preparation is treated as an input schedule, not fully specified by Algorithm S1.

## 9. Experimental setup and reported defaults (Sec. IV-A)

| Parameter | Reported value |
|---|---|
| Source images | NIPS 2017 adversarial competition, 224 × 224 × 3 |
| Target images | Randomly sampled MS COCO validation images |
| Main benchmark size | 1,000 source–target pairs per victim model |
| Surrogate encoders | CLIP ViT-B/16, ViT-B/32, ViT-G/14 (LAION-2B), InternVL3-1B, DINOv2 |
| Perturbation budget $\epsilon$ | 16/255, $\ell_\infty$ |
| Step size $\alpha$ | 1/255 |
| Outer iterations | 300 |
| Local clusters $K$ | 10 |
| Local loss weight $\lambda_l$ | 2.0 |
| Marginal penalty $\rho$ | 0.2 |
| Entropic temperature $\epsilon_{ot}$ | 0.1 |
| Confidence modulation $\gamma$ | 1.0 |
| Ensemble temperature $\tau_w$ | 1.0 |
| Stabilizer $\eta$ | 1e-8 |
| Intensity half-range $h$ | 2 |
| Intensity scales | 0.25, 0.5, 1, 2, 4 |
| Channel gain amplitude $s_\beta$ | 0.5 (range 0.5–1.5) |
| Hardware | NVIDIA H100, 80 GB |

Evaluation: the victim captions the perturbed and target images using the same image-description prompt (maximum 25 words). GPT-4o judges semantic similarity on a 0–1 scale, focusing on the main subject rather than wording/minor details (Appendix S6). ASR = fraction with GPTScore ≥ 0.5; AvgSim = mean GPTScore. These are judge-based semantic metrics, not classification accuracy or exact string matches.

## 10. Empirical evidence relevant to method selection

All numbers are author-reported. Main benchmark (1,000 pairs/model) and component analyses (100 pairs/model) are separate experiments and must not be pooled.

### 10.1 Main comparison (Tables I–III, pp. 10–11)

| Target group | IAU-FOA ASR | IAU-FOA AvgSim | MPCAttack ASR | MPCAttack AvgSim |
|---|---:|---:|---:|---:|
| Six open-source MLLMs | 0.863 | 0.685 | 0.785 | 0.623 |
| Six commercial MLLMs | 0.750 | 0.600 | 0.589 | 0.493 |
| Five additional commercial MLLMs | 0.667 | 0.542 | 0.452 | 0.408 |

The authors report that IAU-FOA outperforms compared baselines on both metrics in these settings. AdvDiffVLM does not share the same $\ell_\infty$ constraint as the other baselines.

### 10.2 Component ablation (Table V, p. 12)

100 pairs per model, six commercial targets, one component removed/replaced at a time.

| Variant | Mean ASR | Mean AvgSim | ASR difference vs. full (pp) |
|---|---:|---:|---:|
| Full IAU-FOA | 0.855 | 0.659 | 0.0 |
| Without local OT (global only) | 0.692 | 0.543 | -16.3 |
| Balanced OT instead of adaptive UOT | 0.812 | 0.635 | -4.3 |
| Without VIA | 0.675 | 0.551 | -18.0 |
| Equal instead of dynamic ensemble weights | 0.800 | 0.646 | -5.5 |

In this study, VIA accounts for the largest ASR decrease when removed; local alignment accounts for the largest AvgSim decrease. These are individual ablations, not additive or independent estimates of component contributions.

### 10.3 Parameter sensitivity (Sec. IV-B, Appendix S3)

- $\rho$: tested 0.1, 0.2, 0.3, 0.4; 0.2 has the best reported family means. The authors describe a trade-off between over-relaxation and retaining unreliable matches.
- $\lambda_l$: tested 1, 2, 3, 4; 2 gives the best reported family means. Global/local weighting has a non-monotonic relationship with observed performance.
- $K$: tested 6, 8, 10, 12, 14, 16; best mean ASR is 0.855 at 10; 6 and 8 yield 0.822 and 0.793; larger values yield 0.828–0.838. Individual target optima differ.
- Outer iterations: tested 100, 200, 300, 400, 500. Reported mean ASR at 100/300/400/500 iterations is 0.695/0.855/0.825/0.845. More iterations do not consistently improve transferability.

### 10.4 Augmentation and ensemble controls (Fig. 5, Table VI)

| Augmentation | Copies | ASR | AvgSim |
|---|---:|---:|---:|
| None | 1 | 0.675 | 0.5510 |
| DI | 1 | 0.708 | 0.5700 |
| SIM | 5 | 0.803 | 0.6280 |
| Admix | 5 | 0.818 | 0.6340 |
| SSA | 5 | 0.685 | 0.5547 |
| SIA | 5 | 0.817 | 0.6320 |
| VIA | 5 | 0.855 | 0.6590 |

Equal/random/score-proportional/dynamic weighting produce mean ASRs of 0.800/0.817/0.832/0.855 respectively (six targets). The score-proportional control uses current nonnegative scores rather than score ratios. Random weighting uses symmetric Dirichlet weights scaled to sum to $M$.

Fig. 6 compares local transport on three commercial targets: mean ASR is 0.703 (no OT), 0.823 (balanced OT), 0.820 (plain UOT), 0.860 (adaptive UOT). Plain uniform relaxation alone does not improve upon balanced OT in this comparison.

## 11. Interpretation and limits of the evidence

- Sec. III-H provides a **conditional** analysis of balanced OT versus uniform local matching, not a general guarantee for adaptive UOT, the entire IAU-FOA system, or the projected sign update. Proofs are omitted here.
- The paper's transport solver is approximate and its plan is detached; the outer objective is not differentiated through the transport optimization.
- The spatial view schedule, exact K-means initialization, empty-cluster handling, and some encoder-specific preprocessing details are not fully defined by the summarized equations/algorithm. Consult the original implementation for exact reproduction. This context does not invent missing details.
- Appendix S2 reports PSNR/SSIM only for three displayed examples (IAU-FOA mean 30.9 dB / 0.769), not dataset-wide visual quality.
- Appendix S5 reports slightly higher clean source–target CLIP similarity for successful than failed examples on all 12 main targets. This is a post-hoc association, not causal evidence.
- Hyperparameter and ablation findings are specific to the paper's datasets, model ensemble, evaluation judge, and sample counts. They are not universal optimization guarantees.
