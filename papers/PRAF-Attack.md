# PRAF-Attack — Method & Optimization Context

**Paper:** Adversarial Attacks Against MLLMs via Progressive Resolution Processing and Adaptive Feature Alignment  
**Authors:** Haobo Wang, Xiaorong Ma, Weiqi Luo, Xiaojun Jia, Jiwu Huang  
**Source:** arXiv:2605.09902v1, 11 May 2026 (supplied PDF).  
**Scope:** Condensed English technical context for adversarial robustness research on authorized models and datasets. Preserves the method, equations, algorithm, experimental configuration, ablations, efficiency, and limitations. Page and section references refer to the supplied PDF. This is a technical synthesis, not a verbatim transcription; reported findings have not been independently reproduced.

## 1. Problem formulation and design motivation

*Source: Sections 1, 3.1, Figure 2, pp. 2–4.*

Given a clean image $x_{\mathrm{cle}}$ and a target image $x_{\mathrm{tgt}}$, construct an adversarial image:

$$
x_{\mathrm{adv}}=x_{\mathrm{cle}}+\delta,\qquad \|\delta\|_\infty\leq\epsilon.
$$

The objective is to make the visual semantics inferred from $x_{\mathrm{adv}}$ align with those of $x_{\mathrm{tgt}}$. In the strict black-box setting, only local surrogate vision encoders are used for optimization; victim-model parameters, gradients, and representations are unavailable.

The surrogate ensemble is $\mathcal E=\{f_n\}_{n=1}^N$. PRAF-Attack builds on the ensemble and random cropping augmentation of M-Attack.

| Limitation of existing methods | PRAF component | Intended effect |
|---|---|---|
| Original-resolution target details dominate early optimization | Progressive Resolution Processing (PRP) | Coarse-to-fine semantic trajectory |
| Final-layer global alignment ignores intermediate representations | Adaptive Intermediate Layer Selection (AILS) | Select transferable hierarchical features using gradient consistency |
| All-patch alignment includes spatial mismatches; optimal transport is expensive | Adaptive Patch-Level Optimization (APLO) | Retain highly correlated patch pairs by lightweight filtering |

AILS and APLO jointly constitute Adaptive Feature Alignment. The final-layer global objective remains active throughout the process.

## 2. Notation

| Symbol | Meaning |
|---|---|
| $x_{\mathrm{cle}},x_{\mathrm{tgt}},x_{\mathrm{adv}}$ | Source, original target, adversarial image |
| $\delta$ | Pixel-space perturbation |
| $N$ | Number of surrogate encoders |
| $L$ | Final layer (of the corresponding encoder) |
| $l$ | Candidate intermediate layer, before the final layer |
| $z_{\mathrm{cls}}^{(n,l)}(x)$ | CLS representation at encoder $n$, layer $l$ |
| $z_p^{(n,l)}(x)$ | Spatial patch token at position $p$ |
| $P$ | Number of spatial patch tokens in the corresponding feature tensor |
| $T,M,m$ | Total iterations, number of stages, current stage |
| $R_m$ | Target resolution for stage $m$ |
| $\tilde x_{\mathrm{tgt}}^{(m)}$ | Refined target at stage $m$ |
| $\Omega_{\mathrm{sel}}$ | Selected encoder-layer pairs |
| $\gamma$ | Retained patch ratio |
| $\lambda_{\mathrm{cls}},\lambda_{\mathrm{patch}}$ | Intermediate loss weights |
| $\eta,\epsilon$ | Step size and perturbation budget |

## 3. Progressive Resolution Processing (PRP)

*Source: Section 3.2, pp. 4–5; Algorithm 1, p. 14.*

Direct original-resolution feature alignment can trap early optimization in model-specific high-frequency details. PRP instead changes the target reference across $M$ stages, from coarse global structure to fine local detail.

$$
R_1 < R_2 < \cdots < R_M=H.
$$

For each stage, construct a target by downsampling the original target to $R_m\times R_m$, then upsampling back to its original $H\times W$ dimensions:

$$
\tilde x_{\mathrm{tgt}}^{(m)} = \mathcal T_{R_m}(x_{\mathrm{tgt}})
=\operatorname{NNUp}_{H,W}\big(\operatorname{NNDown}_{R_m,R_m}(x_{\mathrm{tgt}})\big).
$$

Both interpolation operations use **nearest-neighbor**. The method retains the encoder input dimensions while changing the spatial detail in the target. Each refined target is generated from the original target, not from the preceding stage's degraded image.

The stage index for iteration $t\in\{1,\ldots,T\}$ is:

$$
m(t)=\min\left(\left\lfloor\frac{(t-1)M}{T}\right\rfloor+1,M\right).
$$

The default schedule has three stages, $R=\{56,112,224\}$, for $T=300$. Figure 2 illustrates low-, mid-, and original-resolution phases.

## 4. Adaptive Intermediate Layer Selection (AILS)

*Source: Section 3.3, p. 5; Algorithm 1, p. 14.*

### 4.1 Final-layer global loss

The ensemble objective aligns final-layer CLS embeddings with the current stage target:

$$
\mathcal L_{\mathrm{global}}=1-\frac{1}{N}\sum_{n=1}^{N}\cos\left(z_{\mathrm{cls}}^{(n,L)}(x_{\mathrm{adv}}),z_{\mathrm{cls}}^{(n,L)}(\tilde x_{\mathrm{tgt}}^{(m)})\right).
\tag{1}
$$

### 4.2 Reference gradient and intermediate gradient proxies

Layer selection is anchored to the **original** target $x_{\mathrm{tgt}}$, not the stage-refined target. At the start of a stage, the gradients for selection are evaluated at $\delta=0$, i.e. using the clean image.

The reference gradient is the gradient of the ensemble final-layer alignment loss against the original target:

$$
g_{\mathrm{global}}^{(0)}=\left.\nabla_\delta\left[1-\frac{1}{N}\sum_{n=1}^{N}\cos\left(z_{\mathrm{cls}}^{(n,L)}(x_{\mathrm{adv}}),z_{\mathrm{cls}}^{(n,L)}(x_{\mathrm{tgt}})\right)\right]\right|_{\delta=0}.
\tag{2}
$$

For each candidate encoder-layer pair $(n,l)$, apply global average pooling **only over spatial patch tokens** (not CLS):

$$
\bar z_{\mathrm{patch}}^{(n,l)}(x)=\frac{1}{P}\sum_{p=1}^{P}z_p^{(n,l)}(x).
$$

Compute its local gradient proxy:

$$
g_n^{(l)}=\left.\nabla_\delta\left[1-\cos\left(\bar z_{\mathrm{patch}}^{(n,l)}(x_{\mathrm{adv}}),\bar z_{\mathrm{patch}}^{(n,l)}(x_{\mathrm{tgt}})\right)\right]\right|_{\delta=0}.
\tag{3}
$$

### 4.3 Gradient consistency score

$$
S_{\mathrm{grad}}(n,l)=\frac{\langle g_{\mathrm{global}}^{(0)},g_n^{(l)}\rangle}{\|g_{\mathrm{global}}^{(0)}\|_2\,\|g_n^{(l)}\|_2}.
\tag{4}
$$

Rank candidate encoder-layer pairs in descending order of gradient consistency and form $\Omega_{\mathrm{sel}}$ from spaced high-ranking positions. The reported default selection uses ranks **1, 3, 5**, rather than the three consecutive top ranks. The authors motivate spacing as a way to mitigate representation redundancy.

The selected layers remain fixed within a stage. Selection is described as occurring at each stage boundary, but always uses the original source and target. If preprocessing and encoder execution are deterministic, those selection inputs do not change with stage; the paper does not specify what would otherwise cause the ranking to change.

## 5. Adaptive Patch-Level Optimization (APLO)

*Source: Section 3.4, pp. 5–6.*

For each selected encoder-layer pair $(n,l)\in\Omega_{\mathrm{sel}}$, compute the cosine similarity of spatial tokens at the same patch index in the adversarial and refined target images:

$$
s_p=\cos\left(z_p^{(n,l)}(x_{\mathrm{adv}}),z_p^{(n,l)}(\tilde x_{\mathrm{tgt}}^{(m)})\right).
$$

Define $K=\lfloor\gamma P\rfloor$ and the binary selection mask:

$$
M^{(n,l)}(p)=\begin{cases}
1 & \text{if }s_p\text{ ranks among the top }K,\\
0 & \text{otherwise}.
\end{cases}
\tag{5}
$$

This is same-position patch filtering, not an all-to-all patch correspondence or optimal-transport assignment. The mask is computed using current features during iterative optimization.

### 5.1 Filtered patch loss

$$
\mathcal L_{\mathrm{patch}}^{(n,l)}=1-\frac{1}{\lfloor\gamma P\rfloor}\sum_{p=1}^{P}M^{(n,l)}(p)s_p.
\tag{6}
$$

### 5.2 Intermediate CLS loss

$$
\mathcal L_{\mathrm{cls}}^{(n,l)}=1-\cos\left(z_{\mathrm{cls}}^{(n,l)}(x_{\mathrm{adv}}),z_{\mathrm{cls}}^{(n,l)}(\tilde x_{\mathrm{tgt}}^{(m)})\right).
\tag{7}
$$

### 5.3 Intermediate and total objectives

$$
\mathcal L_{\mathrm{inter}}=\sum_{(n,l)\in\Omega_{\mathrm{sel}}}\left(\lambda_{\mathrm{cls}}\mathcal L_{\mathrm{cls}}^{(n,l)}+\lambda_{\mathrm{patch}}\mathcal L_{\mathrm{patch}}^{(n,l)}\right).
\tag{8}
$$

$$
\boxed{\mathcal L_{\mathrm{total}}=\mathcal L_{\mathrm{global}}+\mathcal L_{\mathrm{inter}}.}
$$

Important: Equation (8) **sums**, rather than averages, over selected layers. Equation (1) averages over surrogate models. The authors describe intermediate CLS alignment as preserving global semantics while patch alignment supplies localized detail.

## 6. Optimization pipeline (Appendix B, Algorithm 1)

The algorithm initializes $\delta_0=0$, $x_{\mathrm{adv}}^{(0)}=x_{\mathrm{cle}}$ and a stage tracker $m_{\mathrm{curr}}=0$.

For each iteration $t$:

1. Compute the stage index $m(t)$.
2. At a stage transition, update the stage tracker, synthesize the PRP reference from the original target, evaluate AILS gradients at the clean image and original target, and construct the selected-layer subset.
3. Evaluate the global loss with the previous adversarial image and current refined target.
4. For each selected layer, evaluate its CLS loss, current patch similarities, top-$K$ mask and filtered patch loss; accumulate the weighted intermediate losses.
5. Form the total loss and update the perturbation, projecting onto the allowed $\ell_\infty$ interval; clip the resulting image to $[0,1]$.

Return $x_{\mathrm{adv}}^{(T)}$. The perturbation carries across stage boundaries; only selection gradients are evaluated at zero perturbation.

The paper prints the following update in line 26:

$$
\delta_t\leftarrow\operatorname{Clip}_{[-\epsilon,\epsilon]}\{\delta_{t-1}+\eta\,\operatorname{sign}(\nabla_\delta\mathcal L_{\mathrm{total}})\},\qquad
x_{\mathrm{adv}}^{(t)}=\operatorname{Clip}(x_{\mathrm{cle}}+\delta_t,0,1).
$$

**Source inconsistency:** the positive sign is gradient ascent on a loss defined as $1-\cos$ and described in the text as a distance to minimize. It is not consistent with the stated minimization objective under the usual gradient convention. The printed update is preserved here; the source does not resolve whether it is a typographical error or uses an unstated convention.

## 7. Reported implementation configuration

*Source: Section 4.1, pp. 6–7; Appendix E, Table 14, p. 19.*

| Parameter | Default |
|---|---|
| Perturbation norm | $\ell_\infty$ |
| $\epsilon$ | $16/255$ |
| $\eta$ | $1/255$ |
| $T$ | 300 |
| $M$ | 3 |
| $R$ | 56, 112, 224 |
| PRP interpolation | Nearest-neighbor down/up |
| Selected ranks | 1, 3, 5 |
| $\gamma$ | 0.6 |
| $\lambda_{\mathrm{cls}}$ | 0.5 |
| $\lambda_{\mathrm{patch}}$ | 1.5 |
| Initial perturbation | Zero |
| Hardware | NVIDIA A100 40 GB |

The multi-paradigm surrogate ensemble includes:

| Encoder | Checkpoint identifier as given in Table 14 |
|---|---|
| CLIP ViT-B/16 | `clip-vit-base-patch16` |
| CLIP ViT-B/32 | `clip-vit-base-patch32` |
| CLIP ViT-G/14 | `CLIP-ViT-g-14-laion2B-s12B-b42K` |
| InternVL3-1B vision encoder | `InternVL3-1B` |
| DINOv2-base | `dinov2-base` |

The paper does not give precise per-encoder preprocessing, feature hook locations, projection/head treatment, random crop distributions, crop placement in Algorithm 1, normalization epsilon, patch tie-breaking, seed, precision, or batching details. These are unresolved reproduction variables, not established settings.

## 8. Evaluation setup and metrics

*Source: Sections 4.1–4.2 and Appendix A.*

- Main benchmark: 1,000 clean images from the NIPS 2017 Adversarial Attacks and Defenses Competition dataset paired with 1,000 randomly sampled MSCOCO validation target images.
- Main component ablations: 100 image pairs, five evaluated models.
- Appendix C ablations: 100 samples, averaged over four open-source MLLMs.
- Caption prompt: `Describe this image in one concise sentence, no longer than 20 words.`
- LLM-as-a-judge compares captions for adversarial and target images with a semantic similarity score (GPTScore) in $[0,1]$. The rubric emphasizes shared main subjects and context, tolerates paraphrases and noncontradictory extra details, and requests a numeric-only answer.

For scores $q_i$ and a threshold $\tau$:

$$
\operatorname{ASR}(\tau)=\frac{100}{D}\sum_{i=1}^{D}\mathbf 1[q_i>\tau],\qquad
\operatorname{AvgSim}=\frac{1}{D}\sum_{i=1}^{D}q_i.
$$

$D$ is the number of evaluation pairs. The main text uses $\tau=0.5$ and says the score must exceed the threshold, while Figure 1 depicts a greater-than-or-equal comparator. The exact handling of equality is therefore ambiguous. Appendix D evaluates thresholds 0.6, 0.7, 0.8 and 0.9. The judge model/version is not explicitly identified in Appendix A.

## 9. Ablations and optimization-relevant findings

### 9.1 Component contributions (Table 4, p. 9)

Averages across five MLLMs on 100 pairs. Drops are computed relative to full PRAF-Attack.

| Configuration | ASR (%) | AvgSim | ASR drop (pp) | AvgSim drop |
|---|---:|---:|---:|---:|
| Full PRAF-Attack | 81.40 | 0.627 | 0.00 | 0.000 |
| Without PRP | 77.60 | 0.611 | 3.80 | 0.016 |
| Without AILS | 62.80 | 0.521 | 18.60 | 0.106 |
| Without APLO | 76.20 | 0.608 | 5.20 | 0.019 |

AILS removal causes the largest measured degradation. These are single-component ablations; they do not establish the isolated additive contribution of each module.

### 9.2 Resolution schedule and layer selection (Figure 4, pp. 8–9)

- One stage at original resolution corresponds to no PRP. The authors compare one through five stages; the three-stage schedule with AILS performs best among tested schedules.
- AILS provides consistent gains across the resolution configurations.
- Layer selection comparisons include Rank-1,3,5, contiguous top-ranked three, middle-ranked three, late adjacent three, low-ranked three, early adjacent three, and no intermediate layers.
- Rank-1,3,5 is the best reported strategy. PRP improves performance across the layer-selection configurations.

### 9.3 Patch ratio and selection (Figure 6, pp. 14–15)

- Tested $\gamma$ from 0.1 to 1.0 in increments of 0.1.
- All-patch alignment ($\gamma=1$) is suboptimal because irrelevant same-position patches are included.
- Aggressive filtering ($\gamma\leq0.3$) can discard too much semantic information.
- The best reported balance is around $\gamma=0.6$.
- PRP and APLO exhibit a positive interaction: the authors attribute this to a more stable early target reference that makes patch similarity rankings more meaningful.
- Top-K filtering outperforms Bottom-K (retaining least-correlated patches), especially at lower retention ratios.

The prose describes a peak of approximately 92.5% ASR at $\gamma=0.6$ with PRP. This figure is retained as an approximate statement, not reconciled with the different 93.75% average in Table 5.

### 9.4 Interpolation (Figure 7, pp. 15–16)

All nine combinations of nearest-neighbor, bilinear and bicubic down/up interpolation are tested. Nearest-neighbor in both directions performs best. The authors attribute the result to preserving raw intensities and clear macro-structural boundaries instead of introducing weighted-average blur. This is their interpretation, not a separately established causal proof.

### 9.5 Intermediate loss weights (Table 5, p. 16)

The sweep fixes $\lambda_{\mathrm{cls}}+\lambda_{\mathrm{patch}}=2$.

| CLS weight | Patch weight | Average ASR (%) | Average AvgSim |
|---:|---:|---:|---:|
| 0.0 | 2.0 | 91.75 | 0.7225 |
| 0.5 | 1.5 | 93.75 | 0.7330 |
| 1.0 | 1.0 | 89.75 | 0.6953 |
| 1.5 | 0.5 | 88.00 | 0.6833 |
| 2.0 | 0.0 | 86.75 | 0.6515 |

Intermediate patch alignment is the larger contributor in this sweep; the best tested configuration retains a modest intermediate CLS term. The weights apply to the summed intermediate loss; the global final-layer loss remains present in every configuration.

### 9.6 Hyperparameter sensitivity (Figure 8, p. 16)

| Parameter | Tested values | Main-experiment default |
|---|---|---|
| Step size ($\eta$, units of 1/255) | 0.5, 0.75, 1, 1.25, 1.5 | 1 |
| Budget ($\epsilon$, units of 1/255) | 4, 8, 16, 32, 64 | 16 |
| Iterations ($T$) | 100, 200, 300, 500, 800 | 300 |

Figure 8 visually suggests relatively small variation across tested step sizes, a strong dependence on the perturbation budget at low budgets, and diminishing gains with more optimization steps. Exact plotted values are not tabulated in the paper and are deliberately not reconstructed. Defaults are chosen for comparability with prior methods, not established as universal optima.

### 9.7 Controlled ensemble comparison (Appendix E, Table 15)

The original M-Attack and FOA configurations use three CLIP encoders. M-Attack-v2 adds another CLIP encoder. MPCAttack and PRAF-Attack use the five-encoder multi-paradigm configuration. The authors additionally equip the earlier baselines with a unified multi-paradigm ensemble to assess whether gains result from model diversity alone.

Reported results show improvements for the earlier baselines under the unified ensemble, but PRAF-Attack remains ahead on the six open-source models. Therefore ensemble composition is a confounder that should be controlled when comparing methods.

## 10. Compact reference results and computational cost

*Source: Tables 2–3, Section 4.4, Appendix F, Tables 16–17. Values are reported by the paper, not independent measurements.*

Main open-source benchmark, 1,000 pairs, threshold 0.5:

| Method | Mean ASR across six models (%) | Mean AvgSim |
|---|---:|---:|
| M-Attack | 56.32 | 0.4662 |
| FOA | 60.43 | 0.4954 |
| M-Attack-v2 | 74.42 | 0.5789 |
| MPCAttack | 79.87 | 0.6118 |
| PRAF-Attack | 87.72 | 0.6779 |

These means are calculated from the per-model entries in Table 2 (equal weighting). The paper additionally reports results against six closed-source models and higher similarity thresholds; repetitive per-model result tables are omitted here.

### Runtime per image (Section 4.4)

| Method | Reported generation time |
|---|---:|
| COA | 67.60 s |
| AnyAttack | Microsecond-level (pretrained generator) |
| AdvDiffVLM | 112.54 s |
| M-Attack | 105.42 s |
| FOA | 245.28 s |
| M-Attack-v2 | 140.10 s |
| MPCAttack | 85.02 s |
| PRAF-Attack | 109.32 s |

PRAF-Attack adds 3.90 s over M-Attack (about 3.7% relative overhead). FOA is substantially slower. MPCAttack is faster than M-Attack in the reported table despite the general runtime claim in Section 4.4. No memory usage breakdown or per-module profiling is reported.

### Defensive evaluation and image fidelity (Appendix F)

The paper evaluates JPEG compression and DiffPure on four open-source MLLMs. Both degrade measured attack effectiveness; DiffPure has the larger effect. The authors interpret the residual vulnerability as evidence that visual robustness cannot be guaranteed by image-level purification alone.

| Defense setting | PRAF mean ASR (%) | PRAF mean AvgSim |
|---|---:|---:|
| No defense | 88.58 | 0.6881 |
| JPEG | 70.08 | 0.5617 |
| DiffPure | 42.73 | 0.3845 |

PRAF-Attack image quality: PSNR 28.1712 dB and SSIM 0.7277 (Table 17). For comparison, M-Attack reports 28.6570 dB / 0.7364, and FOA 28.6212 dB / 0.7367. Exact defense hyperparameters are not specified in the appendix.

## 11. Limitations, ambiguities, and reproducibility checks

*Source: Appendix I, p. 26, and inconsistencies observed in Sections 3–4 / Algorithm 1.*

**Author-reported failure modes:** targets dominated by dense, complex text rather than coherent objects, and source images with prominent contrasting textures. These can interfere with the coarse semantic structure used by PRP. The authors identify adaptive downsampling conditioned on image semantic complexity as a future research direction; no evaluated solution is presented.

**Source ambiguities to preserve instead of silently resolving:**

- Algorithm 1's positive gradient update conflicts with the minimization objective described in Section 3.
- AILS recomputes its ranking at stage boundaries using the same original images at zero perturbation. The paper does not specify any stage-dependent selection inputs or randomness.
- Section 4.3 loosely describes ranking intermediate feature similarity, but the actual method in Eq. (2)–(4) ranks input-gradient cosine consistency. The equations are more specific.
- The paper selects spaced **ranking positions**, not explicitly nonadjacent physical transformer indices. No separate minimum layer-distance rule is defined.
- The global objective averages encoders, whereas the intermediate objective sums selected layers; changes in the number of layers alter the relative loss scale.
- Eq. (6) is undefined for $\lfloor\gamma P\rfloor=0$, and Eq. (4) is undefined for zero-norm gradients. The paper does not specify handling of either edge case.
- Random cropping is inherited from M-Attack but not fully documented in the algorithm or configuration.
- Section 4.1 labels MiniCPM-o-4.5 as 9B; the main tables label it 8B. The discrepancy is not resolved in the paper.
- The ASR boundary comparator differs between the main text and Figure 1.

## 12. Source map

| Content | Original location |
|---|---|
| Framework diagram and attack model | Section 3.1, Figure 2, pp. 3–4 |
| PRP | Section 3.2, pp. 4–5 |
| AILS, Eq. (1)–(4) | Section 3.3, p. 5 |
| APLO, Eq. (5)–(8) | Section 3.4, pp. 5–6 |
| Defaults and evaluation | Section 4.1–4.2, pp. 6–8 |
| Main ablations / efficiency | Sections 4.3–4.4, Table 4, Figure 4, pp. 8–9 |
| LLM judge rubric | Appendix A, p. 13 |
| Algorithm | Appendix B, Algorithm 1, p. 14 |
| Patch, interpolation, weights, hyperparameters | Appendix C, Figures 6–8, Table 5, pp. 14–16 |
| Threshold sensitivity | Appendix D, pp. 17–19 |
| Ensemble comparison | Appendix E, Tables 14–15, p. 19 |
| Defense and image quality | Appendix F, Tables 16–17, p. 20 |
| Limitations | Appendix I, p. 26 |

Excluded: extended introduction, general related work, bibliography, repetitive per-model results, full qualitative image/caption galleries, and broad societal discussion. No new optimization method, empirical result, or unreported implementation default has been added.
