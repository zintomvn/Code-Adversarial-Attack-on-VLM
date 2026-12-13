# SPARK — Amortized Initialization for Transferable VLM Adversarial Attacks

> Source: Haz Sameen Shahgir et al., *Beyond Random Starts: Amortized Initialization for Adversarial Attacks on Vision-Language Models*, arXiv:2611.33414v1 (24 Nov 2026), supplied PDF, 24 pages. Code/weights URL reported by the paper: https://github.com/Patchwork53/SPARK
>
> Method-focused extraction for optimization context. English terminology and original equation/table numbers are retained; prose is condensed. Results are reported by the supplied paper, not independently validated. Page numbers below refer to physical PDF pages. No new experimental results or unreported hyperparameters are introduced.

## 1. Core idea

- Conventional transferable gradient-based attacks optimize each source–target image pair independently, typically from random noise. Hundreds of surrogate forward/backward passes are required.
- SPARK amortizes optimization across training pairs using a lightweight source- and target-conditioned generator with a shared iterative refinement rule.
- The generator is trained for standalone feature alignment, **not** through the downstream optimizer or a meta-learning objective.
- At inference, its output may be used directly or substituted for the random initialization of an existing gradient-based attack. The downstream objective and optimization procedure remain unchanged.
- Main design: attention U-Net, Transformer bottleneck, tied weights, four refinement steps, supervision at every step, three frozen surrogate vision encoders.

## 2. Problem formulation (Sec. 2, Eq. 1)

Given source image $x_s$, target image $x_t$, perturbation $\delta$, adversarial image $x_a=x_s+\delta$, and budget $\epsilon$, targeted transferable feature alignment is formulated as:

$$
\delta^*=\arg\max_{\|\delta\|_\infty\leq\epsilon}\frac{1}{M}\sum_{i=1}^{M}\operatorname{sim}(E_i(x_s+\delta),E_i(x_t)).
$$

- $E_i$: frozen surrogate vision encoder; $M$: number of encoders.
- Main budget: $\epsilon=16/255$. Additional experiments use $8/255$.
- Victim VLM parameters and gradients are unavailable. Evaluation measures transfer to unseen VLMs rather than surrogate loss alone.

## 3. Generator and learned refinement (Sec. 3.1, Eqs. 2–3)

### 3.1 Conditioning

Concatenate global representations of the target image:

$$z_t=[E_1(x_t),\ldots,E_M(x_t)].$$

The shared generator $G_\theta$ receives the source image $x_s$, target feature vector $z_t$, normalized current perturbation, and refinement-step index $k$.

### 3.2 Bounded perturbation parameterization

Initialize a random perturbation and its unconstrained latent state:

$$\delta^{(0)}\sim\mathcal U(-\epsilon,\epsilon),\qquad h^{(0)}=\operatorname{arctanh}(\delta^{(0)}/\epsilon).$$

At each refinement step $k=0,\ldots,K-1$, the network predicts a residual update in unconstrained state space (Eq. 2):

$$h^{(k+1)}=h^{(k)}+G_\theta(x_s,z_t,\tanh(h^{(k)}),k).$$

Map the updated state to the bounded perturbation (Eq. 3):

$$\delta^{(k+1)}=\epsilon\tanh(h^{(k+1)}).$$

The tanh parameterization enforces the perturbation's $\ell_\infty$ constraint without explicit projection. The state update is additive in $h$ space, not directly in pixel perturbation space. Each call builds on the prior perturbation, using the same generator parameters.

### 3.3 Architecture

| Component | Specification reported in paper |
|---|---|
| Backbone | Attention U-Net |
| Bottleneck | Transformer for spatial information exchange |
| Spatial inputs | Source image and normalized current perturbation |
| Conditioning | Concatenated target global features and refinement-step index via convolutional blocks |
| Step embedding | Sinusoidal (Appendix 11.4) |
| State update | Residual update in unconstrained latent state |
| Default depth | $K=4$ |
| Parameter sharing | Same $G_\theta$ across all calls |
| Parameter count | 9.8M |

The U-Net processes image/perturbation inputs across multiple spatial resolutions. The Transformer enables cross-location information exchange. Parameter count is independent of the number of tied refinement steps.

## 4. Training objective (Sec. 3.1, Eqs. 4–5)

### 4.1 PRAFAttack-based feature alignment

$$\mathcal L_{\mathrm{PRAF}}(x_a,x_t)=-S_{\mathrm{global}}(x_a,x_t)+0.5\mathcal L_{\mathrm{CLS}}(x_a,x_t)+1.5\mathcal L_{\mathrm{patch}}(x_a,x_t).$$

| Term | Definition | Weight |
|---|---|---:|
| $S_{\mathrm{global}}$ | Mean cosine similarity between final global features across surrogate encoders | -1.0 |
| $\mathcal L_{\mathrm{CLS}}$ | Cosine distance between corresponding intermediate-layer CLS tokens | 0.5 |
| $\mathcal L_{\mathrm{patch}}$ | Cosine distance between corresponding spatial patch tokens at selected intermediate layers | 1.5 |

- Patch alignment averages over the **60% of corresponding patches with highest cosine similarity**.
- Intermediate layers are selected per image pair according to alignment of their input gradients with the final-layer gradient, following PRAFAttack.
- The paper does not provide a more detailed layer-selection algorithm or the full underlying PRAFAttack implementation.

### 4.2 Intermediate supervision

All $K$ outputs contribute equally to the generator training objective (Eq. 5):

$$\mathcal L_{\mathrm{SPARK}}(\theta)=\frac{1}{K}\sum_{k=1}^{K}\mathcal L_{\mathrm{PRAF}}(A_k(x_s+\delta^{(k)}),x_t).$$

$A_k$ is a randomly sampled image crop. During training, gradients propagate through the frozen surrogate encoders and the unrolled generator to update $\theta$. Encoder parameters remain frozen. Target representations are precomputed once per target and cached (Appendix 9.1).

At standalone inference, there are no encoder backward passes; the target feature extraction and generator calls are forward-only.

## 5. Using SPARK outputs (Sec. 3.2, Eq. 6)

$$\delta_{\mathrm{init}}=\delta^{(K)}=\mathrm{SPARK}_\theta(x_s,x_t).$$

Two evaluation modes:

- Standalone: final generator output defines $x_a=x_s+\delta^{(K)}$.
- Amortized initialization: replace only the downstream attack's random starting perturbation with $\delta^{(K)}$. Continue with the original objective and optimization procedure. No downstream optimization is included in SPARK training.

The paper evaluates PRAFAttack, MPCAttack, and M-Attack-V2. The same trained generator is used across different objectives and surrogate ensemble configurations.

## 6. Experimental and training configuration (Sec. 4; Appendix 9)

### 6.1 Data

| Setting | Value |
|---|---|
| Dataset | ImageNet-train / ImageNet-val |
| In-distribution (ID) classes | 800 of 1,000 randomly split classes |
| Out-of-distribution (OOD) classes | 200 held-out classes |
| Pairing | Fixed one-to-one source-to-target class mapping within each group; no self-pairs |
| Training pairs | 50,400 (63 per ID class mapping) |
| ID validation | 1,000 disjoint image pairs |
| ID test | 1,000 image pairs |
| OOD test | 1,000 image pairs from unseen classes |
| ObjectNet test | 1,000 examples, excluding ID training classes |

### 6.2 Surrogate encoders

Default training and main comparison ensemble ($M=3$):

1. CLIP ViT-B/16 (OpenAI).
2. LAION OpenCLIP ViT-B/32.
3. DINOv2 ViT-B/14.

Stronger five-encoder PRAFAttack evaluation ensemble (no generator retraining): OpenAI CLIP ViT-B/16 and ViT-B/32, LAION CLIP ViT-g/14, DINOv2-base, and InternVL3-1B vision encoder. SPARK itself still uses its original three-encoder conditioning.

### 6.3 Reported training and evaluation settings

| Hyperparameter / setting | Reported value |
|---|---|
| Main perturbation budget | 16/255 |
| Smaller-budget experiment | 8/255 |
| Default generator calls | 4 |
| Other native training depths | 1, 2, 6 |
| Batch size | 32 |
| Training iterations | 256K (256,000) |
| Processed training samples | 8.192M |
| Training supervision | Every refinement output |
| Gradient-based comparison budget | 300 steps, extended to 600 for convergence |
| Model selection metric details | Not specified in supplied paper |
| Optimizer, learning rate/schedule, exact channel widths, Transformer depth/heads, input resolution, crop distribution, precision, seeds | Not specified in supplied paper; do not assume |

### 6.4 Evaluation metrics

- Six open-source black-box VLMs: Gemma 4 12B, Qwen3-VL 8B, InternVL3.5 8B, GLM-4.6V Flash, Kimi-VL A3B, Phi-4-reasoning-vision 15B.
- Selected experiments include three frontier VLMs named in the paper: GPT-6.1 Sol, Claude Opus 5.5, Gemini 4 Argon.
- Reasoning disabled where supported, otherwise low effort.
- Generate separate short captions for target and perturbed images. Caption prompt requests one concise sentence, at most 20 words.
- Judge: Qwen-3.8-27B. GPTScore $s\in[0,1]$ measures semantic similarity, primarily main subject and context rather than fine-grained wording.

$$\mathrm{ASR}(\%)=\frac{100}{N}\sum_{n=1}^N\mathbf 1[s_n\geq0.5],\qquad \mathrm{AvgScore}=\frac1N\sum_{n=1}^N s_n.$$

ASR tables below use percentages (absolute changes are percentage points). The default results are averages across six open-source VLMs unless stated otherwise.

## 7. Main quantitative results (Secs. 5.1–5.4)

### 7.1 Initialization comparison at 300 steps (Table 1)

Each cell: ASR / mean GPTScore.

| Method | ID test | OOD test | ObjectNet test |
|---|---:|---:|---:|
| M-Attack-V2, random | 50.5 / 0.470 | 49.7 / 0.461 | 30.7 / 0.368 |
| M-Attack-V2 + SPARK | 65.8 / 0.563 | 64.5 / 0.557 | 45.4 / 0.452 |
| MPCAttack, random | 48.5 / 0.460 | 44.7 / 0.435 | 31.6 / 0.373 |
| MPCAttack + SPARK | 59.9 / 0.526 | 57.8 / 0.511 | 40.9 / 0.425 |
| PRAFAttack, random | 61.6 / 0.537 | 58.8 / 0.523 | 43.0 / 0.442 |
| PRAFAttack + SPARK | 69.0 / 0.588 | 66.6 / 0.572 | 52.0 / 0.492 |

ASR changes reported in Table 1:

| Method | ID | OOD | ObjectNet |
|---|---:|---:|---:|
| M-Attack-V2 | +15.3 | +14.8 | +14.7 |
| MPCAttack | +11.4 | +13.1 | +9.3 |
| PRAFAttack | +7.4 | +7.8 | +9.0 |

### 7.2 Standalone performance and compute (Table 2)

Each $K$ in this table is the generator depth used in both training and inference, not just inference-time unrolling.

| Method | TFLOPs/image | ID ASR | OOD ASR | ObjectNet ASR |
|---|---:|---:|---:|---:|
| M-Attack-V2, 300 steps | 1366 | 50.5 | 49.7 | 30.7 |
| MPCAttack, 300 steps | 56.1 | 48.5 | 44.7 | 31.6 |
| PRAFAttack, 300 steps | 57.0 | 61.6 | 58.8 | 43.0 |
| AnyAttack | 0.013 | 0.4 | 0.3 | 1.2 |
| SPARK, K=1 | 0.161 | 42.2 | 31.6 | 14.2 |
| SPARK, K=2 | 0.232 | 47.7 | 35.3 | 15.4 |
| SPARK, K=4 | 0.373 | 53.4 | 40.8 | 19.9 |
| SPARK, K=6 | 0.515 | 54.9 | 42.8 | 20.7 |

AnyAttack differs in conditioning (does not receive source image); M-Attack-V2 uses ten source crops and augments the primary and two retrieved target images per iteration.

### 7.3 Convergence (Sec. 5.2, Fig. 3; Appendix 10.1)

Selected ID-test points for PRAFAttack with three surrogates:

| Gradient steps | Random ASR | SPARK-initialized ASR |
|---:|---:|---:|
| 0 | — | 53.4 |
| 50 | 6.3 | 63.4 |
| 300 | 61.6 | 69.0 |
| 600 | 66.8 | 70.2 |

- 50 steps with SPARK surpass 300 steps with random initialization in the reported ID-test, a sixfold reduction in gradient step count (not necessarily sixfold wall-clock speedup).
- The advantage persists at 600 steps, though smaller than at early steps.
- MPCAttack and M-Attack-V2 plateau relatively quickly after amortized initialization; PRAFAttack continues improving.
- Appendix Fig. 5 also reports gains on OOD and ObjectNet across optimization budgets.

### 7.4 Surrogate ensemble mismatch (Table 3)

Same SPARK trained with three encoders, evaluated as initialization for five-encoder PRAFAttack, 300 steps.

| Test set | Open-source VLMs: random → SPARK | Frontier VLMs: random → SPARK |
|---|---:|---:|
| ID | 72.6 → 76.2 | 48.8 → 53.2 |
| OOD | 69.5 → 74.3 | 45.6 → 51.5 |
| ObjectNet | 53.6 → 59.6 | 30.2 → 34.3 |

Table 3 reports frontier average gains of +4.4, +6.0, +4.1 percentage points, respectively. Differences can vary by 0.1 from subtraction of rounded values. Appendix 10.2 reports that 100 steps with amortized initialization are comparable to 300 steps with random initialization for this configuration, rather than universally equal across all datasets.

## 8. Computational cost (Sec. 5.3; Appendix 9.1)

Let $C_G\approx0.071$ TFLOPs per generator forward pass and $C_E\approx0.090$ TFLOPs per forward pass through the three encoders.

Inference cost including target encoding:

$$C_{\mathrm{SPARK}}(K)\approx0.090+0.071K\quad\text{TFLOPs/image}.$$

Training cost approximation (cached target features; generator backward costs approximately twice its forward; frozen encoder backward approximately equals its forward):

$$C_{\mathrm{sample}}\approx3KC_G+2KC_E.$$

For $K=4$: 1.572 TFLOPs/sample. At 256,000 steps × 32 samples = 8.192M training samples, estimated total training compute is 12.88 EFLOPs; measured cost reported as 13.1 EFLOPs.

- Three-encoder PRAFAttack, 300 steps: 57.0 TFLOPs/image.
- Five-encoder PRAFAttack, 300 steps: 893.3 TFLOPs/image.
- Five-encoder PRAFAttack, 100 steps: 297.8 TFLOPs/image.
- SPARK initialization with K=4: approximately 0.37 TFLOPs/image.

The paper's estimated break-even point for replacing 300-step five-encoder runs with comparable 100-step initialized runs:

$$N^*=\frac{C_{\mathrm{train}}}{C_{300}-C_{100}-C_{\mathrm{SPARK}}}\approx22{,}000\ \text{images}.$$

This estimate depends on the reported compute costs and comparable-quality assumption; it is not a universal break-even point or a measured latency result.

## 9. Ablations — design evidence (Sec. 6; Appendix 11)

### 9.1 Training loss and intermediate supervision (Table 7, PDF p.18)

Each cell: ASR / mean GPTScore.

| K | Loss | Supervision | ID | OOD | ObjectNet |
|---:|---|---|---:|---:|---:|
| 4 | PRAF | All steps | 53.4 / 0.484 | 40.8 / 0.413 | 19.9 / 0.293 |
| 4 | PRAF | Final only | 52.2 / 0.481 | 39.5 / 0.408 | 18.9 / 0.291 |
| 4 | InfoNCE | All steps | 41.6 / 0.431 | 30.7 / 0.372 | 13.3 / 0.280 |
| 6 | PRAF | All steps | 54.9 / 0.497 | 42.8 / 0.427 | 20.7 / 0.303 |
| 6 | PRAF | Final only | 52.5 / 0.482 | 39.0 / 0.403 | 17.6 / 0.282 |

Observed: all-step supervision has a larger effect at greater depth. Replacing PRAF with the MPCAttack InfoNCE objective (other settings unchanged) reduces ID ASR by 11.8 percentage points at K=4.

### 9.2 Architecture (Table 8, PDF p.19)

Each dataset cell: ASR / mean GPTScore. Cost includes target encoding.

| K | Variant | Params | GFLOPs/image | ID | OOD | ObjectNet |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Default | 9.8M | 161.0 | 42.2 / 0.415 | 31.6 / 0.347 | 14.2 / 0.251 |
| 1 | No Transformer | 6.4M | 153.5 | 31.2 / 0.357 | 19.8 / 0.282 | 8.6 / 0.215 |
| 1 | 2× channel width | 35.5M | 366.9 | 43.7 / 0.423 | 31.8 / 0.351 | 13.7 / 0.250 |
| 4 | Tied weights | 9.8M | 373.1 | 53.4 / 0.484 | 40.8 / 0.413 | 19.9 / 0.293 |
| 4 | Separate weights | 39.1M | 373.1 | 50.8 / 0.468 | 38.9 / 0.403 | 18.7 / 0.286 |

Observed:

- Untying weights increases parameter count about fourfold at equal compute and produces lower surrogate train/validation loss, yet worse transfer. The paper hypothesizes that sharing reduces surrogate overfitting (Fig. 9).
- Four tied calls outperform a wider single call at similar compute; benefits cannot be attributed to compute alone.
- Removing the Transformer saves 7.5 GFLOPs/image in the K=1 comparison but reduces ID ASR by 11.0 percentage points. The paper attributes this to spatial information exchange; the experiment is not a K=4 removal ablation.

### 9.3 Perturbation budget (Table 9, PDF p.20)

Comparison at evaluation budget 8/255. All generators use K=4. Each cell: ASR / mean GPTScore.

| Method | Train budget (units of 1/255) | ID | OOD | ObjectNet |
|---|---:|---:|---:|---:|
| Final perturbation rescaled | 16 | 2.6 / 0.084 | 1.4 / 0.075 | 3.6 / 0.149 |
| Final perturbation clipped | 16 | 3.8 / 0.096 | 2.4 / 0.087 | 3.9 / 0.157 |
| Initial and every intermediate perturbation clipped | 16 | 5.3 / 0.116 | 3.6 / 0.103 | 4.6 / 0.163 |
| Native 8/255 training | 8 | 22.1 / 0.279 | 15.7 / 0.232 | 8.9 / 0.210 |
| PRAFAttack, 300 steps | — | 22.5 / 0.263 | 19.5 / 0.246 | 19.3 / 0.286 |
| PRAFAttack + SPARK, 300 steps | 8 | 25.4 / 0.287 | 22.6 / 0.271 | 22.0 / 0.304 |
| PRAFAttack, 600 steps | — | 25.0 / 0.283 | 22.6 / 0.272 | 22.6 / 0.308 |
| PRAFAttack + SPARK, 600 steps | 8 | 26.8 / 0.295 | 23.3 / 0.277 | 23.8 / 0.314 |

Rescaling/clipping a generator trained with the larger budget does not preserve effectiveness. Native training at the smaller budget is evaluated with other training hyperparameters unchanged. The paper does not establish whether a budget-conditioned generator could generalize across budgets.

### 9.4 Inference-time unrolling beyond training depth (Table 10, PDF p.21)

A generator trained for $T=4$ steps may be evaluated at $K>T$ because weights are shared. Step-index conditioning uses a sinusoidal embedding. Appendix 11.4 compares clamped and interpolated mappings of inference indices into the training range:

$$t_j^{\mathrm{clamp}}=\min(j,T-1),\qquad t_j^{\mathrm{interp}}=\frac{j(T-1)}{K-1},\qquad j=0,\ldots,K-1.$$

Both recover the original index schedule when K=T (T>1). Each dataset cell below: ASR / mean GPTScore.

| Method | K inference | ID | OOD | ObjectNet |
|---|---:|---:|---:|---:|
| Native training | 4 | 53.22 / 0.4888 | 40.98 / 0.4184 | 20.00 / 0.2983 |
| Native training | 6 | 54.93 / 0.4971 | 42.80 / 0.4265 | 20.67 / 0.3032 |
| Clamp | 8 | 53.52 / 0.4900 | 41.25 / 0.4221 | 20.98 / 0.3030 |
| Clamp | 12 | 52.77 / 0.4894 | 41.58 / 0.4237 | 21.58 / 0.3057 |
| Clamp | 16 | 53.52 / 0.4919 | 41.93 / 0.4250 | 20.60 / 0.3047 |
| Clamp | 24 | 54.27 / 0.4935 | 42.33 / 0.4262 | 20.83 / 0.3018 |
| Interpolate | 8 | 54.22 / 0.4941 | 42.13 / 0.4276 | 20.63 / 0.3033 |
| Interpolate | 12 | 54.22 / 0.4949 | 42.73 / 0.4323 | 20.43 / 0.3032 |
| Interpolate | 16 | 54.38 / 0.4960 | 42.85 / 0.4319 | 21.07 / 0.3081 |
| Interpolate | 24 | 54.17 / 0.4965 | 42.97 / 0.4311 | 21.17 / 0.3092 |

- Native 6-step training is distinct from applying more calls to a 4-step checkpoint.
- Interpolation is more consistent across tested configurations than clamping. Gains are modest and saturate around K=16. Native deeper training can be more compute-efficient than extensive inference unrolling.
- Table 10 uses recommended VLM decoding with nonzero temperature, so its 4-step baseline is slightly different from the main standalone results.
- The paper's general claim that inference unrolling yields smaller gains than deeper native training is not true for every individual dataset/metric (e.g., OOD and ObjectNet at interpolation K=16/24); use the table rather than overgeneralizing.

## 10. Evaluation caveats (Appendix 10.3–10.5)

- Improvement persists across almost all tested GPTScore thresholds, not only 0.5 (Fig. 7).
- Paired significance evaluation combines 3,000 image pairs per VLM: exact two-sided McNemar test for ASR, paired t-test for GPTScore, Holm correction over 42 tests. Most improvements are significant; at 600 steps / three surrogates, InternVL3.5 and Phi-4 ASR improvements do not meet corrected 0.05 significance, and Phi-4 GPTScore does not either. All observed changes are positive.
- Alternative judge GPT-6.1 Terra correlates with Qwen-3.8-27B (Pearson r=0.937 over 36,000 caption pairs), scoring 0.116 higher on average. Fixed-threshold ASR differences depend on judge calibration. Both mean score and ASR should be interpreted with the judge and threshold held constant across compared runs.
- Standalone generalization is substantially weaker on ObjectNet than ID ImageNet. Warm-start performance and standalone performance should be distinguished.
- Surrogate feature-alignment loss alone does not reliably measure black-box transfer (see tied vs. separate weights).
- Compute figures are FLOPs, not actual elapsed time, memory consumption, or throughput.

## 11. Scope and omissions

Retained: problem definition, architecture, bounded state recurrence, training objective, supervision, dataset construction, experimental settings, compute model, main aggregate results, quantitative ablations, and evaluation caveats.

Omitted: general introduction and related-work narrative, acknowledgements, full bibliography, individual victim-model result matrices, full statistical tables, repeated explanations, caption prompt rubric details, and qualitative example images/responses. No proof material is necessary to understand the retained method. The underlying PRAFAttack layer-selection implementation, network block-level specifications, optimizer and learning rate are not given in the supplied paper; consult the original implementation if exact reproduction is needed. No external sources were used or verified.
