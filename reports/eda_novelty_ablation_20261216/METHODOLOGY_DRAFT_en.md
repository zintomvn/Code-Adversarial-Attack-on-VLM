# Methodology (draft)

<!-- Matches src/exp/exp28_head2head as run. [ABL: x] marks a claim that needs ablation x from REPORT_vi.md before submission. -->

## 3.1 Problem setting

Given a source image $x_s$ and a target image $x_t$, we seek a perturbation $\delta$ with $\|\delta\|_\infty \le \epsilon$ such that an unseen vision-language model describes $x_s+\delta$ as it would describe $x_t$. We optimize on an ensemble of $M$ frozen CLIP surrogates. The victim models and the encoders used for held-out measurement never enter the optimization.

For surrogate $m$, $g_m(x)\in\mathbb{R}^{D_m}$ is the unit-norm global image embedding and $h_m(c)$ the unit-norm text embedding of a caption $c$. $H_m(x)\in\mathbb{R}^{N_m\times d_m}$ denotes the patch tokens entering the last transformer block. We use these tokens because the patch outputs of the last block do not reach the pooled embedding. We write $\mathrm{u}(v)=v/\|v\|_2$ and drop $m$ when the meaning is clear.

Captions $c_s$ and $c_t$ come from an independent captioner that is not among the victims. From $c_t$ we extract a set of named entities $\{e_1,\dots,e_E\}$ and a set $\mathcal{E}$ of entity pairs that the caption connects. Only the existence of a connection is used, not its label or direction.

## 3.2 Global objective: a rotated target

Following prior work [MPCAttack, Chain of Attack], we fuse image and caption embeddings:
$$\phi(x,c)=\mathrm{u}\big(\alpha\,g(x)+(1-\alpha)\,h(c)\big),\qquad \alpha=0.6 .$$
At each step we average the fused target over $V$ random crops $\{x_t^{(v)}\}$ and normalize, $\bar t=\mathrm{u}\big(\sum_v \phi(x_t^{(v)},c_t)\big)$. The fused source is $s=\phi(x_s,c_s)$.

Attraction to $\bar t$ alone does not penalize evidence of the source that remains in the image. Let $o=\mathrm{u}\big(s-(s^\top\bar t)\bar t\big)$ be the part of the source that the target does not explain. We minimize
$$\mathcal{L}_{\text{glob}}=\sum_{m=1}^{M}\mathbb{E}_v\Big[-g_m(x^{(v)})^\top\bar t_m+\lambda_o\,g_m(x^{(v)})^\top o_m\Big],\qquad \lambda_o=\tfrac13 ,$$
where $x^{(v)}$ are views of the adversarial image (Sec. 3.5).

**Proposition 1.** *For $o\perp\bar t$, $\mathcal{L}_{\text{glob}}=-\sqrt{1+\lambda_o^2}\,\sum_m\mathbb{E}_v[g_m(x^{(v)})^\top t^\star_m]$ with $t^\star=\cos\varphi\,\bar t-\sin\varphi\,o$ and $\varphi=\arctan\lambda_o$.*

*Proof.* $\bar t$ and $o$ are orthonormal, so $\|\bar t-\lambda_o o\|=\sqrt{1+\lambda_o^2}$. Factoring out this norm gives the result. $\square$

Removing source evidence is therefore the same as aiming at a target rotated away from the source by a fixed angle, here $\varphi\approx18.4^\circ$. The same view covers earlier source-aware losses. Any loss $\ell(g^\top\bar t,\,g^\top s)$ has its gradient with respect to $g$ in $\mathrm{span}(\bar t,s)$. If $\theta$ is the angle between $s$ and $\bar t$, plain repulsion $-g^\top\bar t+\lambda g^\top s$ gives $\tan\varphi=\lambda\sin\theta/(1-\lambda\cos\theta)$. InfoNCE with the source as the only negative and positive weight $\omega$ gives $\tan\varphi=\sin\theta/(\omega-\cos\theta)$. These angles depend on the image pair, whereas ours does not. We study $\varphi$ directly in Sec. 4.x. [ABL: NO_OSR, PLAIN_REPULSION, $\varphi\approx30^\circ$]

## 3.3 Entity nodes with guaranteed mass

Earlier local objectives transport adversarial patches to clusters of target patches [FOA-Attack, IAU-FOA]. Clusters carry no identity, so nothing ensures that each object named in the target receives any of the transported mass. We build the target side of the transport from named entities instead.

**Grounding.** Let $D(x_t)\in\mathbb{R}^{N\times D}$ be dense patch features in the joint image-text space, taken from the value path of the last block [MaskCLIP]. For entity $e$,
$$\text{heat}_{ie}=D_i^\top h(e)-D_i^\top h_{\text{bg}},\qquad w_{\cdot e}=\mathrm{softmax}_i\big(\mathrm{zscore}_i(\text{heat}_{\cdot e})/\tau\big),$$
where $h_{\text{bg}}$ summarizes four generic background prompts and $\tau=0.5$.

**Nodes.** We center tokens at $c=\tfrac12(\bar H(x_t)+\bar H(x_s))$, the midpoint of the mean target and mean source tokens, to remove the component that both images share. Entity nodes and their positions are
$$z_e=\mathrm{u}\Big(\sum_i w_{ie}H_i(x_t)-c\Big),\qquad q_e=\sum_i w_{ie}\,p_i,$$
with $p_i\in[0,1]^2$ the patch centers. Four scene nodes, one per image quadrant, represent the remaining context.

**Mass.** Entities share mass $0.6$ equally and scene nodes share $0.4$. The marginal $b$ over nodes is enforced exactly, so each named entity receives $0.6/E$ whatever its size. [ABL: OT_MATCHED, SHUFFLED_GRAPH, UNIFORM_MASS]

## 3.4 Entity-relation transport

For each adversarial view let $a_i=\mathrm{u}(H_i(x^{(v)})-c)$. The feature cost is $C_{ik}=1-a_i^\top z_k$, divided by its mean over the view. We solve an entropic problem that is relaxed only on the patch side:
$$T=\arg\min_{T\ge0,\;T^\top\mathbf 1=b}\langle T,C\rangle+\varepsilon\sum_{ik}T_{ik}(\log T_{ik}-1)+\kappa\,\mathrm{KL}\big(T\mathbf 1\,\|\,\tfrac1N\mathbf 1\big),$$
with $\varepsilon=0.1$, $\kappa=0.5$ and 30 Sinkhorn iterations. Patches that match no node may receive little mass, while every node must be served.

**Relative layout.** Let $\hat p_f$ be the barycenter of the mass assigned to entity $f$. For an entity $e$ with neighbors $\mathcal N(e)$ we add
$$C^{\text{rel}}_{ie}=\frac1{|\mathcal N(e)|}\sum_{f\in\mathcal N(e)}\big\|p_i-(\hat p_f+q_e-q_f)\big\|^2,$$
normalized over entity columns and weighted by $0.5$. We re-solve twice, so the current plan sets the layout cost of the next. Patch centers of cropped views are mapped back to full-image coordinates first. The cost constrains relative rather than absolute positions.

**Local loss.** With $T$ held constant and $\hat z_k=\mathrm{u}(\sum_iT_{ik}a_i)$,
$$\mathcal L_{\text{loc}}=\sum_{ik}T_{ik}(1-a_i^\top z_k)+\frac{\lambda_r}{|\mathcal E|}\sum_{(e,f)\in\mathcal E}\Big[1-\cos\big(\hat z_e-\hat z_f,\;z_e-z_f\big)\Big],\qquad\lambda_r=0.5,$$
averaged over views and surrogates. The second term is zero when $\mathcal E$ is empty. [ABL: NO_RELATION, BALANCED]

## 3.5 Views and update

Each step uses $V=10$ adversarial views. A view applies an intensity scale from $\{0.25,0.5,1,2,4\}$ (each used twice) and a random per-channel gain in $[0.5,1.5]$, as in IAU-FOA, followed by a random crop. Averaging gradients over crops follows M-Attack-V2.

The two gradients differ in scale across pairs and steps. We fix their ratio instead of a loss weight:
$$g=g_{\text{glob}}+\rho\,\frac{\|g_{\text{glob}}\|_2}{\|g_{\text{loc}}\|_2}\,g_{\text{loc}},\qquad\rho=0.3 .$$
The update is projected sign descent from $\delta=0$, with $\epsilon=16/255$, step $1/255$, 300 steps and no momentum:
$$\delta\leftarrow\Pi_{\{\|\delta\|_\infty\le\epsilon,\;x_s+\delta\in[0,1]\}}\big(\delta-\tfrac1{255}\,\mathrm{sign}(g)\big).$$

| Step | Operation |
|---|---|
| Once per pair | Compute $s$; ground entities; build $z,q,b,c$ for each surrogate |
| 1 | Sample target crops; compute $\bar t$ and $o$ |
| 2 | Sample adversarial views; compute $g_{\text{glob}}$ |
| 3 | Solve $T$; add the layout cost and re-solve twice |
| 4 | Compute $g_{\text{loc}}$ with $T$ fixed; rescale by $\rho$; update and project $\delta$ |

## Evaluation protocol (Sec. 4.1)

Each victim captions both the clean target and the adversarial image. A judge model scores how similar the two captions are, so no victim is compared with another model's wording. We report the mean score (AvgSim), the attack success rate at 0.5 and 0.7, and the share of pairs that succeed on all victims at once. Confidence intervals come from a paired bootstrap over image pairs (10,000 draws), keeping all victims of a pair together. Design choices were made on pairs 0-99, and confirmatory claims use only pairs from 100 onward.

## Ethics (short version)

The study measures how well published perturbation attacks transfer between public models, using standard benchmark images. State disclosure to affected vendors and the release policy here.
