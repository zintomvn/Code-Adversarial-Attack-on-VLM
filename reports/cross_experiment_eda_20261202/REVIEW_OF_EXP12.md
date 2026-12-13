# Independent review of proposed Exp12

2026-12-03. Review only; no attack implementation or model execution.

Objective: improve both held-out caption AvgSim and ASR against Exp1 and historical LocalOT, preserving FOA pairs, independent LLaVA bank, each evaluated VLM's own clean-target caption reference and gpt-4o-mini judge.

## Mathematical result

For one model/view, let a, v, t be unit embeddings, rho=v·t, c=||0.6v+0.4t||, and w the historical detached weight. Original fusion loss is

`Lold = -(w/c)[0.6 a·v + 0.4 a·t]`.

Proposed loss is

`Lcal = (w/c)[0.6(1-a·v) + 0.4 max(0,rho-a·t)]`.

For `a·t < rho`, `Lcal-Lold = (w/c)(0.6+0.4rho)`, constant with respect to the adversarial pixels. Thus their pixel gradients are exactly equal, provided **v, t, rho, c and w are detached**, the same encoders/normalization/crops are used, and reductions match. Equality holds term by term; if some model/view terms exceed the hinge, the full aggregate gradient changes for those terms.

For `a·t > rho`, text attraction disappears from this global term, while its image attraction remains. At equality the selected zero hinge subgradient must be explicit. This changes the balance with OSRT; preserving beta=1 does not preserve the gradient ratio. Keep the historical c rather than recomputing a normalizer after removing text, otherwise image-gradient rescaling becomes an additional intervention.

The candidate does not add the stronger text objective tested in Exp3. It conditionally removes part of the original text attraction. Source/target fusion used by the reward controller and OSRT remains present, so it is not an experiment removing all textual information.

## Premise is a hypothesis, not a finding

The E11 full-frame reconstruction reported by the main analysis estimates clean image/text rho mean about0.31215, range0.226–0.409, versus adversarial/text mean0.3403; 50/60 model/pair values exceed the corresponding clean reference. The inversion's rank3, condition number about215, residual around1e-7 and rho fold agreement around5e-6 concern numerical reconstruction consistency. They do not show that text attraction harmed the attack. These figures are not an independent re-extraction performed in this review.

Above-clean text cosine is neither semantic overfitting nor a semantic upper-bound violation. A target image is not necessarily the vector maximizing its own caption cosine. The relevant threshold for Exp12 is the actual target **crop/photo/view** score. A crop lacking the caption's object can have low or negative rho and disable text while adv still represents the wrong content. A stochastic crop may repeatedly toggle the gate, introducing a new source of trajectory variation.

Therefore full-frame endpoint evidence cannot replace the planned unchanged-Exp1 instrumentation and same-view finite probes. Do not reuse E8's falsified conflict mechanism as justification; this is a different hypothesis about unnecessary target-text pressure and must supply its own evidence.

## Minimum controls and ordering

Include image-only **global attraction** as a prespecified control, using `(w/c)0.6(1-a·v)` with the same historical c, controller and OSRT. This tests whether calibration is better than simply removing the text branch from G. The no-hinge rewrite is an arithmetic/gradient parity check, not by itself an effectiveness ablation requiring a full new run once exact parity is demonstrated.

Before a pilot, replace phrases such as “almost no cutoff” or “clearly improves” with locked quantitative measurement rules, denominators, zero-gradient conventions and probe schedules. Count model/view terms separately from steps/pairs. Log cutoff rate, changes of active status, post-sign/clamp step difference and actual same-view component changes. A raw image/text gradient dot product alone cannot justify removing the term.

Priority: run the small unchanged-update Exp12 diagnostic first if the immediate research question is global-loss design. Do not launch its full N20 arm until there is material intervention and a defensible premise. Exp13 alpha0.5×600 and Exp14 alpha1×600 currently have stronger direct trajectory motivation: E11 still improves late on all20 pairs. They are separate horizon/compute controls, not proof that Exp12 works and not a new optimization algorithm. Report 2× compute and preselect endpoints300/600 rather than choosing by judge scores.

If Exp12's surrogate changes improve image distance but caption scores do not, reject its proposed transfer benefit. If it matches image-only attraction, report that result without claiming calibrated gating was necessary. All observed N20 remains exploratory; confirming improvement requires independently declared pairs/seeds. Neither hinge algebra nor numerical inversion proves novelty or guarantees higher ASR/AvgSim.
