# Protocol: per-experiment diagnostic context

Objective: explain measured failure patterns in valid completed300-step experiments and create separate reusable context documents for future optimization research. This task reads saved data only; it does not modify attacks, generate new captions or run encoders.

Included: fixed LocalOT baseline, E1,E2,E3,E4.1,E11,E12,E12C,E15,E16,E18. Excluded:600-step E13/E14; problematic E4/E5/E6; invalid-geometry E7; n2 pilots and unexecuted gated arms. Successfully executed is distinct from semantically successful.

Benchmark: same20FOA image pairs, three evaluated VLMs, each VLM's own clean-target caption as reference, gpt-4o-mini judge. Attack caption bank is independent LLaVA. Primary outcome is score>=0.5, not CLIP cosine. Preserve E2's historical baseline-cache difference. Do not pool reference realizations indiscriminately.

Each experiment report must contain: input coverage and hashes; actual loss formulas/reduction; all20sample score/outcome rows; convergence and stability statistics where logged; explicit missing fields; representative matched successes/failures/regressions versus E1; cosine/gradient/pixel diagnostics with units; alternative explanations and limits; falsifiable next measurements. Link actual curves where available. Do not fabricate raw curves from compact bin means.

Outcome stratification: each image has three model scores. Report per-VLM failures separately; optional pair grouping3/3success versus at-least-onefailure is descriptive and cannot attribute a shared optimization trajectory to one VLM. Pairs are the independent resampling unit. A high-ASR group may have too few failures for meaningful group statistics; report sample sizes.

Losses and proxies: G/O changing targets, crops and detached controller weights are nonstationary. Fixed full-frame D is a surrogate diagnostic, distinct from training losses. Negative cosine loss is not divergence. Threshold-crossing t50/t90 must specify definition and signed progress handling; do not call it proof of convergence or a local minimum. Compare G and O on separate panels and retain scaling differences across variants.

Gradients: norm/cos between components, within-view cosine, actual projected-step directional dot, same-state leave-one-out update and finite loss probe measure different things. Raw negative cosine is not causal harm. Norm trajectories do not recover temporal gradient direction stability. Declare unavailable per-pixel gradient vectors.

Pixels: distinguish spatial geometry inclusion, nonzero gradient support, raw delta movement, image-domain projection, epsilon-bound occupancy, continuous visible difference and quantized PNG difference. Region denominators and pixel-channel versus spatial-pixel units must be explicit. E16 projection masks include both image and epsilon constraints.

Embedding: report only logged image/text/source similarities. Fused cosine cannot uniquely reconstruct all underlying vector geometry. Without vectors/population statistics do not claim anisotropy, covariance rank, collapse or causal information loss. Do not infer per-token grounding from global feature similarity.

No literature-driven algorithm is introduced in this analysis task. Any suggested optimization is a hypothesis linked to measured evidence, with a proposed counterfactual test. Preserve historical artifacts and configurations.
