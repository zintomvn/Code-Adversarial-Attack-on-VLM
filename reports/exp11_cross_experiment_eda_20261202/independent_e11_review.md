# Independent E11 optimization audit

This CPU-only audit checks all6,000 saved E11 rows, all600 E8 pilot rows, matching saved E1/E11 caption scores and the archived E1 convergence analysis. No model or browser calls were made. The reproducible script and source SHA256 map are in `independent_e11_review.py` and `independent_e11_review.json`.

## E11 keeps optimizing; slower movement is a plausible limitation

| Step | E1 mean fixed distance, archived | E11 mean fixed distance, raw logs |
|---|---:|---:|
| 1 | 0.60825 | 0.61526 |
| 50 | 0.28877 | 0.38326 |
| 100 | 0.22647 | 0.27754 |
| 150 | Exact endpoint unavailable | 0.23714 |
| 200 | 0.19738 | 0.21654 |
| 300 | 0.18818 | 0.19865 |

Distance is1 minus optimizing-CLIP cosine to the normalized0.6 clean-target-image +0.4 target-caption fusion. It is a surrogate proxy, not a held-out semantic score. E1's stored bin141–150 is not exact step150 and is not substituted here.

E11's distance still improves by0.03849 on average between steps150 and300. Final distance exceeds its own best by only0.001631 on average. Its final proxy is worse than E1 on18/20 pairs. This is consistent with slower convergence or insufficient movement budget; it does not prove that longer optimization would restore caption performance. E11 alpha0.5×300 has a nominal coordinate path-length limit150 versus300 for E1 alpha1×300, while both retain L∞16. A matched-movement-budget intervention has not been run.

Late E11 steps still change64.42% of delta pixel-channel coordinates; mean absolute step is0.32209. Only2.26% of coordinates are outward blocked, despite4.50% bound occupancy. Thus optimization is not globally stalled at the perturbation bound. These counts concern delta after L∞ projection, before rendering into[0,255]; source+delta is outside that interval on3.20% of late coordinates. All6,000 steps are finite, use maximum coordinate step≤0.5, and have no solver fallback.

## Raw conflict is frequent; executed-step harm is uncommon

Late raw G/O cosine is negative on54.85% of rows. The **executed** half-step has positive normalized directional cosine for either component on only2.10% of late rows, or1.7167% of the full run (G:1/6,000; O:102/6,000). Negative raw G/O cosine alone should not be treated as a failed executed update.

All100 same-view, frozen-weight finite probes reduce G by more than1e−5; O increases on2 probes. The two O increases are pair5/step299 (+0.006968) and pair15/step150 (+0.003813), both with positive local O directional derivative. Average finite changes are ΔG=−0.07528 and ΔO=−0.03226. These are direct same-view objective changes, not measured semantic or caption improvements. The E8 two-pair gate remains a separate preregistered decision; these E11 observations do not retrospectively change it.

## Caption regression varies across models and samples

| VLM | E1 | E11 | Mean change | E11 wins / ties / losses |
|---|---:|---:|---:|---:|
| Qwen3-VL | 0.705 | 0.690 | −0.015 | 7 /6 /7 |
| InternVL3 | 0.755 | 0.665 | −0.090 | 4 /7 /9 |
| GPT-5 | 0.755 | 0.670 | −0.085 | 2 /8 /10 |

The pooled per-pair score falls on13/20 pairs. Largest pooled regressions are pair9(−0.300),19(−0.2333),15(−0.200),16(−0.1667) and0(−0.1667). Pair0 has a slightly **better** final proxy than E1 (distance−0.00129) but lower caption score. Therefore insufficient proxy optimization cannot explain every failure; a proxy-to-caption transfer gap also remains.

E8's two-pair actual baseline has final distances0.16632/0.20972; E11 on those same pairs reaches0.16894/0.23404. E8 is not a20-pair performance estimate. Exact CPU source parity does not imply every real GPU trajectory is bitwise identical to an older run: E8 pair0 differs slightly from the archived E1 endpoint0.17023, whereas pair1 matches the archived endpoint. Do not silently equate all measured E8 and E1 trajectories.

## What embedding diagnostics do and do not show

At the final E11 step, mean image-to-clean-target-image cosines are0.88985/0.86150/0.84787 for the three optimizing CLIPs, while image-to-target-single-caption cosines are0.34968/0.33264/0.33849. Corresponding image-to-clean-source-image cosines are0.45733/0.48012/0.35813. They show that the adversarial features remain much closer to target image vectors than to the text vectors in raw cosine terms; modality calibration prevents treating these different cosine scales as directly interchangeable performance scores.

The main agent's separate `fusion_geometry_inference.json` algebraically infers the clean-target image–caption cosine from the saved same-state image/text/fused projections. The identity is valid for the preserved normalized fusion. All20 fits have rank3; maximum condition number215.3, held-out residual9.86e−8 and crossfold inferred-cosine change5.19e−6. Thus the reported approximate mean0.31215 (range0.22613–0.40900) is supported as an **inference**, not a direct vector measurement. This updates the earlier limitation that only scalar logs were available; it does not recover covariance, anisotropy, local token geometry or causal transfer effects. It should not be generalized to old experiments lacking these extra same-state scalar projections.

The next scientifically informative control would compare update schedules under a matched movement budget and retain actual-step/finite-probe diagnostics. It remains an unrun proposal. The current evidence does not justify blaming widespread executed-gradient conflict, deleting OSRT, claiming anisotropy was measured, or promising that more steps will exceed baseline.
