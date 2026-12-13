# Evidence from saved optimization logs

The script `log_evidence.py` reads all 12,000 E7/E41 trajectory rows (20 pairs ×300 steps per arm), checks pair/step identities and joins the three VLM scores by FOA pair. It runs on CPU and loads no models. The JSON stores SHA256 for every input trace, score table, diagnostic implementation and archived E1 analysis used. Metrics are averaged within each pair before arm summaries. Bootstrap resamples the 20 pair clusters, retaining their three VLM scores; steps are not independent samples.

E7 has a known mismatch with the user's intended geometry and is diagnostic evidence only. It should not be described as a clean test establishing the causal benefit of cropping or the intended update mechanism.

## Main measured findings

Late means below cover steps 201–300. E1 figures come from the previous archived 6,000-row convergence analysis, not newly inspected raw E1 vectors. E7/E41 figures were recomputed directly from the saved raw logs.

| Measurement | E1 archived | E41 direct logs | E7 diagnostic direct logs |
|---|---:|---:|---:|
| Caption Average Similarity, 20 pairs ×3 VLMs | 0.7383 | 0.6283 | 0.2033 |
| Late G/O cosine | −0.0418 | +0.0688 | −0.2894 |
| Late steps with negative G/O cosine | 56.5% | 42.0% | 86.7% |
| Late L1 gradient cancellation | Not available | 24.06% | 40.33% |
| Late delta coordinates blocked outward at L∞ bound | Not available | 6.31% | 5.26% |
| Late delta coordinates actually changing | Not available | 59.51% | 91.21% |
| Removing O changes projected delta update | Not available | 9.70% | 22.42% |
| Removing G changes projected delta update | Not available | 21.95% | 36.62% |
| Late normalized model-weight entropy | 0.999739 | 0.999481 | Approximately 1 |
| Late maximum model weight, sum weights=3 | 1.02286 | 1.03193 | Approximately 1 |

E41 has less negative raw gradient cosine than E1 but worse caption performance. Its paired mean score difference from E1 is −0.1100, with a descriptive pair-cluster bootstrap 95% interval [−0.1717, −0.0517], on this one seed and 20 pairs. E41 wins on 4 pairs, ties on 3 and loses on 13. These results do not support a general inference that reducing negative cosine will improve transfer or ASR.

OSRT is not inert in the E41 optimizer: removing it changes the same-state projected delta update at 9.70% of all pixel-channel coordinates on average late in optimization. This intervention measures immediate update influence, not whether OSRT improves caption performance. Its late gradient norm is approximately 0.000833 versus G's 0.001659; the mean per-step G/O norm ratio is 2.131. Late G is −2.1822 and O is +0.1134, with the original G model-sum/O model-mean reductions retained.

The update is not globally blocked. E41 still changes 59.51% of delta coordinates per late step; 65.82% request nonzero motion, and outward clipping blocks 6.31% of all coordinates (about 9.60% of requested coordinates). Bound occupancy alone, 13.66%, would overstate blocking. These quantities count B×C×H×W elements, not distinct spatial pixels. They describe delta after L∞ projection, before clamping the rendered image into [0,255]. Late `source+delta` is out of range at 4.56% of E41 coordinates, so changed delta need not imply changed visible pixels.

E1 already has almost uniform gradient-stage model weights. Therefore E7's nearly uniform weights cannot, by themselves, explain its failure. E7's proxy improves while transfer deteriorates: 19/20 pairs have a higher final optimizing-CLIP fused-target cosine than E1 and all 20 have lower caption scores. This is a proxy/transfer discrepancy, with the E7 validity limitation above. E41 instead has lower final fused-target proxy cosine than E1 on all 20 pairs. Its mean final proxy is 0.7814; the mean best proxy is 0.7873. Choosing the best proxy checkpoint would address only a mean distance regret of 0.00582, and no held-out caption evaluation of those checkpoints exists.

Exploratory E41 pair-level associations also caution against a conflict-only explanation: Spearman correlation of late negative-cosine fraction with caption score is +0.314, while O's leave-one-out update influence has correlation +0.009. These 20-pair correlations are unadjusted exploratory descriptions, not causal or statistically established mechanisms.

## What is not established

- The logs do not save the actual component gradients and projected sign step. They cannot recover `g_G · d` or `g_O · d`, where d is the step after sign and box projection. Logged `total_gradient_dot_component` is a raw Euclidean gradient-sum statistic; its sign does not prove descent or harm under the executed step. E41's raw sum has negative dot with G on only 0.20% of late steps and with O on 3.90%; these numbers do not measure sign-step harm.
- Immediate leave-one-out update differences do not measure actual component loss changes, semantic transfer, or the causal contribution to ASR. A box-aware gradient solver remains a hypothesis until executed-step directional derivatives or controlled loss-change diagnostics demonstrate the premise.
- The saved Local OT baseline supplies captions/scores and images, but component gradient trajectories and matched leave-one-out updates are missing. Its small or large causal influence cannot be inferred from current evidence. E1 versus baseline score alone is not a pixel-direction attribution.
- Per-caption embeddings, patch-token features, covariance spectra and held-out semantic trajectories are absent. Fusion mismatch, embedding anisotropy and semantic information loss cannot be established from scalar cosine logs alone.
- E1 context is the previous analysis artifact and its derived table; full E1 raw trajectories are not locally available in this evidence package. E1 lacks the newly added coordinate/leave-one-out diagnostics. Missing fields should remain missing rather than be estimated from average norms or cosines.

The minimum useful new diagnostics are the actual projected/sign step's dot product with each component, active/free-coordinate and rendered-image update masks, fixed-view before/after loss changes using the same random draw, and a separately named controlled intervention. Preserve OSRT and the successful historical view policy while testing any new solver against those measured quantities; current logs do not justify claiming that conflict removal is already the solution.
