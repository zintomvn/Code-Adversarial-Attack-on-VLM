# Independent E7 / E41 implementation review

Status: optimizer source and independent CPU arithmetic checks passed. Actual MoLab GPU smoke and its artifact verifier must pass before a long run. No pretrained model was loaded by these CPU checks. Attack effectiveness remains unmeasured for these new arms.

## Research objective and controlled changes

The objective is to measure whether changing the adversarial gradient geometry improves targeted caption Average Similarity and ASR against preserved Exp1 and the saved OSRT + Local OT baseline. Scoring uses each evaluated VLM's own clean-target caption. The independent LLaVA optimization bank is separate from those scoring references.

Both new arms derive directly from preserved Exp1. Both retain its five brightness scales `(0.25,0.5,1,2,4)`, seeded per-channel RGB gains, five full-photometric history observations, independent random target crop per step, single source/target captions, target/source fusion, three model revisions, original two-stage model controller, G+O loss scaling, beta1, alpha1, L∞16 and final-step endpoint. Neither adds a text-centroid or Local OT loss.

- `E7_OSRT_full_frame_gradient` replaces only the adversarial gradient crop with identity. Its actual gradient image is the full photometric image, not an unaugmented image. Full geometric exposure does not guarantee every pixel has nonzero gradient in real images because clipping and the encoder can suppress coordinates.
- `E41_OSRT_crop_multi_resolution` retains the historical adversarial random crop and adds resolution down/up sampling after it: `photo_i(source+delta) → seeded ADV crop → resolution_i → encoder`, with resolutions `(56,112,168,196,224)` paired by index with the five photo views. There are five gradient views, not 25 Cartesian combinations. The target crop remains unchanged and receives no added resolution operator. The 224 branch recovers the historical cropped image without extra resizing.

The delta tensor is always full-image sized. E41's step gradient has support only within that step's shared original-image crop; crop coordinates vary across steps. E7 permits full-image support each step.

## Scalar objective and controller

For every view, `G = -sum_m(w_m * cos(f_m, target_fused_m))` and `O = mean_m(cos(f_m, source_orthogonal_m))`. The final gradient is the sum of the two gradients, averaged over five views. Delta is updated by subtracting the sign of that gradient, then clipping delta to ±16. These signs and reductions are unchanged from Exp1.

The two-stage controller is preserved: a detached full-photometric observation updates history first, then the actual gradient-view observation supplies the weights used in G. In E7 both observations encode the same photometric input. Its second ratios are therefore `r_m/(r_m+1e-8)`, producing approximately uniform model weights for ordinary nonzero rewards. This is a consequence of removing the adversarial crop while preserving the controller, not a separately introduced weight fix. We do not claim exact equality to 1 or meaningful temporal adaptation in this E7 gradient-weight stage.

## Independent evidence

`independent_review_cpu.py` runs the actual attack runner for two steps per arm using three deterministic nonlinear arithmetic encoders. It independently reconstructs all seeded photo gains, ADV/target crops, image transforms, target fusions, source-orthogonal directions, both controller stages and scalar objective before differentiating directly with respect to delta.

All five feature inputs per model and step match. Full-history weights, actual gradient weights, raw G/O reductions and target-crop records match. Maximum total pixel-gradient error is `2.842170943040401e-14` for E7 and `8.526512829121202e-14` for E41. E7's arithmetic fixture has nonzero gradients at every pixel-channel coordinate. E41's gradient is exactly zero outside the historical ROI; its test boxes move from `[4,11,218,183]` to `[15,28,186,195]`. Source and target tensors remain unchanged.

The test then replaces only E41's resolution list with five identity resolutions `(224,224,224,224,224)` and compares against executing the actual preserved Exp1 module. Both steps' gradients are exactly equal; losses, gradient norms, controller weights, cosines, brightness/RGB gains, source/target crops and final PNG bytes are identical. This checks the historical equivalence rather than merely comparing two formulas in the new code.

All 49 protected historical source/result files retained their hashes, including preserved Exp1 code and the original Exp3–6/E4R bundles. Remote outputs were not modified or rehashed by this local review. Machine-readable evidence is in `independent_review_cpu.json`, with the preservation snapshot in `review_preservation_before.json`.

## Frozen attack bundle and deployment boundary

The attack ZIP SHA256 is `9e80af255475ee36104479a4ea7fc614e3332ce6971c7808e12d6b791114515f`, size 61,864 bytes with 14 source members. ZIP CRC, every member hash and byte equality with the live reviewed source all pass. The hardened artifact verifier now checks run/receipt arm and pair identities, exactly G/O losses and gradients, exact seeded RGB gains, source/target crop policies, resolution order, scalar reductions and PNG identity/budget. The implementation's five packaged contracts passed for both arms (10 checks total).

The separate `orchestration/pipeline.py` is outside this frozen attack ZIP. Initial smoke and parallel benchmark output paths are separate, and both use the same four pair-arm jobs. The production queue is two arms ×20 pairs; evaluation retains all three prior VLMs and strict baseline-caption/score reuse. Initial orchestration findings requested fresh attempt paths and stronger persistence proof. Both have been addressed in the reviewed patch.

Final orchestration source review passed. Smoke and benchmark now use fresh attempt-scoped paths. The gate binds the exact four arm/pair identities to the current attempt, code manifest, receipt hash/fingerprint and PNG; reloads the actual trusted-store pickle; validates ZIP CRC and member SHA; and checks archived receipt/protocol/index/PNG identities. Persistence waits until the current pair is committed to the index before caching and checks source/target PNG identities. Both files parse successfully. Reviewed SHA256 values are pipeline `db89f5099e40001555ac77ba02f18c9c22cde3b4b1997b14f9770f52a7bc8b49` and notebook support `19784f9362eefca2ae661c758e2e8c412a44f80969084e3c11fbbffec926d003`. Machine-readable evidence is `independent_orchestration_review.json`. This source gate permits actual MoLab smoke; production remains conditional on the runtime artifact verifier and persistence gates passing.
