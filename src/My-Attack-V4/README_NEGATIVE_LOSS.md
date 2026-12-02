# Negative-caption loss experiment

This is an archived experiment. The current V4 runner uses MPCAttack InfoNCE
with crop averaging. See [the current FINER guide](README_FINER.md) for the
supported CLI and [the paired-loss experiment](README_SEMANTIC_OPTIMIZATION.md)
for the objective used in the earlier FINER ASR run.

Entry point: `generate_adversarial_examples_MPCAttack.py::run_attack`.
Archived implementation: `tmp/v4_archived_losses/negative_loss.py`. The legacy `run_old_attack` and independent
token/layer ablation runners do not implement this experiment.

Minimize `L_total = L_img + beta * L_text`, where the original image loss is
`L_img = softplus((cos(z_adv,z_src) - omega*cos(z_adv,z_tgt))/tau)`.
For each CLIP backbone b and positive caption k:

```text
s_pos[b,k] = cosine(CLIP_image_b(x_adv), CLIP_text_b(positive_k))
s_neg[b,j] = cosine(CLIP_image_b(x_adv), CLIP_text_b(negative_j))
L_text = mean_over_images_backbones_positives(
    log(1 + (eta/K_neg) * sum_j exp((s_neg[b,j] - s_pos[b,k] + margin)/tau_text))
)
```

The implementation uses logsumexp and softplus in float32, without materializing
all positive/negative pairs. All caption vectors are detached. Each image only
uses its own banks; each CLIP backbone uses its own embedding space. Every
positive caption receives a loss. Duplicating the negative bank leaves its
loss and image gradient unchanged because total mass eta is fixed.

The existing utility returns **negative** image CE and the attack uses ascent:

```python
image_objective = info_nce_loss(z_adv, z_tgt, z_src, temperature=args.tau, omega=args.omega)
text_loss = ensemble_text_negative_loss(
    adv_feats, negative_banks,
    temperature=args.negative_loss_tau,
    margin=args.negative_loss_margin,
    mass=args.negative_loss_mass,
)
objective = image_objective - args.negative_loss_weight * text_loss
grad = torch.autograd.grad(objective, delta)[0]
```

## Run

From `src/My-Attack-V4`, in the existing model environment, replace the source
and target directories below. Each must follow ImageFolder layout, e.g.
`images/source/class/example.png` and `images/target/class/example.png`.
Source/target pairs follow sorted ImageFolder order.

PowerShell, one run with negatives:

```powershell
python generate_adversarial_examples_MPCAttack.py --cle_data_path images/source --tgt_data_path images/target --output runs/negative_beta03 --clip_backbone B16 --caption_k 5 --negative_technique semantic --steps 300 --lam 0.6 --omega 2.0 --tau 0.2 --negative_loss_weight 0.3 --negative_loss_tau 0.2 --negative_loss_mass 1.0 --negative_loss_margin 0.0
```

Suggested beta sweep (same pairs, backbone, bank size and other settings):

```powershell
foreach ($beta in @(0.0, 0.1, 0.3, 1.0)) {
    python generate_adversarial_examples_MPCAttack.py --cle_data_path images/source --tgt_data_path images/target --output "runs/negative_beta_$beta" --clip_backbone B16 --caption_k 5 --negative_technique semantic --steps 300 --negative_loss_weight $beta --negative_loss_tau 0.2 --negative_loss_mass 1.0 --negative_loss_margin 0.0
    if ($LASTEXITCODE -ne 0) { throw "Attack failed for beta=$beta" }
}
```

`beta=0` (default) skips text loss and preserves the original optimization.
`caption_k` changes both positive and negative counts. Negative candidates are
mined by the existing pipeline; their saved scores are not loss weights.
Try `replace` instead of `semantic` as a separate bank-generation experiment.

Every 10 steps stdout reports `objective` (maximize), `loss_img`, `loss_text`,
`weighted_text`, `z_sim_src` and `z_sim_tgt`. Images remain under `output/img`.
Caption bank JSONs remain under `output/caption_banks`.

These commands regenerate banks each run. For controlled comparisons, compare
the saved caption-bank contents across runs; a shared seed does not guarantee
identical GPU/VLM generation. A frozen cached-bank runner is not included here.
Measure target-caption ASR using the same evaluator for every run; surrogate
loss improvements alone do not establish transfer success. No ASR result is
claimed by this implementation.

## CPU checks

```powershell
python test_negative_loss.py
python -m pytest test_negative_loss.py test_caption_pipeline.py -q
```

