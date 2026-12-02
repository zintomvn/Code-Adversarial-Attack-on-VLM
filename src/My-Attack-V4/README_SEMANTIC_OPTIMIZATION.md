# Semantic concepts, fluent negatives and paired loss

This document records the previous V4 objective, including the FINER ASR run.
See [the current FINER guide](README_FINER.md) for the MPC InfoNCE runner and
its crop averaging option.

The previous implementation used `caption_pipeline.py`,
`semantic_caption_pipeline.py`, and two loss modules. The loss modules are
archived under `tmp/v4_archived_losses/` in this workspace.

## Concepts and negative sentences

`SemanticConcept` preserves `caption_index`, literal `span`, contextual `meaning`,
`kind` and an attribute's owning object. For example, `scarlet` can mean `red color`
without forcing the canonical meaning to occur literally in the caption. Its span
must still occur in the parent caption; invented concepts are rejected. Extraction
requires objects and a reason when attributes are absent. Do not invent attributes
merely to fill an empty category.

`SemanticNegativeGenerator.select` reuses CLIP ablation ranking, but reserves a
selection for each available type (object and attribute) in each caption. Thus a
high-scoring noun cannot displace every explicitly extracted attribute. Other
types from the legacy extractor remain available in legacy mode.

The LLM writes a whole negative sentence, rather than concatenating a replacement
span. For `A bicycle rests beside a wall.`, an object edit can produce
`An airplane rests beside a wall.`: article repair is allowed. A separate text-only
review checks fluency, contradiction, exactly one semantic change and preservation
of all unrelated facts. All four verdicts must be actual JSON `true`, with a reason.
Unclear or failed verdicts are rejected and returned as feedback. Each accepted
negative retains its parent index and review. Incomplete banks raise an error;
there is no duplicate padding or unreviewed fallback.

This is an LLM quality gate, not a mathematical guarantee of grammar or visual
truth. No new image-verification stage is added. Review quality and actual attack
success still require a real-model experiment and inspection.

## Text layers: the user's chosen 50/50 rule

For L transformer blocks (embedding output excluded), choose m = ceil(L/2):

    mixed_hidden = (hidden_state[m] + hidden_state[L]) / 2

The existing `LayerTextEncoder`/`LayerMixer` performs this arithmetic before the
native final layer normalization, EOS pooling and text projection. Normalize the
projected vector afterward. This is not the average of two independently
normalized final embeddings. A one-block encoder uses that block once.
Image encoders are unchanged. Every CLIP backbone retains its own dimension and
projection; different backbone vectors are never directly averaged.

## Parent-aligned objective

Let v_b be a normalized adversarial image vector, p_bi target caption vectors,
n_bj negative vectors, and a_bj the positive caption index that produced n_bj.
For each backbone define:

    d_bj = (<v_b,n_bj> - <v_b,p_b,a_bj> + margin) / tau + log(mass)
    L_rank = mean_bj softplus(d_bj)
    L_align = mean_bi (1 - <v_b,p_bi>)
    L_text = L_rank + alignment_weight * L_align

The ranking term is the negative log probability of preferring the parent over
its counterfactual with negative prior odds `mass`. Its partial derivatives are
`sigmoid(d)/tau` for the negative score and `-sigmoid(d)/tau` for the parent score.
Minimization therefore lowers the negative score and raises its parent's score.
Alignment additionally attracts all positive captions. Text banks are detached;
gradients flow into image features and ultimately pixels.

Average scalar losses across backbones, weighting each backbone equally. Use
float32 with autocast disabled and stable `softplus`. Averaging over negatives
makes repeating the entire bank leave loss and gradient unchanged. Increasing
the count of distinct harder negatives can still change the objective.

The existing optimizer performs **gradient ascent**, so integration is:

    objective = image_objective - beta * L_text

`image_objective` already equals negative image cross entropy. Adding positive
`L_text` here would reverse the intended direction. Existing momentum, clipping
and image loss are unchanged.

## Run and inspect

From this directory, the CLI defaults enable semantic mode, `middle_last_mean`,
paired loss, beta=0.3, tau=0.2, margin=0.1, mass=1 and alignment_weight=1. These are
starting hyperparameters, not experimentally validated optima.

```bash
python generate_adversarial_examples_MPCAttack.py --cle_data_path ../../datasets/resources/images/bigscale --tgt_data_path ../../datasets/resources/images/target_images --output ./semantic_output --caption_max_new_tokens 1536
```

To inspect caption/negative banks without image optimization:

```bash
python generate_adversarial_examples_MPCAttack.py --cle_data_path ../../datasets/resources/images/bigscale --tgt_data_path ../../datasets/resources/images/target_images --output ./semantic_banks --stage12_only
```

For the prior image-only baseline:

```bash
python generate_adversarial_examples_MPCAttack.py --cle_data_path ../../datasets/resources/images/bigscale --tgt_data_path ../../datasets/resources/images/target_images --no-semantic_pipeline --negative_loss_kind bank --negative_loss_weight 0 --negative_loss_margin 0 --output ./legacy_output
```

Old programmatic callers without the new settings retain their legacy behavior.
The paired loss requires semantic mode because legacy results have no parent
mapping. Literal replacement mode is available through the legacy pipeline.

Saved `caption_banks/*.json` additionally contains `semantic_concepts`,
`negative_positive_indices`, `negative_edits` (including review and parent text),
and `text_layer_metadata`. Existing bank vectors, shapes and legacy fields remain.

CPU checks need Torch, Torchvision and Transformers, but no model downloads:

```bash
python -B test_semantic_optimization.py -v
python -B -m unittest test_layer_embedding_ablation test_token_embedding_ablation -v
python -B test_caption_pipeline.py
python -B test_negative_loss.py
```

The tests establish mathematical and integration properties, not fluent output
quality from a real LLM or improved ASR. The comparison should keep the cohort,
surrogates, perturbation budget, steps, caption prompt and judge fixed, with
separate ablations for semantic negatives, layer mixing and paired loss.
