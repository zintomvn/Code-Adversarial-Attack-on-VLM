"""Five target-text representations, without altering V4's text encoder.

CLIP's native EOT is trained for image/text alignment. Projecting other final
token states is an experimental pooling rule, not an equivalently trained head.
Contextual states still attend to preceding words under CLIP's causal mask.
"""
from __future__ import annotations
import math
import re
import torch
import torch.nn.functional as F

MODES = ('full_sentence_eot', 'content_mean', 'concept_context_mean',
         'concept_only_eot', 'deleted_concepts_eot')


def literal_spans(text, concepts):
    spans = set()
    for phrase in concepts:
        if not phrase.strip():
            continue
        pattern = r'(?<!\w)' + re.escape(phrase.strip()) + r'(?!\w)'
        spans.update(match.span() for match in re.finditer(pattern, text, re.I))
    return sorted(spans)


def summarize_scores(rows, expected=20):
    valid = [r for r in rows if r.get('status') == 'ok']
    successes = sum(bool(r['success']) for r in valid)
    n = len(valid)
    if n:
        z = 1.959963984540054
        p = successes / n
        center = (p + z*z/(2*n))/(1+z*z/n)
        radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        interval = [center-radius, center+radius]
    else:
        interval = None
    return dict(total=expected, valid=n, coverage=n/expected, successes=successes,
                asr=successes/expected if n == expected else None,
                observed_asr=successes/n if n else None, wilson95=interval)


class TokenEmbeddingEncoder:
    def __init__(self, extractors):
        if not extractors:
            raise ValueError('At least one CLIP backbone required')
        self.extractors = list(extractors)

    @torch.no_grad()
    def encode(self, texts, mode, concepts):
        """Return per-backbone [K,D] vectors and explicit token-selection audits.

        Isolated concepts: average normalized native-EOT phrase vectors per
        caption, then normalize. Other modes normalize one vector per caption.
        The caller averages K caption vectors exactly as V4 does.
        """
        if mode not in MODES or not texts:
            raise ValueError('Unknown mode or empty caption bank')
        features, audits = [], []
        for extractor in self.extractors:
            model, tokenizer = extractor.model, extractor.tokenizer
            if not getattr(tokenizer, 'is_fast', False):
                raise ValueError('A fast tokenizer with character offsets is required')
            vectors, records = [], []
            for text in texts:
                spans = literal_spans(text, concepts)
                matched = list(dict.fromkeys(text[a:b] for a,b in spans))
                encoded = [text]
                lexical_remainder_empty = False
                if mode in ('concept_context_mean', 'concept_only_eot', 'deleted_concepts_eot') and not spans:
                    raise ValueError(f'No selected concept occurs in caption: {text!r}')
                if mode == 'concept_only_eot':
                    encoded = matched
                elif mode == 'deleted_concepts_eot':
                    remainder = list(text)
                    for a,b in spans:
                        remainder[a:b] = [' '] * (b-a)
                    remainder = ' '.join(''.join(remainder).split())
                    # An empty remainder is a legitimate null-text control,
                    # never a fallback to the original sentence. Keep any
                    # literal punctuation and explicitly audit this case.
                    lexical_remainder_empty = not any(c.isalnum() for c in remainder)
                    encoded = [remainder]
                inputs = tokenizer(encoded, padding=True, truncation=True,
                                   max_length=model.config.text_config.max_position_embeddings,
                                   return_tensors='pt', return_offsets_mapping=True)
                offsets = inputs.pop('offset_mapping').tolist()
                inputs = {k:v.to(model.device) for k,v in inputs.items()}
                # CLIPTextTransformer in Transformers 4.57 always returns a
                # ModelOutput and does not accept return_dict; 5.x also works
                # with its default return type.
                output = model.text_model(**inputs)
                states = output.last_hidden_state  # includes final_layer_norm
                if mode in ('full_sentence_eot', 'concept_only_eot', 'deleted_concepts_eot'):
                    projected = model.text_projection(output.pooler_output)
                    projected = F.normalize(projected.float(), dim=-1)
                    vector = projected.mean(dim=0)
                    selected = []
                    eos_id = getattr(tokenizer, 'eos_token_id', None)
                    if eos_id is None:
                        eos_id = model.config.text_config.eos_token_id
                    for row in range(len(encoded)):
                        valid = inputs['attention_mask'][row].bool()
                        positions = ((inputs['input_ids'][row] == eos_id) & valid).nonzero().flatten()
                        if not len(positions):
                            raise ValueError('No valid EOT position')
                        selected.append(int(positions[0]))
                    # Numeric parity is checked for every actual backbone.
                    native = model.get_text_features(**inputs)
                    if not isinstance(native, torch.Tensor):
                        native = native.pooler_output
                    torch.testing.assert_close(projected, F.normalize(native.float(), dim=-1), atol=2e-5, rtol=2e-4)
                else:
                    selected = []
                    for index, (a,b) in enumerate(offsets[0]):
                        if not inputs['attention_mask'][0,index] or b <= a:
                            continue
                        lexical = any(c.isalnum() for c in text[a:b])
                        if lexical and (mode == 'content_mean' or any(a < end and b > start for start,end in spans)):
                            selected.append(index)
                    if not selected:
                        raise ValueError('No selected lexical tokens after truncation')
                    if mode == 'concept_context_mean':
                        for start,end in spans:
                            covered = [offsets[0][i] for i in selected if offsets[0][i][0] < end and offsets[0][i][1] > start]
                            lexical_chars = [j for j in range(start,end) if text[j].isalnum()]
                            if not lexical_chars or any(not any(a <= j < b for a,b in covered) for j in lexical_chars):
                                raise ValueError('Selected concept was truncated or only partially tokenized')
                    vector = model.text_projection(states[0, selected].mean(dim=0)).float()
                if not torch.isfinite(vector).all() or vector.norm() == 0:
                    raise ValueError('Non-finite or zero embedding')
                vectors.append(F.normalize(vector, dim=-1))
                records.append(dict(caption=text, concepts=matched, encoded_texts=encoded,
                    lexical_remainder_empty=lexical_remainder_empty,
                    selected_positions=selected, input_ids=inputs['input_ids'].cpu().tolist(),
                    tokens=[tokenizer.convert_ids_to_tokens(ids) for ids in inputs['input_ids'].cpu().tolist()],
                    offsets=offsets))
            features.append(torch.stack(vectors).detach())
            audits.append(dict(mode=mode, backbone=getattr(model.config, '_name_or_path', ''), captions=records))
        return features, audits
