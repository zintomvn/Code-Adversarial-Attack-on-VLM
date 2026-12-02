"""Pinned independent five-caption target bank; no parser or model loading."""
import hashlib
import json
from core import unit
import torch

FG_BANK_SHA='77cc37c0e043355bdeb4c53d47c6e502e7745e7aef6c34697e2102bbc50ed2fa'


def read_bank(path,rows):
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=FG_BANK_SHA:
        raise ValueError('Five-caption bank SHA mismatch')
    bank=json.loads(payload)
    if bank['model']!='llava-hf/llava-1.5-7b-hf' or bank['revision']!='b234b804b114d9e37bb655e11cbbb5f5e971b7a9':
        raise ValueError('Unexpected independent caption-bank model/revision')
    for row in rows:
        record=bank['rows'][f"images/target/{row['pair_id']:04d}.png"]
        if record['image_sha256']!=row['inputs']['target']['sha256']:
            raise ValueError('Five-caption bank image provenance mismatch')
        captions=[entry['text'] for entry in record['captions']]
        if len(captions)!=5 or len(set(captions))!=5:
            raise ValueError('Exactly five distinct independent captions required')
        row['target_five_captions']=captions


@torch.no_grad()
def encode(model,captions):
    inputs=model.tokenizer(captions,padding=True,truncation=False,return_tensors='pt').to(model.device)
    if inputs.input_ids.shape[1]>model.model.config.text_config.max_position_embeddings:
        raise ValueError('Caption exceeds CLIP context; no silent truncation')
    features=model.model.get_text_features(**inputs)
    if hasattr(features,'pooler_output'):
        features=features.pooler_output
    return unit(unit(features).mean(0,keepdim=True)).detach()


def loss(image_feature,centroid):
    return 1-(unit(image_feature)*centroid.detach()).sum()
