"""FGv2 visual anchor only. No global/local floor is evaluated."""
import hashlib
import json
import random
import torch
from core import unit,calibrated_attention,fact_weights
from augment import photometric,full_transform
from phrases import extract_queries

BANK_SHA='77cc37c0e043355bdeb4c53d47c6e502e7745e7aef6c34697e2102bbc50ed2fa'
SCALES=(.85,.95,1.,1.05,1.15)


def seed_for(pair,step,purpose):
    return int.from_bytes(hashlib.sha256(f'0:{pair}:{step}:{purpose}'.encode()).digest()[:4],'big')


def full_view(image,pair,step,index):
    if index==2:
        return image,dict(identity=True,scale=1.,gains=[1.,1.,1.],transform={})
    rng=random.Random(seed_for(pair,step,f'mild_photo:{index}'))
    gains=[rng.uniform(.95,1.05) for _ in range(3)]
    operations=['resize','blur','gamma','noise']
    random.Random(seed_for(pair,step,'permutation')).shuffle(operations)
    operation=dict(zip((0,1,3,4),operations))[index]
    result=photometric(image,SCALES[index],gains)
    result,transform=full_transform(result,operation,random.Random(seed_for(pair,step,f'full:{index}')))
    return result,dict(identity=False,scale=SCALES[index],gains=gains,transform=transform)


@torch.no_grad()
def reference(projected,hidden,queries):
    selection,selection_log=calibrated_attention(unit(queries)@unit(projected).T,fallback_flat=True)
    seed=unit(selection@unit(hidden))
    attention,attention_log=calibrated_attention(seed@unit(hidden).T,fallback_flat=True)
    return dict(seed=seed.detach(),hidden=unit(attention@unit(hidden)).detach(),
                text_attention=selection,attention=attention,
                text_calibration=selection_log,calibration=attention_log)


def loss(hidden,ref,base):
    attention,stats=calibrated_attention(ref['seed'].detach()@unit(hidden).T,fallback_flat=True)
    pooled=unit(attention@unit(hidden))
    distances=(1-(pooled*ref['hidden'].detach()).sum(-1)).clamp_min(0)
    weights,weight_stats=fact_weights(distances,base)
    total=(distances*weights).sum()
    return total,dict(query_losses=distances,anchor_distance=distances,fact_weights=weights,
        fact_weight_factors=weight_stats['factor'],attention=attention,
        attention_normalized_entropy=stats['normalized_entropy'],attention_flat=stats['flat'],
        target_attention=ref['attention'],target_attention_normalized_entropy=ref['calibration']['normalized_entropy'],
        target_text_selection_flat=ref['text_calibration']['flat'])


def tensor_data(value):
    if torch.is_tensor(value):return value.detach().cpu().tolist()
    if isinstance(value,dict):return {k:tensor_data(v) for k,v in value.items()}
    return value


def read_bank(path,rows):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BANK_SHA:raise ValueError('FG bank SHA mismatch')
    bank=json.loads(raw)
    if bank['model']!='llava-hf/llava-1.5-7b-hf' or bank['revision']!='b234b804b114d9e37bb655e11cbbb5f5e971b7a9':
        raise ValueError('FG independent bank model/revision mismatch')
    for row in rows:
        member=f"images/target/{row['pair_id']:04d}.png"
        record=bank['rows'][member]
        if record['image_sha256']!=row['inputs']['target']['sha256']:
            raise ValueError('FG bank target input SHA mismatch')
        captions=[c['text'] for c in record['captions']]
        if len(captions)!=5 or len(set(captions))!=5:raise ValueError('Expected five distinct FG captions')
        row['fg_captions']=captions


@torch.no_grad()
def encode(models,target,captions,nlp):
    queries,extraction=extract_queries(captions,nlp)
    cache=[];audit=dict(queries=queries,captions=captions,extraction=extraction,models=[])
    for model in models:
        _,projected,hidden=model.image(target,include_local=True)
        q,_=model.phrases([query['text'] for query in queries])
        base=target.new_tensor([query['base_weight'] for query in queries])
        ref=reference(projected,hidden,q)
        self_loss,self_log=loss(hidden,ref,base)
        if float(self_loss)>1e-6:raise ValueError('Target self-match failed')
        cache.append(dict(queries=q,base=base,identity=ref))
        audit['models'].append(dict(repo=model.repo,revision=model.revision,
            self_match_loss=float(self_loss),reference=tensor_data(ref)))
    return cache,audit


def gradient(models,source,target,delta,cache,pair,step,enabled=True):
    result=torch.zeros_like(source);value=0.;logs=[]
    if not enabled:return result,value,logs
    for index in range(5):
        adv,transform=full_view(source+delta,pair,step,index)
        target_view,target_transform=full_view(target,pair,step,index)
        for model,cached in zip(models,cache):
            with torch.no_grad():
                if index==2:ref=cached['identity']
                else:
                    _,p,h=model.image(target_view,include_local=True)
                    ref=reference(p,h,cached['queries'])
            _,_,hidden=model.image(adv,include_local=True)
            scalar,evidence=loss(hidden,ref,cached['base'])
            grad=torch.autograd.grad(scalar,delta,retain_graph=True)[0].detach()
            result+=grad/15;value+=float(scalar.detach())/15
            if step+1 not in {1,50,100,150,200,250,300}:
                evidence={k:v for k,v in evidence.items() if k not in ('attention','target_attention')}
            logs.append(dict(view=index,model=model.repo,transform=transform,target_transform=target_transform,
                             loss=float(scalar.detach()),evidence=tensor_data(evidence)))
    return result,value,logs
