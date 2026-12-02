"""Depth ablations using unchanged native encoder heads and preprocessing.

Temporary hooks replace the last raw block state with selected earlier states
or their arithmetic mean. Native final norms, projections, pooling and InternVL
pixel shuffle remain in their existing forward path. No head is retrained.
"""
from contextlib import AbstractContextManager
from collections.abc import Mapping
import math
import torch
from caption_pipeline import SurrogateTextEncoder

LAYER_MODES=('last','middle','middle_mean','middle_last_mean','middle_band_last_mean')
ARMS={'baseline_last':('last','last')}
ARMS.update({'text_'+m:(m,'last') for m in LAYER_MODES[1:]})
ARMS.update({'image_'+m:('last',m) for m in LAYER_MODES[1:]})


def layer_indices(depth,mode):
    if depth<1 or mode not in LAYER_MODES:
        raise ValueError('Positive transformer depth and a known layer mode are required')
    ratios={'last':[1.], 'middle':[.5], 'middle_mean':[.25,.5,.75],
            'middle_last_mean':[.5,1.], 'middle_band_last_mean':[.25,.5,.75,1.]}[mode]
    return sorted({max(1,min(depth,math.ceil(depth*r))) for r in ratios})


def tower_blocks(tower):
    for path in ('encoder.layers','encoder.layer','transformer.layers','layers'):
        value=tower
        for name in path.split('.'):
            value=getattr(value,name,None)
            if value is None: break
        if isinstance(value,(torch.nn.ModuleList,list,tuple)) and len(value):
            return list(value)
    raise TypeError(f'Cannot locate transformer blocks on {type(tower).__name__}')


def image_towers(backbones,internvl,dino):
    towers=[(f'clip_{i}_vision',tower_blocks(extractor.model.vision_model)) for i,extractor in enumerate(backbones)]
    candidates=[getattr(internvl.model,'vision_tower',None),
                getattr(getattr(internvl.model,'model',None),'vision_tower',None)]
    vision=next((v for v in candidates if v is not None),None)
    if vision is None: raise TypeError('InternVL vision tower not found; refusing to select language-model blocks')
    config=getattr(internvl.model,'config',None)
    feature_layer=getattr(config,'vision_feature_layer',-1)
    if feature_layer not in (-1,None):
        raise ValueError('InternVL native feature selection must use its last vision block')
    return towers+[('internvl_vision',tower_blocks(vision)),('dinov2_vision',tower_blocks(dino.model))]


def _hidden(output):
    if isinstance(output,torch.Tensor): return output
    if isinstance(output,(tuple,list)) and output and isinstance(output[0],torch.Tensor): return output[0]
    if isinstance(output,Mapping) and isinstance(output.get('last_hidden_state'),torch.Tensor):
        return output['last_hidden_state']
    raise TypeError(f'Unsupported transformer block output: {type(output).__name__}')


def _replace_hidden(output,value):
    if isinstance(output,torch.Tensor): return value
    if isinstance(output,tuple): return (value,)+output[1:]
    if isinstance(output,list): return [value]+output[1:]
    if isinstance(output,Mapping):
        values=dict(output);values['last_hidden_state']=value
        return type(output)(**values) if type(output) is not dict else values
    raise TypeError('Unsupported transformer block output')


class LayerMixer(AbstractContextManager):
    def __init__(self,towers,mode):
        self.towers=list(towers)
        self.mode=mode
        self.handles=[]
        self.frames=[]
        self.metadata=[dict(tower=name,depth=len(blocks),selected_blocks=layer_indices(len(blocks),mode))
                       for name,blocks in self.towers]

    def __enter__(self):
        if self.handles: raise RuntimeError('Layer mixer is already active')
        if self.mode=='last': return self  # exact native forward, no hooks
        try:
            for (name,blocks),meta in zip(self.towers,self.metadata):
                selected=meta['selected_blocks']
                frame={};self.frames.append(frame)
                def make_hook(index,depth,selected,frame):
                    def hook(module,inputs,output):
                        if index in selected:
                            frame[index]=_hidden(output).clone()  # preserves input gradients
                        if index==depth:
                            if any(i not in frame for i in selected):
                                raise RuntimeError('Selected earlier blocks were not captured')
                            values=[frame[i] for i in selected]
                            if len(values)==1: mixed=values[0]
                            else: mixed=torch.stack([v.float() for v in values]).mean(0).to(values[0].dtype)
                            frame.clear()
                            return _replace_hidden(output,mixed)
                        return None
                    return hook
                for index in sorted(set(selected+[len(blocks)])):
                    self.handles.append(blocks[index-1].register_forward_hook(make_hook(index,len(blocks),selected,frame)))
        except Exception:
            self.__exit__(None,None,None)
            raise
        return self

    def __exit__(self,exc_type,exc,traceback):
        for handle in self.handles: handle.remove()
        self.handles.clear()
        for frame in self.frames: frame.clear()
        self.frames.clear()
        return False


class LayerTextEncoder:
    def __init__(self,extractors):
        self.extractors=list(extractors)
        self.native=SurrogateTextEncoder(self.extractors)
        self.towers=[(f'clip_{i}_text',tower_blocks(e.model.text_model)) for i,e in enumerate(self.extractors)]

    @torch.no_grad()
    def encode(self,texts,mode='last'):
        with LayerMixer(self.towers,mode):
            return self.native.encode(texts)

    def describe(self,mode):
        return LayerMixer(self.towers,mode).metadata
