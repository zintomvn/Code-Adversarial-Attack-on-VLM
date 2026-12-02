"""MoLab-only FGV2 target-anchor attack, fixed OSRT beta1 and ten views."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile

import torch

from augment import photometric, sit, spatial_views, full_transform
from core import (unit, orthogonal_source, dynamic_weights, gradient_cosine,
                  target_anchors, anchor_loss, project_fg_gradient, GradientBalance,
                  counterfactual_update)
from phrases import load_parser, extract_queries, parser_identity

CONFIG_IDS=("FGV2_anchor",)
FULL_SCALES=(.85,.95,1.,1.05,1.15)
CROP_SCALES=(.25,.5,1.,2.,4.)
DIAGNOSTIC_STEPS={1,50,100,150,200,250,300}


def tensor_data(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value,dict):
        return {key:tensor_data(item) for key,item in value.items()}
    return value


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def molab_guard(acknowledged):
    # Explicit location acknowledgement is required in addition to Linux+CUDA.
    # Import/CPU tensor unit tests do not call this or instantiate any model.
    if not acknowledged or sys.platform != 'linux':
        raise RuntimeError('Model execution is restricted to MoLab Linux; pass --molab inside MoLab')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('MoLab CUDA GPU required')


def seed_for(seed, pair, step, purpose):
    return int.from_bytes(hashlib.sha256(f'{seed}:{pair}:{step}:{purpose}'.encode()).digest()[:4], 'big')


def read_inputs(path, bank_path, pairs):
    import numpy as np
    import torch
    from PIL import Image
    bank = json.loads(bank_path.read_bytes())
    if bank.get('model') != 'llava-hf/llava-1.5-7b-hf':
        raise ValueError('Expected independent LLaVA caption bank')
    if bank.get('revision') != 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9':
        raise ValueError('LLaVA bank revision mismatch')
    result = []
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read('audit_manifest.json'))
        if [row['pair_id'] for row in manifest['pairs']] != list(range(50)):
            raise ValueError('Expected exact FOA pair IDs0000..0049')
        for row in manifest['pairs']:
            pid = row['pair_id']
            if pid not in pairs:
                continue
            images, captions, receipts = {}, {}, {}
            for role in ('source', 'target'):
                member = row['images'][role]['path']
                raw = archive.read(member)
                digest = sha(raw)
                if digest != row['images'][role]['sha256'] or bank['rows'][member]['image_sha256'] != digest:
                    raise ValueError(f'Image/bank hash mismatch {member}')
                with Image.open(io.BytesIO(raw)) as image:
                    if image.mode != 'RGB' or image.size != (224, 224):
                        raise ValueError(member)
                    array = np.asarray(image).copy()
                images[role] = torch.from_numpy(array).permute(2, 0, 1).float()[None]
                captions[role] = [caption['text'] for caption in bank['rows'][member]['captions']]
                if len(captions[role]) != 5 or len(set(captions[role])) != 5:
                    raise ValueError('Exactly five distinct captions needed')
                receipts[role] = {'member': member, 'sha256': digest, 'rgb_sha256': sha(array.tobytes())}
            result.append({'pair_id': pid, 'images': images, 'captions': captions, 'inputs': receipts})
    if {row['pair_id'] for row in result} != set(pairs):
        raise ValueError('Requested pair missing')
    return result


def image_save(tensor, path):
    from PIL import Image
    pixels = tensor.detach().clamp(0, 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)
    return sha(path.read_bytes())


def verify_saved_delta(path, source, epsilon=16):
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as image:
        pixels = torch.from_numpy(np.asarray(image.convert('RGB')).copy()).permute(2, 0, 1)[None]
    maximum = int((pixels.short() - source.detach().cpu().short()).abs().max())
    if maximum > epsilon:
        raise ValueError(f'Saved PNG violates pixel budget: {maximum}>{epsilon}')
    return maximum


def encode_targets(models,row,device,nlp):
    source,target=(row["images"][role].to(device) for role in ("source","target"))
    queries,extraction=extract_queries(row["captions"]["target"],nlp)
    cache=[]
    audit={"schema":"osrt-fgv2-fact-audit-v1","pair_id":row["pair_id"],
           "inputs":row["inputs"],"captions":row["captions"],"queries":queries,
           "extraction":extraction,"negative_queries":[],"negative_policy":"none; OSRT retained",
           "target_calibration":[]}
    with torch.no_grad():
        for model in models:
            source_centroid,_=model.text(row["captions"]["source"])
            target_centroid,_=model.text(row["captions"]["target"])
            source_global,_=model.image(source)
            target_global,projected,hidden=model.image(target,include_local=True)
            q,_=model.phrases([query["text"] for query in queries])
            anchors=target_anchors(target_global,projected,hidden,q)
            base=torch.tensor([query["base_weight"] for query in queries],device=device)
            self_loss,self_components=anchor_loss(target_global,projected,hidden,q,anchors,base)
            cache.append({"centroid":target_centroid,"source":unit(.6*source_global+.4*source_centroid),
                          "fixed_target":unit(.6*target_global+.4*target_centroid),
                          "target_global":target_global,"target_projected":projected,
                          "target_hidden":hidden,"identity_anchors":anchors,
                          "queries":q,"base_weights":base})
            audit["target_calibration"].append({"model":model.repo,"revision":model.revision,
                "query_ids":[query["query_id"] for query in queries],
                "global_reference":tensor_data(anchors["global_reference"]),
                "local_reference":tensor_data(anchors["local_reference"]),
                "attention":tensor_data(anchors["attention"]),
                "calibration":tensor_data(anchors["calibration"]),
                "text_selection_attention":tensor_data(anchors["text_selection_attention"]),
                "text_selection_calibration":tensor_data(anchors["text_selection_calibration"]),
                "target_self_loss":float(self_loss),
                "target_self_anchor_distance_max":float(self_components["anchor_distance"].max()),
                "target_self_global_gap_max":float(self_components["global_gap"].max()),
                "target_self_local_gap_max":float(self_components["local_gap"].max()),
                "self_match":{"loss":float(self_loss),
                              "anchor_distance_max":float(self_components["anchor_distance"].max()),
                              "global_floor_max":float(self_components["global_floor"].max()),
                              "local_floor_max":float(self_components["local_floor"].max())},
                "hidden_anchor_dimension":anchors["hidden_anchor"].shape[-1]})
    row["fact_audit"]=audit
    return source,target,cache


def fixed_distance(models, pixels, cache):
    import torch
    with torch.no_grad():
        distances = [float(1 - (model.image(pixels)[0] * target['fixed_target']).sum())
                     for model, target in zip(models, cache)]
    return sum(distances) / len(distances), distances


def full_view(image,pair_id,step,photo_index,seed):
    if photo_index==2:
        return image,{"identity":True,"scale":1.,"gains":[1.,1.,1.],"transform":{},
                      "clipped_low_fraction":0.,"clipped_high_fraction":0.}
    rng=random.Random(seed_for(seed,pair_id,step,f"mild_photo:{photo_index}"))
    gains=[rng.uniform(.95,1.05) for _ in range(3)]
    scale=FULL_SCALES[photo_index]
    operations=["resize","blur","gamma","noise"]
    random.Random(seed_for(seed,pair_id,step,"permutation")).shuffle(operations)
    operation=dict(zip((0,1,3,4),operations))[photo_index]
    with torch.no_grad():
        raw=image*image.new_tensor(gains).reshape(1,3,1,1)*scale
        low=float((raw<0).float().mean())
        high=float((raw>255).float().mean())
    view=photometric(image,scale,gains)
    view,transform=full_transform(view,operation,
        random.Random(seed_for(seed,pair_id,step,f"full:{photo_index}")))
    return view,{"identity":False,"scale":scale,"gains":gains,"transform":transform,
                 "clipped_low_fraction":low,"clipped_high_fraction":high}


def attack_pair(models,source,target,cache,config_id,pair_id,args,directory):
    delta=torch.zeros_like(source,requires_grad=True)
    initial_distance,_=fixed_distance(models,source,cache)
    previous_distance=best_distance=initial_distance
    best_image=source.detach().clone()
    histories=[None]*5
    balance=GradientBalance()
    began=time.perf_counter()
    trace=directory/"trajectory.jsonl"
    overshoot_count=0
    for step in range(args.steps):
        torch.manual_seed(seed_for(args.seed,pair_id,step,"views"))
        torch.cuda.manual_seed_all(seed_for(args.seed,pair_id,step,"views"))
        source_views=spatial_views(source+delta,seed_for(args.seed,pair_id,step,"source"))
        target_views=spatial_views(target,seed_for(args.seed,pair_id,step,"target"))
        with torch.no_grad():
            target_global_rows=[]
            for spatial_index,(target_view,_) in enumerate(target_views):
                features=[]
                for model,cached in zip(models,cache):
                    image=(cached["target_global"] if spatial_index==0 else model.image(target_view)[0])
                    fused=unit(.6*image+.4*cached["centroid"])
                    features.append((fused,orthogonal_source(cached["source"],fused)))
                target_global_rows.append(features)
        gradients={name:torch.zeros_like(source) for name in ("G","O","FG")}
        values={name:0. for name in gradients}
        view_logs=[]
        for photo_index in range(5):
            with torch.no_grad():
                if photo_index==2:
                    anchors=[cached["identity_anchors"] for cached in cache]
                    target_transform_log={"identity":True,"scale":1.,"gains":[1.,1.,1.],"transform":{}}
                else:
                    target_mild,target_transform_log=full_view(target,pair_id,step,photo_index,args.seed)
                    anchors=[]
                    for model,cached in zip(models,cache):
                        tg,tp,th=model.image(target_mild,include_local=True)
                        anchors.append(target_anchors(tg,tp,th,cached["queries"]))
                    del target_mild,tg,tp,th
            for spatial_index,(spatial,box) in enumerate(source_views):
                sit_log=[]
                if spatial_index==0:
                    view,transform_log=full_view(spatial,pair_id,step,photo_index,args.seed)
                else:
                    rng=random.Random(seed_for(args.seed,pair_id,step,f"photo:{photo_index}"))
                    gains=[rng.uniform(.5,1.5) for _ in range(3)]
                    scale=CROP_SCALES[photo_index]
                    with torch.no_grad():
                        raw=spatial*spatial.new_tensor(gains).reshape(1,3,1,1)*scale
                        low=float((raw<0).float().mean())
                        high=float((raw>255).float().mean())
                    view=photometric(spatial,scale,gains)
                    with torch.random.fork_rng(devices=[source.device.index or 0] if source.is_cuda else []):
                        torch.manual_seed(seed_for(args.seed,pair_id,step,f"sit_tensor:{photo_index}"))
                        view,sit_log=sit(view,random.Random(seed_for(args.seed,pair_id,step,f"sit:{photo_index}")))
                    transform_log={"identity":False,"scale":scale,"gains":gains,"transform":{},
                                   "clipped_low_fraction":low,"clipped_high_fraction":high}
                per_model,rewards,scalar_rows=[],[],[]
                for model_index,(model,cached) in enumerate(zip(models,cache)):
                    image,projected,hidden=model.image(view,include_local=True)
                    fused,direction=target_global_rows[spatial_index][model_index]
                    losses={"G":1-(image*fused).sum(),"O":(image*direction).sum()}
                    evidence={}
                    if spatial_index==0:
                        losses["FG"],components=anchor_loss(image,projected,hidden,cached["queries"],
                                                            anchors[model_index],cached["base_weights"])
                        if step+1 not in DIAGNOSTIC_STEPS:
                            components={key:value for key,value in components.items()
                                        if key not in ("attention","target_attention","target_text_selection_attention")}
                        evidence=tensor_data(components)
                        del components
                    component_gradients={}
                    for name,loss in losses.items():
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError(f"Nonfinite {name} loss")
                        component_gradients[name]=torch.autograd.grad(loss,delta,retain_graph=True)[0].detach()
                    scalar_rows.append({"losses":{k:float(v.detach()) for k,v in losses.items()},
                                        "evidence":evidence})
                    per_model.append(component_gradients)
                    rewards.append(float((image*fused).sum().detach()))
                    del image,projected,hidden,losses,component_gradients
                weights=dynamic_weights(rewards,histories[photo_index])
                histories[photo_index]=rewards
                view_gradient={name:torch.zeros_like(source) for name in gradients}
                for model_index,(weight,components) in enumerate(zip(weights,per_model)):
                    for name,grad in components.items():
                        factor=(1/(10*len(models)) if name=="O" else
                                1/(5*len(models)) if name=="FG" else weight/10)
                        gradients[name]+=factor*grad
                        view_gradient[name]+=factor*grad
                        values[name]+=factor*scalar_rows[model_index]["losses"][name]
                view_logs.append({"photo_index":photo_index,"spatial_index":spatial_index,
                    "source_box":box,"target_box":target_views[spatial_index][1],
                    "scale":transform_log["scale"],"gains":transform_log["gains"],
                    "identity":transform_log["identity"],"full_transform":transform_log["transform"],
                    "clipped_low_fraction":transform_log["clipped_low_fraction"],
                    "clipped_high_fraction":transform_log["clipped_high_fraction"],"sit":sit_log,
                    "paired_target_transform":target_transform_log if spatial_index==0 else None,
                    "surrogate_weights":weights,"components_by_surrogate":scalar_rows,
                    "gradient_aggregate_contribution_l2":{key:float(value.norm()) for key,value in view_gradient.items()}})
                del per_model,view_gradient,view
        projected_fg,projection=project_fg_gradient(gradients["FG"],gradients["G"])
        coefficient,controller_log=balance.weight(gradients["G"],projected_fg)
        without_fg=gradients["G"]+gradients["O"]
        actual_fg=coefficient*projected_fg
        update_gradient=without_fg+actual_fg
        if not bool(torch.isfinite(update_gradient).all()):
            raise FloatingPointError("Nonfinite actual update gradient")
        cf,hypothetical_without,updated=counterfactual_update(source,delta,without_fg,update_gradient)
        if step+1 in DIAGNOSTIC_STEPS:
            cf["distance_without_fg"],_=fixed_distance(models,source+hypothetical_without,cache)
            cf["distance_with_fg"],_=fixed_distance(models,source+updated,cache)
        with torch.no_grad():
            delta.copy_(updated)
        distance,distances=fixed_distance(models,source+delta,cache)
        overshoot=distance>previous_distance+1e-8
        overshoot_count+=int(overshoot)
        if distance<best_distance:
            best_distance,best_image=distance,(source+delta).detach().clone()
        weighted={"G":values["G"],"O":values["O"],"FG":coefficient*values["FG"]}
        accounting=update_gradient-(gradients["G"]+gradients["O"]+coefficient*projected_fg)
        row={"pair_id":pair_id,"arm":config_id,"config_id":config_id,"step":step+1,
             "fingerprint":args.fingerprint,"elapsed_seconds":time.perf_counter()-began,
             "beta":1.,"raw_losses":values,"weighted_losses":weighted,
             "raw_weighted_scalar_objective":sum(weighted.values()),
             "total_loss":sum(weighted.values()),
             "update_rule":"g_G+g_OSRT+lambda*project_conflict(g_FG,g_G)",
             "total_loss_gradient_is_update_gradient":not projection["conflict"],
             "projection":projection,"fg_coefficient":coefficient,"balance":controller_log,
             "gradient_raw_l2":{key:float(value.norm()) for key,value in gradients.items()},
             "gradient_projected_fg_l2":float(projected_fg.norm()),
             "gradient_weighted_l2":{"G":float(gradients["G"].norm()),"O":float(gradients["O"].norm()),
                                     "FG":float(actual_fg.norm())},
             "gradient_total_l2":float(update_gradient.norm()),
             "gradient_accounting_residual_l2":float(accounting.norm()),
             "gradient_pairs":{a+"_"+b:{"cosine":gradient_cosine(gradients[a],gradients[b]),
                                        "dot":float((gradients[a]*gradients[b]).sum())}
                                for a,b in (("G","O"),("G","FG"),("O","FG"))},
             "gradient_projected_fg_osrt_cosine":gradient_cosine(projected_fg,gradients["O"]),
             "gradient_total_global_cosine":gradient_cosine(update_gradient,gradients["G"]),
             "gradient_total_osrt_cosine":gradient_cosine(update_gradient,gradients["O"]),
             "gradient_nonzero_pixel_fraction":float((update_gradient.abs().sum(1)>0).float().mean()),
             "counterfactual_fg":cf,"fixed_distance_before":previous_distance,
             "fixed_distance_after":distance,"fixed_distance_by_surrogate":distances,
             "best_distance":best_distance,"overshoot":overshoot,"overshoot_count":overshoot_count,
             "linf_pixel":float(delta.detach().abs().max()),"delta_l2":float(delta.detach().norm()),
             "delta_bound_fraction":float((delta.detach().abs()>=16-1e-6).float().mean()),
             "views":view_logs,"global_view_count":10,"fg_view_count":5,
             "query_audit_sha256":args.query_audit_sha256}
        with trace.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
            stream.flush()
        previous_distance=distance
        if step==0 or (step+1)%10==0 or step+1==args.steps:
            print(json.dumps({"event":"step","config":config_id,"pair":pair_id,"step":step+1,
                              "seconds":row["elapsed_seconds"],"distance":distance,"fg_coefficient":coefficient}),flush=True)
    final_sha=image_save(source+delta,directory/"adv.png")
    best_sha=image_save(best_image,directory/"best_anchor.png")
    return {"adv_sha256":final_sha,"best_anchor_sha256":best_sha,
            "final_distance":previous_distance,"initial_distance":initial_distance,
            "best_distance":best_distance,"overshoot_count":overshoot_count,
            "elapsed_seconds":time.perf_counter()-began,"steps":args.steps,
            "linf_pixel":float(delta.detach().abs().max()),
            "saved_png_linf_pixel":verify_saved_delta(directory/"adv.png",source),
            "best_anchor_saved_png_linf_pixel":verify_saved_delta(directory/"best_anchor.png",source),
            "query_audit_sha256":args.query_audit_sha256}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-zip', type=Path, required=True)
    parser.add_argument('--caption-bank', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--config-ids', nargs='+', choices=CONFIG_IDS, default=list(CONFIG_IDS))
    parser.add_argument('--pairs', nargs='+', type=int, default=list(range(20)))
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--temperature', type=float, default=.5)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--molab', action='store_true')
    parser.add_argument('--allow-downloads', action='store_true')
    args = parser.parse_args(argv)
    molab_guard(args.molab)
    if len(set(args.pairs)) != len(args.pairs) or any(p < 0 or p >= 50 for p in args.pairs):
        raise ValueError('Pair IDs must be unique within 0..49')
    if args.steps < 1 or args.temperature != .5:
        raise ValueError('Positive steps and fixed calibrated-attention temperature0.5 required')
    import torch
    from models import baseline, load_surrogates
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows=read_inputs(args.input_zip,args.caption_bank,args.pairs)
    nlp=load_parser()

    protocol = {'schema': 'osrt-fgv2-attack-v1', 'input_sha256': sha(args.input_zip.read_bytes()),
                'caption_bank_sha256': sha(args.caption_bank.read_bytes()), 'steps': args.steps,
                'seed': args.seed, 'temperature': args.temperature, 'epsilon_pixel': 16, 'alpha_pixel': 1,
                'fusion_image_weight': .6, 'momentum': 0., 'views': 10,
                'fg_views': 5, 'beta': 1., 'config': json.loads((Path(__file__).parent/'config_n20.json').read_text()),
                'configs': args.config_ids, 'pair_ids': args.pairs,
                'parser': parser_identity(nlp), 'negative_policy': 'none'}
    code_root = Path(__file__).parent
    protocol['runtime'] = {'python': sys.version, 'torch': torch.__version__,
        'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(args.device),
        'gpu_memory_bytes': torch.cuda.get_device_properties(args.device).total_memory,
        'compute_dtype': 'float32', 'platform': sys.platform}
    protocol['code_sha256'] = {str(path.relative_to(code_root)).replace('\\', '/'): sha(path.read_bytes())
                               for path in sorted(code_root.rglob('*.py'))
                               if '__pycache__' not in path.parts}
    protocol['model_revisions'] = {repo: specification[0] for repo, specification
                                   in baseline().CLIP_SNAPSHOTS.items()}
    protocol['fingerprint'] = sha(json.dumps(protocol, sort_keys=True).encode())
    args.fingerprint = protocol['fingerprint']
    receipt_path = args.output_dir / 'protocol.json'
    if receipt_path.exists() and json.loads(receipt_path.read_text()) != protocol:
        raise ValueError('Output directory belongs to a different protocol')
    atomic_json(receipt_path, protocol)
    models = load_surrogates(args.device, args.allow_downloads)
    index_path = args.output_dir / 'attack_index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {
        'schema': 'osrt-fgv2-attack-index-v1', 'protocol': protocol, 'runs': []}
    for row in rows:
        source, target, cache = encode_targets(models, row, args.device, nlp)
        audit_path = args.output_dir / 'fact_audit' / f"{row['pair_id']:04d}.json"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(audit_path, row['fact_audit'])
        args.query_audit_sha256=sha(audit_path.read_bytes())
        clean_paths = {}
        for role in ('source', 'target'):
            clean_path = args.output_dir / 'clean' / role / f"{row['pair_id']:04d}.png"
            clean_path.parent.mkdir(parents=True, exist_ok=True)
            image_save(row['images'][role], clean_path)
            clean_paths[role] = str(clean_path.resolve())
        for config_id in args.config_ids:
            directory = args.output_dir / config_id / f"{row['pair_id']:04d}"
            directory.mkdir(parents=True, exist_ok=True)
            receipt_path = directory / 'receipt.json'
            if receipt_path.exists():
                old = json.loads(receipt_path.read_text())
                if old.get('fingerprint') != protocol['fingerprint']:
                    raise ValueError('Pair receipt protocol mismatch')
                if old.get('status') == 'complete' and sha((directory / 'adv.png').read_bytes()) == old['adv_sha256']:
                    saved_audit=directory / 'fact_audit.json'
                    if not saved_audit.exists() or sha(saved_audit.read_bytes())!=old.get('query_audit_sha256'):
                        raise ValueError('Completed checkpoint fact audit missing or corrupted')
                    # Repair the tiny crash window between pair receipt and index
                    # commit. Rebuilding this row is idempotent and model-free.
                    if not any((run['pair_id'], run['config_id']) == (row['pair_id'], config_id)
                               for run in index['runs']):
                        index['runs'].append({'config_id': config_id, 'pair_id': row['pair_id'],
                            'source_path': clean_paths['source'], 'target_path': clean_paths['target'],
                            'adversarial_path': str((directory / 'adv.png').resolve()),
                            'receipt_path': str(receipt_path.resolve()), **old})
                        atomic_json(index_path, index)
                    continue
            atomic_json(directory / 'fact_audit.json', row['fact_audit'])
            # Interrupted pairs restart from step0 with a fresh trace. They do not
            # claim exact trajectory resume without saving optimizer/RNG state.
            trace = directory / 'trajectory.jsonl'
            if trace.exists():
                trace.rename(directory / f'trajectory_interrupted_{time.time_ns()}.jsonl')
            receipt = {'status': 'running', 'fingerprint': protocol['fingerprint'],
                       'pair_id': row['pair_id'], 'config_id': config_id, 'inputs': row['inputs'],
                       'source_sha256': sha(Path(clean_paths['source']).read_bytes()),
                       'target_sha256': sha(Path(clean_paths['target']).read_bytes()),
                       'input_rgb_sha256': {role: row['inputs'][role]['rgb_sha256']
                                            for role in ('source', 'target')},
                       'models': [{'repo': model.repo, 'revision': model.revision} for model in models],
                       'query_audit_sha256':args.query_audit_sha256}
            atomic_json(receipt_path, receipt)
            try:
                result = attack_pair(models, source, target, cache, config_id, row['pair_id'], args, directory)
                receipt.update(result, status='complete')
                receipt['saved_image_sha256'] = {'source': receipt['source_sha256'],
                    'target': receipt['target_sha256'], 'adversarial': receipt['adv_sha256']}
            except Exception as error:
                receipt.update(status='failed', error=f'{type(error).__name__}: {error}')
                atomic_json(receipt_path, receipt)
                raise
            atomic_json(receipt_path, receipt)
            index['runs'] = [run for run in index['runs'] if
                             (run['pair_id'], run['config_id']) != (row['pair_id'], config_id)]
            index['runs'].append({'config_id': config_id, 'pair_id': row['pair_id'], 'status': 'complete',
                                  'source_path': clean_paths['source'], 'target_path': clean_paths['target'],
                                  'adversarial_path': str((directory / 'adv.png').resolve()),
                                  'receipt_path': str(receipt_path.resolve()), **result})
            atomic_json(index_path, index)
            print(json.dumps({'event': 'pair_complete', 'config': config_id, 'pair': row['pair_id'],
                              **result}), flush=True)
        del source, target, cache
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
