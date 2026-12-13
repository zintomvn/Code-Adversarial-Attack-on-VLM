"""Exp17 diagnostic only: independent clean geometry audit, pretrained execution in MoLab."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from geometry_metrics import geometry, unit, cross_modal, contribution_concentration, labeled_image_margin

INPUT_SHA = '3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90'
MIN_ROWS_PER_SPLIT = 32
PINNED_MODELS = {
    'openai/clip-vit-base-patch16': '57c216476eefef5ab752ec549e440a49ae4ae5f3',
    'openai/clip-vit-base-patch32': '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268',
    'laion/CLIP-ViT-g-14-laion2B-s12B-b42K': '4b0305adc6802b2632e11cbe6606a9bdd43d35c9',
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def rgb_digest(raw):
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as image:
        array = np.asarray(image.convert('RGB')).copy()
    return sha(array.tobytes()), array


def validate_calibration(manifest_path, benchmark_zip, minimum_per_split=MIN_ROWS_PER_SPLIT):
    """Reject all images in the pinned dev100 archive, exceeding minimum n20 exclusion."""
    raw = benchmark_zip.read_bytes()
    if sha(raw) != INPUT_SHA:
        raise ValueError('Benchmark input ZIP pin differs')
    forbidden = set()
    with ZipFile(io.BytesIO(raw)) as archive:
        for name in archive.namelist():
            if name.lower().endswith(('.png','.jpg','.jpeg','.webp')):
                digest, _ = rgb_digest(archive.read(name))
                forbidden.add(digest)
    if len(forbidden) < 40:
        raise ValueError('Benchmark exclusion inventory must cover at least forty source/target RGB images')
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get('schema') != 'independent-clip-geometry-calibration-v1':
        raise ValueError('Calibration schema differs')
    if manifest.get('caption_source') != 'independent_llava' or not manifest.get('caption_provenance'):
        raise ValueError('Independent LLaVA caption source and provenance required')
    if not manifest.get('dataset_provenance'):
        raise ValueError('Independent calibration dataset provenance required')
    rows = manifest.get('rows',[])
    seen, ids, captions_seen, validated = set(), set(), set(), []
    for row in rows:
        if row.get('split') not in ('fit','validation') or not isinstance(row.get('id'),str) or row['id'] in ids:
            raise ValueError('Unique string ID and fixed fit/validation split required')
        path = Path(row['image_path'])
        path = path if path.is_absolute() else manifest_path.parent/path
        digest, array = rgb_digest(path.read_bytes())
        if digest != row.get('rgb_sha256'):
            raise ValueError('Calibration RGB hash differs')
        if digest in forbidden:
            raise ValueError('Calibration overlaps benchmark source/target image')
        if digest in seen:
            raise ValueError('Duplicate calibration RGB across rows or splits')
        caption = row.get('caption','')
        if not isinstance(caption,str) or not caption.strip() or sha(caption.encode()) != row.get('caption_sha256'):
            raise ValueError('Caption text/hash missing or mismatched')
        canonical_caption=' '.join(caption.lower().split())
        if canonical_caption in captions_seen:
            raise ValueError('Duplicate caption text across calibration rows or splits')
        seen.add(digest); ids.add(row['id']);captions_seen.add(canonical_caption)
        validated.append({**row,'image_path':str(path.resolve()),'_pixels':array})
    for split in ('fit','validation'):
        if sum(r['split']==split for r in validated) < minimum_per_split:
            raise ValueError(f'Need at least {minimum_per_split} distinct images in {split}')
    return validated, dict(manifest_sha256=sha(manifest_path.read_bytes()),benchmark_zip_sha256=sha(raw),
        excluded_benchmark_rgb_count=len(forbidden),rows=len(validated),minimum_rows_per_split=minimum_per_split,
        caption_source=manifest['caption_source'],caption_provenance=manifest['caption_provenance'],
        dataset_provenance=manifest['dataset_provenance'])


def ensure_molab(output_dir):
    # Called before importing torch, transformers or anything that can load checkpoints.
    if sys.platform != 'linux' or not Path('/marimo').is_dir():
        raise RuntimeError('All pretrained encoding and feature artifacts are restricted to MoLab')
    if not output_dir.resolve().is_relative_to(Path('/marimo').resolve()):
        raise ValueError('Feature/audit artifacts must remain inside /marimo')


def encode_model(model, rows):
    import torch
    features = {k:[] for k in ('image_raw_cls','image_preprojection','image_projected','text_preprojection','text_projected')}
    with torch.inference_mode():
        for row in rows:
            pixels=torch.from_numpy(row['_pixels']).permute(2,0,1).float()[None].to(model.device)
            visual=model.model.vision_model(pixel_values=model.normalizer(pixels))
            inputs=model.tokenizer([row['caption']],padding=True,truncation=False,return_tensors='pt').to(model.device)
            if inputs.input_ids.shape[1] > model.model.config.text_config.max_position_embeddings:
                raise ValueError('Calibration caption exceeds context; silent truncation is forbidden')
            text=model.model.text_model(**inputs)
            tensors=dict(image_raw_cls=visual.last_hidden_state[:,0,:],image_preprojection=visual.pooler_output,
                image_projected=model.model.visual_projection(visual.pooler_output),text_preprojection=text.pooler_output,
                text_projected=model.model.text_projection(text.pooler_output))
            for key,value in tensors.items():
                features[key].append(value.float().cpu().numpy()[0])
    return {key:np.stack(value) for key,value in features.items()}


def report_features(features, rows):
    fit=np.asarray([r['split']=='fit' for r in rows]);valid=~fit
    result=dict(spaces={},cross_modal={},contributions={},image_group_margins={},
        feature_definitions=dict(image_raw_cls='final visual CLS before final post-LayerNorm',
            image_preprojection='final pooled CLS after post-LayerNorm, before visual_projection',
            image_projected='unnormalized visual_projection output; cosine normalization done by metrics',
            text_preprojection='text EOS pooler output',text_projected='unnormalized text_projection output'),
        attack_release=False,gate='Diagnostic completeness only; no calibrated efficacy/metric-selection gate is defined.')
    bases={}
    for name,x in features.items():
        fit_report,basis=geometry(x[fit]);validation_report,_=geometry(x[valid])
        fit_unit,_=geometry(unit(x[fit]));validation_unit,_=geometry(unit(x[valid]))
        result['spaces'][name]=dict(fit=fit_report,validation=validation_report,
            unit_normalized_fit=fit_unit,unit_normalized_validation=validation_unit)
        bases[name+'_fit_mean']=basis['mean'];bases[name+'_fit_eigenbasis_rows']=basis['eigenbasis_rows']
        result['image_group_margins'][name]=labeled_image_margin(x[valid],[r.get('group_id',r['id'])for r in rows if r['split']=='validation']) if name.startswith('image_') else None
    for split,mask in [('fit',fit),('validation',valid)]:
        result['cross_modal'][split]=cross_modal(features['image_projected'][mask],features['text_projected'][mask])
        result['contributions'][split]=dict(native=contribution_concentration(features['image_projected'][mask],features['text_projected'][mask]),
            fit_pca=contribution_concentration(features['image_projected'][mask],features['text_projected'][mask],bases['image_projected_fit_eigenbasis_rows']))
    result['isoclip']=dict(status='not_implemented_or_selected',
        paper='https://arxiv.org/abs/2603.19862',official_code='https://github.com/simomagi/IsoCLIP',
        verified_equation='Psi=Wi.T@Wt; SVD; Wi_hat=Wi@U_mid@U_mid.T; Wt_hat=Wt@V_mid@V_mid.T',
        reason='No validated middle-band cutoffs or image-image transfer gate for these checkpoints. PCA diagnostic artifacts are not IsoCLIP.',
        cross_modal_warning='The paper reports cross-modal degradation; do not apply an intra-modal transform to original text fusion.')
    return result,bases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration-manifest',type=Path,required=True)
    parser.add_argument('--benchmark-input-zip',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--molab',action='store_true')
    parser.add_argument('--allow-downloads',action='store_true')
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if not args.molab:raise RuntimeError('--molab is required')
    ensure_molab(args.output_dir)
    rows,provenance=validate_calibration(args.calibration_manifest,args.benchmark_input_zip)
    # Sibling model loader is copied unchanged from frozen E1 by the attack bundle owner.
    import torch
    from models import load_surrogates, baseline
    if not torch.cuda.is_available() or not args.device.startswith('cuda'):
        raise RuntimeError('Model-backed audit requires MoLab GPU')
    inventory={repo:spec[0] for repo,spec in baseline().CLIP_SNAPSHOTS.items()}
    if inventory != PINNED_MODELS:raise ValueError('Surrogate checkpoint pins differ')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    code_sha={n:sha((Path(__file__).parent/n).read_bytes())for n in ('geometry_audit.py','geometry_metrics.py','models.py')}
    identity=dict(schema='clip-geometry-audit-v1',research_objective='Measure geometry on an independent clean calibration split before any Exp17 metric loss.',
                  provenance=provenance,models=inventory,code_sha256=code_sha,
                  row_identities=[{k:r[k]for k in ('id','split','rgb_sha256','caption_sha256')}for r in rows],
                  model_backed_outputs_must_remain_in_molab=True,attack_release=False)
    protocol_path=args.output_dir/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_bytes())!=identity:
        raise ValueError('Output audit identity differs; use a fresh directory')
    protocol_path.write_text(json.dumps(identity,indent=2)+'\n')
    models=load_surrogates(args.device,args.allow_downloads)
    for index,model in enumerate(models):
        features=encode_model(model,rows);report,bases=report_features(features,rows)
        directory=args.output_dir/f'model_{index}';directory.mkdir(exist_ok=True)
        np.savez_compressed(directory/'features_molab_only.npz',**features)
        np.savez_compressed(directory/'diagnostic_fit_pca_molab_only.npz',**bases)
        report.update(model=model.repo,revision=model.revision,protocol_sha256=sha(protocol_path.read_bytes()))
        (directory/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(event='geometry_audit_model_complete',repo=model.repo,n=len(rows),attack_release=False)),flush=True)
    manifest={p.relative_to(args.output_dir).as_posix():sha(p.read_bytes())for p in args.output_dir.rglob('*')if p.is_file()and p.name!='MANIFEST_SHA256.json'}
    (args.output_dir/'MANIFEST_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status='audit_complete',attack_release=False,models=len(models))),flush=True)


if __name__=='__main__':main()
