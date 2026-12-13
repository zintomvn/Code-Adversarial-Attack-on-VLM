"""Score completed FOA images on MoLab, with a separate cache for each arm."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import subprocess
import sys


ENCODERS = ('openai/clip-vit-large-patch14-336', 'google/siglip2-base-patch16-224',
            'google/siglip2-so400m-patch14-384')


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def heldout(root, out):
    from huggingface_hub import snapshot_download
    from PIL import Image
    import torch
    from transformers import AutoModel, AutoProcessor

    for encoder in ENCODERS:
        result = out / (encoder.split('/')[-1] + '.json')
        if result.exists():
            continue
        print('held_out_start', encoder, flush=True)
        try:
            snapshot = snapshot_download(encoder, local_files_only=True)
            if not any(p.is_file() for p in Path(snapshot).glob('*.safetensors')) and not (Path(snapshot)/'pytorch_model.bin').is_file():
                raise FileNotFoundError('Incomplete cached snapshot')
        except Exception:
            snapshot = snapshot_download(encoder, allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', 'pytorch_model.bin'])
        processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        model = AutoModel.from_pretrained(snapshot, local_files_only=True).eval().to('cuda')
        rows = []
        with torch.inference_mode():
            for pair in range(20):
                name = f'{pair:04d}'
                paths = [root/'B'/'clean'/role/(name+'.png') for role in ('source','target')]
                paths += [root/a/('CG1_'+a)/name/'adv.png' for a in 'BAM']
                images = []
                for path in paths:
                    with Image.open(path) as image:
                        images.append(image.convert('RGB'))
                inputs = processor(images=images, return_tensors='pt').to('cuda')
                features = model.get_image_features(pixel_values=inputs['pixel_values'])
                if not isinstance(features, torch.Tensor):
                    features = features.pooler_output
                features = torch.nn.functional.normalize(features.float(), dim=-1)
                for arm, feature in zip('BAM', features[2:]):
                    target = float(feature @ features[1])
                    source = float(feature @ features[0])
                    rows.append(dict(pair=pair, arm=arm, target=target, source=source, margin=target-source))
                print('held_out_pair', encoder, name, flush=True)
        summary = {a: {key: statistics.mean(r[key] for r in rows if r['arm']==a)
                       for key in ('target','source','margin')} for a in 'BAM'}
        write(result, dict(encoder=encoder, revision=Path(snapshot).name, rows=rows, summary=summary))
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser()
    for name in ('root','out','adapter','references'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--stage', choices=('heldout','caption'), required=True)
    args=parser.parse_args()
    if sys.platform != 'linux' or not args.out.resolve().is_relative_to(Path('/marimo').resolve()):
        raise RuntimeError('Run only in MoLab')
    runs=read(args.root/'construction_ledger.json')['runs']
    if set(runs)!={f'{a}/{p:04d}' for a in 'BAM' for p in range(20)} or any(r['status']!='complete' for r in runs.values()):
        raise ValueError('Expected all 60 completed construction receipts')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage=='heldout':
        heldout(args.root,args.out)
    else:
        evaluator=Path(__file__).with_name('caption_eval.py')
        for arm in 'BAM':
            output=args.out/arm
            if (output/'summary.json').is_file() and read(output/'summary.json').get('status')=='complete':
                continue
            print('caption_judge_start',arm,flush=True)
            subprocess.run([sys.executable,'-u',str(evaluator),'--molab','--allow-downloads',
                            '--skip-clean-controls','--attack-index',str(args.root/arm/'attack_index.json'),
                            '--output-dir',str(output),'--protocol',str(args.adapter),
                            '--reference-cache-root',str(args.references),'--config-ids','CG1_'+arm],check=True)
        write(args.out/'caption_summary.json',{a:read(args.out/a/'summary.json') for a in 'BAM'})
    print('stage_complete',args.stage,flush=True)


if __name__=='__main__':
    main()
