"""Generate caption-consistency data from the frozen audit's clean images."""

import argparse
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


MODEL = 'florence-community/Florence-2-base-ft'
REVISION = '0b03b6f15a4a211370fb204aee4e7dd48887ea37'
WEIGHTS_SHA256 = 'ab06dea66b16d5e54513256d64854be2194443452fd0d84353b40a278bf87d42'
TASKS = ('<CAPTION>', '<DETAILED_CAPTION>', '<MORE_DETAILED_CAPTION>')
SEED = 20261127


def caption_image(image, processor, model, device, dtype, seed):
    import torch

    captions = []
    seen = set()
    torch.manual_seed(seed)
    for round_index in range(6):
        for task in TASKS:
            inputs = processor(text=task, images=image, return_tensors='pt').to(device, dtype)
            with torch.inference_mode():
                tokens = model.generate(
                    **inputs, do_sample=True, num_beams=1, num_return_sequences=3,
                    temperature=0.75, top_p=0.92, max_new_tokens=96,
                )
            for result in processor.batch_decode(tokens, skip_special_tokens=False):
                parsed = processor.post_process_generation(result, task=task, image_size=image.size)[task]
                text = ' '.join(parsed.split())
                normalized = ' '.join(re.findall(r'\w+', text.casefold()))
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                captions.append({'task': task, 'text': text, 'sampling_round': round_index})
            if len(captions) >= 10:
                return captions[:10]
    raise ValueError(f'Florence-2 returned only {len(captions)} distinct captions for seed {seed}.')


def generate(args):
    import torch
    import transformers
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Select --device cpu to use CPU inference.')
    dtype = torch.float16 if args.device == 'cuda' else torch.float32
    source = str(args.model_dir) if args.model_dir else MODEL
    config = {'local_files_only': bool(args.model_dir)}
    if args.model_dir:
        with (args.model_dir / 'model.safetensors').open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != WEIGHTS_SHA256:
                raise ValueError('Local weights do not match the pinned Florence-2 model.')
    else:
        config['revision'] = REVISION
    processor = AutoProcessor.from_pretrained(source, **config)
    model = Florence2ForConditionalGeneration.from_pretrained(source, dtype=dtype, **config)
    model = model.to(args.device).eval()

    expected = [f'images/{role}/{index:04d}.png' for index in range(20) for role in ('source', 'target')]
    with args.clean_zip.open('rb') as stream:
        clean_zip_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    provenance = {
        'scope': 'Clean-image caption consistency evaluation',
        'model': MODEL, 'revision': REVISION, 'torch': torch.__version__,
        'transformers': transformers.__version__, 'device': args.device, 'dtype': str(dtype),
        'model_weights_sha256': WEIGHTS_SHA256, 'clean_zip_sha256': clean_zip_sha256,
        'base_seed': SEED, 'temperature': 0.75, 'top_p': 0.92, 'max_new_tokens': 96,
        'num_return_sequences_per_call': 3,
    }
    rows = []
    with ZipFile(args.clean_zip) as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError('Expected a ZIP containing exactly the 40 n20 prepared clean PNGs.')
        for offset, name in enumerate(expected[:args.limit]):
            raw = archive.read(name)
            with Image.open(BytesIO(raw)) as image:
                if (image.format, image.mode, image.size) != ('PNG', 'RGB', (224, 224)):
                    raise ValueError(f'Unexpected clean image format for {name}.')
                seed = SEED + offset
                captions = caption_image(image, processor, model, args.device, dtype, seed)
            rows.append({'image': name, 'sha256': hashlib.sha256(raw).hexdigest(), 'seed': seed, 'captions': captions})
            print(f'{len(rows)}/{args.limit} {name}: {len(captions)} distinct captions', flush=True)
    return {'provenance': provenance, 'image_count': len(rows), 'caption_count': sum(len(row['captions']) for row in rows),
            'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--limit', type=int, default=40)
    args = parser.parse_args()
    if not 1 <= args.limit <= 40:
        parser.error('--limit must be in [1, 40].')
    result = generate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(args.output)
    print(f"Saved {result['caption_count']} captions in {args.output}")


if __name__ == '__main__':
    main()
