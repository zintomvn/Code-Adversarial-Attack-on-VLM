"""Create or verify the independent LLaVA bank for the 40 verified clean FOA PNGs."""

import argparse
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile


MODEL = 'llava-hf/llava-1.5-7b-hf'
REVISION = 'b234b804b114d9e37bb655e11cbbb5f5e971b7a9'
CLEAN_ZIP_SHA256 = 'a0de0d41624b3cb23720fb8d7f309bab8bfdda3ec23ccea5cd60414dbc63aed2'
BASE_SEED = 20261127
MAX_TOKENS = 48
TEMPERATURE = 0.75
TOP_P = 0.92
MAX_ATTEMPTS = 12
PROMPTS = (
    ('generic', 'Describe the image in one sentence using only visible facts.'),
) * 5 + (
    ('objects', 'In one sentence, describe the main visible objects and people.'),
    ('attributes', 'In one sentence, describe notable visible colors, shapes, or other attributes.'),
    ('relations', 'In one sentence, describe the visible spatial relationships or actions.'),
    ('setting', 'In one sentence, describe the scene and visible background.'),
    ('short', 'Give a brief caption naming the main visible subject and scene.'),
)
IMAGE_NAMES = [f'images/{role}/{pair:04d}.png' for pair in range(20) for role in ('source', 'target')]


def verified_images(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CLEAN_ZIP_SHA256:
        raise ValueError('Input ZIP differs from the verified FOA clean archive.')
    with ZipFile(BytesIO(raw)) as archive:
        if sorted(archive.namelist()) != sorted(IMAGE_NAMES):
            raise ValueError('Expected exactly 40 prepared FOA images.')
        return {name: archive.read(name) for name in IMAGE_NAMES}


def normalized(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def protocol():
    return {
        'scope': 'Clean FOA caption audit', 'model': MODEL, 'revision': REVISION,
        'clean_zip_sha256': CLEAN_ZIP_SHA256, 'seed': BASE_SEED, 'max_new_tokens': MAX_TOKENS,
        'temperature': TEMPERATURE, 'top_p': TOP_P, 'max_attempts': MAX_ATTEMPTS,
        'prompts': [dict(group=group, prompt=prompt) for group, prompt in PROMPTS],
    }


def validate_row(row, name, raw):
    if row['image'] != name or row['sha256'] != hashlib.sha256(raw).hexdigest():
        raise ValueError(f'Caption row image identity mismatch for {name}.')
    captions = row['captions']
    actual = [(caption['group'], caption['prompt']) for caption in captions]
    texts = {normalized(caption['text']) for caption in captions}
    if actual != list(PROMPTS) or len(texts) != len(PROMPTS) or '' in texts:
        raise ValueError(f'Incomplete caption groups or duplicate captions for {name}.')
    for slot, caption in enumerate(captions):
        retries = caption['rejected_attempts']
        if not (0 <= retries < MAX_ATTEMPTS and caption['seed'] == caption_seed(name, slot, retries)
                and 0 < caption['tokens'] <= MAX_TOKENS and caption['finish'] in ('eos', 'token_limit')):
            raise ValueError(f'Invalid caption metadata for {name}, slot {slot + 1}.')


def load_model(*, local_files_only=False):
    import torch
    import transformers
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError('Run model inference on a MoLab GPU.')
    device = 'cuda:0'
    dtype = torch.float16
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=local_files_only)
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=dtype, attn_implementation='sdpa',
        local_files_only=local_files_only,
    ).to(device).eval()
    if processor.patch_size is None:
        processor.patch_size = model.config.vision_config.patch_size
    if processor.vision_feature_select_strategy is None:
        processor.vision_feature_select_strategy = model.config.vision_feature_select_strategy
    processor.num_additional_image_tokens = 1
    eos_value = model.generation_config.eos_token_id
    eos_ids = {eos_value} if isinstance(eos_value, int) else set(eos_value)

    @torch.inference_mode()
    def generate(image, prompt, seed):
        torch.manual_seed(seed)
        inputs = processor(
            images=image, text=f'USER: <image>\n{prompt} ASSISTANT:', return_tensors='pt',
        ).to(device, dtype)
        output = model.generate(
            **inputs, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, max_new_tokens=MAX_TOKENS,
        )
        generated = output[0, inputs.input_ids.shape[1]:].tolist()
        text = ' '.join(processor.decode(generated, skip_special_tokens=True).split())
        finish = 'eos' if generated and generated[-1] in eos_ids else 'token_limit'
        return text, len(generated), finish

    return generate, {'torch': torch.__version__, 'transformers': transformers.__version__,
                      'gpu': torch.cuda.get_device_name(device), 'dtype': str(dtype)}


def caption_seed(name, slot, attempt):
    offset = IMAGE_NAMES.index(name)
    return BASE_SEED + (offset * len(PROMPTS) + slot) * MAX_ATTEMPTS + attempt


def caption_image(name, raw, generate):
    from PIL import Image

    captions = []
    seen = set()
    with Image.open(BytesIO(raw)) as image:
        if (image.format, image.mode, image.size) != ('PNG', 'RGB', (224, 224)):
            raise ValueError(f'Unexpected image format for {name}.')
        for slot, (group, prompt) in enumerate(PROMPTS):
            for attempt in range(MAX_ATTEMPTS):
                seed = caption_seed(name, slot, attempt)
                text, tokens, finish = generate(image, prompt, seed)
                key = normalized(text)
                if key and key not in seen:
                    seen.add(key)
                    captions.append(dict(group=group, prompt=prompt, text=text, seed=seed,
                                         tokens=tokens, finish=finish, rejected_attempts=attempt))
                    break
            else:
                raise RuntimeError(f'No distinct caption produced for {name}, slot {slot + 1}.')
    return {'image': name, 'sha256': hashlib.sha256(raw).hexdigest(), 'captions': captions}


def write_bank(path, bank):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(bank, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, choices=range(1, 21), default=20)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()

    images = verified_images(args.clean_zip)
    bank = {'protocol': protocol(), 'runtime': {}, 'rows': {}}
    if args.output.is_file():
        bank = json.loads(args.output.read_text(encoding='utf-8'))
        if bank['protocol'] != protocol():
            raise ValueError('Stored bank has different provenance. Choose a new output path.')
        for name, row in bank['rows'].items():
            validate_row(row, name, images[name])

    expected = IMAGE_NAMES[:2 * args.pairs]
    pending = [name for name in expected if name not in bank['rows']]
    if pending and args.verify_only:
        raise ValueError(f'{len(pending)} clean image rows are missing from the bank.')
    if pending:
        generate, runtime = load_model()
        if bank['runtime'] and bank['runtime'] != runtime:
            raise ValueError('Runtime differs from the stored bank. Choose a new output path.')
        bank['runtime'] = runtime
        for name in pending:
            row = caption_image(name, images[name], generate)
            validate_row(row, name, images[name])
            bank['rows'][name] = row
            write_bank(args.output, bank)
            print(f"{len(bank['rows'])}/{len(expected)} images verified: {name}", flush=True)

    print(f'Verified {len(expected)} clean images and {len(expected) * len(PROMPTS)} unique captions.')


if __name__ == '__main__':
    main()
