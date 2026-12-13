"""Gemma-4-E4B captioner for Exp28 (stage 2a). Runs ONLY inside MoLab, from the separate Gemma venv (transformers 5.20.1,
tokenizers 0.23.3, torch 2.11.0, approved 2026-12-12). It never imports protocol.py or the vendor protocol file.

Pins and decoding follow the MPC200 victim reader (datasets/h57_mpc200_pack/h57_mpc200_victim_captioner_v1.py) and its
config-pin override (h57_mpc200_gemma_override_v1.py, sidecar h57_mpc200_gemma_caption_sidecar_v1.json):
  revision google/gemma-4-E4B-it @ 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c, bf16, local files only,
  processor ids (280 soft tokens, vocab 262144, image/boi/eoi token ids), parameter count 7941100832,
  model.config JSON sha256 = the override value a8f48abc299a... (the observed value that the override was set to).
Decoding: the Exp27/28 prompt, greedy (do_sample=False, num_beams=1), at most 64 new tokens, one image per call.

Deviation (recorded in the Exp28 report): the reader imports h57_victim_caption_runner_v1.py, which is not in this
workspace, so its PINS are not available here. The checks above are the ones the sidecar records; the template and
tokenizer-backend hashes of the runner's PINS are not re-checked by this module.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ID = 'google/gemma-4-E4B-it'
REVISION = '4ecc2ba63bcac23ba4a767fc87025b1450f84c9c'
CONFIG_SHA256 = 'a8f48abc299aa25d9eb2a0776d0ac09a1fafac06f32f3239e20e0bed57ff1405'
PARAMETERS = 7941100832
PROCESSOR_IDS = dict(max_soft_tokens=280, vocab=262144, image_token_id=258880, boi_token_id=255999, eoi_token_id=258882)
PROMPT = 'Describe this image in one concise sentence, no longer than 20 words.'
MAX_NEW_TOKENS = 64
REQUIRED = ('torch', 'transformers', 'tokenizers', 'huggingface_hub', 'PIL', 'numpy')


class GemmaRefused(RuntimeError):
    """The snapshot, processor, model or config does not match the pins. No caption is produced."""


def require_molab():
    if not sys.platform.startswith('linux') or not Path('/marimo').is_dir():
        raise GemmaRefused('E28_NOT_MOLAB: pretrained execution and downloads require MoLab')


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def config_sha256(config):
    """sha256 of the config JSON exactly as the sidecar's observe run computed it."""
    return sha256_bytes(config.to_json_string().encode())


def check_processor(processor):
    tokenizer = processor.tokenizer
    observed = dict(max_soft_tokens=getattr(processor.image_processor, 'max_soft_tokens', None), vocab=len(tokenizer),
                    image_token_id=getattr(tokenizer, 'image_token_id', None),
                    boi_token_id=getattr(tokenizer, 'boi_token_id', None),
                    eoi_token_id=getattr(tokenizer, 'eoi_token_id', None))
    mismatched = sorted(k for k, v in PROCESSOR_IDS.items() if observed.get(k) != v)
    if mismatched:
        raise GemmaRefused('processor ids differ from the pins: ' + ', '.join(mismatched))
    return observed


def check_model(model):
    """Model type, parameter count, frozen weights and the config-pin override. Raises GemmaRefused on any mismatch."""
    if getattr(model.config, 'model_type', None) != 'gemma4':
        raise GemmaRefused('model_type is not gemma4')
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise GemmaRefused('parameter count differs from the pin')
    if any(p.requires_grad for p in model.parameters()):
        raise GemmaRefused('a parameter requires grad; captioning must be inference only')
    observed = config_sha256(model.config)
    if observed != CONFIG_SHA256:
        raise GemmaRefused('observed config sha256 ' + observed[:12] + ' differs from the override value')
    return observed


def load_generator(allow_downloads=False, device='cuda:0'):
    """Revision-pinned load from the MoLab cache (download only when allowed). Refuses on any pin mismatch."""
    require_molab()
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor
    try:
        location = snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True)
    except Exception:
        if not allow_downloads:
            raise GemmaRefused(f'MoLab checkpoint unavailable: {MODEL_ID}') from None
        location = snapshot_download(MODEL_ID, revision=REVISION)
    processor = AutoProcessor.from_pretrained(location, local_files_only=True, trust_remote_code=False)
    check_processor(processor)
    model = AutoModelForImageTextToText.from_pretrained(location, local_files_only=True, trust_remote_code=False,
                                                        dtype=torch.bfloat16).eval().requires_grad_(False).to(device)
    check_model(model)
    return GemmaCaptioner(processor, model, device)


class GemmaCaptioner:
    """generate_batch(paths) -> one outcome per path, the same shape captions.py reads for the other local VLMs."""

    def __init__(self, processor, model, device):
        self.processor = processor
        self.model = model
        self.device = device

    def generate_batch(self, paths):
        return [self._one(path) for path in paths]

    def _one(self, path):
        import torch
        from PIL import Image
        try:
            with Image.open(path) as opened:
                image = opened.convert('RGB')
            messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image},
                                                     {'type': 'text', 'text': PROMPT}]}]
            batch = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                       return_dict=True, return_tensors='pt')
            batch = batch.to(self.device, dtype=torch.bfloat16)
            with torch.inference_mode():
                output = self.model.generate(**batch, do_sample=False, num_beams=1, use_cache=True,
                                             max_new_tokens=MAX_NEW_TOKENS)
            prompt_len = batch['input_ids'].shape[1]
            trimmed = output[:, prompt_len:]
            text = self.processor.batch_decode(trimmed, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0].strip()
            token_ids = trimmed[0].tolist()
            eos = self.model.generation_config.eos_token_id
            eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
            if len(token_ids) >= MAX_NEW_TOKENS and not any(t in eos_ids for t in token_ids):
                return {'status': 'error', 'error': {'error_type': 'TruncatedCaption'}}
            if not text:
                return {'status': 'error', 'error': {'error_type': 'EmptyCaption'}}
            return {'status': 'ok', 'caption': text, 'response': {'device': str(self.device)}}
        except Exception as error:  # one image never stops the batch; the error type is recorded
            detail = str(error)[:240] if isinstance(error, (ValueError, TypeError)) else None
            return {'status': 'error', 'error': {'error_type': type(error).__name__, 'message': detail}}
