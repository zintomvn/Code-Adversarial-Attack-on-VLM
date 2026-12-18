"""Caption stage: each evaluated VLM describes (a) the clean TARGET image, which is its own scoring reference, and
(b) every adversarial image written by generate_adversarial_examples_ERT.py.

Protocol (ported from the Exp27/28 caption stage, src/exp/exp28_head2head/captions.py): one image per call, the prompt
"Describe this image in one concise sentence, no longer than 20 words.", the clean target captioned on the same 224x224
pixels the attack used (shorter side 224 BICUBIC + CenterCrop 224; their rgb sha256 is checked against caption_bank.json
before the caption is made). A caption is kept exactly as the VLM wrote it (strip only, newlines included).

VLMs (--model_name):
  qwen3_vl    Qwen/Qwen3-VL-8B-Instruct @ 0c351dd0, nf4, sdpa, greedy, 64 new tokens        (local, MoLab)
  internvl    OpenGVLab/InternVL3-8B-hf @ 259a3b64, nf4, sdpa, greedy, 64 new tokens        (local, MoLab)
  gemma4_e4b  google/gemma-4-E4B-it @ 4ecc2ba6, bf16, greedy, 64 new tokens, pins checked   (local, MoLab, open source)
  gpt54       gpt-5.4, OpenAI Responses API, detail high, store false, 2048 output tokens,
              no reasoning and no temperature parameter                                       (closed source, API)
Local weights are loaded inside MoLab only. gpt54 sends the images to an external service, so it runs only when the
environment variable ERT_API_CAPTION_APPROVED is exactly "1"; the key comes from OPENAI_API_KEY or api_keys.yaml
(key "gpt-5.4", "gpt54" or "openai") and is never printed. ONE preflight call (the first clean target) precedes any
other call; if it fails the stage stops and writes gpt54_preflight.json; no other model is substituted.

Output (JSONL, one JSON object per line and per image; a newline inside a caption is JSON-escaped, so it survives):
  <des_path_src_tgt>/target_<model_name>.jsonl     reference captions (clean target)
  <output>/description/adversarial_<model_name>.jsonl
Record: {"image": "<file name>", "caption": "<text>", "model": "<model id>", "revision": "<revision>"}; a clean-target
record also has "rgb_sha256" (hash of the 224x224 pixels that were captioned, equal to the caption bank). gpt_evaluate.py
checks that hash against the bank again before it judges.
"""
import os
import sys
import json
import time
import base64
import random
import argparse
import mimetypes
from pathlib import Path
from typing import List

import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from utils import (VLM_NAMES, CaptionFileError, append_description, ensure_dir, load_api_keys, load_caption_bank,
                   read_descriptions, require_molab, rgb_sha256)

# Define valid image extensions
VALID_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".JPEG"]

PROMPT = "Describe this image in one concise sentence, no longer than 20 words."
MODEL_SETTINGS = {
    "qwen3_vl": {"provider": "huggingface", "model_id": "Qwen/Qwen3-VL-8B-Instruct",
                 "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"},   # exp28 captions.py MODEL_SETTINGS
    "internvl": {"provider": "huggingface", "model_id": "OpenGVLab/InternVL3-8B-hf",
                 "revision": "259a3b64a14623c0ec91a045cb43f7c5af5fa6af"},    # exp28 captions.py MODEL_SETTINGS
    "gemma4_e4b": {"provider": "gemma", "model_id": "google/gemma-4-E4B-it",
                   "revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"},   # exp28 gemma_captioner.py
    "gpt54": {"provider": "openai", "model_id": "gpt-5.4", "revision": "gpt-5.4"},   # exp28 captions.py (no alias)
}
assert tuple(MODEL_SETTINGS) == VLM_NAMES
MAX_NEW_TOKENS = 64
MIN_IMAGE_PIXELS = 256 * 256
MAX_IMAGE_PIXELS = 512 * 512
ATTENTION = "sdpa"
INPUT_RES = 224   # the attack image side is fixed at 224 (see generate_adversarial_examples_ERT.py --input_res)

# Gemma-4-E4B pins (exp28 gemma_captioner.py; the config hash is the value of the MPC200 override, transformers 5.20.1)
GEMMA_CONFIG_SHA256 = "a8f48abc299aa25d9eb2a0776d0ac09a1fafac06f32f3239e20e0bed57ff1405"
GEMMA_PARAMETERS = 7941100832
GEMMA_PROCESSOR_IDS = dict(max_soft_tokens=280, vocab=262144, image_token_id=258880, boi_token_id=255999,
                           eoi_token_id=258882)

# GPT-5.4 request and retry policy (exp28 captions.py)
API_APPROVAL_VARIABLE = "ERT_API_CAPTION_APPROVED"
OPENAI_ENDPOINT = "https://api.openai.com/v1"
API_TIMEOUT_SECONDS = 120
API_MAX_OUTPUT_TOKENS = 2048
API_ATTEMPTS = 5
API_RETRY_STATUS = (408, 409, 429)   # plus every status >= 500; 404 and the other client errors are never retried
API_WAIT_SECONDS = (1.0, 30.0)
PREFLIGHT_NAME = "gpt54_preflight.json"

NOT_APPROVED_EXIT = 3
NO_KEY_EXIT = 4
PREFLIGHT_FAILED_EXIT = 5
CAPTION_FILE_EXIT = 6
INCOMPLETE_EXIT = 1


class CaptionNotApproved(RuntimeError):
    pass


class MissingKey(RuntimeError):
    pass


class PreflightFailed(RuntimeError):
    def __init__(self, record):
        super().__init__("GPT-5.4 preflight failed")
        self.record = record


class GemmaRefused(RuntimeError):
    """The snapshot, processor, model or config does not match the pins. No caption is produced."""


class TargetPixelMismatch(ValueError):
    """The clean target pixels differ from the caption bank. Fatal: the reference would belong to another image."""


def snapshot_location(setting, allow_downloads, error_type=RuntimeError):
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(setting["model_id"], revision=setting["revision"], local_files_only=True)
    except Exception:
        if not allow_downloads:
            raise error_type(f"MoLab checkpoint unavailable: {setting['model_id']}") from None
        return snapshot_download(setting["model_id"], revision=setting["revision"])


def finish_caption(text, token_ids, eos_ids, max_new_tokens=MAX_NEW_TOKENS):
    """The Exp27/28 acceptance rule: strip only; a caption that used all tokens without EOS, or an empty one, is an error."""
    text = text.strip()
    if len(token_ids) >= max_new_tokens and not any(token in eos_ids for token in token_ids):
        raise ValueError("TruncatedCaption")
    if not text:
        raise ValueError("EmptyCaption")
    return text


class Captioner:
    """Local VLM captioner for Qwen3-VL and InternVL3 (nf4, one image per call)."""

    def __init__(self, model_name: str, allow_downloads: bool = False, device_id: int = 0):
        require_molab()
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        setting = MODEL_SETTINGS[model_name]
        location = snapshot_location(setting, allow_downloads)
        self.model_id = setting["model_id"]
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(device_id)[0] >= 8 else torch.float16
        self.processor = AutoProcessor.from_pretrained(location, trust_remote_code=False)
        self.processor.tokenizer.padding_side = "left"
        if "Qwen3-VL" in self.model_id:
            self.processor.image_processor.size = {"shortest_edge": MIN_IMAGE_PIXELS, "longest_edge": MAX_IMAGE_PIXELS}
        opts = dict(device_map={"": device_id}, dtype=self.dtype, low_cpu_mem_usage=True,
                    attn_implementation=ATTENTION, trust_remote_code=False,
                    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=self.dtype))
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(location, **opts).eval()
        except (ValueError, RuntimeError) as error:
            if not any(t in str(error).lower() for t in ("sdpa", "attention", "attn")):
                raise
            opts["attn_implementation"] = "eager"
            self.model = AutoModelForImageTextToText.from_pretrained(location, **opts).eval()

    def caption(self, path: str) -> str:
        conversation = [[{"role": "user", "content": [{"type": "image", "url": str(Path(path).resolve())},
                                                      {"type": "text", "text": PROMPT}]}]]
        batch = self.processor.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True,
                                                   padding=True, return_dict=True, return_tensors="pt")
        batch = batch.to(self.device, dtype=self.dtype)
        with torch.inference_mode():
            output = self.model.generate(**batch, do_sample=False, num_beams=1, use_cache=True,
                                         max_new_tokens=MAX_NEW_TOKENS)
        trimmed = output[:, batch["input_ids"].shape[1]:]
        text = self.processor.batch_decode(trimmed, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0]
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
        return finish_caption(text, trimmed[0].tolist(), eos_ids)


# ----------------------------------------------------------------------------------------- Gemma-4 (open source)

def check_gemma_processor(processor):
    tokenizer = processor.tokenizer
    observed = dict(max_soft_tokens=getattr(processor.image_processor, "max_soft_tokens", None), vocab=len(tokenizer),
                    image_token_id=getattr(tokenizer, "image_token_id", None),
                    boi_token_id=getattr(tokenizer, "boi_token_id", None),
                    eoi_token_id=getattr(tokenizer, "eoi_token_id", None))
    mismatched = sorted(k for k, v in GEMMA_PROCESSOR_IDS.items() if observed.get(k) != v)
    if mismatched:
        raise GemmaRefused("processor ids differ from the pins: " + ", ".join(mismatched))
    return observed


def check_gemma_model(model):
    """Model type, parameter count, frozen weights and the config-pin override. Raises GemmaRefused on any mismatch."""
    import hashlib
    if getattr(model.config, "model_type", None) != "gemma4":
        raise GemmaRefused("model_type is not gemma4")
    if sum(p.numel() for p in model.parameters()) != GEMMA_PARAMETERS:
        raise GemmaRefused("parameter count differs from the pin")
    if any(p.requires_grad for p in model.parameters()):
        raise GemmaRefused("a parameter requires grad; captioning must be inference only")
    observed = hashlib.sha256(model.config.to_json_string().encode()).hexdigest()
    if observed != GEMMA_CONFIG_SHA256:
        raise GemmaRefused("observed config sha256 " + observed[:12] + " differs from the pinned value")
    return observed


class GemmaCaptioner:
    """Gemma-4-E4B-it, bf16, greedy, one image per call. Needs transformers >= 5 (requirements_eval.txt)."""

    def __init__(self, allow_downloads: bool = False, device: str = "cuda:0"):
        require_molab()
        from transformers import AutoModelForImageTextToText, AutoProcessor
        setting = MODEL_SETTINGS["gemma4_e4b"]
        location = snapshot_location(setting, allow_downloads, GemmaRefused)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(location, local_files_only=True, trust_remote_code=False)
        check_gemma_processor(self.processor)
        self.model = AutoModelForImageTextToText.from_pretrained(
            location, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16).eval().requires_grad_(False).to(device)
        check_gemma_model(self.model)

    def caption(self, path: str) -> str:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": PROMPT}]}]
        batch = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt")
        batch = batch.to(self.device, dtype=torch.bfloat16)
        with torch.inference_mode():
            output = self.model.generate(**batch, do_sample=False, num_beams=1, use_cache=True,
                                         max_new_tokens=MAX_NEW_TOKENS)
        trimmed = output[:, batch["input_ids"].shape[1]:]
        text = self.processor.batch_decode(trimmed, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0]
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
        return finish_caption(text, trimmed[0].tolist(), eos_ids)


# ----------------------------------------------------------------------------------------- GPT-5.4 (closed source)

def api_retryable(error):
    """Connection and timeout errors, 408/409/429 and every status >= 500 (the vendor rule); 404 is never retried."""
    status = getattr(error, "status_code", None)
    if status is not None:
        return status in API_RETRY_STATUS or status >= 500
    try:
        from openai import APIConnectionError, APITimeoutError
        return isinstance(error, (APIConnectionError, APITimeoutError))
    except ImportError:
        return type(error).__name__ in ("APIConnectionError", "APITimeoutError")


def call_with_retry(call, sleep=time.sleep, uniform=random.uniform):
    """Calls until success, a non-retryable error, or API_ATTEMPTS failures; the last error is raised."""
    low, high = API_WAIT_SECONDS
    for attempt in range(1, API_ATTEMPTS + 1):
        try:
            return call()
        except Exception as error:
            if attempt == API_ATTEMPTS or not api_retryable(error):
                raise
            sleep(uniform(low, min(high, low * 2 ** attempt)))
    raise RuntimeError("unreachable: the loop returns or raises")


SAFE_TOKEN_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-")


def safe_token(value):
    """An error field we may record: None, or a plain token. Free text (which may carry request details) is dropped."""
    if isinstance(value, str) and value and set(value) <= SAFE_TOKEN_CHARS:
        return value
    return None


class OpenAICaptioner:
    """gpt-5.4 through the Responses API, the request of exp28 captions.make_openai_infer (no reasoning, no temperature)."""

    def __init__(self, api_key: str, model_id: str = MODEL_SETTINGS["gpt54"]["model_id"], client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, timeout=API_TIMEOUT_SECONDS, max_retries=0)
        self.client = client
        self.model_id = model_id
        self.official_endpoint = str(getattr(client, "base_url", OPENAI_ENDPOINT)).rstrip("/") == OPENAI_ENDPOINT
        if not self.official_endpoint:
            raise RuntimeError("the OpenAI client does not point to the official endpoint; refusing to send the key")
        self.last_error = {}

    def caption(self, path: str) -> str:
        self.last_error = {}   # fields of an earlier API error must never accompany a later non-API error
        data = Path(path).read_bytes()
        mime =mimetypes.guess_type(str(path))[0] or "image/png"
        encoded = base64.b64encode(data).decode("ascii")

        def call():
            try:
                response = self.client.responses.create(
                    model=self.model_id, store=False, max_output_tokens=API_MAX_OUTPUT_TOKENS,
                    input=[{"role": "user", "content": [
                        {"type": "input_text", "text": PROMPT},
                        {"type": "input_image", "image_url": f"data:{mime};base64,{encoded}", "detail": "high"}]}])
            except Exception as error:
                body = getattr(error, "body", None)
                nested = body.get("error", {}) if isinstance(body, dict) else {}
                self.last_error = dict(
                    error_type=type(error).__name__, http_status=getattr(error, "status_code", None),
                    code=safe_token(getattr(error, "code", None) or nested.get("code")),
                    type=safe_token(getattr(error, "type", None) or nested.get("type")),
                    param=safe_token(getattr(error, "param", None) or nested.get("param")),
                    request_id=safe_token(getattr(error, "request_id", None)))
                raise
            if response.status != "completed":
                raise ValueError(f"Incomplete caption response: {response.status}")
            return response

        response = call_with_retry(call)
        text = response.output_text
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty caption")
        return text.strip()


def get_openai_key(environ, keys_path):
    key = environ.get("OPENAI_API_KEY")
    if key:
        return key
    keys = load_api_keys(keys_path)
    return keys.get("gpt-5.4") or keys.get("gpt54") or keys.get("openai") or ""


def load_captioner(args, environ=None):
    """The captioner of args.model_name. gpt54 additionally needs ERT_API_CAPTION_APPROVED=1 and a key."""
    environ = os.environ if environ is None else environ
    provider = MODEL_SETTINGS[args.model_name]["provider"]
    if provider == "openai":
        if environ.get(API_APPROVAL_VARIABLE) != "1":
            raise CaptionNotApproved(f"set {API_APPROVAL_VARIABLE}=1: gpt54 sends the images to an external service")
        key = get_openai_key(environ, args.api_keys)
        if not key:
            raise MissingKey("set OPENAI_API_KEY or add gpt-5.4 to api_keys.yaml")
        return OpenAICaptioner(key)
    if provider == "gemma":
        return GemmaCaptioner(allow_downloads=args.allow_downloads)
    return Captioner(args.model_name, allow_downloads=args.allow_downloads)


# ----------------------------------------------------------------------------------------- files and targets

def find_target(tgt_data_path: str, stem: str):
    """The clean target of a pair: <tgt_data_path>/1/<stem>.<ext> (numeric stem pairing)."""
    for ext in VALID_IMAGE_EXTENSIONS:
        candidate = os.path.join(tgt_data_path, "1", stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def prepare_clean_target(path: str, out_path: str, expected_sha=None):
    """The 224x224 pixels the attack saw: shorter side 224 BICUBIC, CenterCrop 224, saved as PNG.

    expected_sha is the rgb sha256 of the caption bank; a different hash raises TargetPixelMismatch before anything is
    written or captioned. None (the bank has no hash for this pair) prints a warning and skips the check."""
    transform = transforms.Compose([
        transforms.Resize(INPUT_RES, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.CenterCrop(INPUT_RES)])
    with Image.open(path) as image:
        crop = transform(image.convert("RGB"))
    observed = rgb_sha256(crop)
    if expected_sha is None:
        print(f"WARNING {path}: the caption bank has no pixel hash for this target; check skipped")
    elif observed != expected_sha:
        raise TargetPixelMismatch(f"{path}: pixels differ from the caption bank (sha256 {observed[:12]})")
    ensure_dir(os.path.dirname(out_path))
    crop.save(out_path, format="PNG", optimize=False)
    return out_path


def adversarial_files(output_dir: str) -> List[str]:
    files = []
    for root, _, names in os.walk(output_dir):
        for name in names:
            if any(name.lower().endswith(ext.lower()) for ext in VALID_IMAGE_EXTENSIONS):
                files.append(os.path.join(root, name))
    return sorted(files, key=lambda p: (len(os.path.basename(p)), os.path.basename(p)))


def write_preflight(directory, record):
    ensure_dir(directory)
    with open(os.path.join(directory, PREFLIGHT_NAME), "w", encoding="utf-8") as stream:
        stream.write(json.dumps(record, indent=2, sort_keys=True) + "\n")


def generate_descriptions(args, captioner_factory=None, environ=None):
    """Caption the clean target and the adversarial image of every file under <output>/img. Returns the number of errors."""
    output_dir = os.path.join(args.output, "img")
    desc_output_adv = os.path.join(args.output, "description")
    ensure_dir(desc_output_adv)
    desc_output_src_tgt = args.des_path_src_tgt
    ensure_dir(desc_output_src_tgt)

    target_jsonl = os.path.join(desc_output_src_tgt, f"target_{args.model_name}.jsonl")
    adv_jsonl = os.path.join(desc_output_adv, f"adversarial_{args.model_name}.jsonl")
    clean_dir = os.path.join(desc_output_src_tgt, "clean_target_png")
    bank = load_caption_bank(args.caption_path)["pairs"]

    print("Using model:", args.model_name)
    print("Processing images...")

    done_target = read_descriptions(target_jsonl)
    done_adv = read_descriptions(adv_jsonl)
    if done_target:
        print(f"{len(done_target)} target descriptions exist; they are skipped.")

    model = captioner_factory(args) if captioner_factory else load_captioner(args, environ)
    setting = MODEL_SETTINGS[args.model_name]
    metadata = dict(model=setting["model_id"], revision=setting["revision"])
    state = dict(preflight_pending=MODEL_SETTINGS[args.model_name]["provider"] == "openai")
    errors = 0

    def caption(path, pair):
        """model.caption; for gpt54 the very first call is the preflight: if it fails, stop for good."""
        try:
            text = model.caption(path)
        except Exception:
            if state["preflight_pending"]:
                last = getattr(model, "last_error", {}) or {}
                record = dict(model=args.model_name, state="failed", pair=pair, bulk_calls_started=0, **last)
                write_preflight(desc_output_adv, record)
                raise PreflightFailed(record) from None
            raise
        state["preflight_pending"] = False
        return text

    for adv_path in tqdm(adversarial_files(output_dir)):
        file = os.path.basename(adv_path)
        stem = os.path.splitext(file)[0]
        try:
            tgt_path = find_target(args.tgt_data_path, stem)
            if tgt_path is None:
                print(f"Target not found for {stem}, skip.")
                continue
            print("ADV Path:", adv_path)
            if file not in done_target:
                if not stem.isdecimal() or str(int(stem)) not in bank:
                    raise KeyError(f"pair {stem} is not in {args.caption_path}")
                expected = bank[str(int(stem))]["target"]["rgb_sha256"]
                clean_png = prepare_clean_target(tgt_path, os.path.join(clean_dir, stem + ".png"), expected)
                tgt_desc = caption(clean_png, stem)
                with Image.open(clean_png) as clean_image:
                    clean_hash = rgb_sha256(clean_image)
                append_description(target_jsonl, file, tgt_desc, rgb_sha256=clean_hash, **metadata)
                done_target[file] = tgt_desc
                print("TGT:", tgt_desc)
            if file not in done_adv:
                adv_desc = caption(adv_path, stem)
                append_description(adv_jsonl, file, adv_desc, **metadata)
                done_adv[file] = adv_desc
                print("ADV:", adv_desc)
        except (TargetPixelMismatch, PreflightFailed):
            raise
        except Exception as e:
            errors += 1
            # never print the raw exception text: an API error can echo key fragments
            safe = {k: v for k, v in (getattr(model, "last_error", None) or {}).items()
                    if (k == "http_status" and isinstance(v, int)) or (k in ("code", "type", "param", "request_id")
                                                                       and safe_token(v) is not None)}
            print(f"Error processing {file}: {type(e).__name__}" + (f" {json.dumps(safe, sort_keys=True)}" if safe else ""))

    print("\nDescriptions finished.")
    return errors


def get_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="./ERT")
    parser.add_argument("--tgt_data_path", type=str, default="resources/images/target_images")
    parser.add_argument("--caption_path", type=str, default="resources/captions/caption_bank.json",
                        help="caption bank: only its rgb_sha256 of the clean targets is used here (pixel check)")
    parser.add_argument("--des_path_src_tgt", type=str, default="descriptions_src_tgt")
    parser.add_argument("--model_name", type=str, default="qwen3_vl", choices=list(VLM_NAMES),
                        help="qwen3_vl (Qwen3-VL-8B-Instruct), internvl (InternVL3-8B-hf), gemma4_e4b (Gemma-4-E4B-it, "
                             "open source), gpt54 (GPT-5.4 through the OpenAI API; needs ERT_API_CAPTION_APPROVED=1)")
    parser.add_argument("--allow_downloads", action="store_true",
                        help="fetch a missing pinned checkpoint (MoLab only)")
    parser.add_argument("--api_keys", type=str, default="api_keys.yaml",
                        help="yaml with the OpenAI key (gpt54 only); OPENAI_API_KEY takes precedence")
    return parser.parse_args(argv)


# ============================================================
# Entry
# ============================================================

def main(argv=None, environ=None, captioner_factory=None):
    args = get_args(argv)
    try:
        errors = generate_descriptions(args, captioner_factory=captioner_factory, environ=environ)
    except CaptionNotApproved as error:
        print(f"CAPTION_NOT_APPROVED: {error}", flush=True)
        return NOT_APPROVED_EXIT
    except MissingKey as error:
        print(f"CAPTION_NO_KEY: {error}", flush=True)
        return NO_KEY_EXIT
    except CaptionFileError as error:
        print(f"CAPTION_FILE_ERROR: {error}", flush=True)
        return CAPTION_FILE_EXIT
    except PreflightFailed as error:
        print("GPT54_PREFLIGHT_FAILED " + json.dumps(error.record, sort_keys=True), flush=True)
        return PREFLIGHT_FAILED_EXIT
    return INCOMPLETE_EXIT if errors else 0


if __name__ == "__main__":
    sys.exit(main())
