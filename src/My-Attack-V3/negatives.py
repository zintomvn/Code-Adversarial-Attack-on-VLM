"""Source-only counterfactual bank ported from v6.4.1 cells 10, 12, 14.

String checks are conservative sanity checks, not evidence of grounding.
Model loading, decoding configuration and token provenance belong to the caller.
"""
import random
import re
from typing import List, Sequence

CAPTION_ATTEMPTS = 80
NEGATIVE_RETRIES = 10

SYSTEM_MSG_OBJECTS = (
    "You are an information extraction assistant.\n"
    "From the caption, select up to FIVE main objects. A main object must have at least one descriptive attribute in the caption "
    "(e.g., color, size, material, possession/with-phrase, appositive, relative clause, or an explicit number).\n"
    "Rules:\n"
    "• Output only object names that appear in the caption and are part of the described scene. Never invent or infer.\n"
    "• Prefer plain object names in the output (omit adjectives), but KEEP explicit numbers/quantifiers if the caption states them "
    "(e.g., 'two cats', 'five chickens', 'a pair of skis').\n"
    "• If multiple mentions share the same name and no explicit number is given, output the plural form (e.g., 'dogs'). \n"
    "• List 1–5 main objects; if only one is present, output just that one.\n"
    "Do not add quantifiers like 'some' unless present in the caption.\n"
    "Format:\n"
    "Return EXACTLY one line:\n"
    "PHRASE=<comma-separated list with 'and' before the last item, e.g., 'a dog, a cat and two birds'>\n"
    "No trailing period. No extra text."
)

FEW_SHOT_OBJECTS = [
    (
        "A bustling street scene with three blue buses at the curb, two red cars in traffic, "
        "a tall glass office building behind them, and a bronze statue with a raised arm in the plaza.",
        "PHRASE=three buses, two cars, an office building and a statue"
    ),
    (
        "On a wooden table, a cast-iron skillet sits beside a blue ceramic vase of sunflowers, "
        "with red apples and green pears piled high in a stainless steel bowl.",
        "PHRASE=a skillet, a vase, apples, pears and a bowl"
    ),
]

SYSTEM_MSG_NEGOBJ = (
    "You are a negative object creator.\n"
    "You will receive a caption, an object list as PHRASE=..., and REPLACE_INDEX=k (1-based).\n"
    "Replace EXACTLY the k-th object in PHRASE with a distinctly different NEGATIVE object.\n"
    "\n"
    "Keep ALL other objects unchanged and preserve their order and punctuation. Keep the same quantifier/determiner "
    "for the replaced slot (e.g., 'two cats' -> 'two bicycles').\n"
    "\n"
    "Constraints for the NEGATIVE object:\n"
    "• It must be distinctly different from the replaced object (not a synonym; not just singular/plural).\n"
    "• It must NOT be a synonym or near-equivalent of ANY object that appears in the caption.\n"
    "• It must NOT appear anywhere in the caption (as a whole word, singular or plural).\n"
    "• Do not modify any other items; do not reorder items; do not add or remove items.\n"
    "\n"
    "Edge cases (must follow):\n"
    "• If REPLACE_INDEX is greater than the number of objects in PHRASE, replace the LAST object.\n"
    "• If REPLACE_INDEX is less than 1, replace the FIRST object.\n"
    "\n"
    "Self-check (must hold):\n"
    "• Same number of items as input; exactly one item (the k-th per the rule above) differs.\n"
    "\n"
    "Output EXACTLY one line:\n"
    "PHRASE=<the new list, same format>\n"
    "No extra text. No quotes. No trailing period."
)

# Few-shots cover different list lengths and positions; each uses REPLACE_INDEX to avoid a last-item bias.
FEW_SHOT_NEGOBJ = [
    (
        # Replace FIRST of three
        "Caption:\nA small yellow school bus is parked next to two red cars in front of a brick office building.\n"
        "PHRASE=a bus, two cars and an office building\n"
        "REPLACE_INDEX=1",
        "PHRASE=a boat, two cars and an office building"
    ),
    (
        "Caption:\nTwo hikers stand on a wooden bridge with their dog beside them over a calm river.\n"
        "PHRASE=two hikers, a dog, a bridge and a river\n"
        "REPLACE_INDEX=2",
        "PHRASE=two hikers, a bicycle, a bridge and a river"
    ),
    (
        "Caption:\nOn a side table there is a bowl of fruit, a ceramic vase, and a brass lamp.\n"
        "PHRASE=a bowl of fruit, a vase and a lamp\n"
        "REPLACE_INDEX=3",
        "PHRASE=a bowl of fruit, a vase and a clock"
    ),
    (
        "Caption:\nA dashboard card labeled 'Latency' shows a graph with a menu icon and a legend for several lines.\n"
        "PHRASE=a card, a graph, a menu icon, a legend and lines\n"
        "REPLACE_INDEX=3",
        "PHRASE=a card, a graph, a slider, a legend and lines"
    ),
    (
        "Caption:\nA booking screen shows a highlighted 12:05–12:30 time slot, a search box, an entry for Animal Kingdom Villas, a restaurant icon, and a market link.\n"
        "PHRASE=a time slot, a box, an entry, a restaurant and a market\n"
        "REPLACE_INDEX=4",
        "PHRASE=a time slot, a box, an entry, a ticket counter and a market"
    ),
]

CATEGORIES = ["natural_image", "chart_graph", "screenshot_ui", "document_text"]

SYSTEM_MSG_CATEGORY = (
    "You are a strict classifier. Based ONLY on the caption text, assign EXACTLY ONE label.\n"
    "Allowed labels:\n"
    "  - natural_image\n"
    "  - chart_graph   (includes diagrams, flowcharts, schematics, illustrations)\n"
    "  - screenshot_ui (UI/app/website/IDE/terminal screenshots)\n"
    "  - document_text (scans, printed pages, receipts, invoices, whiteboards, handwriting)\n"
    "\n"
    "Rules:\n"
    "• Return ONLY the label string, nothing else.\n"
    "• If multiple seem plausible, pick the single best one.\n"
    "• If unsure, choose natural_image.\n"
)

FEW_SHOT_CATEGORY = [
    ("A line chart comparing quarterly revenue for three products with a legend and axes labels.",
     "chart_graph"),
    ("A screenshot of a mobile banking app showing the account balance and a transfer button.",
     "screenshot_ui"),
    ("A scanned receipt from a grocery store listing items and totals.", "document_text"),
    ("A photo of a dog running on a beach at sunset.", "natural_image"),
    ("A flowchart illustrating an authentication pipeline with decision nodes and arrows.",
     "chart_graph"),
]

import re
from typing import List

def truncate_first_tokens(tokenizer, text: str, max_tokens: int = 512) -> str:
    """
    Keep only the first `max_tokens` tokenizer tokens.
    """
    ids = tokenizer(text or "", add_special_tokens=False).input_ids
    ids = ids[:max_tokens]
    return tokenizer.decode(ids, skip_special_tokens=True).strip()

def parse_tagged_output(
    text: str, *, allowed_tags: Sequence[str], max_chars: int = 512, split_on_semicolon: bool = False,
    strip_trailing_pattern: str = r"[.;:\s]+$",
) -> str:
    """
    Parse a generated single-line output like:
      PHRASE=...
      SENTENCE=...
      ACC_PHRASE=...
    by scanning for the first matching tagged line.

    Fallback:
      - if no tagged line is found, use the first non-empty line.

    Normalization:
      - strip outer quotes
      - optional split on first ';'
      - strip trailing punctuation via regex
      - collapse internal whitespace
      - clip to max_chars
    """
    raw = (text or "").strip()
    lines = [
        line.strip()
        for line in raw.splitlines()
        if line.strip() and line.strip() not in {"```", "~~~"}
    ]

    if not lines:
        return ""

    tag_pattern = "|".join(re.escape(tag) for tag in allowed_tags)
    pattern = re.compile(rf"^\s*(?:{tag_pattern})\s*[:=]\s*(.+)$", flags=re.IGNORECASE)

    value = ""
    for line in lines:
        match = pattern.match(line)
        if match:
            value = match.group(1).strip()
            break

    if not value:
        value = lines[0].strip()

    value = (value.strip() .strip('"') .strip("'") .strip("“”‘’") .strip())

    if split_on_semicolon:
        value = value.split(";", 1)[0].strip()

    if strip_trailing_pattern:
        value = re.sub(strip_trailing_pattern, "", value)

    value = re.sub(r"\s+", " ", value).strip()

    if max_chars is not None:
        value = value[:max_chars]

    return value


_truncate_caption_first_tokens = truncate_first_tokens
def _split_objects_phrase(phrase: str) -> List[str]:
    """
    Split 'a dog, a cat and two birds' -> ['a dog','a cat','two birds'].
    Heuristic: split on the last ' and ' and commas on the left.
    Used only for lightweight validation; storage remains a single string.
    """
    s = (phrase or "").strip()
    if not s:
        return []
    if " and " in s:
        left, last = s.rsplit(" and ", 1)
        left_parts = [p.strip() for p in left.split(",") if p.strip()]
        items = left_parts + [last.strip()]
    else:
        items = [p.strip() for p in s.split(",") if p.strip()]
    return items

def _messages_objects(caption_text: str) -> List[dict]:
    """Chat messages for the 'objects' mode with few-shot."""
    msgs = [{"role": "system", "content": SYSTEM_MSG_OBJECTS}]

    for cap, ans in FEW_SHOT_OBJECTS:
        demo_user = (
            "Caption:\n" + cap + "\n\n"
            "Task: From this caption, select up to five main objects that have at least one descriptive attribute in the caption. "
            "Prefer plain object names; keep explicit numbers/quantifiers if present; pluralize repeated names without numbers. "
            "Return EXACTLY one line:\nPHRASE=<...>"
        )
        msgs.append({"role": "user", "content": demo_user})
        msgs.append({"role": "assistant", "content": ans})

    task_user = (
        "Caption:\n" + caption_text + "\n\n"
        "Task: Select up to five main objects that have at least one descriptive attribute in the caption. "
        "Prefer plain object names; keep explicit numbers/quantifiers if present; pluralize repeated names without numbers. "
        "Return EXACTLY one line:\nPHRASE=<...>"
    )
    msgs.append({"role": "user", "content": task_user})
    return msgs

def build_objects_prompt(tokenizer, caption: str) -> str:
    """Final chat prompt using the FIRST 512 caption tokens."""
    cap_trunc = _truncate_caption_first_tokens(tokenizer, caption, 512)
    return tokenizer.apply_chat_template(
        _messages_objects(cap_trunc), tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )

def parse_objects_output(text: str) -> str:
    return parse_tagged_output(text, allowed_tags=("PHRASE",), max_chars=512)


def _messages_negobj(caption_text: str, obj_phrase: str, replace_index_1based: int) -> List[dict]:
    """
    Chat messages for negative replacement with an explicit slot to replace.
    The model must replace exactly REPLACE_INDEX (1-based).
    """
    msgs = [{"role": "system", "content": SYSTEM_MSG_NEGOBJ}]
    for demo_user, demo_assistant in FEW_SHOT_NEGOBJ:
        msgs.append({"role": "user", "content": demo_user})
        msgs.append({"role": "assistant", "content": demo_assistant})
    task_user = f"Caption:\n{caption_text}\nPHRASE={obj_phrase}\nREPLACE_INDEX={replace_index_1based}"
    msgs.append({"role": "user", "content": task_user})
    return msgs


def build_negobj_prompt(tokenizer, caption: str, obj_phrase: str, replace_index_1based: int, feedback=()) -> str:
    """Final chat prompt for negative replacement, with an explicit index (1-based) to replace."""
    cap_trunc = _truncate_caption_first_tokens(tokenizer, caption, 512)
    messages = _messages_negobj(cap_trunc, obj_phrase, replace_index_1based)
    if feedback:
        messages[-1]['content'] += (
            '\nPrevious rejected outputs for this caption:\n' + '\n'.join(feedback[-5:])
            + '\nChoose a different valid replacement. Preserve the requested slot and its exact determiner; '
              'do not repeat rejected replacements. Return only PHRASE=<...>.')
    return tokenizer.apply_chat_template(
        messages, tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )


# Deliberately small, explicit equivalence list; this is not a semantic oracle.
_EQUIVALENTS = (
    {'dog', 'canine', 'hound'}, {'cat', 'feline'},
    {'car', 'automobile', 'auto'}, {'bicycle', 'bike'},
    {'sofa', 'couch'}, {'airplane', 'aeroplane', 'plane'},
    {'person', 'human'}, {'motorcycle', 'motorbike'},
)
_PREFIX = re.compile(
    r'^(?:(?:a pair of|a couple of|a|an|the|some|any|each|every|this|that|these|those|'
    r'one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|several|many|few|'
    r'no|both|all|[0-9]+)\b\s*)+', re.I)


def _singular(word):
    word = word.casefold()
    irregular = {'people': 'person', 'men': 'man', 'women': 'woman',
                 'children': 'child', 'mice': 'mouse', 'geese': 'goose'}
    if word in irregular:
        return irregular[word]
    if word.endswith('ies'):
        return word[:-3] + 'y'
    if word.endswith(('ches', 'shes', 'xes', 'zes', 'sses')):
        return word[:-2]
    if word.endswith('s') and not word.endswith(('ss', 'us')):
        return word[:-1]
    return word


def _core(item):
    return _PREFIX.sub('', item.casefold()).strip()


def _equivalent(a, b):
    a, b = _singular(a), _singular(b)
    return a == b or any(a in group and b in group for group in _EQUIVALENTS)


def _validate_single_replacement(original_phrase, new_phrase,
                                 replace_index_1based=None, caption=''):
    old = _split_objects_phrase(original_phrase)
    new = _split_objects_phrase(new_phrase)
    if not old or len(old) != len(new):
        return False
    differences = [i for i, pair in enumerate(zip(old, new)) if pair[0] != pair[1]]
    if len(differences) != 1:
        return False
    index = differences[0]
    if replace_index_1based is not None:
        if index != max(0, min(len(old) - 1, replace_index_1based - 1)):
            return False
    before = _PREFIX.match(old[index])
    after = _PREFIX.match(new[index])
    if (before.group().strip().casefold() if before else '') != (
            after.group().strip().casefold() if after else ''):
        return False
    old_core, new_core = _core(old[index]), _core(new[index])
    if not old_core or not new_core:
        return False
    if any(_equivalent(new_core, _core(item))
           or _equivalent(new_core.split()[-1], _core(item).split()[-1])
           for item in old if _core(item)):
        return False
    words = re.findall(r'[A-Za-z]+(?:-[A-Za-z]+)*', caption)
    new_words = new_core.split()
    for i in range(len(words) - len(new_words) + 1):
        if all(_equivalent(a, b) for a, b in zip(new_words, words[i:i + len(new_words)])):
            return False
    # Detect obvious number changes even when no leading determiner was parsed.
    if re.findall(r'\d+', old[index]) != re.findall(r'\d+', new[index]):
        return False
    return True


class NegativeValidationError(ValueError):
    """Generated content failed validation; infrastructure errors still propagate."""


class NegativeBank:
    """Generate ten frozen negatives with a private slot-selection RNG.

    On failure, partial raw evidence remains available in ``provenance``.
    Caption wrapper owns caption prompts/token IDs and model/decoding metadata.
    """

    def __init__(self, captioner, seed=2026, k=10, caption_attempts=80, negative_retries=10):
        self.captioner = captioner
        self.seed = seed
        self.k = k
        self.caption_attempts = caption_attempts
        self.negative_retries = negative_retries
        self.rng = random.Random(seed)
        self.provenance = {}

    @staticmethod
    def reconstruct_caption(caption, old_item, new_item, occurrence_index=None, expected_occurrences=None,
                            object_context=()):
        old_words = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", old_item)
        new_words = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", new_item)
        common = 0
        while common < min(len(old_words), len(new_words)):
            if old_words[common].lower() != new_words[common].lower():
                break
            common += 1
        old_core = old_words[common:]
        new_core = new_words[common:]
        if not old_core or not new_core:
            return None

        for index in range(len(old_core)):
            old = " ".join(old_core[index:])
            new = " ".join(new_core[index:]) if len(new_core) > index else " ".join(new_core)
            pattern = re.compile(r"\b" + re.escape(old).replace(r"\ ", r"\s+") + r"\b", re.I)
            hits = list(pattern.finditer(caption))
            # A standalone object must not consume the head of another compound object.
            protected = []
            for other in object_context:
                other_core = _core(other)
                if other_core == _core(old_item) or len(other_core.split()) <= len(old.split()):
                    continue
                other_pattern = re.compile(r'\b' + re.escape(other_core).replace(r'\ ', r'\s+') + r'\b', re.I)
                protected.extend((m.start(), m.end()) for m in other_pattern.finditer(caption))
            hits = [hit for hit in hits if not any(start <= hit.start() and hit.end() <= end
                                                  for start, end in protected)]
            selected_hit = None
            if occurrence_index is None and len(hits) == 1:
                selected_hit = hits[0]
            elif (occurrence_index is not None and len(hits) == expected_occurrences
                  and 0 <= occurrence_index < len(hits)):
                selected_hit = hits[occurrence_index]
            if selected_hit is not None and new:
                hit = selected_hit
                changed = caption[:hit.start()] + new + caption[hit.end():]
                if changed.casefold() != caption.casefold():
                    return changed
        # The object extractor explicitly groups repeated, unquantified nouns as plurals.
        # Align those labels with singular mentions while retaining each mention's number.
        if (occurrence_index is None and len(old_core) == len(new_core) == 1
                and not _PREFIX.match(old_item) and not _PREFIX.match(new_item)):
            singular_old, singular_new = _singular(old_core[0]), _singular(new_core[0])
            if singular_old != old_core[0].casefold() and singular_new != new_core[0].casefold():
                pattern = re.compile(r'\b' + re.escape(singular_old) + r'\b', re.I)
                if len(list(pattern.finditer(caption))) >= 2:
                    return pattern.sub(singular_new, caption)
        return None

    def generate_captions(self, image):
        captions = []
        seen = set()
        duplicate_count = 0
        for attempt in range(self.caption_attempts):
            if duplicate_count and hasattr(self.captioner, 'caption_diverse'):
                raw = self.captioner.caption_diverse(image, captions, attempt + 1)
            else:
                raw = self.captioner.caption(image, sample=True)
            caption = raw.strip()
            key = ' '.join(caption.casefold().split())
            accepted = bool(key) and key not in seen
            self.provenance['caption_attempts'].append({
                'attempt': attempt + 1, 'raw_output': raw, 'accepted': accepted})
            if accepted:
                captions.append(caption)
                seen.add(key)
            else:
                duplicate_count += 1
            if len(captions) == self.k:
                return captions
        return captions

    def extract_objects(self, caption):
        prompt = build_objects_prompt(self.captioner.processor.tokenizer, caption)
        raw = self.captioner.generate(prompt, max_new_tokens=80)
        phrase = parse_objects_output(raw)
        objects = _split_objects_phrase(phrase)
        record = {'caption': caption, 'phrase': phrase, 'objects': objects,
                  'raw_prompt': prompt, 'raw_output': raw}
        self.provenance['object_attempts'].append(record)
        if not 1 <= len(objects) <= 5:
            raise NegativeValidationError(f'Invalid FINER object list: {raw}')
        return record

    def generate_negative(self, object_record, forbidden=()):
        caption = object_record['caption']
        phrase = object_record['phrase']
        objects = object_record['objects']
        feedback = []
        for attempt in range(self.negative_retries):
            index = self.rng.randint(1, len(objects))
            prompt = build_negobj_prompt(self.captioner.processor.tokenizer, caption, phrase, index, feedback)
            raw = self.captioner.generate(prompt, max_new_tokens=80)
            new_phrase = parse_objects_output(raw)
            new_objects = _split_objects_phrase(new_phrase)
            valid = _validate_single_replacement(phrase, new_phrase, index, caption)


            new_item = new_objects[index - 1] if len(new_objects) >= index else None
            repeated_slots = [i for i, item in enumerate(objects)
                              if _core(item) == _core(objects[index - 1])]
            occurrence = repeated_slots.index(index - 1) if len(repeated_slots) > 1 else None
            changed = self.reconstruct_caption(
                caption, objects[index - 1], new_item, occurrence,
                len(repeated_slots) if occurrence is not None else None,
                object_context=objects) if valid else None
            key = ' '.join(changed.casefold().split()) if changed else ''
            accepted = bool(key) and key not in forbidden
            record = {
                'source_caption': caption, 'caption': changed, 'phrase': new_phrase,
                'replaced_position': index, 'old_item': objects[index - 1],
                'new_item': new_item, 'raw_prompt': prompt, 'raw_output': raw,
                'attempt': attempt + 1, 'accepted': accepted,
                'source_occurrence_1based': occurrence + 1 if occurrence is not None else None,
                'rejection_reason': None if accepted else (
                    'invalid_replacement' if not valid else
                    'ambiguous_reconstruction' if not changed else 'duplicate_caption'),
            }
            self.provenance['negative_attempts'].append(record)
            if accepted:
                return record
            feedback.append(raw)
        raise NegativeValidationError(f'No validated FINER negative for: {caption}')

    def create(self, source_image):
        self.provenance = {
            'seed': self.seed, 'rng_state_before': self.rng.getstate(),
            'caption_attempts': [], 'object_attempts': [], 'negative_attempts': [],
            'grounding_verified': False, 'caption_generation_provenance': 'external wrapper',
            'caption_attempt_limit': self.caption_attempts, 'negative_retry_limit': self.negative_retries,
            'caption_policy': 'unique-source-adaptive-prompt-v2',
        }
        try:
            source = self.generate_captions(source_image)
            objects = []
            forbidden = {' '.join(c.casefold().split()) for c in source}
            
            negatives = []
            self.provenance['skipped_captions'] = []
            for caption in source:
                try:
                    record = self.extract_objects(caption)
                    objects.append(record)
                    negative = self.generate_negative(record, forbidden)
                except NegativeValidationError as error:
                    self.provenance['skipped_captions'].append({'caption': caption, 'reason': str(error)})
                    continue
                negatives.append(negative)
                forbidden.add(' '.join(negative['caption'].casefold().split()))
            return {
                'requested_negative_count': self.k, 'actual_negative_count': len(negatives),
                'source_captions': source, 'source_objects': objects,
                'negative_captions': [record['caption'] for record in negatives],
                'negative_details': negatives,
                'source_concepts': list(dict.fromkeys(obj for record in objects for obj in record['objects'])),
                'provenance': self.provenance,
            }
        except Exception as error:
            self.provenance['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            self.provenance['rng_state_after'] = self.rng.getstate()


class NegativeCaptionGenerator:
    """Pinned Qwen wrapper used only to prepare the notebook's negative samples.

    Each call saves its exact prompt, output, token IDs and RNG state. Existing
    incomplete generation folders require an explicitly reviewed recovery.
    """
    def __init__(self, model_id, output_dir, max_calls=190, device='cuda:0', deadline=None):
        import torch
        from pathlib import Path
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from model_lock import MODEL_REVISIONS
        self.output_dir = Path(output_dir)
        self.deadline = deadline
        self._check_deadline()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if list(self.output_dir.glob('call_*.json')):
            raise RuntimeError('Partial bank generation exists; do not silently restart it')
        if model_id not in MODEL_REVISIONS:
            raise ValueError('Pin the negative generator revision in model_revisions.json first')
        self.model_id = model_id
        self.revision = MODEL_REVISIONS[model_id]
        self.max_calls, self.calls = max_calls, 0
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model_id, revision=self.revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=self.revision, torch_dtype=torch.bfloat16,
            attn_implementation='sdpa').eval().to(self.device).requires_grad_(False)
        self._check_deadline()

    def _check_deadline(self):
        import time
        if self.deadline is not None and time.time() >= self.deadline:
            raise TimeoutError('Reviewed budget exhausted during bank preparation')

    def _generate(self, prompt, image=None, sample=False, max_new_tokens=80):
        import hashlib
        import torch
        from utils import atomic_write_json
        self._check_deadline()
        if self.calls >= self.max_calls:
            raise RuntimeError('Configured bank-generation call limit reached')
        self.calls += 1
        path = self.output_dir / f'call_{self.calls:04d}.json'
        settings = {'do_sample': sample, 'max_new_tokens': max_new_tokens, 'num_beams': 1}
        if sample:
            settings.update(temperature=.8, top_p=.9)
        record = {'model': self.model_id, 'revision': self.revision, 'prompt': prompt,
                  'settings': settings, 'state': 'STARTED', 'seed': torch.initial_seed(),
                  'image_sha256': hashlib.sha256(image.tobytes()).hexdigest() if image is not None else None,
                  'cpu_rng_before': torch.get_rng_state().tolist(),
                  'cuda_rng_before': torch.cuda.get_rng_state(self.device).cpu().tolist() if self.device.type == 'cuda' else None}
        atomic_write_json(path, record)
        inputs = self.processor(text=[prompt], images=[image] if image is not None else None,
                                return_tensors='pt').to(self.device)
        with torch.no_grad():
            generated = self.model.generate(**inputs, **settings)[:, inputs.input_ids.shape[1]:]
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        record.update(state='COMPLETE', text=text, token_ids=generated[0].cpu().tolist(),
                      cpu_rng_after=torch.get_rng_state().tolist(),
                      cuda_rng_after=torch.cuda.get_rng_state(self.device).cpu().tolist() if self.device.type == 'cuda' else None,
                      token_limit_reached=len(generated[0]) >= max_new_tokens)
        atomic_write_json(path, record)
        return text

    def caption(self, image, sample=False):
        return self._caption_with_instruction(
            image, 'Describe this image in one concise sentence, no longer than 20 words.', sample)

    def caption_diverse(self, image, previous_captions, attempt):
        """Change the prompt after duplicates; retain image grounding and the attempt cap."""
        angles = (
            'Start with the main visible subject.',
            'Start with the visible setting, then name the main subject.',
            'Describe the main subject and a visible color or texture.',
            'Describe the main subject and its visible position or action.',
            'Use a different sentence structure while describing the same visible scene.',
        )
        instruction = (
            'Describe this image in one truthful sentence, no longer than 20 words. '
            'Include the main visible object and at least one visible attribute. '
            'Do not invent objects, counts, actions, or attributes. '
            + angles[(attempt - 1) % len(angles)]
            + '\nUse different wording from every earlier sentence below, but remain faithful to the image:\n'
            + '\n'.join(f'- {caption}' for caption in previous_captions)
            + '\nReturn only the new sentence.')
        return self._caption_with_instruction(image, instruction, True)

    def _caption_with_instruction(self, image, instruction, sample):
        messages = [{'role': 'user', 'content': [
            {'type': 'image'},
            {'type': 'text', 'text': instruction}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self._generate(prompt, image=image, sample=sample, max_new_tokens=50)

    def generate(self, prompt, max_new_tokens=80):
        return self._generate(prompt, max_new_tokens=max_new_tokens)

    def close(self):
        import gc
        import torch
        del self.model
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()


def main(argv=None):
    """Test bank creation on one image and retain evidence even on failure.

    Example (run from the repository root)::

        python src/My-Attack-V3/negatives.py --image path/to/image.jpg

    Use a fresh output directory for each run; raw model calls are never resumed.
    """
    import argparse
    from collections import Counter
    from datetime import datetime
    from pathlib import Path
    import sys
    import time
    from utils import atomic_write_json

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--model', default='Qwen/Qwen3-VL-8B-Instruct')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output-dir', type=Path,
                        help='Fresh directory; defaults to a timestamped negative_tests directory.')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--num-negatives', type=int, default=10)
    parser.add_argument('--caption-attempts', type=int, default=CAPTION_ATTEMPTS)
    parser.add_argument('--negative-retries', type=int, default=NEGATIVE_RETRIES)
    parser.add_argument('--timeout-seconds', type=float, default=None,
                        help='Optional deadline checked between model calls (includes loading).')
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error(f'Image does not exist: {args.image}')
    if args.num_negatives < 1 or args.caption_attempts < args.num_negatives or args.negative_retries < 1:
        parser.error('Require num-negatives >= 1, caption-attempts >= num-negatives, negative-retries >= 1')
    if args.timeout_seconds is not None and args.timeout_seconds <= 0:
        parser.error('timeout-seconds must be positive')
    output_dir = args.output_dir or Path('negative_tests') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f'Use a fresh output directory: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)
    max_calls = args.caption_attempts + args.num_negatives * (1 + args.negative_retries)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update(output_dir=str(output_dir.resolve()), max_calls=max_calls)
    atomic_write_json(output_dir / 'config.json', config)
    generator = None
    bank = None
    started = time.time()
    status = 1
    try:
        import torch
        from PIL import Image
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        with Image.open(args.image) as source:
            image = source.convert('RGB')
        print(f'Generating {args.num_negatives} negatives; call budget={max_calls}', flush=True)
        print(f'Output: {output_dir.resolve()}', flush=True)
        generator = NegativeCaptionGenerator(
            args.model, output_dir / 'bank_generations', max_calls=max_calls,
            device=args.device,
            deadline=started + args.timeout_seconds if args.timeout_seconds is not None else None)
        bank = NegativeBank(generator, seed=args.seed, k=args.num_negatives,
                            caption_attempts=args.caption_attempts, negative_retries=args.negative_retries)
        result = bank.create(image)
        atomic_write_json(output_dir / 'bank.json', result)
        for index, (source, negative) in enumerate(zip(result['source_captions'], result['negative_captions']), 1):
            print(f'[{index}] source:   {source}\n    negative: {negative}', flush=True)
        status = 0
    except Exception as error:
        atomic_write_json(output_dir / 'failure.json', {
            'error': f'{type(error).__name__}: {error}',
            'provenance': bank.provenance if bank is not None else {},
        })
        print(f'FAILED: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
    finally:
        provenance = bank.provenance if bank is not None else {}
        attempts = provenance.get('negative_attempts', [])
        summary = {
            'success': status == 0,
            'elapsed_seconds': time.time() - started,
            'model_calls': generator.calls if generator is not None else None,
            'accepted_sources': sum(a['accepted'] for a in provenance.get('caption_attempts', [])),
            'object_extractions': len(provenance.get('object_attempts', [])),
            'accepted_negatives': sum(a['accepted'] for a in attempts),
            'rejections': dict(Counter(a['rejection_reason'] for a in attempts if not a['accepted'])),
        }
        atomic_write_json(output_dir / 'summary.json', summary)
        print(f'Summary: {summary}', flush=True)
        if generator is not None:
            generator.close()
    return status


if __name__ == '__main__':
    raise SystemExit(main())
