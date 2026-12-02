"""Stage 1–2: grounded Qwen3-VL caption banks and surrogate-ranked negatives.

Images passed to this module are PIL RGB images. Target captions are positives.
Each text embedding list contains one [K, D_model] tensor per CLIP backbone;
different backbone dimensions are never averaged together. No gradients or
image optimization are performed here. Image-conditioned self-verification
reduces hallucinations but is not an independent factual guarantee.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from stage12_prompts import (
    CONCEPT_DECOMPOSITION_PROMPT,
    CONCEPT_TYPES,
    COUNTERFACTUAL_NEGATIVE_PROMPT,
    COUNTERFACTUAL_REPLACEMENT_PROMPT,
)

# Prompt concept extraction
DEFAULT_CAPTION_PROMPT = (
    "Describe only clearly visible subjects, objects, actions, and spatial relations. "
    "Use short English captions, at most 20 words each. Do not infer intentions, "
    "identities, hidden objects, or uncertain details. Vary wording, not visible facts."
)
DEFAULT_CONCEPT_PROMPT_V1 = (
    "Extract important literal phrases from the caption: subjects and objects first, "
    "then actions, relations, and attributes. Preserve the exact spelling."
)

DEFAULT_CONCEPT_PROMPT_V2 = CONCEPT_DECOMPOSITION_PROMPT
DEFAULT_CONCEPT_PROMPT = DEFAULT_CONCEPT_PROMPT_V2

def parse_json_response(response: str) -> Any:
    """Decode a JSON response, optionally wrapped in one Markdown code fence.

    Explanatory prose is rejected instead of guessing which fragment is the
    intended output. A ValueError lets the calling stage retry generation.
    """
    response = response.strip()
    if response.startswith("```"):
        response = re.sub(r"^```(?:json)?\s*", "", response, flags=re.IGNORECASE)
        response = re.sub(r"\s*```$", "", response)
    return json.loads(response)


def _unique_strings(values: Any) -> list[str]:
    """Validate a JSON string list and remove blanks/case-insensitive duplicates."""
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError("Expected a JSON array of strings.")
    unique = {}
    for value in values:
        value = " ".join(value.split())
        if value:
            unique.setdefault(value.casefold(), value)
    return list(unique.values())


def _phrase_pattern(phrase: str) -> re.Pattern:
    """Match a literal concept at word boundaries, including multiword phrases."""
    return re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.IGNORECASE)


def parse_concept_groups(response: Any, caption: str, n_limit: int) -> dict[str, list[str]]:
    """Validate typed concept JSON and retain at most ``n_limit`` literal spans.

    The response must contain exactly five category keys. Invented phrases and
    duplicates are discarded. Empty categories are retained for inspection.
    """
    if not isinstance(response, dict) or set(response) != set(CONCEPT_TYPES):
        raise ValueError("Concept extraction must contain exactly five typed JSON keys.")
    groups = {category: [] for category in CONCEPT_TYPES}
    seen = set()
    for category in CONCEPT_TYPES:
        for concept in _unique_strings(response[category]):
            key = concept.casefold()
            if key not in seen and _phrase_pattern(concept).search(caption) and sum(map(len, groups.values())) < n_limit:
                groups[category].append(concept)
                seen.add(key)
    return groups


def validate_counterfactual_proposals(
    response: Any,
    positives: list[str],
    concepts: list[str],
    concept_types: dict[str, str] | None = None,
) -> list[str]:
    """Keep provenance-linked proposals that replace precisely one literal span.

    Every proposal points to its own original positive via ``positive_index``.
    We reconstruct the proposed negative from that positive and reject every
    mismatch, including appended intentions and modifications to other facts.
    """
    if not isinstance(response, list):
        raise ValueError("Negative proposals must be a JSON array of objects.")
    selected = {concept.casefold() for concept in concepts}
    candidates = []
    for item in response:
        if not isinstance(item, dict):
            continue
        index, concept, replacement = item.get("positive_index"), item.get("concept"), item.get("replacement")
        category, negative = item.get("concept_type"), item.get("negative_caption")
        if type(index) is not int or not 0 <= index < len(positives):
            continue
        if not all(isinstance(value, str) and value.strip() for value in (concept, replacement, category, negative)):
            continue
        if category not in CONCEPT_TYPES or concept.casefold() not in selected:
            continue
        if concept_types and concept_types.get(concept.casefold()) != category:
            continue
        if concept.casefold() == replacement.casefold() or "\n" in replacement or replacement.strip() != replacement:
            continue
        positive = positives[index]
        pattern = _phrase_pattern(concept)
        if not pattern.search(positive):
            continue
        expected = pattern.sub(lambda _: replacement, positive, count=1)
        if negative != expected or negative.casefold() == positive.casefold():
            continue
        candidates.append(negative)
    return _unique_strings(candidates)


def complete_replacement_proposals(response: Any, positives: list[str]) -> list[dict[str, Any]]:
    """Build full captions from four-field concept edits without LLM paraphrasing.

    A model may supply its own ``negative_caption`` for legacy compatibility;
    in that case the existing one-edit validator must still check it exactly.
    The helper never repairs a supplied, inconsistent full caption.
    """
    if not isinstance(response, list):
        raise ValueError("Negative proposals must be a JSON array of objects.")
    completed = []
    for item in response:
        if not isinstance(item, dict):
            continue
        index, concept, replacement = item.get("positive_index"), item.get("concept"), item.get("replacement")
        if type(index) is not int or not 0 <= index < len(positives):
            continue
        if not isinstance(concept, str) or not isinstance(replacement, str) or not concept.strip():
            continue
        if "negative_caption" in item:
            completed.append(item)
            continue
        if not replacement.strip() or replacement != replacement.strip() or "\n" in replacement:
            continue
        pattern = _phrase_pattern(concept)
        if not pattern.search(positives[index]):
            continue
        negative_caption = pattern.sub(lambda _: replacement, positives[index], count=1)
        completed.append({**item, "negative_caption": negative_caption})
    return completed


class Qwen3VLBackend:
    """Load one frozen dense Qwen3-VL model for both image and text JSON tasks.

    Args:
        model_name: Hugging Face model ID or local directory, e.g.
            ``Qwen/Qwen3-VL-8B-Instruct``.
        device: Explicit Torch device. This does not automatically shard models.
        max_new_tokens: Maximum generated tokens per request.
        temperature: Sampling temperature; zero selects greedy decoding.

    Transformers is imported only during construction, allowing CPU unit tests
    to use deterministic backends without downloading a VLM. Model load errors
    propagate; malformed JSON is handled by bounded retries in each stage.
    """

    def __init__(self, model_name: str, device: str, max_new_tokens: int = 1024, temperature: float = 0.7):
        if max_new_tokens < 1 or temperature < 0:
            raise ValueError("max_new_tokens must be positive and temperature nonnegative.")
        try:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as error:
            raise ImportError("Install a Transformers version with Qwen3-VL support (>=4.57).") from error

        self.device = torch.device(device)
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        dtype = torch.float32
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=dtype,
            )
            .eval()
            .to(self.device)
        )
        self.model.requires_grad_(False)
        self.config = {"model_name": model_name, "revision": getattr(self.model.config, "_commit_hash", None)}

    @torch.inference_mode()
    def generate_json(self, prompt: str, images: Sequence[Image.Image] = ()) -> Any:
        """Generate strict JSON from a prompt and zero or more PIL images.

        The chat template is rendered separately so PIL image preprocessing is
        explicit. Only newly generated tokens are decoded, excluding the prompt.
        """
        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": prompt + " Return JSON only, without explanation."})
        messages = [{"role": "user", "content": content}]
        return self.generate_json_messages(messages, images)

    @torch.inference_mode()
    def generate_json_messages(
        self, messages: list[dict], images: Sequence[Image.Image] = (),
        *, temperature: float | None = None, max_new_tokens: int | None = None,
    ) -> Any:
        """Generate JSON from a complete conversation, preserving few-shot roles.

        ``messages`` contains the system instruction, alternating demonstration
        turns and final user input. Optional sampling settings apply to this
        call only; caption-generation defaults are never mutated. Images follow
        the order of image placeholders in the conversation. ``last_response``
        retains raw text even if JSON parsing fails, allowing task checkpoints
        to explain malformed or truncated outputs without another generation.
        """
        import math

        sampling_temperature = self.temperature if temperature is None else temperature
        token_limit = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if not math.isfinite(sampling_temperature) or sampling_temperature < 0:
            raise ValueError("Generation temperature must be finite and nonnegative.")
        if type(token_limit) is not int or token_limit < 1:
            raise ValueError("Generation max_new_tokens must be a positive integer.")
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("Generation requires a final user message.")
        self.last_response = None
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        kwargs = {"images": list(images)} if images else {}
        inputs = self.processor(text=[text], return_tensors="pt", **kwargs).to(self.device)
        inputs.pop("token_type_ids", None)
        generation_kwargs = {"do_sample": sampling_temperature > 0}
        if sampling_temperature > 0:
            generation_kwargs["temperature"] = sampling_temperature
        output = self.model.generate(
            **inputs,
            max_new_tokens=token_limit,
            **generation_kwargs,
        )
        continuation = output[:, inputs["input_ids"].shape[1] :]
        response = self.processor.batch_decode(continuation, skip_special_tokens=True)[0]
        self.last_response = response
        eos = self.model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, (list, tuple)) else [eos]
        if continuation.shape[1] >= token_limit and continuation[0, -1].item() not in eos_ids:
            raise ValueError(f"Qwen JSON response was truncated at {token_limit} tokens.")
        return parse_json_response(response)


class CaptionBankGenerator:
    """Generate exactly K unique image captions without a separate verifier."""

    def __init__(self, backend: Any, max_attempts: int = 3):
        """Store a JSON generation backend and a positive retry limit."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive.")
        self.backend = backend
        self.max_attempts = max_attempts
        self.last_partial: list[str] = []

    def generate(self, image: Image.Image, prompt: str, k: int) -> list[str]:
        """Return K distinct VLM captions for the image, or raise ValueError.

        The image-conditioned prompt asks for observable details. Invalid JSON
        and duplicates are retried without an extra image-verification request;
        missing captions are never padded or copied. Hallucinations may remain.
        """
        if k < 1:
            raise ValueError("k must be positive.")
        accepted = []
        self.last_partial = []
        last_error = "Insufficient unique image captions."
        for _ in range(self.max_attempts):
            try:
                response = self.backend.generate_json(
                    prompt
                    + f" Generate {max(k - len(accepted), 3) if accepted else k} distinct captions as a JSON string array. "
                    + "Do not repeat: "
                    + json.dumps(accepted),
                    images=(image,),
                )
                existing = {caption.casefold() for caption in accepted}
                candidates = [
                    caption for caption in _unique_strings(response) if caption.casefold() not in existing
                ]
                if not candidates:
                    continue
                accepted.extend(candidates)
                self.last_partial = accepted[:k]
                if len(accepted) >= k:
                    return accepted[:k]
            except ValueError as error:
                last_error = str(error)
        raise ValueError(f"Could not build caption bank: {len(accepted)}/{k}. {last_error}")

    def create_caption_bank(
        self, source_image: Image.Image, target_image: Image.Image, prompt: str, k: int
    ) -> tuple[list[str], list[str]]:
        """Return (K source captions, K target captions), captioning images independently."""
        return self.generate(source_image, prompt, k), self.generate(target_image, prompt, k)


class SurrogateTextEncoder:
    """Adapt existing CLIP backbones to a consistent list-of-[K, D] interface."""

    def __init__(self, extractors: Sequence[Any]):
        """Use already loaded backbones; no extra surrogate weights are loaded."""
        if not extractors:
            raise ValueError("At least one text-capable surrogate is required.")
        self.extractors = list(extractors)

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> list[torch.Tensor]:
        """Encode and normalize texts per backbone, truncating to its text limit.

        Native CLIP tokenization also supports L336, whose legacy wrapper has
        no text_features_get method. Custom extractors can expose that method.
        """
        if not texts:
            raise ValueError("Cannot encode an empty text bank.")
        features = []
        for extractor in self.extractors:
            model = getattr(extractor, "model", None)
            tokenizer = getattr(extractor, "tokenizer", None)
            if tokenizer is None:
                tokenizer = getattr(getattr(extractor, "processor", None), "tokenizer", None)
            if model is not None and tokenizer is not None:
                limit = model.config.text_config.max_position_embeddings
                inputs = tokenizer(
                    list(texts), padding=True, truncation=True, max_length=limit, return_tensors="pt"
                ).to(model.device)
                vectors = model.get_text_features(**inputs)
                if not isinstance(vectors, torch.Tensor):
                    vectors = vectors.pooler_output
            elif hasattr(extractor, "text_features_get"):
                vectors = extractor.text_features_get(list(texts))
            else:
                raise TypeError("Surrogate must expose a CLIP tokenizer/model or text_features_get.")
            if vectors.ndim != 2 or vectors.shape[0] != len(texts):
                raise ValueError("Text features must have shape [number of captions, D].")
            if not torch.isfinite(vectors).all() or (vectors.norm(dim=-1) == 0).any():
                raise ValueError("Surrogate returned non-finite or zero text embeddings.")
            features.append(F.normalize(vectors.float(), dim=-1).detach())
        return features


@dataclass
class ConceptCandidate:
    """A literal caption concept and its mean cosine-ablation importance score."""

    concept: str
    score: float


class ConceptSelector:
    """Select concepts by their measured semantic effect on the surrogate."""

    def __init__(self, encoder: Any):
        """Accept an encoder whose encode(texts) returns per-backbone tensors."""
        self.encoder = encoder

    @torch.no_grad()
    def select_concept_words(
        self, concepts_list: list[str], positive_captions: list[str], n: int
    ) -> list[ConceptCandidate]:
        """Return the top N concepts by mean embedding change after phrase deletion.

        Score = mean(1 - cosine(f(caption), f(caption without concept))) over
        captions containing the concept and over backbones. Subjects/objects
        often rank highly but no grammatical priority is imposed on the score.
        """
        if n < 1 or not positive_captions:
            raise ValueError("n must be positive and positive_captions nonempty.")
        originals = self.encoder.encode(positive_captions)
        ranked = []
        for concept in _unique_strings(concepts_list):
            pattern = _phrase_pattern(concept)
            indices = [i for i, caption in enumerate(positive_captions) if pattern.search(caption)]
            if not indices:
                continue
            ablated = [" ".join(pattern.sub("", positive_captions[i]).split()) or "an image" for i in indices]
            features = self.encoder.encode(ablated)
            scores = [
                1 - F.cosine_similarity(full[indices], removed, dim=-1).mean()
                for full, removed in zip(originals, features)
            ]
            score = sum(value.item() for value in scores) / len(scores)
            ranked.append(ConceptCandidate(concept, score))
        return sorted(ranked, key=lambda item: item.score, reverse=True)[:n]

    def select_with_caption_coverage(
        self, concepts_list: list[str], positive_captions: list[str], n_per_caption: int
    ) -> list[ConceptCandidate]:
        """Rank all literal concepts, retaining the top N present in each caption.

        Global top-N selection can focus on a single caption and leave most
        of a K-caption bank impossible to edit. Coverage preserves the original
        CLIP-ablation ordering while making each caption independently usable.
        The same concept shared by several captions appears only once.
        """
        ranked = self.select_concept_words(concepts_list, positive_captions, len(concepts_list))
        selected = {}
        for caption in positive_captions:
            available = [candidate for candidate in ranked if _phrase_pattern(candidate.concept).search(caption)]
            for candidate in available[:n_per_caption]:
                selected.setdefault(candidate.concept.casefold(), candidate)
        return sorted(selected.values(), key=lambda item: item.score, reverse=True)


class CounterfactualProposalBuilder:
    """Request short structured concept edits and reconstruct exact-one-edit text.

    The prompt assigns original positive indices to each task, so the small
    instruct model need only choose a concept and replacement. Full captions
    are reconstructed in Python and checked by the strict provenance validator.
    No image verification is performed, so semantic contradictions are unconfirmed.
    """

    def __init__(self, backend: Any):
        """Store the model backend and counters for diagnosing rejected edits."""
        self.backend = backend
        self.stats: dict[str, int] = {}

    def propose(
        self,
        positives: list[str],
        sources: list[str],
        concepts: list[str],
        technique: str,
        count: int,
        concept_types: dict[str, str] | None = None,
        avoid: Sequence[str] = (),
    ) -> list[str]:
        """Generate candidates across captions in batches with visible provenance.

        Each task offers up to three ranked concepts found in its own caption.
        Repeated passes rotate these concepts and show earlier negatives as
        exclusions. A failure to obtain a valid edit is recorded, never padded.
        """
        matches = []
        for index, caption in enumerate(positives):
            options = [
                {"concept": concept, "type": (concept_types or {}).get(concept.casefold(), "object")}
                for concept in concepts if _phrase_pattern(concept).search(caption)
            ]
            if options:
                matches.append((index, caption, options))
        self.stats = {"eligible_positives": len(matches), "model_records": 0, "valid_edits": 0, "failed_batches": 0}
        if not matches:
            return []
        accepted = []
        last_error = None
        for start in range(0, count, 4):
            batch_count = min(4, count - start)
            tasks = []
            for position in range(start, start + batch_count):
                index, caption, options = matches[position % len(matches)]
                turn = position // len(matches)
                rotated = options[turn % len(options) :] + options[: turn % len(options)]
                tasks.append({
                    "positive_index": index,
                    "positive_caption": caption,
                    "selected_concepts": rotated[:3],
                })
            mode = (
                "Choose meaningful, visually incompatible semantic concepts."
                if technique == "semantic" else "Choose direct lexical substitutes of the same grammatical kind."
            )
            prompt = (
                COUNTERFACTUAL_REPLACEMENT_PROMPT
                + "\nTECHNIQUE: " + mode
                + "\nFINAL JSON INPUT: "
                + json.dumps({
                    "tasks": tasks,
                    "source_captions": sources[:3],
                    "count": batch_count,
                    "avoid_negative_captions": list(avoid) + accepted,
                }, ensure_ascii=False)
            )
            try:
                response = self.backend.generate_json(prompt)
                self.stats["model_records"] += len(response) if isinstance(response, list) else 0
                completed = complete_replacement_proposals(response, positives)
                indices = {task["positive_index"] for task in tasks}
                allowed = [
                    item for item in completed
                    if item.get("positive_index") in indices
                ]
                valid = validate_counterfactual_proposals(allowed, positives, concepts, concept_types)
                self.stats["valid_edits"] += len(valid)
                accepted = _unique_strings(accepted + valid)
            except ValueError as error:
                last_error = str(error)
                self.stats["failed_batches"] += 1
        if not accepted and last_error is not None:
            raise ValueError(f"No valid structured counterfactual proposal: {last_error}")
        return [caption for caption in accepted if caption.casefold() not in {s.casefold() for s in avoid}]


class NegativeSampleGenerator:
    """Decompose target captions and rank structured negative concept edits."""

    def __init__(self, backend: Any, encoder: Any, max_attempts: int = 3):
        """Reuse the VLM and surrogate encoder with bounded generation attempts."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive.")
        self.backend = backend
        self.encoder = encoder
        self.max_attempts = max_attempts
        self.last_diagnostics: dict[str, int] = {}
        self.last_partial: list[str] = []

    def decompose_concepts(self, positive_caption: str, prompt: str, n_limit: int) -> list[str]:
        """Flatten structured concept groups for the surrogate's existing API."""
        groups = self.decompose_concept_groups(positive_caption, prompt, n_limit)
        return [concept for category in CONCEPT_TYPES for concept in groups[category]]

    def decompose_concept_groups(
        self, positive_caption: str, prompt: str, n_limit: int
    ) -> dict[str, list[str]]:
        """Extract five typed concept arrays with grounded literal spans.

        Empty or malformed Qwen outputs are retried. An output item must be an
        actual substring of the supplied caption, so unsupported visual facts
        are excluded before selecting important concepts.
        """
        if n_limit < 1:
            raise ValueError("n_limit must be positive.")
        for _ in range(self.max_attempts):
            try:
                response = self.backend.generate_json(
                    prompt.replace("{n_limit}", str(n_limit))
                    + "\nFINAL INPUT (the only caption to extract from): "
                    + json.dumps(positive_caption, ensure_ascii=False),
                )
                groups = parse_concept_groups(response, positive_caption, n_limit)
                if any(groups.values()):
                    return groups
            except ValueError:
                continue
        raise ValueError("Concept decomposition produced no literal caption concepts.")

    def _propose(
        self,
        positives: list[str],
        sources: list[str],
        concepts: list[str],
        technique: str,
        count: int,
        concept_types: dict[str, str] | None = None,
        avoid: Sequence[str] = (),
    ) -> list[str]:
        """Delegate structured one-span edits to the provenance-aware builder."""
        builder = CounterfactualProposalBuilder(self.backend)
        try:
            return builder.propose(positives, sources, concepts, technique, count, concept_types, avoid)
        finally:
            for key, value in builder.stats.items():
                self.last_diagnostics[key] = self.last_diagnostics.get(key, 0) + value

    @torch.no_grad()
    def generate_negative_samples(
        self,
        positive_captions: list[str],
        source_captions: list[str],
        concept_candidates_list: list[str],
        target_image: Image.Image,
        k: int,
        technique: str = "semantic",
        candidate_multiplier: int = 3,
        concept_types: dict[str, str] | None = None,
    ) -> tuple[list[str], list[float]]:
        """Return K unique negatives and descending surrogate hardness scores.

        Both techniques use provenance-linked, exact-one-edit proposals without
        image-based verification. A structurally valid edit is a candidate, but
        its actual contradiction with the target image is not guaranteed.
        Hardness is mean cosine similarity to target captions, averaged over
        backbones. Oversampling and ranking do not optimize images.
        """
        if k < 1 or candidate_multiplier < 1 or not positive_captions or not concept_candidates_list:
            raise ValueError("Positive k, candidate_multiplier, captions and concepts are required.")
        if technique not in {"semantic", "replace"}:
            raise ValueError("technique must be 'semantic' or 'replace'.")
        accepted = []
        self.last_partial = []
        self.last_diagnostics = {"proposed": 0, "accepted_without_image_verification": 0}
        positive_keys = {caption.casefold() for caption in positive_captions}
        last_error = "Insufficient unique, structurally valid concept edits."
        for _ in range(self.max_attempts):
            try:
                proposals = self._propose(
                    positive_captions,
                    source_captions,
                    concept_candidates_list,
                    technique,
                    k * candidate_multiplier,
                    concept_types,
                    accepted,
                )
                existing = positive_keys | {caption.casefold() for caption in accepted}
                candidates = [caption for caption in proposals if caption.casefold() not in existing]
                if not candidates:
                    continue
                self.last_diagnostics["proposed"] += len(candidates)
                accepted = _unique_strings(accepted + candidates)
                self.last_partial = list(accepted)
                self.last_diagnostics["accepted_without_image_verification"] = len(accepted)
                if len(accepted) >= k * candidate_multiplier:
                    break
            except ValueError as error:
                last_error = str(error)
        if len(accepted) < k:
            raise ValueError(f"Could not build negative bank: {len(accepted)}/{k}. {last_error}")
        positive_vectors = self.encoder.encode(positive_captions)
        candidate_vectors = self.encoder.encode(accepted)
        scores = [
            (F.normalize(negative, dim=-1) @ F.normalize(positive, dim=-1).T).mean(dim=1)
            for positive, negative in zip(positive_vectors, candidate_vectors)
        ]
        # Backbones can live on different devices; combine scalar scores on CPU.
        hardness = torch.stack([score.cpu() for score in scores]).mean(dim=0)
        order = torch.argsort(hardness, descending=True, stable=True)[:k].tolist()
        return [accepted[i] for i in order], [hardness[i].item() for i in order]


@dataclass
class Stage12Result:
    """Prepared banks and per-backbone [K, D] vectors for one source/target pair."""

    source_captions: list[str]
    target_captions: list[str]
    neg_text_captions: list[str]
    concepts_list: list[str]
    concept_candidates: list[ConceptCandidate]
    negative_scores: list[float]
    source_text_vectors: list[torch.Tensor]
    target_text_vectors: list[torch.Tensor]
    neg_text_vectors: list[torch.Tensor]
    concept_groups: list[dict[str, list[str]]] = field(default_factory=list)

    def save(self, output: str, source_path: str, target_path: str) -> Path:
        """Write inspectable text/score JSON under output/caption_banks.

        The image pair hash avoids basename collisions. Tensor banks remain in
        memory for the caller; this file records their shapes rather than values.
        """
        folder = Path(output) / "caption_banks"
        folder.mkdir(parents=True, exist_ok=True)
        identifier = hashlib.sha256(json.dumps([source_path, target_path]).encode()).hexdigest()[:16]
        path = folder / f"{Path(source_path).stem}_{identifier}.json"
        payload = {
            "source_path": source_path,
            "target_path": target_path,
            "source_sha256": hashlib.sha256(Path(source_path).read_bytes()).hexdigest() if Path(source_path).is_file() else None,
            "target_sha256": hashlib.sha256(Path(target_path).read_bytes()).hexdigest() if Path(target_path).is_file() else None,
            "source_captions": self.source_captions,
            "target_captions": self.target_captions,
            "neg_text_captions": self.neg_text_captions,
            "concepts_list": self.concepts_list,
            "concept_groups": self.concept_groups,
            "concept_candidates": [asdict(candidate) for candidate in self.concept_candidates],
            "negative_scores": self.negative_scores,
            "vector_shapes": {
                name: [list(vector.shape) for vector in getattr(self, name)]
                for name in ("source_text_vectors", "target_text_vectors", "neg_text_vectors")
            },
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


class Stage12Pipeline:
    """Compose caption generation, concept selection and negative-bank preparation."""

    def __init__(
        self,
        backend: Any,
        encoder: Any,
        k: int = 5,
        n_limit: int = 12,
        n_candidates: int = 3,
        technique: str = "semantic",
        max_attempts: int = 3,
        candidate_multiplier: int = 3,
        caption_prompt: str = DEFAULT_CAPTION_PROMPT,
        concept_prompt: str = DEFAULT_CONCEPT_PROMPT,
    ):
        """Configure K captions per bank and at most N selected target concepts.

        n_limit bounds decomposition per caption; N high-impact concepts are
        selected per caption, then deduplicated across the target bank. Models are injectable for
        tests. All numeric limits must be positive.
        """
        if min(k, n_limit, n_candidates, max_attempts, candidate_multiplier) < 1:
            raise ValueError("All Stage 1–2 count and retry limits must be positive.")
        if technique not in {"semantic", "replace"}:
            raise ValueError("Unknown negative technique.")
        self.k, self.n_limit, self.n_candidates = k, n_limit, n_candidates
        self.technique, self.candidate_multiplier = technique, candidate_multiplier
        self.caption_prompt, self.concept_prompt = caption_prompt, concept_prompt
        self.encoder = encoder
        self.caption_generator = CaptionBankGenerator(backend, max_attempts)
        self.concept_selector = ConceptSelector(encoder)
        self.negative_generator = NegativeSampleGenerator(backend, encoder, max_attempts)

    def run(self, source_image: Image.Image, target_image: Image.Image, *, captions=None) -> Stage12Result:
        """Prepare all three K-caption banks and their fixed surrogate embeddings."""
        source, target = captions if captions is not None else self.caption_generator.create_caption_bank(
            source_image,
            target_image,
            self.caption_prompt,
            self.k,
        )
        concepts = []
        concept_groups = []
        concept_types = {}
        for caption in target:
            groups = self.negative_generator.decompose_concept_groups(caption, self.concept_prompt, self.n_limit)
            concept_groups.append(groups)
            for category, phrases in groups.items():
                concepts.extend(phrases)
                for phrase in phrases:
                    concept_types.setdefault(phrase.casefold(), category)
        concepts = _unique_strings(concepts)
        selected = self.concept_selector.select_with_caption_coverage(concepts, target, self.n_candidates)
        negatives, scores = self.negative_generator.generate_negative_samples(
            target,
            source,
            [candidate.concept for candidate in selected],
            target_image,
            self.k,
            self.technique,
            self.candidate_multiplier,
            {candidate.concept.casefold(): concept_types[candidate.concept.casefold()] for candidate in selected},
        )
        return Stage12Result(
            source,
            target,
            negatives,
            concepts,
            selected,
            scores,
            self.encoder.encode(source),
            self.encoder.encode(target),
            self.encoder.encode(negatives),
            concept_groups,
        )


def prepare_stage12_batch(
    pipeline: Stage12Pipeline,
    source_images: torch.Tensor,
    target_images: torch.Tensor,
    source_paths: Sequence[str],
    target_paths: Sequence[str],
    output: str,
    *,
    saved_captions=None,
) -> tuple[list[Stage12Result], dict, dict]:
    """Run Stage 1–2 per pair and return results plus legacy mean text features.

    Input images are [B, 3, H, W] in the existing attack's 0–255 convention.
    Online captioning uses the resized/cropped view. A saved bank is keyed by
    the original files. All vectors are retained; the legacy dictionaries average
    over K, giving backbone_index -> [B, D] for existing image/text fusion.
    """
    batch_size = source_images.shape[0]
    if not (batch_size == target_images.shape[0] == len(source_paths) == len(target_paths)):
        raise ValueError("Source/target image batches and paths must have equal lengths.")
    results = []
    for index in range(batch_size):
        images = []
        for batch in (source_images, target_images):
            pixels = batch[index].detach().cpu().clamp(0, 255).to(torch.uint8)
            images.append(Image.fromarray(pixels.permute(1, 2, 0).numpy()).convert("RGB"))
        kwargs = {}
        if saved_captions is not None:
            kwargs["captions"] = saved_captions.pair(source_paths[index], target_paths[index])
        if hasattr(pipeline, "configure_pair"):
            pipeline.configure_pair(*images, source_paths[index], target_paths[index], output, **kwargs)
        result = pipeline.run(*images, **kwargs)
        result.save(output, source_paths[index], target_paths[index])
        results.append(result)
    source_means, target_means = {}, {}
    if results:
        for backbone in range(len(results[0].source_text_vectors)):
            source_means[backbone] = torch.stack(
                [result.source_text_vectors[backbone].mean(dim=0) for result in results]
            )
            target_means[backbone] = torch.stack(
                [result.target_text_vectors[backbone].mean(dim=0) for result in results]
            )
    return results, source_means, target_means


def add_stage12_arguments(parser: Any) -> None:
    """Register Stage 1–2 options on the attack's existing ArgumentParser."""
    group = parser.add_argument_group("Stage 1–2 caption and negative banks")
    group.add_argument("--caption_model", default="Qwen/Qwen3-VL-8B-Instruct")
    group.add_argument("--caption_device", default=None, help="Defaults to --device.")
    group.add_argument("--caption_k", type=int, default=5)
    group.add_argument("--caption_prompt", default=DEFAULT_CAPTION_PROMPT)
    group.add_argument("--concept_prompt", default=DEFAULT_CONCEPT_PROMPT)
    group.add_argument("--concept_limit", type=int, default=12)
    group.add_argument("--concept_candidates", type=int, default=3)
    group.add_argument("--negative_technique", choices=("semantic", "replace"), default="semantic")
    group.add_argument("--negative_pool_multiplier", type=int, default=3)
    group.add_argument("--caption_max_attempts", type=int, default=3)
    group.add_argument("--caption_max_new_tokens", type=int, default=1024)
    group.add_argument("--caption_temperature", type=float, default=0.7)
    group.add_argument("--stage12_only", action="store_true", help="Save banks and skip image optimization.")
    group.add_argument("--caption_replay_dir", default=None,
                       help="Reuse frozen Stage 1-2 JSON banks; re-embed them with current text layers without loading Qwen.")


def build_stage12_pipeline(args: Any, clip_backbones: Sequence[Any]) -> Stage12Pipeline:
    """Build a shared Qwen backend and reuse the attack's frozen CLIP backbones.

    getattr defaults support older callers that construct args programmatically.
    The Qwen device can differ from the attack device to manage GPU memory.
    """
    options = {
        "k": getattr(args, "caption_k", 5),
        "n_limit": getattr(args, "concept_limit", 12),
        "n_candidates": getattr(args, "concept_candidates", 3),
        "technique": getattr(args, "negative_technique", "semantic"),
        "max_attempts": getattr(args, "caption_max_attempts", 3),
        "candidate_multiplier": getattr(args, "negative_pool_multiplier", 3),
        "caption_prompt": getattr(args, "caption_prompt", DEFAULT_CAPTION_PROMPT),
        "concept_prompt": getattr(args, "concept_prompt", DEFAULT_CONCEPT_PROMPT),
    }
    # Validate configuration before an expensive model load.
    encoder = SurrogateTextEncoder(clip_backbones)
    pipeline = Stage12Pipeline(None, encoder, **options)
    backend = Qwen3VLBackend(
        getattr(args, "caption_model", "Qwen/Qwen3-VL-8B-Instruct"),
        getattr(args, "caption_device", None) or args.device,
        getattr(args, "caption_max_new_tokens", 1024),
        getattr(args, "caption_temperature", 0.7),
    )
    pipeline.caption_generator.backend = backend
    pipeline.negative_generator.backend = backend
    return pipeline
