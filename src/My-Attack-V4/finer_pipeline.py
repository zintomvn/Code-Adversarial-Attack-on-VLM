"""Compose FINER extraction and concept replacement with V4's existing loss banks.

The pipeline owns pair checkpoints and orchestration. Prompt construction,
grounding, replacement validation and CLIP mining remain in focused classes.
All image optimization still belongs to the original attack runner.
"""

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from caption_pipeline import DEFAULT_CONCEPT_PROMPT
from finer_concept_extraction import FinerConceptExtractor
from finer_negative_sampling import FinerNegativeSampler
from finer_prompts import PromptBundle
from semantic_caption_pipeline import SemanticStage12Result


def _save_json(path: Path, payload: dict) -> None:
    """Atomically persist JSON so interruption cannot leave a partial checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


@dataclass
class FinerStage12Result(SemanticStage12Result):
    """Keep the legacy tensor contract and add replayable FINER provenance.

    Tensor banks are lists of ``[K, D_backbone]`` frozen features. Diagnostic
    concepts-only results intentionally have no negatives and cannot be replayed
    as complete attack banks. JSON stores graph/pool metadata, never tensors.
    """

    schema_version: int = 2
    prompt_family: str = "finer_oar_v1"
    negative_generation_mode: str = "concept_replace"
    negative_scoring_mode: str = "clip_parent_cosine"
    concept_graphs: list[dict] = field(default_factory=list)
    candidate_pool: list[dict] = field(default_factory=list)
    finer_config: dict = field(default_factory=dict)
    finer_diagnostics: dict = field(default_factory=dict)
    bank_status: str = "complete"

    def save(self, output: str, source_path: str, target_path: str) -> Path:
        """Extend the original caption-bank JSON with versioned FINER metadata."""
        path = super().save(output, source_path, target_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        fields = (
            "schema_version",
            "prompt_family",
            "negative_generation_mode",
            "negative_scoring_mode",
            "concept_graphs",
            "candidate_pool",
            "finer_config",
            "finer_diagnostics",
            "bank_status",
        )
        payload.update({name: getattr(self, name) for name in fields})
        _save_json(path, payload)
        return path


class FinerStage12Pipeline:
    """Prepare captions, grounded units and globally mined replacement negatives.

    Args:
        base_pipeline: Existing Stage12Pipeline providing the caption generator
            and caption count. Its legacy concept/negative generators are unused.
        encoder: Frozen CLIP text encoder exposing ``encode`` and ``describe``.
        args: Validated CLI/config namespace with FINER extraction/mining options.
        bundle: Optional injected PromptBundle for tests or validated overrides.

    Call ``configure_pair`` before ``run`` to persist pair-specific checkpoints.
    Direct calls to ``run`` also work but do not persist intermediate artifacts.
    """

    def __init__(self, base_pipeline, encoder, args, bundle=None):
        """Reuse the caption generator and bind validated FINER configuration.

        No models are loaded here. ``bundle`` permits dependency injection;
        otherwise a pinned bundle or the configured JSON override is loaded.
        Pair-specific checkpoint paths are assigned by ``configure_pair``.
        """
        self.caption_generator = base_pipeline.caption_generator
        self.caption_prompt = base_pipeline.caption_prompt
        self.k = base_pipeline.k
        self.encoder = encoder
        self.args = args
        bundle_path = getattr(args, "finer_prompt_bundle", None)
        self.bundle = bundle or (
            PromptBundle.from_json(bundle_path) if bundle_path else PromptBundle()
        )
        self.checkpoint_dir = None
        self.caption_identity = None

    def configure_pair(self, source_image, target_image, source_path, target_path, output, *, captions=None):
        """Bind checkpoint identity to actual cropped pixels and generation config.

        Input PIL images are exactly the views passed to caption generation.
        Changing crop resolution, caption prompt, model or sampling settings
        invalidates caption reuse even if original filenames stay unchanged.
        """
        backend = self.caption_generator.backend
        identity = {
            "source_path": str(source_path),
            "target_path": str(target_path),
            "images": [
                hashlib.sha256(image.tobytes()).hexdigest()
                for image in (source_image, target_image)
            ],
            "sizes": [list(image.size) for image in (source_image, target_image)],
            "model": str(getattr(backend, "model_name", type(backend).__name__)),
            "temperature": getattr(backend, "temperature", None),
            "max_new_tokens": getattr(backend, "max_new_tokens", None),
            "caption_prompt": self.caption_prompt,
            "k": self.k,
        }
        if captions is not None:
            identity["saved_captions"] = captions
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
        self.checkpoint_dir = Path(output) / "stage12_checkpoints" / digest
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.caption_identity = identity

    def _captions(self, source_image, target_image):
        """Checkpoint each role immediately; never reuse an incomplete caption list."""
        path = self.checkpoint_dir / "captions.json" if self.checkpoint_dir else None
        payload = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}
        if payload.get("identity") != self.caption_identity:
            payload = {}
        payload["identity"] = self.caption_identity
        for role, image in (("source", source_image), ("target", target_image)):
            key = f"{role}_captions"
            previous = payload.get(key, [])
            if (
                isinstance(previous, list)
                and len(previous) == self.k
                and all(isinstance(text, str) and text.strip() for text in previous)
                and len({text.casefold() for text in previous}) == self.k
            ):
                continue
            try:
                payload[key] = self.caption_generator.generate(image, self.caption_prompt, self.k)
            except ValueError as error:
                payload[f"{role}_partial"] = self.caption_generator.last_partial
                payload["error"] = str(error)
                if path:
                    _save_json(path, payload)
                raise
            payload.pop("error", None)
            payload.pop(f"{role}_partial", None)
            if path:
                _save_json(path, payload)
        return payload["source_captions"], payload["target_captions"]

    def _extract(self, targets):
        """Run independent grounded tasks with task-level resumable checkpoints."""
        extractor = FinerConceptExtractor(
            self.caption_generator.backend,
            self.bundle,
            max_attempts=getattr(self.args, "extraction_max_attempts", 3),
            temperature=getattr(self.args, "extraction_temperature", 0.0),
            max_new_tokens=getattr(self.args, "extraction_max_new_tokens", 1024),
            checkpoint_dir=self.checkpoint_dir / "extractions" if self.checkpoint_dir else None,
        )
        return [extractor.extract(caption, index) for index, caption in enumerate(targets)]

    def _sample(self, targets, graphs):
        """Persist the full pool and failures, including insufficient-K errors."""
        sampler = FinerNegativeSampler(
            self.caption_generator.backend,
            self.encoder,
            self.bundle,
            pool_multiplier=getattr(self.args, "negative_pool_multiplier", 3),
            max_rounds=getattr(self.args, "negative_max_rounds", 3),
            temperature=getattr(self.args, "negative_temperature", 0.7),
            max_new_tokens=getattr(self.args, "extraction_max_new_tokens", 1024),
        )
        try:
            return sampler.generate(targets, graphs, self.k), sampler
        finally:
            if self.checkpoint_dir:
                _save_json(
                    self.checkpoint_dir / "negative_pool.json",
                    {
                        "candidates": sampler.last_pool,
                        "diagnostics": sampler.last_diagnostics,
                        "prompt": self.bundle.metadata(),
                    },
                )

    def run(self, source_image, target_image, *, captions=None):
        """Return the original bank tensor interface with FINER graph provenance.

        The model only proposes replacements. The sampler performs literal span
        replacement and mean-backbone CLIP ranking; no sentence rewriter or
        self-review gate is called. Extraction failures remain visible in graphs.
        """
        source, target = captions if captions is not None else self._captions(source_image, target_image)
        graphs = self._extract(target)
        graph_data = [graph.to_dict() for graph in graphs]
        if self.checkpoint_dir:
            _save_json(self.checkpoint_dir / "concept_graphs.json", {"graphs": graph_data})
        edits, pool, diagnostics = [], [], {}
        concepts_only = getattr(self.args, "concepts_only", False)
        if not concepts_only:
            edits, sampler = self._sample(target, graphs)
            pool, diagnostics = sampler.last_pool, sampler.last_diagnostics
        negatives = [edit["negative_caption"] for edit in edits]
        units = [unit.to_dict() for graph in graphs for unit in graph.edit_units]
        metadata = self.encoder.describe() if hasattr(self.encoder, "describe") else []
        return FinerStage12Result(
            source_captions=source,
            target_captions=target,
            neg_text_captions=negatives,
            concepts_list=list(
                dict.fromkeys(unit["source_span"] for unit in units if unit["editable"])
            ),
            concept_candidates=[],
            negative_scores=[edit["score"] for edit in edits],
            source_text_vectors=self.encoder.encode(source) if not concepts_only else [],
            target_text_vectors=self.encoder.encode(target) if not concepts_only else [],
            neg_text_vectors=self.encoder.encode(negatives) if negatives else [],
            concept_groups=[
                {
                    kind: [
                        unit["source_span"]
                        for unit in graph["edit_units"]
                        if unit["kind"] == kind and unit["editable"]
                    ]
                    for kind in ("object", "attribute", "relation")
                }
                for graph in graph_data
            ],
            negative_positive_indices=[edit["positive_index"] for edit in edits],
            negative_edits=edits,
            semantic_concepts=units,
            layer_metadata=metadata,
            concept_graphs=graph_data,
            candidate_pool=pool,
            finer_config={
                "prompt": self.bundle.metadata(),
                "encoder": metadata,
                "pool_multiplier": getattr(self.args, "negative_pool_multiplier", 3),
                "max_rounds": getattr(self.args, "negative_max_rounds", 3),
                "negative_temperature": getattr(self.args, "negative_temperature", 0.7),
            },
            finer_diagnostics=diagnostics,
            bank_status="concepts_only" if concepts_only else "complete",
        )


def add_finer_arguments(parser):
    """Register opt-in FINER mode and diagnostic/budget controls on the V4 CLI."""
    group = parser.add_argument_group("FINER concept replacement")
    group.add_argument(
        "--concept_extractor", choices=("legacy_semantic", "finer_oar"), default="legacy_semantic"
    )
    group.add_argument(
        "--finer_prompt_bundle",
        default=None,
        help="Validated JSON prompt overrides; hashes are saved.",
    )
    group.add_argument(
        "--concepts_only",
        action="store_true",
        help="Save captions and concept graphs without mining or image optimization.",
    )
    group.add_argument(
        "--negative_bank_only",
        action="store_true",
        help="Save a FINER top-K bank without image optimization.",
    )
    group.add_argument("--extraction_max_attempts", type=int, default=3)
    group.add_argument("--extraction_max_new_tokens", type=int, default=1024)
    group.add_argument("--extraction_temperature", type=float, default=0.0)
    group.add_argument("--negative_max_rounds", type=int, default=3)
    group.add_argument("--negative_temperature", type=float, default=0.7)


def validate_finer_arguments(args):
    """Reject incompatible modes and budgets before any pretrained models load."""
    finer = getattr(args, "concept_extractor", "legacy_semantic") == "finer_oar"
    diagnostic = getattr(args, "concepts_only", False) or getattr(args, "negative_bank_only", False)
    if not finer:
        if diagnostic or getattr(args, "finer_prompt_bundle", None):
            raise ValueError(
                "FINER diagnostic modes/overrides require --concept_extractor finer_oar."
            )
        return
    if not getattr(args, "semantic_pipeline", False):
        raise ValueError("FINER requires semantic_pipeline for paired parent provenance.")
    if getattr(args, "caption_replay_dir", None) and diagnostic:
        raise ValueError("Diagnostic extraction/mining cannot be combined with caption replay.")
    if getattr(args, "concepts_only", False) and getattr(args, "negative_bank_only", False):
        raise ValueError("Choose concepts_only or negative_bank_only, not both.")
    if getattr(args, "concept_prompt", DEFAULT_CONCEPT_PROMPT) != DEFAULT_CONCEPT_PROMPT:
        raise ValueError("FINER uses --finer_prompt_bundle instead of the legacy --concept_prompt.")
    if getattr(args, "negative_selection_mode", "hardness") != "hardness":
        raise ValueError("FINER uses global top-K, not legacy parent-balanced selection.")
    if getattr(args, "negative_max_rounds", 3) > 3:
        raise ValueError("negative_max_rounds must be between 1 and 3.")
    if getattr(args, "concept_limit", 12) != 12 or getattr(args, "concept_candidates", 3) != 3:
        raise ValueError(
            "concept_limit/concept_candidates are legacy caps; FINER uses its fixed extraction unit limits."
        )
    for name in (
        "extraction_max_attempts",
        "extraction_max_new_tokens",
        "negative_max_rounds",
        "negative_pool_multiplier",
    ):
        if getattr(args, name, 1) < 1:
            raise ValueError(f"{name} must be a positive integer.")
    for name in ("extraction_temperature", "negative_temperature"):
        value = getattr(args, name, 0.0)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if getattr(args, "finer_prompt_bundle", None):
        PromptBundle.from_json(args.finer_prompt_bundle)
