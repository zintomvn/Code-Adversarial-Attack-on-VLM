"""Replay frozen Stage 1-2 captions while re-embedding them for controlled ablations.

The snapshot contains text and provenance, never model-specific tensor values.
Re-encoding with the current CLIP configuration allows text-layer experiments
to use exactly the same captions, concepts and counterfactual parents.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import torch

from caption_pipeline import ConceptCandidate, Stage12Result
from caption import CAPTIONS_PER_IMAGE
from semantic_caption_pipeline import SemanticStage12Result


class CaptionReplay:
    """Load exact-path caption snapshots and validate their text/provenance.

    Args:
        directory: Existing caption_banks directory from a completed pilot arm.
        encoder: Frozen surrogate encoder configured for the current experiment.
        k: Expected negative count, also used by legacy source and target banks.
        semantic: Require parent mappings for the semantic paired-negative loss.

    Snapshot paths are derived using Stage12Result.save's original hash scheme.
    Recorded source/target image hashes, when present, are verified against the
    original files to detect accidental dataset changes between experiments.
    """

    def __init__(self, directory: str | Path, encoder, k: int, semantic: bool, concept_extractor: str | None = None):
        """Bind a snapshot directory and optionally enforce its extraction mode.

        A missing mode retains automatic schema detection for existing callers.
        CLI callers pass their explicit mode to prevent accidental cross-mode
        comparisons while still allowing intentional text-layer re-embedding.
        """
        self.directory = Path(directory).resolve()
        self.encoder = encoder
        self.k = k
        self.semantic = semantic
        self.concept_extractor = concept_extractor
        if k < 1 or not self.directory.is_dir():
            raise ValueError("Caption replay requires an existing bank directory and K >= 1.")

    def snapshot_path(self, source_path: str, target_path: str) -> Path:
        """Find the JSON filename used by the existing Stage12Result.save."""
        pair = json.dumps([source_path, target_path]).encode()
        identifier = hashlib.sha256(pair).hexdigest()[:16]
        return self.directory / f"{Path(source_path).stem}_{identifier}.json"

    def load(self, source_path: str, target_path: str) -> tuple[Stage12Result, Path]:
        """Validate a frozen bank and generate fresh text embeddings.

        Raises ValueError for mismatched image paths, changed source files,
        insufficient captions or invalid counterfactual parent indices.
        Missing snapshots raise FileNotFoundError rather than invoking Qwen.
        """
        path = self.snapshot_path(source_path, target_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        finer = payload.get("negative_generation_mode") == "concept_replace"
        expected = "finer_oar" if finer else "legacy_semantic"
        if self.concept_extractor is not None and self.concept_extractor != expected:
            raise ValueError(f"Snapshot extraction mode is {expected}, requested {self.concept_extractor}.")
        if payload.get("schema_version", 1) not in (1, 2):
            raise ValueError("Unsupported caption snapshot schema version.")
        if payload.get("schema_version") == 2 and not finer:
            raise ValueError("Schema-2 snapshots require the FINER concept_replace generation mode.")
        if finer:
            self._validate_finer_snapshot(payload)
        if payload.get("source_path") != source_path or payload.get("target_path") != target_path:
            raise ValueError(f"Caption snapshot pair mismatch: {path}")
        for role, original in (("source", source_path), ("target", target_path)):
            digest = payload.get(f"{role}_sha256")
            if digest and hashlib.sha256(Path(original).read_bytes()).hexdigest() != digest:
                raise ValueError(f"{role} image changed since caption generation: {original}")

        banks = {}
        positive_counts = {self.k, CAPTIONS_PER_IMAGE}
        for field in ("source_captions", "target_captions", "neg_text_captions"):
            values = payload.get(field)
            expected_counts = {self.k} if field == "neg_text_captions" else positive_counts
            if (not isinstance(values, list) or len(values) not in expected_counts
                    or any(not isinstance(item, str) or not item.strip() for item in values)
                    or len({item.casefold() for item in values}) != len(values)):
                raise ValueError(f"Snapshot {path} has an invalid {field} bank (expected {sorted(expected_counts)}).")
            banks[field] = values
        target_count = len(banks["target_captions"])
        if len(banks["source_captions"]) != target_count:
            raise ValueError(f"Snapshot {path} has mismatched source and target caption counts.")

        scores = payload.get("negative_scores")
        if (not isinstance(scores, list) or len(scores) != self.k
                or any(type(score) not in (int, float) or not math.isfinite(score) for score in scores)):
            raise ValueError(f"Snapshot {path} has invalid negative scores.")
        concepts = payload.get("concepts_list")
        groups = payload.get("concept_groups", [])
        raw_candidates = payload.get("concept_candidates", [])
        if not isinstance(concepts, list) or not isinstance(groups, list) or not isinstance(raw_candidates, list):
            raise ValueError(f"Snapshot {path} has invalid concept metadata.")
        candidates = [ConceptCandidate(**candidate) for candidate in raw_candidates]
        common = dict(
            **banks,
            concepts_list=concepts,
            concept_candidates=candidates,
            negative_scores=scores,
            source_text_vectors=self.encoder.encode(banks["source_captions"]),
            target_text_vectors=self.encoder.encode(banks["target_captions"]),
            neg_text_vectors=self.encoder.encode(banks["neg_text_captions"]),
            concept_groups=groups,
        )
        if not self.semantic:
            return Stage12Result(**common), path

        parents = payload.get("negative_positive_indices")
        edits = payload.get("negative_edits")
        if (not isinstance(parents, list) or len(parents) != self.k
                or any(type(index) is not int or not 0 <= index < target_count for index in parents)
                or not isinstance(edits, list) or len(edits) != self.k):
            raise ValueError(f"Snapshot {path} lacks valid semantic parent indices/edits.")
        for index, (edit, parent) in enumerate(zip(edits, parents)):
            if (not isinstance(edit, dict) or edit.get("positive_index") != parent
                    or edit.get("negative_caption") != banks["neg_text_captions"][index]):
                raise ValueError(f"Snapshot {path} has inconsistent negative provenance.")
        metadata = self.encoder.describe() if hasattr(self.encoder, "describe") else []
        result_class = SemanticStage12Result
        extra = {}
        if finer:
            from finer_pipeline import FinerStage12Result

            result_class = FinerStage12Result
            extra = {name: payload[name] for name in (
                "schema_version", "prompt_family", "negative_generation_mode", "negative_scoring_mode",
                "concept_graphs", "candidate_pool", "finer_config", "finer_diagnostics", "bank_status",
            )}
        result = result_class(
            **common,
            negative_positive_indices=parents,
            semantic_concepts=payload.get("semantic_concepts", []),
            negative_edits=edits,
            layer_metadata=metadata,
            **extra,
        )
        return result, path

    def _validate_finer_snapshot(self, payload):
        """Reject incomplete or tampered replacement banks before re-embedding.

        Reconstruct every selected negative from its original parent and literal
        span. Compare selected order/scores with the stored globally ranked pool;
        do not require legacy LLM review booleans on concept-replacement edits.
        """
        if not self.semantic or payload.get("schema_version") != 2:
            raise ValueError("FINER snapshots require semantic mode and schema version 2.")
        if payload.get("bank_status") != "complete":
            raise ValueError("Diagnostic snapshots cannot be replayed as complete negative banks.")
        if payload.get("negative_scoring_mode") != "clip_parent_cosine":
            raise ValueError("Unsupported FINER negative scoring mode.")
        if payload.get("prompt_family") != "finer_oar_v1":
            raise ValueError("Unsupported FINER prompt family.")
        required = ("concept_graphs", "candidate_pool", "finer_config", "finer_diagnostics", "prompt_family")
        if any(name not in payload for name in required):
            raise ValueError("FINER snapshot lacks graph, pool or configuration provenance.")
        positives = payload.get("target_captions", [])
        edits = payload.get("negative_edits", [])
        pool = payload.get("candidate_pool", [])
        if len(edits) != self.k or len(pool) < self.k:
            raise ValueError("FINER snapshot lacks the requested top-K pool.")
        self._validate_finer_pool(payload)

    def _validate_finer_pool(self, payload):
        """Verify all stored ranks, scores, unit references and selected provenance."""
        positives, pool = payload["target_captions"], payload["candidate_pool"]
        for edit in payload["negative_edits"]:
            self._validate_finer_splice(edit, positives)
        units = {(graph["caption_index"], unit["unit_id"]): unit
                 for graph in payload["concept_graphs"] for unit in graph["edit_units"]}
        keys, seen = [], set()
        for index, record in enumerate(pool):
            self._validate_finer_splice(record, positives)
            score = record.get("score")
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("FINER pool score must be finite.")
            if record.get("rank") != index + 1 or record.get("selected") is not (index < self.k):
                raise ValueError("FINER pool rank/selected flags are inconsistent.")
            unit = units.get((record["positive_index"], record.get("unit_id")))
            if unit is None or any(record.get(field) != unit.get(field) for field in
                                   ("source_span", "start", "end", "kind", "unit_index")):
                raise ValueError("FINER pool edit does not match its original graph unit.")
            caption_key = " ".join(record["negative_caption"].casefold().split())
            if caption_key in seen:
                raise ValueError("FINER pool contains duplicate normalized captions.")
            seen.add(caption_key)
            keys.append((-score, record["positive_index"], record["unit_id"], record["replacement"]))
        if keys != sorted(keys):
            raise ValueError("FINER candidate pool is not in global hardness order.")
        scores = payload.get("negative_scores", [])
        if len(scores) != self.k or any(edit != pool[index] or edit.get("score") != scores[index]
                                      for index, edit in enumerate(payload["negative_edits"])):
            raise ValueError("FINER selected top-K provenance or scores are inconsistent.")

    @staticmethod
    def _validate_finer_splice(edit, positives):
        """Reconstruct one selected or unselected candidate from literal evidence."""
        if not isinstance(edit, dict):
            raise ValueError("FINER pool entries must be objects.")
        parent = edit.get("positive_index")
        if type(parent) is not int or not 0 <= parent < len(positives):
            raise ValueError("FINER negative has an invalid parent index.")
        positive = positives[parent]
        start, end = edit.get("start"), edit.get("end")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(positive)
                or positive[start:end] != edit.get("source_span")):
            raise ValueError("FINER negative source span does not match the original caption.")
        replacement = edit.get("replacement")
        if not isinstance(replacement, str) or not replacement.strip():
            raise ValueError("FINER replacement must be a nonempty string.")
        if positive[:start] + replacement + positive[end:] != edit.get("negative_caption"):
            raise ValueError("FINER negative cannot be reconstructed by its recorded splice.")


def prepare_replayed_stage12_batch(
    replay: CaptionReplay,
    source_images: torch.Tensor,
    target_images: torch.Tensor,
    source_paths: Sequence[str],
    target_paths: Sequence[str],
    output: str,
) -> tuple[list[Stage12Result], dict, dict]:
    """Re-embed frozen caption banks and return the original batch contract.

    Saved output JSON includes a SHA-256 digest of each input snapshot, making
    it possible to audit comparisons without retaining model-dependent tensors.
    This function never calls the caption VLM or the negative-sampling LLM.
    """
    batch_size = source_images.shape[0]
    if not (batch_size == target_images.shape[0] == len(source_paths) == len(target_paths)):
        raise ValueError("Source/target batch lengths must match for caption replay.")
    if (Path(output) / "caption_banks").resolve() == replay.directory:
        raise ValueError("Replay output must differ from the frozen input bank directory.")
    results = []
    for source_path, target_path in zip(source_paths, target_paths):
        result, snapshot = replay.load(source_path, target_path)
        destination = result.save(output, source_path, target_path)
        payload = json.loads(destination.read_text(encoding="utf-8"))
        payload["replay"] = dict(
            snapshot_path=str(snapshot),
            snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        )
        destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(result)

    source_means, target_means = {}, {}
    if results:
        for backbone in range(len(results[0].source_text_vectors)):
            source_means[backbone] = torch.stack([
                result.source_text_vectors[backbone].mean(0) for result in results
            ])
            target_means[backbone] = torch.stack([
                result.target_text_vectors[backbone].mean(0) for result in results
            ])
    return results, source_means, target_means
