"""Mine FINER unit replacements and rank literal caption splices with frozen CLIP.

Literal grounding and simple grammar checks are deterministic safeguards. They
do not establish semantic contradiction, grammaticality, or synonym exclusion.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as functional


def _as_dictionary(value: Any) -> dict:
    """Accept extraction dataclasses without coupling to their implementation."""
    return dict(value) if isinstance(value, dict) else value.to_dict()


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read graph fields from either dictionaries or extraction objects."""
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _caption_key(caption: str) -> str:
    """Compare captions without case or whitespace differences, retaining originals."""
    return " ".join(caption.split()).casefold()


@dataclass
class _ProposalHistory:
    """Keep retries local to one generation call and one indexed parent/unit."""

    seen_edits: set[tuple] = field(default_factory=set)
    feedback: dict[tuple, dict] = field(default_factory=dict)
    avoided: dict[tuple, list[str]] = field(default_factory=dict)


class FinerNegativeSampler:
    """Build a complete-round replacement pool, then select global CLIP top K.

    The backend proposes only a replacement for the selected indexed unit.
    Every candidate starts from its original parent caption. ``last_pool`` holds
    the ranked unique caption pool; ``last_diagnostics`` retains attempts,
    rejected responses, and every accepted parent provenance for auditing.
    """

    def __init__(
        self,
        backend,
        encoder,
        bundle,
        pool_multiplier=3,
        max_rounds=3,
        temperature=0.7,
        max_new_tokens=1024,
    ):
        """Configure replacement generation and a bounded complete-round budget."""
        if (
            isinstance(pool_multiplier, bool)
            or not isinstance(pool_multiplier, int)
            or pool_multiplier < 1
        ):
            raise ValueError("pool_multiplier must be a positive integer")
        if (
            isinstance(max_rounds, bool)
            or not isinstance(max_rounds, int)
            or not 1 <= max_rounds <= 3
        ):
            raise ValueError("max_rounds must be between 1 and 3")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature must be finite and nonnegative")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        self.backend = backend
        self.encoder = encoder
        self.bundle = bundle
        self.pool_multiplier = pool_multiplier
        self.max_rounds = max_rounds
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.last_pool: list[dict] = []
        self.last_diagnostics: dict = {}

    def generate(self, positives: list[str], graphs: list, k: int) -> list[dict]:
        """Return at most K distinct negatives, raising when fewer than K exist.

        All eligible units receive one proposal in each round, even when the
        target pool size is reached partway through that round. No source-image
        captions or model review calls participate in proposal or ranking.
        """
        self.last_pool = []
        self.last_diagnostics = {
            "attempts": [],
            "rejected": [],
            "accepted": [],
            "rounds": 0,
            "prompt_fingerprint": getattr(self.bundle, "fingerprint", None),
            "scoring": "mean_per_backbone_cosine_to_parent",
            "validation_policy": "literal_splice_predicate_boundary_v2",
            "pool_multiplier": self.pool_multiplier,
            "max_rounds": self.max_rounds,
            "requested_k": k,
        }
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if len(positives) != len(graphs) or any(
            not isinstance(text, str) or not text for text in positives
        ):
            raise ValueError(
                "positives and graphs must align and captions must be nonempty strings"
            )
        units = self._eligible_units(positives, graphs)
        accepted = self.last_diagnostics["accepted"]
        history = _ProposalHistory()
        for round_index in range(1, self.max_rounds + 1):
            if not units:
                break
            self.last_diagnostics["rounds"] = round_index
            for positive_index, selected, context in units:
                record = self._attempt_replacement(
                    positives, positive_index, selected, context, round_index, history
                )
                if record is not None:
                    accepted.append(record)
            # Budget is measured on distinct captions, after a complete round.
            if (
                len({_caption_key(record["negative_caption"]) for record in accepted})
                >= self.pool_multiplier * k
            ):
                break
        self.last_diagnostics["accepted"] = accepted
        self.last_diagnostics["valid_unique_before_scoring"] = len(
            {_caption_key(row["negative_caption"]) for row in accepted}
        )
        if accepted:
            self.last_pool = self._score_and_rank(accepted, positives)
        self.last_diagnostics["pool_size"] = len(self.last_pool)
        if len(self.last_pool) < k:
            raise ValueError(
                f"Insufficient valid negative candidates: {len(self.last_pool)} < {k}; "
                "see last_diagnostics for rejected responses"
            )
        for record in self.last_pool[:k]:
            record["selected"] = True
        return deepcopy(self.last_pool[:k])

    def _attempt_replacement(
        self, positives, positive_index, selected, context, round_index, history
    ):
        """Audit one proposal, returning a valid splice or retryable rejection.

        Model/runtime failures retain their exception type and terminate mining;
        malformed proposal data receives feedback for the next complete round.
        """
        key = (positive_index, selected["unit_id"])
        attempt = dict(
            round=round_index,
            positive_index=positive_index,
            unit_id=selected["unit_id"],
            unit_index=selected["unit_index"],
            context=deepcopy(context),
            unit=deepcopy(selected),
        )
        self.last_diagnostics["attempts"].append(attempt)
        try:
            messages = self.bundle.replacement_messages(
                deepcopy(selected),
                positives[positive_index],
                list(history.avoided.get(key, [])),
                feedback=deepcopy(history.feedback.get(key)),
                context=deepcopy(context),
            )
            attempt["messages"] = deepcopy(messages)
            response = self.backend.generate_json_messages(
                messages, temperature=self.temperature, max_new_tokens=self.max_new_tokens
            )
            attempt["response"] = deepcopy(response)
            replacement = self._validate_response(response, selected, positive_index)
            if replacement not in history.avoided.setdefault(key, []):
                history.avoided[key].append(replacement)
            candidate = self._splice(positives[positive_index], selected, replacement, context)
            if _caption_key(candidate) in {_caption_key(positive) for positive in positives}:
                raise ValueError("candidate duplicates a positive caption")
            edit_key = (positive_index, selected["unit_id"], _caption_key(candidate))
            if edit_key in history.seen_edits:
                raise ValueError("duplicate proposal for this parent and unit")
            history.seen_edits.add(edit_key)
            record = {
                name: deepcopy(selected.get(name))
                for name in (
                    "unit_id",
                    "unit_index",
                    "kind",
                    "source_span",
                    "start",
                    "end",
                    "canonical_unit",
                    "head_id",
                    "target_ids",
                )
            }
            record.update(
                positive_index=positive_index,
                negative_caption=candidate,
                replacement=replacement,
                round=round_index,
                accepted=True,
                selected=False,
                score=None,
                rank=None,
            )
            attempt["accepted"] = True
            history.feedback.pop(key, None)
            return record
        except (ValueError, TypeError) as error:
            reason = str(error) or type(error).__name__
            attempt.update(accepted=False, reason=reason)
            self.last_diagnostics["rejected"].append(deepcopy(attempt))
            history.feedback[key] = dict(
                reason=reason, previous_output=deepcopy(attempt.get("response"))
            )
            return None
        except Exception as error:
            attempt.update(accepted=False, reason=str(error), fatal=True)
            self.last_diagnostics["fatal_error"] = str(error)
            raise

    def _eligible_units(self, positives, graphs):
        """Validate grounded offsets and expose every editable unit to mining."""
        result = []
        for positive_index, (positive, graph) in enumerate(zip(positives, graphs)):
            if _field(graph, "caption") != positive:
                raise ValueError(f"graph caption does not match positive {positive_index}")
            graph_units = [_as_dictionary(value) for value in _field(graph, "edit_units", [])]
            entities = [_as_dictionary(value) for value in _field(graph, "entities", [])]
            context = dict(
                edit_units=deepcopy(graph_units),
                entities=deepcopy(entities),
                target_captions=list(positives),
            )
            for name in ("main_object_ids", "attribute_group", "relation_group"):
                context[name] = deepcopy(_field(graph, name))
            seen_ids = set()
            for selected in graph_units:
                if not selected.get("editable", False):
                    continue
                selected = dict(selected)
                selected["caption_index"] = positive_index
                selected["positive_index"] = positive_index
                selected["start"] = selected.get("start", selected.get("source_start"))
                selected["end"] = selected.get("end", selected.get("source_end"))
                try:
                    start, end = selected["start"], selected["end"]
                    if (
                        type(start) is not int
                        or type(end) is not int
                        or not 0 <= start < end <= len(positive)
                        or positive[start:end] != selected.get("source_span")
                    ):
                        raise ValueError("unit source span is not anchored at its exact offsets")
                    if selected.get("kind") not in ("object", "attribute", "relation"):
                        raise ValueError("unsupported unit kind")
                    if (
                        not isinstance(selected.get("unit_id"), str)
                        or not selected["unit_id"]
                        or type(selected.get("unit_index")) is not int
                        or selected["unit_index"] < 1
                    ):
                        raise ValueError("unit ID and one-based index are required")
                    if selected["unit_id"] in seen_ids:
                        raise ValueError("duplicate edit unit ID")
                    seen_ids.add(selected["unit_id"])
                    self._validate_head_outside_span(selected, entities)
                    result.append((positive_index, selected, context))
                except ValueError as error:
                    self.last_diagnostics["rejected"].append(
                        dict(
                            positive_index=positive_index,
                            unit=deepcopy(selected),
                            accepted=False,
                            reason=str(error),
                            phase="unit_validation",
                        )
                    )
        return result

    @staticmethod
    def _validate_head_outside_span(selected, entities):
        """Preserve attribute/relation heads when entity evidence is available."""
        if selected["kind"] == "object":
            return
        for entity in entities:
            if entity.get("id", entity.get("entity_id")) != selected.get("head_id"):
                continue
            evidence = entity.get("evidence", entity.get("head_evidence", {}))
            if isinstance(evidence, dict):
                start, end = evidence.get("start"), evidence.get("end")
                if isinstance(start, int) and isinstance(end, int):
                    if start < selected["end"] and end > selected["start"]:
                        raise ValueError("attribute/relation source span includes its head")

    @staticmethod
    def _validate_response(response, selected, positive_index):
        """Reject whole-caption responses and mismatched unit identities."""
        if not isinstance(response, dict):
            raise ValueError("replacement response must be a JSON object")
        if "negative_caption" in response:
            raise ValueError("model-written negative_caption is forbidden")
        expected = dict(
            positive_index=positive_index,
            unit_id=selected["unit_id"],
            unit_index=selected["unit_index"],
        )
        for name, value in expected.items():
            if type(response.get(name)) is not type(value) or response.get(name) != value:
                raise ValueError(f"replacement response has mismatched {name}")
        if set(response) != {*expected, "replacement"}:
            raise ValueError("response must contain only indexed identity and replacement")
        replacement = response["replacement"]
        if not isinstance(replacement, str) or not replacement.strip():
            raise ValueError("replacement must be a nonempty string")
        if replacement != replacement.strip():
            raise ValueError("replacement has surrounding whitespace")
        return replacement

    def _splice(self, positive, selected, replacement, context):
        """Construct one anchored edit while retaining every outside character."""
        source = selected["source_span"]
        if replacement.casefold() == source.casefold():
            raise ValueError("replacement is a no-op")
        if re.search(r"[.!?\r\n]", replacement):
            raise ValueError("replacement looks like a full sentence or multiple sentences")
        prefix, suffix = positive[: selected["start"]], positive[selected["end"] :]
        if re.search(r"\b(?:has|have|had)\s+$", prefix, re.I) and re.match(
            r"(?:with|without|has|have|had)\b", replacement, re.I
        ):
            raise ValueError("replacement conflicts with the preserved predicate before its span")
        if positive.casefold() in replacement.casefold():
            raise ValueError("replacement includes the complete parent caption")
        if len(prefix.split()) >= 2 and replacement.casefold().startswith(
            prefix.strip().casefold()
        ):
            raise ValueError("replacement repeats the parent sentence prefix")
        if selected["kind"] == "object":
            self._validate_object(positive, selected, replacement, context)
        else:
            # An adjective group must not reintroduce the noun just outside it.
            if selected["kind"] == "attribute":
                following = re.match(r"\s+([\w-]+)", suffix)
                if following and re.search(
                    r"\b" + re.escape(following[1]) + r"\b", replacement, re.I
                ):
                    raise ValueError("attribute replacement includes the adjacent head")
            for entity in context["entities"]:
                if entity.get("id", entity.get("entity_id")) == selected.get("head_id"):
                    head = entity.get("head", "")
                    if head and re.search(r"\b" + re.escape(head) + r"\b", replacement, re.I):
                        raise ValueError("replacement includes its preserved head")
        return prefix + replacement + suffix

    @staticmethod
    def _validate_object(positive, selected, replacement, context):
        """Reject detectable object reuse and article/count inconsistencies."""
        source = selected["source_span"]
        outside = positive[: selected["start"]] + " " + positive[selected["end"] :]
        noun = replacement.split()[-1].lower()
        if noun == source.split()[-1].lower():
            raise ValueError("replacement retains the original object head")
        if re.search(r"(?<!\w)" + re.escape(noun) + r"(?!\w)", outside, re.I):
            raise ValueError("replacement object head already occurs in the caption")
        if re.search(r"(?<!\w)" + re.escape(replacement) + r"(?!\w)", outside, re.I):
            raise ValueError("replacement object already occurs in the caption")
        for other in context["edit_units"]:
            if other.get("kind") == "object" and other.get("unit_id") != selected["unit_id"]:
                names = [other.get("canonical_unit", ""), other.get("source_span", "")]
                if replacement.casefold() in {name.casefold() for name in names if name}:
                    raise ValueError("replacement duplicates another object slot")
        determiners = (
            r"(?:a|an|the|one|two|three|four|five|six|seven|eight|nine|ten|some|many|several|\d+)"
        )
        original_determiner = re.match(r"^(" + determiners + r")\s+", source, re.I)
        proposed_determiner = re.match(r"^(" + determiners + r")\s+", replacement, re.I)
        if bool(original_determiner) != bool(proposed_determiner):
            raise ValueError("replacement must preserve the object determiner/quantifier")
        if (
            original_determiner
            and original_determiner[1].casefold() != proposed_determiner[1].casefold()
        ):
            raise ValueError("replacement changes the object determiner/quantifier")
        before = positive[: selected["start"]]
        # Only inspect an immediately preceding article: adjectives between it
        # and the unit determine their own article sound and remain unchanged.
        immediate_article = re.search(r"\b(a|an)\s+$", before, re.I)
        if original_determiner and original_determiner[1].lower() in ("a", "an"):
            immediate_article = original_determiner
            first_word = replacement[proposed_determiner.end() :].split()[0].lower()
        else:
            first_word = replacement.split()[0].lower()
        if immediate_article:
            vowel_sound = first_word.startswith(tuple("aeiou"))
            if first_word.startswith(("uni", "user", "use", "euro", "one")):
                vowel_sound = False
            if first_word.startswith(("hour", "honest", "honor", "heir")):
                vowel_sound = True
            expected = "an" if vowel_sound else "a"
            if immediate_article[1].lower() != expected:
                raise ValueError("replacement conflicts with the preserved a/an article")
        count = re.search(
            r"\b(two|three|four|five|six|seven|eight|nine|ten|many|several|\d+)\s+$", before, re.I
        )
        quantifier = (
            original_determiner[1].lower()
            if original_determiner
            else count[1].lower()
            if count
            else None
        )
        plural_irregular = {"people", "men", "women", "children", "mice", "geese", "feet", "teeth"}
        invariant = {"sheep", "deer", "fish", "moose", "aircraft", "species"}
        plural = noun in plural_irregular or (
            noun.endswith("s") and not noun.endswith(("ss", "us"))
        )
        source_noun = source.split()[-1].lower()
        source_plural = source_noun in plural_irregular or (
            source_noun.endswith("s") and not source_noun.endswith(("ss", "us"))
        )
        if source_noun not in invariant and source_plural and noun not in invariant and not plural:
            raise ValueError("replacement changes a recognizable plural object to singular")
        if source_noun not in invariant and not source_plural and noun not in invariant and plural:
            raise ValueError("replacement changes a recognizable singular object to plural")
        if (
            quantifier
            and quantifier not in ("a", "an", "the", "one", "1", "some")
            and noun not in invariant
            and not plural
        ):
            raise ValueError("replacement conflicts with the preserved plural count")
        if (immediate_article or quantifier in ("one", "1")) and noun not in invariant and plural:
            raise ValueError("replacement conflicts with the preserved singular count")

    @staticmethod
    def _sort_key(record):
        """Order hardness descending, with stable parent/unit/replacement ties."""
        return (
            -record["score"],
            record["positive_index"],
            record["unit_id"],
            record["replacement"],
        )

    def _score_and_rank(self, candidates, positives):
        """Encode each text once and average scalar cosine per backbone."""
        texts = list(dict.fromkeys([*positives, *(row["negative_caption"] for row in candidates)]))
        positions = {text: index for index, text in enumerate(texts)}
        try:
            with torch.no_grad():
                encoded = self.encoder.encode(texts)
                if not isinstance(encoded, (list, tuple)) or not encoded:
                    raise ValueError("encoder must return one [N,D] tensor per backbone")
                normalized = []
                for features in encoded:
                    if (
                        not isinstance(features, torch.Tensor)
                        or features.ndim != 2
                        or features.shape[0] != len(texts)
                    ):
                        raise ValueError("encoder backbone has invalid [N,D] shape")
                    features = features.detach().to(dtype=torch.float32)
                    norms = features.norm(dim=1)
                    valid = (
                        torch.isfinite(features).all(dim=1) & torch.isfinite(norms) & (norms > 0)
                    )
                    normalized.append((functional.normalize(features, dim=1), valid))
                scored = []
                for candidate in candidates:
                    parent_index = positions[positives[candidate["positive_index"]]]
                    negative_index = positions[candidate["negative_caption"]]
                    if not all(
                        bool(valid[parent_index] & valid[negative_index]) for _, valid in normalized
                    ):
                        candidate.update(accepted=False, reason="nonfinite or zero embedding")
                        self.last_diagnostics["rejected"].append(deepcopy(candidate))
                        continue
                    scores = [
                        float((features[parent_index] * features[negative_index]).sum().item())
                        for features, _ in normalized
                    ]
                    candidate["backbone_scores"] = scores
                    candidate["score"] = sum(scores) / len(scores)
                    scored.append(candidate)
        except (ValueError, TypeError) as error:
            self.last_diagnostics["scoring_error"] = str(error)
            raise ValueError(f"CLIP candidate scoring failed: {error}") from error
        except Exception as error:
            self.last_diagnostics["scoring_error"] = str(error)
            raise
        grouped = {}
        for candidate in sorted(scored, key=self._sort_key):
            grouped.setdefault(_caption_key(candidate["negative_caption"]), []).append(candidate)
        unique = []
        for alternatives in grouped.values():
            best = deepcopy(alternatives[0])
            best["alternative_provenance"] = deepcopy(alternatives)
            unique.append(best)
        unique.sort(key=self._sort_key)
        for rank, record in enumerate(unique, start=1):
            record["rank"] = rank
            for alternative in record["alternative_provenance"]:
                alternative["rank"] = rank
            for candidate in grouped[_caption_key(record["negative_caption"])]:
                candidate["rank"] = rank
        self.last_diagnostics["encoded_unique_text_count"] = len(texts)
        self.last_diagnostics["rejected_reason_counts"] = dict(
            Counter(row["reason"] for row in self.last_diagnostics["rejected"])
        )
        return unique
