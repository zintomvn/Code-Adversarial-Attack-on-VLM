"""Ground FINER proposals in literal caption evidence without model dependencies.

Canonical phrases may rephrase the caption. Only independently grounded contiguous
source spans become editable units. These checks establish provenance, not semantic
correctness: ownership, grammar, and contradiction still require separate audits.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TASKS = ("object", "attribute", "relation")
SCHEMA_VERSION = 2
PROMPT_FAMILY = "finer_oar_v1"


@dataclass
class EditUnit:
    """One FINER slot whose offsets refer to the original Python caption string."""

    caption_index: int
    kind: str
    unit_index: int
    unit_id: str
    source_span: str
    start: int
    end: int
    head_id: str = ""
    target_ids: tuple[str, ...] = ()
    canonical_unit: str = ""
    editable: bool = True
    reason: str = ""

    def to_dict(self) -> dict:
        """Return JSON-compatible metadata with explicit source offset aliases."""
        result = asdict(self)
        result["target_ids"] = list(self.target_ids)
        result["source_start"] = self.start
        result["source_end"] = self.end
        return result


@dataclass
class CaptionConceptGraph:
    """Keep the main-object shortlist separate from the anchored entity inventory."""

    caption_index: int
    caption: str
    entities: list[dict]
    main_object_ids: list[str]
    attribute_group: dict
    relation_group: dict
    edit_units: list[EditUnit]
    diagnostics: dict

    def to_dict(self) -> dict:
        """Serialize the graph, schema identity, and ordered edit provenance."""
        result = asdict(self)
        result.update(schema_version=SCHEMA_VERSION, prompt_family=PROMPT_FAMILY)
        result["edit_units"] = [unit.to_dict() for unit in self.edit_units]
        return result

    @classmethod
    def from_dict(cls, payload: dict) -> CaptionConceptGraph:
        """Restore a current-schema checkpoint without silently upgrading legacy data."""
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported extraction graph schema_version")
        units = []
        for item in payload["edit_units"]:
            item = dict(item)
            item.pop("source_start", None)
            item.pop("source_end", None)
            item["target_ids"] = tuple(item.get("target_ids", ()))
            units.append(EditUnit(**item))
        fields = {
            key: payload[key]
            for key in (
                "caption_index",
                "caption",
                "entities",
                "main_object_ids",
                "attribute_group",
                "relation_group",
                "diagnostics",
            )
        }
        return cls(**fields, edit_units=units)


@dataclass
class TaskExtractionResult:
    """A task outcome with grounded payload or an explicit failure reason."""

    task: str
    status: str
    payload: dict = field(default_factory=dict)
    attempts: int = 0
    reason: str = ""


class EvidenceGrounder:
    """Resolve exact literal mentions, refusing implicit repeated-span selection."""

    def __init__(self, caption: str):
        """Bind all evidence resolution to one unchanged caption."""
        self.caption = caption

    def resolve(self, mention: Any, path: str) -> dict:
        """Return character offsets for a zero-based, case-sensitive occurrence."""
        if not isinstance(mention, dict):
            raise ValueError(f"{path}: expected evidence object")
        text = _text(mention.get("text"), f"{path}.text")
        positions = self._positions(text)
        if not positions:
            raise ValueError(f"{path}: literal evidence {text!r} absent from caption")
        if len(positions) > 1 and "occurrence" not in mention:
            raise ValueError(f"{path}: ambiguous occurrence for {text!r}; provide occurrence")
        occurrence = mention.get("occurrence", 0)
        if type(occurrence) is not int or not 0 <= occurrence < len(positions):
            raise ValueError(f"{path}.occurrence: invalid occurrence for {text!r}")
        start = positions[occurrence]
        return {"text": text, "occurrence": occurrence, "start": start, "end": start + len(text)}

    def _positions(self, text: str) -> list[int]:
        """Find every exact occurrence, including overlapping literal matches."""
        positions = []
        start = self.caption.find(text)
        while start >= 0:
            positions.append(start)
            start = self.caption.find(text, start + 1)
        return positions


def _text(value: Any, path: str) -> str:
    """Require a nonblank string while preserving its literal spelling."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: expected nonempty string")
    return value


def _items(value: Any, path: str, maximum: int = 5) -> list:
    """Require a nonempty bounded task list rather than coercing malformed output."""
    if not isinstance(value, list) or not 1 <= len(value) <= maximum:
        raise ValueError(f"{path}: expected 1..{maximum} items")
    if any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{path}: every item must be an object")
    return value


def _overlaps(first: dict, second: dict) -> bool:
    """Whether two half-open grounded spans share any character."""
    return first["start"] < second["end"] and second["start"] < first["end"]


class LiteralEvidenceRepair:
    """Repair unambiguous formatting errors before strict evidence validation.

    Only actual caption bytes may replace a reference. Case repair requires a
    unique whole-token match; source trimming removes an anchored head at an
    edge. Duplicate relation sources become one complete literal clause. Raw
    model responses remain unchanged. These repairs establish literal offsets,
    not the semantic truth of model facts.
    """

    def __init__(self, caption: str):
        """Bind deterministic repairs and their audit trail to one caption."""
        self.caption = caption
        self.grounder = EvidenceGrounder(caption)
        self.repairs = []

    def repair(self, task: str, payload: Any) -> tuple[Any, list[dict]]:
        """Return a detached proposal plus explicit case/head-trim records."""
        self.repairs = []
        result = self._case(payload, "payload")
        if isinstance(result, dict) and result.get("status") == "ok":
            field = "objects" if task == "object" else "units"
            other = "units" if task == "object" else "objects"
            if result.get(field) == [] and not result.get(other):
                result.update(
                    status="not_applicable", reason=f"The model returned no supported {task} units."
                )
                if task != "object":
                    result.update(head=None, phrase="")
                self.repairs.append({"kind": "empty_task_status", "path": "status"})
        if (
            isinstance(result, dict)
            and task in ("attribute", "relation")
            and isinstance(result.get("units"), list)
        ):
            if task == "relation":
                self._merge_relation_sources(result)
                self._coordinated_predicates(result)
            for index, unit in enumerate(result["units"]):
                if isinstance(unit, dict):
                    self._trim_head(task, result.get("head"), unit, index)
        return result, self.repairs

    def _case(self, value: Any, path: str) -> Any:
        """Copy references, restoring capitalization only when the match is unique."""
        if isinstance(value, list):
            return [self._case(item, f"{path}[{index}]") for index, item in enumerate(value)]
        if not isinstance(value, dict):
            return value
        result = {key: self._case(item, f"{path}.{key}") for key, item in value.items()}
        text = result.get("text")
        if (
            set(result) <= {"text", "occurrence"}
            and isinstance(text, str)
            and text
            and text not in self.caption
            and result.get("occurrence", 0) == 0
        ):
            matches = list(
                re.finditer(r"(?<!\w)" + re.escape(text) + r"(?!\w)", self.caption, re.I)
            )
            if len(matches) == 1:
                actual = matches[0].group()
                result["text"] = actual
                self.repairs.append({"kind": "case", "path": path, "before": text, "after": actual})
        return result

    def _trim_head(self, task: str, mention: Any, unit: dict, index: int) -> None:
        """Trim only a resolved edge head, never an ambiguous or internal mention."""
        if unit.get("source") is None:
            reason = unit.get("reason_if_uneditable")
            if "source" in unit and (not isinstance(reason, str) or not reason.strip()):
                unit["reason_if_uneditable"] = (
                    "No reliable editable source span was provided by the model."
                )
                self.repairs.append({"kind": "uneditable_reason", "path": f"units[{index}]"})
            return
        try:
            head = self.grounder.resolve(mention, "head")
            source = self.grounder.resolve(unit["source"], "source")
        except ValueError:
            return
        if not _overlaps(head, source):
            return
        start, end = source["start"], source["end"]
        if start == head["start"] and head["end"] < end:
            start = head["end"]
            cut = start
        elif task == "attribute" and end == head["end"] and start < head["start"]:
            end = head["start"]
            cut = end
        else:
            self._decline_overlapping_edit(unit, index)
            return
        if re.match(r"\w", self.caption[cut - 1 : cut]) and re.match(
            r"\w", self.caption[cut : cut + 1]
        ):
            self._decline_overlapping_edit(unit, index)
            return
        raw = self.caption[start:end]
        candidate = raw.strip()
        if not candidate or not candidate[0].isalnum():
            self._decline_overlapping_edit(unit, index)
            return
        if (
            task == "attribute"
            and candidate.casefold() not in str(unit.get("phrase", "")).casefold()
        ):
            self._decline_overlapping_edit(unit, index)
            return
        start += len(raw) - len(raw.lstrip())
        occurrence = self.grounder._positions(candidate).index(start)
        self.repairs.append(
            {
                "kind": "trim_head",
                "path": f"units[{index}].source",
                "before": unit["source"]["text"],
                "after": candidate,
            }
        )
        unit["source"] = {"text": candidate, "occurrence": occurrence}

    def _decline_overlapping_edit(self, unit: dict, index: int) -> None:
        """Retain a canonical fact but refuse to edit an inseparable preserved head."""
        self.repairs.append(
            {
                "kind": "uneditable_overlap",
                "path": f"units[{index}].source",
                "before": unit["source"],
            }
        )
        unit["source"] = None
        unit["reason_if_uneditable"] = (
            "The proposed source overlaps its preserved head; no safe literal edit is available."
        )

    def _merge_relation_sources(self, payload: dict) -> None:
        """Consolidate duplicated complete-clause anchors with grounded targets.

        Every original head, target and evidence reference must resolve first.
        Only equal spans of the same relation kind are merged, with the head
        outside and all targets inside that span. The canonical clause becomes
        the exact shared source; the original model clauses remain in the audit.
        """
        units = payload["units"]
        if not 1 < len(units) <= 5:
            return
        try:
            head = self.grounder.resolve(payload.get("head"), "head")
        except ValueError:
            return
        groups = {}
        for index, unit in enumerate(units):
            if not isinstance(unit, dict) or unit.get("kind") not in ("spatial", "action"):
                continue
            try:
                _text(unit.get("phrase"), "phrase")
                source = self.grounder.resolve(unit.get("source"), "source")
                targets = [self.grounder.resolve(item, "target") for item in unit["targets"]]
                evidence = [self.grounder.resolve(item, "evidence") for item in unit["evidence"]]
            except (ValueError, TypeError, KeyError):
                continue
            if (
                not targets
                or not evidence
                or _overlaps(head, source)
                or any(
                    not source["start"] <= target["start"] < target["end"] <= source["end"]
                    for target in targets
                )
            ):
                continue
            key = (source["start"], source["end"], unit["kind"])
            groups.setdefault(key, []).append((index, unit, source, targets, evidence))
        removed = set()
        for group in groups.values():
            if len(group) < 2:
                continue
            first, unit, source, _, _ = group[0]
            references = {}
            for label, position in (("targets", 3), ("evidence", 4)):
                unique = {(ref["start"], ref["end"]): ref for row in group for ref in row[position]}
                references[label] = [
                    {"text": ref["text"], "occurrence": ref["occurrence"]}
                    for ref in unique.values()
                ]
            units[first] = {**unit, "phrase": source["text"], **references}
            removed.update(row[0] for row in group[1:])
            self.repairs.append(
                {
                    "kind": "merge_relation_source",
                    "path": "units",
                    "indices": [row[0] for row in group],
                    "source": source["text"],
                }
            )
        payload["units"] = [unit for index, unit in enumerate(units) if index not in removed]

    def _coordinated_predicates(self, payload: dict) -> None:
        """Ground a shared predicate only across an explicit adjacent noun list.

        For 'Shelf holds bowls, plates', the derived 'holds plates' clause is
        noncontiguous and stays uneditable. Evidence is the actual 'holds' and
        'plates' mentions. Intervening clauses, unmatched canonical wording and
        ambiguous anchors stop recovery; valid existing sources are preserved.
        """
        units = payload["units"]
        if len(units) < 2 or any(
            not isinstance(unit, dict) or not isinstance(unit.get("phrase"), str) for unit in units
        ):
            return
        try:
            head = self.grounder.resolve(payload.get("head"), "head")
            source = self.grounder.resolve(units[0].get("source"), "source")
            previous = self._single_target(units[0])
        except ValueError:
            return
        if (
            source["start"] < head["end"]
            or self.caption[head["end"] : source["start"]].strip()
            or source["end"] != previous["end"]
            or previous["start"] <= source["start"]
        ):
            return
        predicate = self.caption[source["start"] : previous["start"]].strip()
        if (
            not predicate
            or units[0].get("phrase", "").casefold()
            != (predicate + " " + previous["text"]).casefold()
        ):
            return
        for index, unit in enumerate(units[1:], 1):
            try:
                target = self._single_target(unit)
            except ValueError:
                return
            separator = self.caption[previous["end"] : target["start"]]
            if (
                not re.fullmatch(r"\s*(?:,\s*(?:and\s+)?|and\s+)", separator)
                or unit.get("phrase", "").casefold()
                != (predicate + " " + target["text"]).casefold()
            ):
                return
            previous = target
            try:
                self.grounder.resolve(unit.get("source"), "source")
                continue
            except ValueError:
                pass
            unit["source"] = None
            unit["reason_if_uneditable"] = (
                "Shared predicate and target are noncontiguous in a coordinated list."
            )
            unit["evidence"] = [
                {
                    "text": predicate,
                    "occurrence": self.grounder._positions(predicate).index(source["start"]),
                },
                {"text": target["text"], "occurrence": target["occurrence"]},
            ]
            self.repairs.append({"kind": "shared_predicate", "path": f"units[{index}]"})

    def _single_target(self, unit: dict) -> dict:
        """Resolve exactly one target; never guess a missing coordination endpoint."""
        targets = unit.get("targets")
        if not isinstance(targets, list) or len(targets) != 1:
            raise ValueError("Coordination repair requires one explicit target per unit")
        return self.grounder.resolve(targets[0], "target")


class TaskValidator:
    """Validate one independent proposal and attach Python-computed evidence."""

    def __init__(self, caption: str):
        """Use the same evidence resolver for every item in the task."""
        self.grounder = EvidenceGrounder(caption)

    def validate(self, task: str, payload: Any) -> TaskExtractionResult:
        """Reject schema/evidence errors; accept explained absence without retries."""
        if task not in TASKS:
            raise ValueError(f"Unknown extraction task: {task}")
        if not isinstance(payload, dict):
            raise ValueError(f"{task}: expected JSON object")
        status = payload.get("status")
        if status == "not_applicable":
            reason = _text(payload.get("reason"), f"{task}.reason")
            # Nonempty facts cannot masquerade as an absent task.
            if payload.get("objects") or payload.get("units"):
                raise ValueError(f"{task}: not_applicable must have no facts")
            return TaskExtractionResult(task, status, dict(payload), reason=reason)
        if status != "ok":
            raise ValueError(f"{task}.status: expected ok or not_applicable")
        grounded = self._objects(payload) if task == "object" else self._group(task, payload)
        return TaskExtractionResult(task, status, grounded)

    def _objects(self, payload: dict) -> dict:
        """Validate at most five main objects, retaining separate quantifier anchors."""
        objects = []
        seen = set()
        for index, item in enumerate(_items(payload.get("objects"), "object.objects")):
            path = f"object.objects[{index}]"
            head = self.grounder.resolve(item.get("head"), f"{path}.head")
            key = (head["start"], head["end"])
            if key in seen:
                raise ValueError(f"{path}: duplicate object head anchor")
            seen.add(key)
            result = {"name": _text(item.get("name"), f"{path}.name"), "head": head}
            if item.get("quantifier") is not None:
                result["quantifier"] = self.grounder.resolve(
                    item["quantifier"], f"{path}.quantifier"
                )
                if _overlaps(head, result["quantifier"]):
                    raise ValueError(f"{path}: quantifier overlaps head")
            objects.append(result)
        return {**payload, "objects": objects}

    def _group(self, task: str, payload: dict) -> dict:
        """Ground a single head and its FINER units without requiring main-object membership."""
        head = self.grounder.resolve(payload.get("head"), f"{task}.head")
        phrase = _text(payload.get("phrase"), f"{task}.phrase")
        units = []
        seen = set()
        for index, item in enumerate(_items(payload.get("units"), f"{task}.units")):
            path = f"{task}.units[{index}]"
            unit = self._unit(task, item, head, path)
            key = json.dumps(unit["source"] or unit["evidence"], sort_keys=True)
            if key in seen:
                raise ValueError(f"{path}: duplicate unit anchor")
            seen.add(key)
            units.append(unit)
        return {**payload, "head": head, "phrase": phrase, "units": units}

    def _unit(self, task: str, item: dict, head: dict, path: str) -> dict:
        """Ground source/evidence and relation endpoints, preserving unmappable facts."""
        phrase = _text(item.get("phrase"), f"{path}.phrase")
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError(f"{path}.evidence: expected nonempty evidence list")
        evidence = [
            self.grounder.resolve(value, f"{path}.evidence[{i}]")
            for i, value in enumerate(evidence)
        ]
        if "source" not in item:
            raise ValueError(f"{path}.source: missing required field (use null if uneditable)")
        source = (
            self.grounder.resolve(item["source"], f"{path}.source")
            if item["source"] is not None
            else None
        )
        reason = item.get("reason_if_uneditable", "")
        if source is None:
            reason = _text(reason, f"{path}.reason_if_uneditable")
        elif _overlaps(head, source):
            raise ValueError(f"{path}.source: selected source must keep head outside edit")
        unit = {
            **item,
            "phrase": phrase,
            "source": source,
            "evidence": evidence,
            "editable": source is not None,
            "reason_if_uneditable": reason,
        }
        if task == "relation":
            if item.get("kind") not in ("spatial", "action"):
                raise ValueError(f"{path}.kind: expected spatial or action")
            targets = item.get("targets")
            if not isinstance(targets, list) or not targets:
                raise ValueError(f"{path}.targets: expected nonempty target list")
            unit["targets"] = [
                self.grounder.resolve(value, f"{path}.targets[{i}]")
                for i, value in enumerate(targets)
            ]
            anchors = {(target["start"], target["end"]) for target in unit["targets"]}
            if len(anchors) != len(targets) or (head["start"], head["end"]) in anchors:
                raise ValueError(f"{path}.targets: duplicate target or target identical to head")
        return unit


def validate_task_result(task: str, payload: Any, caption: str) -> TaskExtractionResult:
    """Validate a task without importing or invoking a model backend."""
    return TaskValidator(caption).validate(task, payload)


class GraphNormalizer:
    """Assign deterministic mention IDs and merge successful independent tasks."""

    def __init__(self, caption_index: int, caption: str, results: dict[str, TaskExtractionResult]):
        """Initialize the inventory and edit list for one caption."""
        self.index = caption_index
        self.caption = caption
        self.results = results
        self.mentions: dict[tuple[int, int], dict] = {}
        self.entities: list[dict] = []
        self.units: list[EditUnit] = []
        self.facts: dict[tuple, str] = {}
        self.fact_units: dict[str, str] = {}

    def normalize(self) -> CaptionConceptGraph:
        """Build inventory first, then resolve group references and duplicate facts."""
        self._collect_mentions()
        main_ids = self._object_units()
        attribute = self._group("attribute")
        relation = self._group("relation")
        diagnostics = {
            "tasks": {
                task: {
                    "status": result.status,
                    "attempts": result.attempts,
                    "reason": result.reason,
                }
                for task, result in self.results.items()
            }
        }
        return CaptionConceptGraph(
            self.index,
            self.caption,
            self.entities,
            main_ids,
            attribute,
            relation,
            self.units,
            diagnostics,
        )

    def _successful(self, task: str) -> dict:
        """Return successful facts only; failed and absent tasks remain diagnostic."""
        result = self.results.get(task)
        return result.payload if result and result.status == "ok" else {}

    def _collect_mentions(self) -> None:
        """Collect all anchored heads/targets and assign IDs by caption offsets."""
        mentions = []
        for item in self._successful("object").get("objects", []):
            mentions.append((item["head"], item))
        for task in ("attribute", "relation"):
            payload = self._successful(task)
            if payload:
                mentions.append((payload["head"], {}))
            for unit in payload.get("units", []):
                mentions.extend((target, {}) for target in unit.get("targets", []))
        for head, item in sorted(mentions, key=lambda value: (value[0]["start"], value[0]["end"])):
            key = (head["start"], head["end"])
            if key not in self.mentions:
                entity = {
                    "id": f"{self.index}:e{len(self.entities)}",
                    "head": head["text"],
                    "name": item.get("name", head["text"]),
                    "evidence": head,
                }
                if "quantifier" in item:
                    entity["quantifier"] = item["quantifier"]
                self.entities.append(entity)
                self.mentions[key] = entity

    def _entity_id(self, head: dict) -> str:
        """Resolve a validated mention through its exact source anchor."""
        return self.mentions[(head["start"], head["end"])]["id"]

    def _object_units(self) -> list[str]:
        """Create noun-head edits, leaving explicit quantifiers outside the edit."""
        ids = []
        for index, item in enumerate(self._successful("object").get("objects", []), 1):
            head = item["head"]
            entity_id = self._entity_id(head)
            ids.append(entity_id)
            self.units.append(
                EditUnit(
                    self.index,
                    "object",
                    index,
                    f"{self.index}:object:{index}",
                    head["text"],
                    head["start"],
                    head["end"],
                    entity_id,
                    canonical_unit=item["name"],
                )
            )
        return ids

    def _group(self, task: str) -> dict:
        """Preserve all task facts while exposing each shared edit anchor only once."""
        payload = self._successful(task)
        if not payload:
            return {}
        head_id = self._entity_id(payload["head"])
        items = []
        for index, item in enumerate(payload["units"], 1):
            targets = tuple(self._entity_id(target) for target in item.get("targets", []))
            source = item["source"]
            fact_key = (head_id, source["start"], source["end"]) if source else (task, index)
            duplicate = fact_key in self.facts
            fact_id = self.facts.setdefault(fact_key, f"{self.index}:f{len(self.facts)}")
            unit_id = f"{self.index}:{task}:{index}"
            record = {
                "phrase": item["phrase"],
                "evidence_segments": item["evidence"],
                "source": source,
                "fact_id": fact_id,
                "unit_id": unit_id,
                "task_unit_index": index,
                "editable": item["editable"],
                "reason": item["reason_if_uneditable"],
            }
            if task == "relation":
                record.update(kind=item["kind"], target_ids=list(targets))
            if duplicate:
                record["duplicate_of_fact"] = fact_id
                record["unit_id"] = self.fact_units[fact_id]
            else:
                self.fact_units[fact_id] = unit_id
                self.units.append(
                    EditUnit(
                        self.index,
                        task,
                        index,
                        unit_id,
                        source["text"] if source else "",
                        source["start"] if source else -1,
                        source["end"] if source else -1,
                        head_id,
                        targets,
                        item["phrase"],
                        item["editable"],
                        item["reason_if_uneditable"],
                    )
                )
            items.append(record)
        return {
            "head_id": head_id,
            "phrase": payload["phrase"],
            "attributes" if task == "attribute" else "relations": items,
        }


def normalize_extractions(
    caption_index: int,
    caption: str,
    results: dict[str, TaskExtractionResult] | list[TaskExtractionResult],
) -> CaptionConceptGraph:
    """Merge validated outcomes without fabricating facts for failed tasks."""
    if not isinstance(results, dict):
        results = {result.task: result for result in results}
    return GraphNormalizer(caption_index, caption, results).normalize()


def _hash(payload: Any) -> str:
    """Hash deterministic JSON cache identity and configuration data."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


class FinerConceptExtractor:
    """Run three independent tasks with bounded retries and atomic checkpoints.

    Validation and JSON parse errors retry the affected task. Other backend errors
    propagate, allowing configuration, authorization, and model failures to remain
    visible instead of becoming fabricated empty extractions. Fatal attempts remain
    in checkpoint history but do not consume the schema retry budget on resume.
    """

    def __init__(
        self,
        backend: Any,
        bundle: Any,
        max_attempts: int = 3,
        temperature: float = 0.0,
        max_new_tokens: int = 1024,
        checkpoint_dir: str | Path | None = None,
    ):
        """Configure task generation independently of caption-generation settings."""
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if (
            not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature must be finite and nonnegative")
        if not callable(getattr(backend, "generate_json_messages", None)):
            raise ValueError("backend requires generate_json_messages")
        if not callable(getattr(bundle, "extraction_messages", None)):
            raise ValueError("bundle requires extraction_messages")
        self.backend = backend
        self.bundle = bundle
        self.max_attempts = max_attempts
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None

    def _identity(self, caption: str, caption_index: int) -> dict:
        """Include prompt contents, model identity, and all extraction settings."""
        model = {
            name: getattr(self.backend, name)
            for name in ("model_name", "model_id", "model_path", "model_name_or_path")
            if hasattr(self.backend, name)
        }
        config = getattr(self.backend, "config", None)
        if config is not None:
            model["config"] = config
        return {
            "schema_version": SCHEMA_VERSION,
            "caption": caption,
            "caption_index": caption_index,
            "prompt_fingerprint": self.bundle.fingerprint,
            "prompt_metadata": self.bundle.metadata(),
            "backend_class": f"{type(self.backend).__module__}.{type(self.backend).__qualname__}",
            "model": model,
            "max_attempts": self.max_attempts,
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
            "grounding_repair_policy": "unique_case_and_edge_head_v1",
        }

    def extract(self, caption: str, caption_index: int) -> CaptionConceptGraph:
        """Return successful facts plus task failures, reusing only matching artifacts."""
        _text(caption, "caption")
        if type(caption_index) is not int or caption_index < 0:
            raise ValueError("caption_index must be a nonnegative integer")
        identity = self._identity(caption, caption_index)
        path = self.checkpoint_dir / f"{_hash(identity)}.json" if self.checkpoint_dir else None
        checkpoint = self._load(path, identity)
        results = {}
        for task in TASKS:
            results[task] = self._run_task(task, caption, checkpoint, path)
        graph = normalize_extractions(caption_index, caption, results)
        graph.diagnostics.update(
            config_hash=_hash(identity), prompt_metadata=self.bundle.metadata()
        )
        graph.diagnostics["grounding_repairs"] = [
            {"task": task, **repair}
            for task, state in checkpoint["tasks"].items()
            for attempt in state["attempts"]
            for repair in [
                *attempt.get("grounding_repairs", []),
                *attempt.get("revalidated_grounding_repairs", []),
            ]
        ]
        checkpoint["graph"] = graph.to_dict()
        self._save(path, checkpoint)
        return graph

    def _run_task(
        self, task: str, caption: str, checkpoint: dict, path: Path | None
    ) -> TaskExtractionResult:
        """Resume one task independently, recording every prompt, response, and error."""
        state = checkpoint["tasks"].setdefault(task, {"status": "pending", "attempts": []})
        if state["status"] in ("ok", "not_applicable"):
            result = validate_task_result(task, state["payload"], caption)
            result.attempts = len(state["attempts"])
            return result
        recovered = self._recover_task(task, caption, state)
        if recovered is not None:
            self._save(path, checkpoint)
            return recovered
        feedback = None
        if state["attempts"]:
            last = state["attempts"][-1]
            feedback = {"error": last["error"], "previous_payload": last.get("raw_response")}
        while (
            sum(not attempt.get("fatal", False) for attempt in state["attempts"])
            < self.max_attempts
        ):
            messages = self.bundle.extraction_messages(task, caption, feedback=feedback)
            attempt = {"messages": messages}
            try:
                raw = self.backend.generate_json_messages(
                    messages, temperature=self.temperature, max_new_tokens=self.max_new_tokens
                )
                attempt["raw_response"] = raw
                payload = json.loads(raw) if isinstance(raw, str) else raw
                attempt["parsed_response"] = payload
                payload, repairs = LiteralEvidenceRepair(caption).repair(task, payload)
                attempt["grounding_repairs"] = repairs
                result = validate_task_result(task, payload, caption)
            except ValueError as error:
                self._record_failure(state, attempt, error, fatal=False)
                self._save(path, checkpoint)
                feedback = {"error": str(error), "previous_payload": attempt.get("raw_response")}
                continue
            except Exception as error:
                self._record_failure(state, attempt, error, fatal=True)
                try:
                    self._save(path, checkpoint)
                except Exception as checkpoint_error:
                    error.add_note(
                        f"Could not save extraction failure checkpoint: {checkpoint_error}"
                    )
                raise
            state["attempts"].append(attempt)
            state.update(
                status=result.status,
                payload=result.payload,
                reason=result.reason,
                fatal=False,
                error_type="",
            )
            result.attempts = len(state["attempts"])
            self._save(path, checkpoint)
            return result
        return TaskExtractionResult(
            task, "failed", attempts=len(state["attempts"]), reason=state["reason"]
        )

    def _recover_task(self, task: str, caption: str, state: dict) -> TaskExtractionResult | None:
        """Revalidate an exhausted schema response after conservative repair fixes.

        Preserve every original attempt and error. Recovery never calls a model,
        increments the generation budget or swallows a fatal runtime failure.
        Existing successful checkpoints keep their original validated payloads.
        """
        if state["status"] != "failed" or state.get("fatal") or not state["attempts"]:
            return None
        attempt = state["attempts"][-1]
        raw = attempt.get("raw_response")
        try:
            payload = json.loads(raw) if isinstance(raw, str) else raw
            payload, repairs = LiteralEvidenceRepair(caption).repair(task, payload)
            if not repairs:
                return None
            result = validate_task_result(task, payload, caption)
        except (ValueError, TypeError):
            return None
        attempt["revalidated_grounding_repairs"] = repairs
        state.update(
            status=result.status,
            payload=result.payload,
            reason=result.reason,
            fatal=False,
            error_type="",
        )
        result.attempts = len(state["attempts"])
        return result

    def _record_failure(self, state: dict, attempt: dict, error: Exception, fatal: bool) -> None:
        """Preserve failed generation provenance before retrying or propagating it."""
        if "raw_response" not in attempt:
            attempt["raw_response"] = getattr(self.backend, "last_response", None)
        error_type = type(error).__name__
        attempt.update(error=str(error), error_type=error_type, fatal=fatal)
        state["attempts"].append(attempt)
        state.update(status="failed", reason=str(error), error_type=error_type, fatal=fatal)

    @staticmethod
    def _load(path: Path | None, identity: dict) -> dict:
        """Read an exact-key checkpoint or initialize a new extraction record."""
        if path is not None and path.exists():
            try:
                checkpoint = json.loads(path.read_text(encoding="utf-8"))
                if _hash(checkpoint.get("identity")) == _hash(identity):
                    return checkpoint
            except (OSError, ValueError):
                pass
        return {"identity": identity, "caption": identity["caption"], "tasks": {}}

    @staticmethod
    def _save(path: Path | None, checkpoint: dict) -> None:
        """Atomically replace a JSON artifact, keeping partial failures reviewable."""
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=path.stem, suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(checkpoint, stream, ensure_ascii=False, indent=2, default=str)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
