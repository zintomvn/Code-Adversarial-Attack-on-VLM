"""Deterministic span-preserving caption clauses and conservative negative candidates."""
import re

STOP = set("a an the is are of in on with and to at there it this that image picture photograph".split())


def canonical(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def words(text):
    return set(canonical(text).split()) - STOP


def extract(captions, role):
    result = []
    for caption_index, caption in enumerate(captions):
        pieces = list(re.finditer(r"[^,;.!?]+", caption))
        spans = []
        for piece in pieces:
            raw = piece.group()
            text = raw.strip()
            start = piece.start() + len(raw) - len(raw.lstrip())
            if len(words(text)) >= 2:
                spans.append((start, start + len(text), text))
        if not spans:
            spans = [(0, len(caption), caption)]
        unique = {}
        for start, end, text in spans:
            unique.setdefault(canonical(text), (start, end, text))
        for start, end, text in unique.values():
            result.append({"text": text, "role": role, "caption_index": caption_index,
                           "start": start, "end": end, "weight": 1 / (len(captions)*len(unique))})
    return result


def candidates(target, source):
    selected, excluded = [], []
    for row in source:
        text_words = words(row["text"])
        overlap = max((len(text_words & words(p["text"])) /
                       max(1, len(text_words | words(p["text"]))) for p in target), default=0.)
        if overlap >= .5 or canonical(row["text"]) in {canonical(p["text"]) for p in target}:
            excluded.append({**row, "reason": "shared_or_high_lexical_overlap"})
        elif canonical(row["text"]) not in {canonical(p["text"]) for p in selected}:
            selected.append(row)
    return selected, excluded
