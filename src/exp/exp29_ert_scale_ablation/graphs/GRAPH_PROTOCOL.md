# Graph extraction protocol, FOA pairs 100–999

Fixed before any graph is written. It follows the conventions of the 100 frozen graphs in
`src/exp/exp28_head2head/graphs.json` (pairs 0–99), which are copied unchanged.

## Input

The LLaVA **target** caption of the independent bank, and nothing else. No image, no caption from an
evaluated VLM (Qwen, InternVL, Gemma, GPT), no attack or judge result. A wrong caption is not corrected.

## Entities

- 1 to 4 noun phrases, in order of first mention.
- Every content word of an entity occurs in the caption. Keep the article, count, colour and other
  modifiers the caption attaches to the noun: "two white horses", "a green street sign".
- One entity per distinct object or group the caption names. A named place or surface is an entity
  ("a beach", "a table"). Clothing and body parts are entities only when the caption relates them to
  something ("red feathers" on a head); otherwise they stay inside the owner's phrase
  ("a man in a black costume").
- With more than 4 candidates, keep the main subject and the objects it has a stated relation with.

## Edges

- `[subject_index, object_index, "predicate"]`, subject first: `a man -[petting]-> a sheep`.
- Only relations the caption states. The predicate uses the caption's own words ("laying on",
  "in the mouth of", "with", "above").
- No invented edge to reach a minimum. A caption without a stated relation gets `"edges": []` and
  `"relation_eligible": false`; the pair stays in the cohort.
- Indices are in range, subject differs from object, no duplicate edge.

## Output

`{"schema": "exp29-graphs-v1", "bank_sha256": ..., "pairs": {"<id>": {"target_caption": <exact bank
string>, "entities": [...], "edges": [...], "relation_eligible": true|false}}}`

## Review before release

1. Mechanical check over all 1000 pairs: caption identical to the bank, the entity, edge and word
   rules above, pairs 0–99 identical to the frozen file (their pair-11 exception included).
2. A second reader goes through all 900 new graphs against their captions and records each change in
   `GRAPH_REVIEW.csv` (pair_id, caption, entities, edges, ok, note).
3. Freeze the file and record its SHA-256. A later edit makes a new release.
