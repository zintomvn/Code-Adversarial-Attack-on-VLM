# FINER prompt provenance

The `object_prompts.py`, `attribute_prompts.py`, and `relation_prompts.py`
files are verbatim from [ExplainableML/FINER](https://github.com/ExplainableML/finer)
at commit `d67831696e122d01c9823114835f7f50fa07b44c`, under
`train/generate_training_data/prompts/`. Authorship belongs to the upstream
FINER contributors. See `manifest.json` for exact raw URLs and SHA256 hashes.
No copyright or license grant is inferred from this attribution.

`adaptations.json` and `../finer_prompts.py` are V4 additions, not unmodified
FINER prompts. They change the PHRASE output format to structured JSON,
annotate original-caption evidence, permit explicit empty results, and ask
negative generation to return only the selected replacement unit. Python owns
offsets, IDs, caption splicing, validation, and downstream scoring. Canonical
answers and the full original upstream input/output pairs remain in the mapping.
The manifest also hashes the adaptation file.

All upstream extraction demonstrations are included (object 2, attribute 2,
relation 1), as are all indexed negative demonstrations (object 5, attribute 4,
relation 3). Random-attribute examples are intentionally unused.

Some canonical attribute clauses rephrase separate sentences; their source is
null and their literal evidence remains visible. The upstream relation answer
includes interpretations that do not supply a literal directed predicate in
the caption. These answers are preserved for provenance with null source spans
and audit reasons; they are not promoted to editable, verified semantic labels.

The upstream taxi negative asks for attribute index 3 while its answer edits
the windscreen, unit 4 under the upstream adjective-group counting rule. The
adaptation retains that requested index and original answer, and explicitly
labels actual selected unit 4. The bottle example requests index 5 with only
two units; its actual selected unit is 2, following FINER's overflow rule.
Both adjustments are recorded per example. Multiword adjective groups and
full clauses remain single edit units.
