"""Build the two JSON banks of the ORERT attack from the human-readable text banks.

    python src/ORERT_Attack/tools/build_banks.py            # from the repository root

Inputs (text banks, pairs 0..999):
    datasets/graph_banks/graphs_0000_0999.txt            '[0000] <target caption>', 'entities: 0:a dog | 1:a toothbrush',
                                                         'edges: a toothbrush -[in the mouth of]-> a dog ; ...'
    datasets/graph_banks/llava_captions_0000_0999.txt    '[0000]', 'source: <LLaVA caption>', 'target: <LLaVA caption>'
Optional sources of identity and pixel hashes (read when present; a missing file gives rgb_sha256 = null and a warning):
    outputs/v5/eda_h57_llava_dev100_caption_bank.json                  pairs 0..99
    datasets/caption_banks/exp29_llava_pairs100_999_caption_bank_v1.json  pairs 100..999 and the LLaVA identity
Outputs (no model, no network, CPU only):
    datasets/graph_banks/graph_bank.json
    datasets/caption_banks/caption_bank.json
    src/ORERT_Attack/resources/graphs/graph_bank.json     (copies of the two files above)
    src/ORERT_Attack/resources/captions/caption_bank.json

Every check below raises (nothing is written) except the two reports at the end, which only list facts about the data:
pairs with fewer than two entities and pairs without an edge.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PAIR_COUNT = 1000
NO_EDGE_MARK = '(khong co)'   # the text bank writes this when a pair has no relation
HEADER = re.compile(r'^\[(\d{4})\] (.+)$')
EDGE = re.compile(r'^(.+?) -\[(.+?)\]-> (.+)$')

GRAPH_SCHEMA = 'orert-graph-bank-v1'
CAPTION_SCHEMA = 'orert-caption-bank-v1'


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


# ----------------------------------------------------------------------------------------- text parsers

def parse_graph_txt(path):
    """{pair_id: dict(target_caption, entities, edges)}; edges are [source_index, target_index, relation] in file order."""
    lines = Path(path).read_text(encoding='utf-8').split('\n')
    pairs, index = {}, 0
    while index < len(lines):
        match = HEADER.match(lines[index])
        if not match:
            if lines[index].strip():
                raise ValueError(f'{path}: unexpected line {index + 1}: {lines[index]!r}')
            index += 1
            continue
        pair = int(match.group(1))
        caption = match.group(2)
        if pair in pairs:
            raise ValueError(f'{path}: duplicate pair {pair}')
        entity_line, edge_line = lines[index + 1], lines[index + 2]
        if not entity_line.startswith('  entities: ') or not edge_line.startswith('  edges: '):
            raise ValueError(f'{path}: pair {pair:04d} lacks an entities/edges line')
        entities = []
        for position, part in enumerate(entity_line[len('  entities: '):].split(' | ')):
            number, _, name = part.partition(':')
            if number != str(position) or not name:
                raise ValueError(f'{path}: pair {pair:04d} entity {part!r} is out of order')
            entities.append(name)
        edges, body = [], edge_line[len('  edges: '):]
        if body != NO_EDGE_MARK:
            for item in body.split(' ; '):
                found = EDGE.match(item)
                if not found:
                    raise ValueError(f'{path}: pair {pair:04d} cannot parse the edge {item!r}')
                first, relation, second = found.groups()
                for name in (first, second):
                    if entities.count(name) != 1:
                        raise ValueError(f'{path}: pair {pair:04d} entity {name!r} is missing or ambiguous')
                edges.append([entities.index(first), entities.index(second), relation])
        pairs[pair] = dict(target_caption=caption, entities=entities, edges=edges)
        index += 3
    return pairs


def parse_caption_txt(path):
    """{pair_id: dict(source=str, target=str)} from the LLaVA caption text bank."""
    lines = Path(path).read_text(encoding='utf-8').split('\n')
    pairs, index = {}, 0
    while index < len(lines):
        match = re.match(r'^\[(\d{4})\]$', lines[index])
        if not match:
            index += 1
            continue
        pair = int(match.group(1))
        source, target = lines[index + 1], lines[index + 2]
        if not source.startswith('  source: ') or not target.startswith('  target: '):
            raise ValueError(f'{path}: pair {pair:04d} lacks a source/target line')
        if pair in pairs:
            raise ValueError(f'{path}: duplicate pair {pair}')
        pairs[pair] = dict(source=source[len('  source: '):], target=target[len('  target: '):])
        index += 3
    return pairs


# ----------------------------------------------------------------------------------------- existing banks

def read_rows(path):
    """{(pair_id, role): row} of a frozen LLaVA caption bank, or {} when the file is absent. Rows must be complete."""
    path = Path(path)
    if not path.exists():
        return {}, None
    document = json.loads(path.read_text(encoding='utf-8'))
    rows = {}
    for row in document['rows']:
        if row['status'] != 'complete' or sha256_bytes(row['caption'].encode()) != row['caption_sha256']:
            raise ValueError(f'{path.name}: bad row {row["pair_id"]}/{row["role"]}')
        rows[(row['pair_id'], row['role'])] = row
    return rows, document


# ----------------------------------------------------------------------------------------- build and checks

def build(graph_txt, caption_txt, dev100_bank, exp29_bank):
    """Returns (graph_document, caption_document, report). Raises on any inconsistency between the sources."""
    graphs = parse_graph_txt(graph_txt)
    captions = parse_caption_txt(caption_txt)
    expected = list(range(PAIR_COUNT))
    if sorted(graphs) != expected or sorted(captions) != expected:
        raise ValueError('the text banks must cover pairs 0..999 exactly once')
    rows_low, document_low = read_rows(dev100_bank)
    rows_high, document_high = read_rows(exp29_bank)
    rows = {**rows_low, **rows_high}
    warnings, errors = [], []

    # Cross-check of the two text banks and of the frozen JSON banks.
    for pair in expected:
        if graphs[pair]['target_caption'] != captions[pair]['target']:
            errors.append(f'pair {pair}: graph target caption differs from the caption bank')
        for role in ('source', 'target'):
            row = rows.get((pair, role))
            if row is not None and row['caption'] != captions[pair][role]:
                errors.append(f'pair {pair} {role}: text bank caption differs from the frozen bank')
    if not rows_low:
        warnings.append('dev100 bank not found: pairs 0..99 get rgb_sha256 = null')
    if not rows_high:
        warnings.append('exp29 bank not found: pairs 100..999 get rgb_sha256 = null')
    if errors:
        raise ValueError('inconsistent sources:\n' + '\n'.join(errors[:20]))

    graph_pairs, caption_pairs = {}, {}
    for pair in expected:
        graph_pairs[str(pair)] = graphs[pair]
        entry = {}
        for role in ('source', 'target'):
            text = captions[pair][role]
            row = rows.get((pair, role))
            entry[role] = dict(caption=text, caption_sha256=sha256_bytes(text.encode()),
                               rgb_sha256=None if row is None else row['crop_rgb_sha256'])
        caption_pairs[str(pair)] = entry

    identity = None if document_high is None else document_high['identity']
    graph_document = dict(
        schema=GRAPH_SCHEMA,
        note=('Entity-relation graph of the clean TARGET caption of every FOA pair 0..999. Keys are pair ids without '
              'padding. entities[i] is a noun phrase; edges are [source_entity_index, target_entity_index, relation], '
              'in the order of the text bank. Used only for the entity anchors of the attack.'),
        source_files={Path(graph_txt).name: sha256_file(graph_txt)},
        pairs=graph_pairs)
    caption_document = dict(
        schema=CAPTION_SCHEMA,
        role='attack anchors only, never the evaluation reference',
        note=('Independent LLaVA-1.5-7B captions of the clean source and target image of every FOA pair 0..999. '
              'caption_sha256 is the sha256 of the UTF-8 caption; rgb_sha256 is the sha256 of the uint8 RGB bytes '
              '(H, W, 3) of the 224x224 image the attack sees (shorter side 224 BICUBIC, CenterCrop 224), or null when '
              'no frozen bank recorded it (the pixel check is then skipped with a warning).'),
        identity=identity,
        identity_pairs_0_99=None if document_low is None else dict(
            schema=document_low['schema'], protocol_sha256=document_low['protocol_sha256'],
            manifest_sha256=document_low['manifest_sha256'],
            note='the dev100 bank file does not record model/revision/decoding; same prompt and image crops as exp29'),
        source_files={Path(caption_txt).name: sha256_file(caption_txt),
                      **({} if document_low is None else {Path(dev100_bank).name: sha256_file(dev100_bank)}),
                      **({} if document_high is None else {Path(exp29_bank).name: sha256_file(exp29_bank)})},
        pairs=caption_pairs)

    report = dict(
        pairs=len(graph_pairs),
        pairs_with_hashes=sum(1 for e in caption_pairs.values()
                              if e['source']['rgb_sha256'] and e['target']['rgb_sha256']),
        fewer_than_two_entities=[p for p in expected if len(graphs[p]['entities']) < 2],
        no_edge=[p for p in expected if not graphs[p]['edges']],
        bad_edge_indices=[p for p in expected if any(
            not (0 <= e[0] < len(graphs[p]['entities']) and 0 <= e[1] < len(graphs[p]['entities']) and e[0] != e[1])
            for e in graphs[p]['edges'])],
        warnings=warnings)
    if report['bad_edge_indices']:
        raise ValueError(f'edges with an invalid index: {report["bad_edge_indices"][:10]}')
    return graph_document, caption_document, report


def write_json(path, document):
    """Header keys indented, one line per pair (readable and diff-friendly)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({k: v for k, v in document.items() if k != 'pairs'}, indent=1, ensure_ascii=False)
    lines = [f'  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}' for key, value in document['pairs'].items()]
    text = header[:-2] + ',\n "pairs": {\n' + ',\n'.join(lines) + '\n }\n}\n'
    json.loads(text)  # the hand-assembled document must stay valid JSON
    path.write_text(text, encoding='utf-8', newline='\n')


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--graph_txt', type=Path, default=REPO / 'datasets/graph_banks/graphs_0000_0999.txt')
    parser.add_argument('--caption_txt', type=Path, default=REPO / 'datasets/graph_banks/llava_captions_0000_0999.txt')
    parser.add_argument('--dev100_bank', type=Path, default=REPO / 'outputs/v5/eda_h57_llava_dev100_caption_bank.json')
    parser.add_argument('--exp29_bank', type=Path,
                        default=REPO / 'datasets/caption_banks/exp29_llava_pairs100_999_caption_bank_v1.json')
    parser.add_argument('--out_graph', type=Path, default=REPO / 'datasets/graph_banks/graph_bank.json')
    parser.add_argument('--out_caption', type=Path, default=REPO / 'datasets/caption_banks/caption_bank.json')
    parser.add_argument('--resources', type=Path, default=REPO / 'src/ORERT_Attack/resources',
                        help='the two banks are copied to <resources>/graphs and <resources>/captions; "" skips the copy')
    parser.add_argument('--check_only', action='store_true', help='validate, print the report, write nothing')
    return parser.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    graph_document, caption_document, report = build(args.graph_txt, args.caption_txt, args.dev100_bank,
                                                     args.exp29_bank)
    print(json.dumps(dict(pairs=report['pairs'], pairs_with_both_hashes=report['pairs_with_hashes'],
                          fewer_than_two_entities=report['fewer_than_two_entities'],
                          no_edge_count=len(report['no_edge']), no_edge=report['no_edge'],
                          warnings=report['warnings']), indent=1))
    if args.check_only:
        return 0
    write_json(args.out_graph, graph_document)
    write_json(args.out_caption, caption_document)
    if str(args.resources):
        write_json(Path(args.resources) / 'graphs' / 'graph_bank.json', graph_document)
        write_json(Path(args.resources) / 'captions' / 'caption_bank.json', caption_document)
    print('written:', args.out_graph, args.out_caption)
    return 0


if __name__ == '__main__':
    sys.exit(main())
