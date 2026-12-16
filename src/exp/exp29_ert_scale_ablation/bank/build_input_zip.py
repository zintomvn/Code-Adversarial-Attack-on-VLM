"""Local builder: deterministic input ZIP for the exp29 LLaVA caption bank (pairs 100-999).

Writes, under outputs/exp29_ert_scale_ablation_20261213/bank/ by default:
  exp29_bank_inputs_p100_999_v1.zip       224x224 RGB PNGs (1800 pair images) + parity PNGs + manifest.json
  exp29_bank_inputs_p100_999_v1.zip.sha256
  exp29_bank_input_manifest_v1.json       per-image hashes (same content as manifest.json in the ZIP)
  exp29_bank_parity_reference_v1.json     dev100 bank rows for PARITY_PAIRS (captions and token ids only)
  exp29_bank_build_receipt_v1.json        checks performed, counts and sha256 of inputs used

No model is loaded and nothing leaves the machine. Images are read locally from the repo
dataset folders. Pairs 0-99 are used only for a hash parity check against the existing
dev100 bank; the ZIP itself carries 100-999 plus the small parity subset.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol as P  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT = REPO_ROOT / 'outputs' / 'exp29_ert_scale_ablation_20261213' / 'bank'
ZIP_NAME = 'exp29_bank_inputs_p100_999_v1.zip'
ZIP_DATE = (1980, 1, 1, 0, 0, 0)


def numeric_index(folder: Path, suffixes: tuple[str, ...]) -> dict[int, Path]:
    """Map numeric filename id -> path. Exactly one file per id is required."""
    found: dict[int, list[Path]] = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        if not re.fullmatch(r'\d+', path.stem):
            continue
        found.setdefault(int(path.stem), []).append(path)
    duplicates = {pid: paths for pid, paths in found.items() if len(paths) != 1}
    if duplicates:
        raise ValueError(f'ambiguous ids in {folder}: {sorted(duplicates)[:5]}')
    return {pid: paths[0] for pid, paths in found.items()}


def image_record(root: Path, role: str, pid: int, path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    original = Image.open(path)
    original.load()
    crop = P.prepare_image(original)
    png = P.png_bytes(crop)
    record = dict(
        pair_id=pid, id=P.pair_id_str(pid), role=role, member=P.member_name(role, pid),
        source_file=str(path.relative_to(root)).replace('\\', '/'),
        raw_sha256=P.sha256_bytes(raw), original_rgb_sha256=P.rgb_sha256(original),
        original_size=list(original.size), crop_rgb_sha256=P.rgb_sha256(crop),
        png_sha256=P.sha256_bytes(png), png_bytes=len(png),
    )
    return record, png


def check_dev100(root: Path, bank_path: Path, pids: list[int]) -> dict:
    bank = json.loads(bank_path.read_text(encoding='utf-8'))
    rows = {(row['pair_id'], row['role']): row for row in bank['rows']}
    sources = numeric_index(root / P.REPO_SOURCE_DIR, ('.png',))
    targets = numeric_index(root / P.REPO_TARGET_DIR, ('.jpg',))
    mismatches = []
    checked = 0
    for pid in pids:
        for role, path in (('source', sources.get(pid)), ('target', targets.get(pid))):
            if path is None:
                mismatches.append((pid, role, 'missing file'))
                continue
            record, _ = image_record(root, role, pid, path)
            row = rows[(pid, role)]
            checked += 1
            for key in ('raw_sha256', 'original_rgb_sha256', 'crop_rgb_sha256'):
                if record[key] != row[key]:
                    mismatches.append((pid, role, key))
    return dict(bank=str(bank_path.name), pairs=len(pids), images_checked=checked, mismatches=len(mismatches),
                mismatch_examples=[list(m) for m in mismatches[:10]])


def check_caption_manifest(records: dict[tuple[int, str], dict], manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    checked = 0
    rgb_mismatch = []
    png_match = 0
    for row in manifest['rows']:
        for role in P.ROLES:
            key = (row['pair_id'], role)
            if key not in records:
                rgb_mismatch.append((row['pair_id'], role, 'not in input set'))
                continue
            checked += 1
            if records[key]['crop_rgb_sha256'] != row[role]['rgb_sha256']:
                rgb_mismatch.append((row['pair_id'], role, 'rgb'))
            if records[key]['png_sha256'] == row[role].get('raw_sha256'):
                png_match += 1
    return dict(manifest=str(manifest_path.name), manifest_sha256=P.sha256_file(manifest_path),
                images_checked=checked, rgb_mismatches=len(rgb_mismatch),
                rgb_mismatch_examples=[list(m) for m in rgb_mismatch[:10]],
                png_sha_equal_to_manifest_raw_field_count=png_match,
                note='PNG byte equality is informational only; RGB equality is the gate')


def write_zip(zip_path: Path, members: dict[str, bytes]) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, members[name])


def build(root: Path, out_dir: Path, *, pair_range: tuple[int, int] = (P.PAIR_START, P.PAIR_END),
          parity_pairs: tuple[int, ...] = P.PARITY_PAIRS, caption_manifest: Path | None = None,
          dev100_bank: Path | None = None) -> dict:
    root = Path(root)
    pids = P.pair_ids(*pair_range)
    sources = numeric_index(root / P.REPO_SOURCE_DIR, ('.png',))
    targets = numeric_index(root / P.REPO_TARGET_DIR, ('.jpg',))
    for pid in pids:
        if pid not in sources or pid not in targets:
            raise ValueError(f'missing source or target image for pair {pid}')

    members: dict[str, bytes] = {}
    records: dict[tuple[int, str], dict] = {}
    for pid in pids:
        for role, path in (('source', sources[pid]), ('target', targets[pid])):
            record, png = image_record(root, role, pid, path)
            records[(pid, role)] = record
            members[record['member']] = png

    parity_records = []
    for pid in parity_pairs:
        for role, path in (('source', sources[pid]), ('target', targets[pid])):
            record, png = image_record(root, role, pid, path)
            record['member'] = P.member_name(role, pid, group='parity')
            parity_records.append(record)
            members[record['member']] = png

    checks = {}
    if dev100_bank is not None and dev100_bank.exists():
        checks['dev100_crop_check'] = check_dev100(root, dev100_bank, list(range(P.DEV100_MAX_PAIR + 1)))
    if caption_manifest is not None and caption_manifest.exists():
        checks['caption_manifest_check'] = check_caption_manifest(records, caption_manifest)
        if checks['caption_manifest_check']['rgb_mismatches']:
            raise ValueError('RGB hash mismatch against the caption manifest; refusing to build')
    if 'dev100_crop_check' in checks and checks['dev100_crop_check']['mismatches']:
        raise ValueError('dev100 parity check failed; refusing to build')

    manifest = dict(
        schema=P.SCHEMA_INPUT_MANIFEST, pair_range=list(pair_range), pair_count=len(pids),
        image_count=len(pids) * len(P.ROLES), roles=list(P.ROLES),
        model=P.MODEL_ID, revision=P.MODEL_REVISION, prompt=P.PROMPT, prompt_template=P.PROMPT_TEMPLATE,
        decoding=dict(do_sample=P.DO_SAMPLE, num_beams=P.NUM_BEAMS, max_new_tokens=P.MAX_NEW_TOKENS,
                      seed=P.SEED, eos_token_id=P.EOS_TOKEN_ID),
        preprocessing='RGB convert; bicubic resize shorter edge to 224 (antialias); center crop 224; saved as PNG',
        protocol_py_sha256=P.sha256_file(Path(P.__file__)),
        rows=[records[(pid, role)] for pid in pids for role in P.ROLES],
        parity_pairs=list(parity_pairs), parity_rows=parity_records,
    )
    members['manifest.json'] = (json.dumps(manifest, ensure_ascii=False, indent=1) + '\n').encode('utf-8')

    zip_path = out_dir / ZIP_NAME
    write_zip(zip_path, members)
    zip_sha = P.sha256_file(zip_path)
    (out_dir / (ZIP_NAME + '.sha256')).write_text(f'{zip_sha}  {ZIP_NAME}\n', encoding='utf-8')
    P.write_json_atomic(out_dir / 'exp29_bank_input_manifest_v1.json', manifest)

    if dev100_bank is not None and dev100_bank.exists() and parity_pairs:
        bank = json.loads(dev100_bank.read_text(encoding='utf-8'))
        wanted = {(pid, role) for pid in parity_pairs for role in P.ROLES}
        reference_rows = [row for row in bank['rows'] if (row['pair_id'], row['role']) in wanted]
        P.write_json_atomic(out_dir / 'exp29_bank_parity_reference_v1.json', dict(
            schema=P.SCHEMA_PARITY_REFERENCE, source=dev100_bank.name, rows=reference_rows))

    receipt = dict(
        schema='exp29_bank_build_receipt_v1', zip=ZIP_NAME, zip_bytes=zip_path.stat().st_size, zip_sha256=zip_sha,
        member_count=len(members), pair_count=len(pids), image_count=len(pids) * len(P.ROLES),
        parity_image_count=len(parity_records), protocol_py_sha256=manifest['protocol_py_sha256'],
        checks=checks, pair_ids_first_last=[pids[0], pids[-1]],
    )
    P.write_json_atomic(out_dir / 'exp29_bank_build_receipt_v1.json', receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--no-checks', action='store_true', help='skip the dev100 and caption-manifest checks')
    args = parser.parse_args(argv)
    caption_manifest = None if args.no_checks else args.root / P.REPO_CAPTION_MANIFEST
    dev100_bank = None if args.no_checks else args.root / P.REPO_DEV100_BANK
    receipt = build(args.root, args.out_dir, caption_manifest=caption_manifest, dev100_bank=dev100_bank)
    print(json.dumps(dict(zip=receipt['zip'], zip_bytes=receipt['zip_bytes'], zip_sha256=receipt['zip_sha256'],
                          images=receipt['image_count'], parity_images=receipt['parity_image_count'],
                          checks=receipt['checks']), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
