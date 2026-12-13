"""Read-only geometric measurements on saved full-image traces and clean galleries."""
import argparse
import json
from pathlib import Path

import numpy as np


def unit_rows(values):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not all(matrix.shape) or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty finite matrix of row vectors")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Undefined vector direction")
    return matrix / norms


def angles(cosine):
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def polar_summary(cosine):
    theta = angles(cosine)
    # Spherical triangle inequality, also valid for the equal-weight concatenated ensemble.
    sums = theta[:-1] + theta[1:]
    return dict(samples=len(theta), polar_span_deg=float(np.ptp(theta)),
                path_lower_bound_deg=float(np.abs(np.diff(theta)).sum()),
                path_upper_bound_deg=float(np.minimum(sums, 360 - sums).sum()))


def scalar_trace(path, window):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) < window:
        raise ValueError("Trace shorter than window")
    rows = rows[-window:]
    keys = {(r["arm"], r["pair_id"]) for r in rows}
    steps = [r["step"] for r in rows]
    if len(keys) != 1 or steps != list(range(steps[0], steps[0] + window)):
        raise ValueError("Expected consecutive steps of a single pair and arm")
    scores = 1 - np.asarray([r["fixed_distance_after"] for r in rows], dtype=float)
    if not np.isfinite(scores).all() or (abs(scores) > 1 + 1e-6).any():
        raise ValueError("Invalid fixed monitor")
    return dict(arm=rows[0]["arm"], pair_id=rows[0]["pair_id"], first_step=steps[0],
                last_step=steps[-1], **polar_summary(scores))


def vector_trace(archive, window):
    matrix = archive["embeddings"]
    axis = np.asarray(archive["fusion"])
    steps = archive["steps"]
    if (matrix.ndim != 2 or len(matrix) < window or axis.shape != (matrix.shape[1],)
            or steps.shape != (len(matrix),) or not np.issubdtype(steps.dtype, np.integer)
            or not np.all(np.diff(steps[-window:].astype(np.int64)) == 1)):
        raise ValueError("Expected consecutive embeddings and one fixed fusion vector")
    images = unit_rows(matrix[-window:])
    fusion = unit_rows(axis[None, :])[0]
    scores = images @ fusion
    gram = images @ images.T
    result = polar_summary(scores)
    result.update(first_step=int(steps[-window]), last_step=int(steps[-1]),
                  observed_path_deg=float(angles(gram.diagonal(offset=1)).sum()),
                  angular_diameter_deg=float(angles(gram.min())))
    return result


def midranks(scores):
    """Rank each gallery row from best to worst, giving ties their mean rank."""
    from scipy.stats import rankdata

    return rankdata(-scores, method="average", axis=1)


def image_ids(values):
    ids = np.asarray(values)
    if ids.dtype.kind == "S":
        ids = np.char.decode(ids, "utf-8")
    if ids.ndim != 1 or ids.dtype.kind not in ("i", "u", "U"):
        raise ValueError("Image IDs must be a vector of integers or UTF-8 strings")
    return ids


def clean_retrieval(archive):
    query, visual, caption = (unit_rows(archive[k]) for k in ("query", "visual", "caption"))
    qids, gids = (image_ids(archive[k]) for k in ("query_ids", "gallery_ids"))
    if (visual.shape != caption.shape or query.shape[1] != visual.shape[1]
            or qids.shape != (len(query),) or gids.shape != (len(visual),)
            or len(np.unique(gids)) != len(gids) or len(np.unique(qids)) != len(qids)
            or set(qids.tolist()) != set(gids.tolist()) or len(gids) < 2):
        raise ValueError("Expected two clean views of the same uniquely identified gallery")
    index = {key: col for col, key in enumerate(gids.tolist())}
    matching = np.array([index[key] for key in qids.tolist()])
    image_scores, caption_scores = query @ visual.T, query @ caption.T
    scores = {"visual": image_scores, "caption": caption_scores,
              "early_fusion": query @ unit_rows(.6 * visual + .4 * caption).T,
              "late_rank_fusion": -(.6 * midranks(image_scores) + .4 * midranks(caption_scores))}
    result = {}
    for name, values in scores.items():
        ranks = midranks(values)[np.arange(len(query)), matching]
        truth = values[np.arange(len(query)), matching]
        wrong = values.copy()
        wrong[np.arange(len(query)), matching] = -np.inf
        # A tie with a distractor does not count as a unique correct first match.
        result[name] = dict(unique_top1=float(np.mean(truth > wrong.max(axis=1))),
                            mean_rank=float(ranks.mean()), rank_by_query=ranks.tolist())
    return dict(query_ids=qids.tolist(), gallery_size=len(gids), methods=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("trace", "vectors", "retrieval"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    if args.window < 2:
        parser.error("--window must be at least two")
    if args.mode == "trace":
        result = scalar_trace(args.input, args.window)
    else:
        with np.load(args.input, allow_pickle=False) as archive:
            result = vector_trace(archive, args.window) if args.mode == "vectors" else clean_retrieval(archive)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
