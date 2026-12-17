"""Read-only Exp30 ZIP audit. Never imports a model, executes archived code or extracts files."""
import argparse
import ast
import hashlib
import io
import json
import math
import random
import statistics
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageChops


HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parents[1] / "outputs" / HERE.name / "exp30_bundle.zip"
EXPECTED = "10cf9a9ae52e6190c1b03408e4c45a9145fb5f8dfb49b216432022176998e8de"
ARM = "E27C_10V_ERT"
CONFIGS = {"plain": (.30, .50), "paired0": (.30, .50), "shift": (.30, .50)}
CONFIGS.update({f"shift_r{r}_l{l}": (r/100, l/100) for r in (15, 45) for l in (25, 75)})


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse(data):
    def unique(items):
        check(len(items) == len(dict(items)), "duplicate JSON field")
        return dict(items)

    def finite(value):
        number = float(value)
        check(math.isfinite(number), "nonfinite value")
        return number

    return json.loads(data, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


def rgb(data):
    with Image.open(io.BytesIO(data)) as image:
        check((image.format, image.mode, image.size) == ("PNG", "RGB", (224, 224)), "invalid PNG")
        return image.copy()


def crop(pair, step, index):
    # Reproduce the locked historical crop distribution with a private RNG.
    role = "adv" if index == 0 else f"adv_v{index}"
    key = f"2023:{pair:04d}:{step}:crop:{role}".encode()
    rng = random.Random(int(sha(key)[:16], 16) % (2**63-1))
    for _ in range(10):
        area = 224**2 * rng.uniform(.5, .9)
        ratio = math.exp(rng.uniform(math.log(.75), math.log(4/3)))
        w, h = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
        if 0 < w <= 224 and 0 < h <= 224:
            return [rng.randint(0, 224-h), rng.randint(0, 224-w), h, w]
    return [0, 0, 224, 224]


def geometry(pair, step, mode):
    rects, offsets = [], []
    for i in range(10 if mode == "plain" else 5):
        t, l, h, w = crop(pair, step, i)
        if mode == "plain":
            rects.append([t, l, h, w])
            offsets.append(dict(anchor=i, dy=0, dx=0))
            continue
        slack = [min(t, 224-t-h), min(l, 224-l-w)]
        axis = (pair + step + i) % 2
        if not slack[axis] and slack[1-axis]:
            axis = 1-axis
        amount = min(8, slack[axis]) if mode == "shift" else 0
        for sign in (-1, 1):
            dy, dx = (0, sign*amount) if axis else (sign*amount, 0)
            rects.append([t+dy, l+dx, h, w])
            offsets.append(dict(anchor=i, dy=dy, dx=dx, axis="yx"[axis], available_slack=slack[axis]))
    return dict(pair_id=pair, step=step+1, mode=mode, rects=rects, offsets=offsets)


def protocol(raw, config, steps, base, inputs):
    p = parse(raw)
    fingerprint = p.pop("fingerprint")
    check(sha(json.dumps(p, sort_keys=True).encode()) == fingerprint, "protocol digest")
    mode = config.split("_")[0]
    rho, strength = CONFIGS[config]
    code = {n[5:]: sha(base.read(n)) for n in base.namelist() if n.startswith("base/")}
    tree = ast.parse(base.read("base/vendor/ladder.py"))
    snapshots = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                     and getattr(n.targets[0], "id", None) == "CLIP_SNAPSHOTS")
    expected = dict(schema="exp30-spatial-ert-screen-v1", steps=steps, screen_only=True,
                    cohort=list(range(20, 28)), exp30_config=config, code_sha256=code,
                    adapter_sha256=sha(base.read("code/pilot.py")), graphs_sha256=code["graphs.json"],
                    model_revisions={k: v[0] for k, v in snapshots.items()},
                    inputs_manifest_sha256=sha(base.read("inputs/inputs.json")),
                    input_sha256=inputs["input_zip_sha256"], caption_bank_sha256=inputs["caption_bank_sha256"],
                    n_views=10, epsilon_pixel=16, alpha=1., momentum=0., seed=2023,
                    arm_definitions={ARM: dict(local="ert")}, scales=[1.]*10, photo_gains=None,
                    panel=dict(every=50, plus_steps=[1, "final"], crops=4, seed_base=10000),
                    exp30_parameters=dict(mode=mode, rho=rho, lambda_rel=strength))
    for key, value in expected.items():
        check(p[key] == value, f"protocol mismatch {config}/{key}")
    local = dict(rho_local=rho, lambda_rel=strength, rel_cost=.5, rel_rounds=2,
                 sinkhorn_eps=.1, sinkhorn_iters=30, entity_mass=.6, scene_mass=.4, adv_relax=.5)
    check(local.items() <= p["local"].items(), "local parameters")
    check(all(p["spatial"][k] is True for k in ("no_photo", "target_unchanged", "symmetric_cap"))
          and p["spatial"]["radius"] == 8 and p["spatial"]["anchors"] == 5, "view protocol")
    check(not p["selection"]["heldout_used"] and not p["selection"]["victims_used"], "tuning isolation")
    return fingerprint


def verify_pair(z, directory, base, pair, config, steps, fingerprint, inputs, graph, *, ofat=None):
    key = f"{config}/{pair}"
    folder = f"{directory}{ARM}/{pair:04d}/"
    receipt = parse(z.read(folder+"receipt.json"))
    identity = dict(pair_id=pair, arm=ARM, fingerprint=fingerprint)
    required = dict(**identity, local="ert", steps=steps, status="complete", weights="uniform", views=10)
    check(required.items() <= receipt.items(), f"receipt {key}")
    for role in ("source", "target"):
        item = inputs[role]
        check(receipt["captions"][role] == item["caption"] and
              receipt["inputs"][role]["sha256"] == item["png_sha256"] and
              receipt["inputs"][role]["rgb_sha256"] == item["rgb_sha256"], f"{key} {role} input")
        path = f"{directory}clean/{role}/{pair:04d}.png"
        if path in z.NameToInfo:
            clean = z.read(path)
            check(sha(clean) == receipt[role+"_sha256"] and
                  sha(rgb(clean).tobytes()) == item["rgb_sha256"], f"{key} clean {role}")
    ref_name = f"{directory}er/{pair:04d}/er_reference.json"
    if ref_name in z.NameToInfo:
        ref = parse(z.read(ref_name))
        check(ref["pair_id"] == pair and ref["fingerprint"] == fingerprint, f"{key} ER reference")
    adv = z.read(folder+"adv.png")
    check(sha(adv) == receipt["adv_sha256"], f"PNG digest {key}")
    source = rgb(base.read("inputs/"+inputs["source"]["png"]))
    linf = max(v for _, v in ImageChops.difference(rgb(adv), source).getextrema())
    check(linf == receipt["quantized_linf"] == receipt["linf_pixel"] <= min(16, steps), f"Linf {key}")
    trace = z.read(folder+"trajectory.jsonl").splitlines()
    if ofat is None:
        logs = z.read(f"{directory}view_offsets/{pair:04d}.jsonl").splitlines()
        strength = CONFIGS[config][1]
    else:
        logs = [None] * steps
        strength = ofat.parameters(config)["LAMBDA_REL"]
    check(len(trace) == len(logs) == steps, f"step count {key}")
    for step, (line, log) in enumerate(zip(trace, logs)):
        row = parse(line)
        label = f"{key} step {step+1}"
        check(identity.items() <= row.items() and row["step"] == step+1, f"identity {label}")
        if ofat is None:
            check(parse(log) == geometry(pair, step, config.split("_")[0]), f"geometry {label}")
        check(0 <= row["linf"] <= min(16, step+1) and 0 <= row["D"] <= 2.00001, f"bounds {label}")
        check(math.isclose(row["L"], row["L_E"]+strength*row["L_R"],
                           rel_tol=1e-5, abs_tol=1e-6), f"local loss {label}")
        if step in (0, steps-1):
            panel, er = row["fixed_panel"], row["er_panel"]
            check(math.isclose(panel["panel_D"], 1+panel["panel_G"]/3, abs_tol=1e-5), f"panel {label}")
            for field, nodes in (("entity_cos", "entities"), ("edge_cos", "edges")):
                check(len(er[field]) == len(graph[nodes]) and all(abs(x) <= 1.00001 for x in er[field]),
                      f"{field} {label}")
    check(row["linf"] == linf and row["D"] == receipt["final_distance"], f"endpoint {key}")
    return dict(config=config, pair_id=pair, adv_sha256=sha(adv), panel_D=panel["panel_D"],
                entity_cos=statistics.mean(er["entity_cos"]), edge_cos=statistics.mean(er["edge_cos"]))


def audit(path, steps, configs, bundle=BUNDLE, expected_sha=None, *, ofat=None):
    release = ofat if ofat else None
    expected_bundle = release.EXPECTED if release else EXPECTED
    check(sha(bundle.read_bytes()) == expected_bundle, "unverified input bundle")
    digest = sha(path.read_bytes())
    check(not expected_sha or digest == expected_sha.lower(), "archive digest")
    pairs = range(20, 22 if steps == 3 else 28)
    rows = []
    with ZipFile(bundle) as base, ZipFile(path) as z:
        check(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), "ZIP CRC or duplicates")
        if "RELEASE_MANIFEST.json" in z.NameToInfo:
            check(z.read("RELEASE_MANIFEST.json") == base.read("MANIFEST.json"), "release manifest")
        if "EXPORT_MANIFEST.json" in z.NameToInfo:
            exported = parse(z.read("EXPORT_MANIFEST.json"))
            members = {n: sha(z.read(n)) for n in z.namelist() if n.startswith("run/") and not n.endswith("/")}
            check(exported == members, "export manifest")
        inputs = parse(base.read("inputs/inputs.json"))
        graphs = parse(base.read("base/graphs.json"))["pairs"]
        marker = f"{configs[0]}/steps{steps}/protocol.json"
        prefixes = [n[:-len(marker)] for n in z.namelist() if n.endswith(marker)]
        check(len(prefixes) == 1, "expected one matching run prefix")
        root = prefixes[0]
        directories = {name: f"{root}{name}/steps{steps}/" for name in configs}
        expected = {f"{folder}{ARM}/{pair:04d}/receipt.json" for folder in directories.values() for pair in pairs}
        found = {n for n in z.namelist() if f"/steps{steps}/" in n and n.endswith("/receipt.json")}
        check(found == expected, f"unexpected or missing receipts {sorted(expected ^ found)}")
        for config, folder in directories.items():
            reader = release.protocol if release else protocol
            fp = reader(z.read(folder+"protocol.json"), config, steps, base, inputs)
            for pair in pairs:
                rows.append(verify_pair(z, folder, base, pair, config, steps, fp,
                                        inputs["pairs"][str(pair)], graphs[str(pair)], ofat=release))
        if release:
            release.check_measurements(z, directories, pairs)
        summary = f"{root}screen_steps{steps}.json"
        if summary in z.NameToInfo:
            stored = parse(z.read(summary))
            check(stored["steps"] == steps and len(stored["rows"]) == len(rows), "summary length")
            index = {(r["config"], r["pair_id"]): r for r in stored["rows"]}
            for r in rows:
                check(r.items() <= index[r["config"], r["pair_id"]].items(), "summary mismatches raw")
            complete = steps == 50 and len(configs) == len(release.CONFIGS if release else CONFIGS)
            check(stored["complete_dev_grid"] == complete and stored["provisional"] != complete, "summary gate")
            ranking = sorted((statistics.mean(r["panel_D"] for r in rows if r["config"] == c), c)
                             for c in configs) if complete else []
            check([(x["mean_panel_D"], x["config"]) for x in stored["ranking"]] == ranking, "ranking")
        return dict(status="PASS", archive_sha256=digest, bundle_sha256=expected_bundle, configs=list(configs),
                    steps=steps, pairs=list(pairs), receipts=len(rows), trajectory_rows=steps*len(rows),
                    offset_rows=0 if release else steps*len(rows), summary_verified=summary in z.NameToInfo,
                    scope="all" if len(configs) == len(release.CONFIGS if release else CONFIGS) else "subset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--steps", type=int, choices=(3, 50), required=True)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    check(len(args.configs) == len(set(args.configs)), "duplicate configurations")
    print(json.dumps(audit(args.zip, args.steps, args.configs, args.bundle, args.sha256), indent=2))
