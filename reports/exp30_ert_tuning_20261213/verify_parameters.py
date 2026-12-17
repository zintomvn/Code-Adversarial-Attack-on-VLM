"""Offline verification for the original-views Exp30 OFAT release only."""
import argparse
import ast
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile

from verify_run import ARM, HERE, audit, check, parse, sha


BUNDLE = HERE.parents[1] / "outputs" / HERE.name / "exp30_parameters_bundle.zip"
EXPECTED = "fd4ad062e9681c68605472bc5a59469645e1ec1897f83fab12efd1f33800d3c4"
DEFAULTS = dict(RHO_LOCAL=.3, LAMBDA_REL=.5, REL_COST=.5, HEAT_TAU=.5, ENTITY_MASS=.6, SCENE_MASS=.4)
CONFIGS = {"baseline": {}}
for prefix, field, lower, upper in (
    ("rho", "RHO_LOCAL", .15, .45), ("lambda", "LAMBDA_REL", .25, .75),
    ("rel_cost", "REL_COST", .25, .75), ("heat_tau", "HEAT_TAU", .25, 1.),
    ("entity_mass", "ENTITY_MASS", .4, .8),
):
    CONFIGS[prefix+"_low"] = {field: lower}
    CONFIGS[prefix+"_high"] = {field: upper}


def parameters(name):
    values = DEFAULTS | CONFIGS[name]
    values["SCENE_MASS"] = 1-values["ENTITY_MASS"]
    return values


def protocol(raw, config, steps, base, inputs):
    p = parse(raw)
    fingerprint = p.pop("fingerprint")
    check(sha(json.dumps(p, sort_keys=True).encode()) == fingerprint, "protocol digest")
    code = {n[5:]: sha(base.read(n)) for n in base.namelist() if n.startswith("base/")}
    tree = ast.parse(base.read("base/vendor/ladder.py"))
    snapshots = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                     and getattr(n.targets[0], "id", None) == "CLIP_SNAPSHOTS")
    expected = dict(schema="exp30-parameters-ofat-v1", steps=steps, screen_only=True,
                    cohort=list(range(20, 28)), exp30_config=config, code_sha256=code,
                    adapter_sha256=sha(base.read("code/pilot_parameters.py")),
                    helper_sha256=sha(base.read("code/pilot.py")), graphs_sha256=code["graphs.json"],
                    model_revisions={k: v[0] for k, v in snapshots.items()},
                    inputs_manifest_sha256=sha(base.read("inputs/inputs.json")),
                    input_sha256=inputs["input_zip_sha256"], caption_bank_sha256=inputs["caption_bank_sha256"],
                    n_views=10, epsilon_pixel=16, alpha=1., momentum=0., seed=2023,
                    arm_definitions={ARM: dict(local="ert")}, scales=[.25, .5, 1., 2., 4.]*2,
                    panel=dict(every=50, plus_steps=[1, "final"], crops=4, seed_base=10000),
                    exp30_parameters=parameters(config), independent_change=CONFIGS[config],
                    measurement_parameters=DEFAULTS)
    for key, value in expected.items():
        check(p[key] == value, f"protocol mismatch {config}/{key}")
    local = {k.lower(): v for k, v in parameters(config).items()}
    local.update(sinkhorn_eps=.1, sinkhorn_iters=30, adv_relax=.5, rel_rounds=2)
    check(local.items() <= p["local"].items(), "local parameters")
    check("spatial" not in p and "photo_gains" not in p, "unexpected view override")
    check(not p["selection"]["heldout_used"] and not p["selection"]["victims_used"], "tuning isolation")
    return fingerprint


def check_measurements(archive, directories, pairs):
    """Every arm must reproduce the same reference E/R and pre-update global scores."""
    check(not any("/view_offsets/" in n for n in archive.namelist()), "unexpected shifted-view logs")
    for pair in pairs:
        reference = None
        for config, folder in directories.items():
            er = parse(archive.read(f"{folder}er/{pair:04d}/er_reference.json"))
            first = parse(archive.read(f"{folder}{ARM}/{pair:04d}/trajectory.jsonl").splitlines()[0])
            scores = [first["G"], first["O"], *first["crop_cosine_per_model"]]
            for image in ("source", "target"):
                scores.extend(er[image]["entity_cos"])
                scores.extend(er[image]["edge_cos"])
            if reference is None:
                reference = scores
            check(len(scores) == len(reference) and
                  all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(scores, reference)),
                  f"reference or step-1 global score drift {pair}/{config}")


def compare_original(path, parity):
    """Compare 3-step OFAT baseline with the original control in a combined or separate ZIP."""
    with ZipFile(path) as run, ZipFile(parity) as original:
        check(original.testzip() is None, "original CRC")
        prior_root = "parity_original/" if "parity_original/protocol.json" in original.NameToInfo else ""
        original_settings = parse(original.read(prior_root+"protocol.json"))
        baseline = parse(run.read("run/baseline/steps3/protocol.json"))
        fingerprint = original_settings.pop("fingerprint")
        check(sha(json.dumps(original_settings, sort_keys=True).encode()) == fingerprint, "original fingerprint")
        for field in ("code_sha256", "model_revisions", "inputs_manifest_sha256", "graphs_sha256",
                      "caption_bank_sha256", "local", "steps", "scales", "n_views", "epsilon_pixel",
                      "alpha", "momentum", "seed"):
            check(original_settings[field] == baseline[field], f"original settings {field}")
        for pair in (20, 21):
            suffix = f"{ARM}/{pair:04d}/adv.png"
            current = [n for n in run.namelist() if n.endswith("baseline/steps3/"+suffix)]
            prior = [n for n in original.namelist() if n == prior_root+suffix]
            check(len(current) == len(prior) == 1, f"missing or ambiguous parity pair {pair}")
            check(run.read(current[0]) == original.read(prior[0]), f"PNG parity {pair}")
            control = parse(original.read(prior[0][:-7]+"receipt.json"))
            check(control["fingerprint"] == fingerprint and control["adv_sha256"] == sha(original.read(prior[0])) and
                  control["steps"] == 3 and control["pair_id"] == pair and
                  control["status"] == "complete", f"original receipt {pair}")
    return sha(parity.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--steps", type=int, choices=(3, 50), required=True)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--sha256")
    parser.add_argument("--parity", type=Path)
    args = parser.parse_args()
    check(len(args.configs) == len(set(args.configs)), "duplicate configurations")
    result = audit(args.zip, args.steps, args.configs, args.bundle, args.sha256, ofat=sys.modules[__name__])
    if args.steps == 3 and args.parity is None and "baseline" in args.configs:
        with ZipFile(args.zip) as archive:
            if "parity_original/protocol.json" in archive.NameToInfo:
                args.parity = args.zip
    if args.parity:
        check(args.steps == 3, "parity applies to 3-step smoke only")
        result["original_png_parity_sha256"] = compare_original(args.zip, args.parity)
    print(json.dumps(result, indent=2))
