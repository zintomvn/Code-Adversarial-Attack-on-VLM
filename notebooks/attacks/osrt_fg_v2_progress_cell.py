"""MoLab notebook cell: actual v2 receipts, stage, gradients, and captions."""
import marimo as fgv2_ui
fgv2_refresh = fgv2_ui.ui.refresh(options=[10, 30, 60], default_interval=10, label="FGv2 progress")


def fgv2_live_progress(tick):
    from collections import deque
    from datetime import datetime, timezone
    from pathlib import Path
    import html
    import json
    import re

    root = Path("/marimo/osrt_fg_v2_anchor_grounded_n20")
    def read(path):
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
    complete, active = [], []
    for receipt_path in sorted((root / "production").glob("FGV2_anchor/*/receipt.json")):
        receipt = read(receipt_path)
        if receipt.get("status") == "complete":
            complete.append(receipt_path.parent.name)
        else:
            row = {}
            trace = receipt_path.parent / "trajectory.jsonl"
            if trace.is_file():
                with trace.open() as stream:
                    for line in deque(stream, maxlen=2):
                        try:
                            row = json.loads(line)
                        except ValueError:
                            pass
            active.append({"pair": receipt_path.parent.name, "status": receipt.get("status"),
                           "step": row.get("step", 0), "elapsed_seconds": row.get("elapsed_seconds"),
                           "raw_losses": row.get("raw_losses"), "gradient_raw_l2": row.get("gradient_raw_l2"),
                           "lambda": row.get("fg_coefficient"), "linf_pixel": row.get("linf_pixel"),
                           "error": receipt.get("error")})
    captions, scores = {}, {}
    for path in sorted((root / "evaluation").glob("*/captions.json")):
        value = read(path)
        captions[path.parent.name] = {"saved": len(value),
            "ok": sum(row.get("status") == "ok" for row in value.values())}
    for path in sorted((root / "evaluation").glob("*/scores.json")):
        scores[path.parent.name] = len(read(path))
    state = {"updated_utc": datetime.now(timezone.utc).isoformat(), "completed_pairs": len(complete),
             "target_pairs": 20, "active": active, "pipeline": read(root / "pipeline_status.json"),
             "pair_persistence": read(root / "persistence_status.json"),
             "evaluation_persistence": read(root / "evaluation_persistence_status.json"),
             "captions": captions, "judgments": scores}
    tail = ""
    log = root / "pipeline.log"
    if log.is_file():
        with log.open(errors="replace") as stream:
            tail = "".join(deque(stream, maxlen=25))
    def safe(text):
        text = re.sub(r"sk-[A-Za-z0-9_-]+", "[redacted]", text)
        return re.sub(r"(?i)(api[_ -]?key|authorization|token)\s*[:=]\s*\S+", r"\1=[redacted]", text)
    return fgv2_ui.vstack([fgv2_ui.md(
        f"## OSRT-FGv2 — target visual anchor\n**{len(complete)}/20 completed** · 300 steps · 10 views · OSRT β=1"),
        fgv2_refresh, fgv2_ui.Html("<pre style='max-height:450px;overflow:auto'>" +
        html.escape(safe(json.dumps(state, indent=2))) + "</pre>"),
        fgv2_ui.Html("<pre style='max-height:400px;overflow:auto'>" + html.escape(safe(tail)) + "</pre>")])


fgv2_live_progress(fgv2_refresh.value)
