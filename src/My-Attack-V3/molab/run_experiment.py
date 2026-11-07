"""Background experiment controller with persistent progress and strict completion checks."""
from __future__ import annotations

import argparse
import copy
import fcntl
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from workflow import attack_command, child_env, completed_pairs, freeze_config, read_json, sha, write_json


def utcnow():
    return datetime.now(timezone.utc).isoformat()


class Experiment:
    def __init__(self, config_path, code_dir, public_status):
        self.config = read_json(config_path)
        self.root = Path(self.config["attack"]["output"]).resolve()
        self.code = Path(code_dir).resolve()
        self.public_status = Path(public_status)
        self.started = time.monotonic()
        self.state = dict(started_utc=utcnow(), controller_pid=os.getpid(),
                          expected=self.config["attack"]["num_samples"], output=str(self.root))
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        if (self.root / "evaluation_scope.json").exists():
            raise ValueError("A full experiment must not inherit a subset evaluation scope")
        self.config_path = freeze_config(self.config)
        self.lock = (self.root / "controller.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.backup = None
        if self.config.get("persistent_cache_dir"):
            from persistent_backup import PersistentBackup
            self.backup = PersistentBackup(self.root, self.config["persistent_cache_dir"], self.config["run_name"])

    def status(self, stage, **values):
        completed = len(list((self.root / "checkpoints").glob("*/attack_complete.json")))
        if self.backup is not None:
            values["backed_up"] = self.backup.sync()
        self.state.update(stage=stage, updated_utc=utcnow(), completed=completed,
                          elapsed_seconds=round(time.monotonic() - self.started), **values)
        write_json(self.root / "status.json", self.state)
        write_json(self.public_status, self.state)

    def run_process(self, command, stage, log_name):
        log = self.root / "logs" / log_name
        with log.open("ab") as stream:
            process = subprocess.Popen([str(x) for x in command], cwd=self.code, env=child_env(),
                                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            while process.poll() is None:
                self.status(stage, worker_pid=process.pid, log=str(log))
                time.sleep(5)
        self.status(stage, worker_pid=None, last_exit_code=process.returncode, log=str(log))
        return process.returncode

    def pilot(self, index):
        """Exercise the previously failing sample with the same policy, seed and limits."""
        cfg = copy.deepcopy(self.config)
        cfg["attack"].update(output=str(self.root / "pilot"), num_samples=1, start_index=index)
        if (self.root / "pilot" / "checkpoints").exists():
            previous = list((self.root / "pilot" / "checkpoints").glob("*/attack_complete.json"))
            if len(previous) == 1:
                self.status("pilot_already_verified", pilot_sample_id=previous[0].parent.name)
                return
        if self.run_process(attack_command(sys.executable, cfg), "pilot", "pilot.log"):
            raise RuntimeError("Pilot failed; inspect pilot.log. No sample was skipped or retried silently.")
        pilot_pairs = completed_pairs(cfg)
        assert len(pilot_pairs) == 1
        sample_id = pilot_pairs[0]["id"]
        origin = self.root / "pilot" / "checkpoints" / sample_id
        bank = read_json(origin / "negative_bank.json")
        if bank["identity"]["generator_source_sha256"] != sha(self.code / "negatives.py"):
            raise ValueError("Pilot bank belongs to a different generator policy")
        destination = self.root / "checkpoints" / sample_id
        destination.mkdir(parents=True, exist_ok=True)
        # Bank identity excludes cohort size/output path; seeds and image hashes are unchanged.
        for name in ("negative_bank.json", "bank_provenance.json"):
            shutil.copyfile(origin / name, destination / name)
        if (origin / "bank_generations").exists():
            shutil.copytree(origin / "bank_generations", destination / "bank_generations", dirs_exist_ok=True)
        write_json(destination / "bank_reuse.json", dict(source=str(origin),
                   negative_bank_sha256=sha(origin / "negative_bank.json"), reason="verified pilot bank"))
        self.status("pilot_passed", pilot_sample_id=sample_id)

    def execute(self, pilot_index):
        self.status("starting")
        self.pilot(pilot_index)
        if self.run_process(attack_command(sys.executable, self.config), "attack", "attack.log"):
            raise RuntimeError("Attack failed; see attack.log. Completed samples are preserved.")
        pairs = completed_pairs(self.config)
        if len(pairs) != self.config["attack"]["num_samples"]:
            raise ValueError("Full attack cohort is incomplete")
        self.status("attack_complete")
        if not self.config.get("run_evaluation", True):
            self.status("complete", evaluation="not_requested")
            return
        from evaluation import configure_api_credentials
        configure_api_credentials(self.config, self.config.get("credential_code_dir", str(self.code)))
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Attack complete; supply OPENAI_API_KEY before evaluation")
        for stage in ("captions", "judge"):
            for model in self.config["evaluation"]["models"]:
                slug = model.replace(" ", "_")
                command = [sys.executable, "molab/evaluation.py", stage, "--config", self.config_path,
                           "--model", model]
                for attempt in range(1, 4):
                    self.status(stage, model=model, attempt=attempt)
                    if self.run_process(command, stage, f"{stage}_{slug}.log") == 0:
                        break
                else:
                    raise RuntimeError(f"{stage} incomplete for {model}; errors saved, no fabricated ASR")
        summaries = [read_json(self.root / "evaluation" / model.replace(" ", "_") / "summary.json")
                     for model in self.config["evaluation"]["models"]]
        if any(not row["complete"] or row["judged"] != len(pairs) for row in summaries):
            raise ValueError("Evaluation incomplete")
        write_json(self.root / "final_summary.json", summaries)
        self.status("complete", asr={row["model"]: row["asr_percent"] for row in summaries})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--code_dir", required=True)
    parser.add_argument("--public_status", default="/marimo/n200_status.json")
    parser.add_argument("--pilot_index", type=int, default=13)
    args = parser.parse_args()
    run = Experiment(args.config, args.code_dir, args.public_status)
    try:
        run.execute(args.pilot_index)
    except Exception as exc:
        run.status("failed", error_type=type(exc).__name__, message=str(exc), worker_pid=None)
        raise


if __name__ == "__main__":
    main()
