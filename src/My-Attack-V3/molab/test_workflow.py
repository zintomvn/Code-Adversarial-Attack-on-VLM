"""Offline checks: no model downloads, GPU calls, or API requests."""
import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from workflow import attack_command, child_env, completed_pairs, digest, freeze_config, sha, write_json, validate_code_dir
from evaluation import configure_api_credentials, export_table, judge


def notebook_config():
    tree = ast.parse(Path(__file__).with_name("my_attack_v3_molab.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("Missing parameter cell")


class WorkflowTests(unittest.TestCase):
    def test_new_molab_secret_is_read_after_process_has_started(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {}, clear=True):
            code = Path(root) / "project"
            code.mkdir()
            config = notebook_config()
            config["credential_code_dir"] = str(code)
            configure_api_credentials(config)
            self.assertNotIn("OPENAI_API_KEY", os.environ)
            (Path(root) / ".env").write_text('OPENAI_API_KEY="synthetic-secret-from-ui"\n')
            configure_api_credentials(config)
            self.assertEqual(os.environ["OPENAI_API_KEY"], "synthetic-secret-from-ui")

    def test_project_credential_remains_in_environment_only(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {}, clear=True):
            write_json(Path(root) / "api_keys.json", {"gpt-4o-mini": "synthetic-test-key"})
            config = notebook_config()
            configure_api_credentials(config, root)
            self.assertEqual(os.environ["OPENAI_API_KEY"], "synthetic-test-key")
            self.assertNotIn("synthetic-test-key", json.dumps(config))
            os.environ["OPENAI_API_KEY"] = "preferred-env-key"
            configure_api_credentials(config, root)
            self.assertEqual(os.environ["OPENAI_API_KEY"], "preferred-env-key")

    def test_explicit_subset_uses_original_attack_identity(self):
        with tempfile.TemporaryDirectory() as root:
            config = notebook_config()
            args = config["attack"]
            args.update(output=root, cle_data_path="source", tgt_data_path="target")
            source = Path(root) / "source" / "0.png"
            target = Path(root) / "target" / "0.jpg"
            adv = Path(root) / "adv.png"
            for path in (source, target, adv):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic")
            directory = Path(root) / "checkpoints" / "0"
            write_json(directory / "config.json", dict(args=args, source=str(source), target=str(target),
                       source_sha256=sha(source), target_sha256=sha(target)))
            write_json(directory / "attack_complete.json", dict(adversarial_path=str(adv), image_sha256=sha(adv)))
            scope_path = Path(root) / "evaluation_scope.json"
            scope = dict(num_samples=1, sample_ids=["0"], attack_args_sha256=digest(args))
            write_json(scope_path, scope)
            fake = SimpleNamespace(ImageFolder=lambda path: SimpleNamespace(samples=[(str(source if path == "source" else target), 0)]))
            with patch.dict("sys.modules", {"torchvision.datasets": fake}):
                self.assertEqual(len(completed_pairs(config)), 1)
                self.assertEqual(args["num_samples"], 200)
                scope["sample_ids"] = ["different"]
                write_json(scope_path, scope)
                with self.assertRaisesRegex(ValueError, "scope IDs"):
                    completed_pairs(config)

    def test_child_can_import_sibling_with_molab_safe_path_enabled(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "config_schema.py").write_text("VALUE = 42\n")
            Path(root, "entry.py").write_text("import config_schema; print(config_schema.VALUE)\n")
            with patch.dict(os.environ, {"PYTHONSAFEPATH": "1", "PYTHONPATH": "/kernel/site-packages"}):
                env = child_env()
            self.assertNotIn("PYTHONSAFEPATH", env)
            self.assertNotIn("PYTHONPATH", env)
            result = subprocess.run([sys.executable, str(Path(root, "entry.py"))], env=env,
                                    capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.strip(), "42")

    def test_missing_upload_reports_project_module(self):
        validate_code_dir(Path(__file__).parents[1])
        with tempfile.TemporaryDirectory() as root:
            Path(root, "generate_adversarial_examples_MPCAttack.py").touch()
            with self.assertRaisesRegex(FileNotFoundError, "config_schema.py"):
                validate_code_dir(root)

    def test_cli_matches_unchanged_parser(self):
        config = notebook_config()
        command = attack_command("python", config)
        tree = ast.parse(Path(__file__).parents[1].joinpath("generate_adversarial_examples_MPCAttack.py").read_text(encoding="utf-8"))
        flags = {node.args[0].value for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "add_argument" and node.args and isinstance(node.args[0], ast.Constant)}
        self.assertTrue({"--" + k for k in config["attack"]}.issubset(flags))
        self.assertEqual(command[command.index("--num_samples") + 1], "200")
        self.assertEqual(config["attack"]["caption_attempts"], 80)
        self.assertEqual(len(config["evaluation"]["models"]), 4)

    def test_config_cannot_reuse_changed_experiment(self):
        with tempfile.TemporaryDirectory() as root:
            config = notebook_config()
            config["attack"]["output"] = root
            freeze_config(config)
            freeze_config(config)
            config["attack"]["seed"] += 1
            with self.assertRaisesRegex(ValueError, "Configuration changed"):
                freeze_config(config)

    def test_completion_and_image_hash_required(self):
        with tempfile.TemporaryDirectory() as root:
            config = notebook_config()
            args = config["attack"]
            args.update(num_samples=1, output=root, cle_data_path="source", tgt_data_path="target")
            source = Path(root) / "source.png"
            target = Path(root) / "target.png"
            adv = Path(root) / "adv.png"
            for path in (source, target, adv):
                path.write_bytes(b"synthetic image")
            source = source.with_name("same.png")
            source.write_bytes(b"source")
            target = Path(root) / "targets" / "same.png"
            target.parent.mkdir()
            target.write_bytes(b"target")
            fake = SimpleNamespace(ImageFolder=lambda path: SimpleNamespace(samples=[(str(source if path == "source" else target), 0)]))
            with patch.dict("sys.modules", {"torchvision.datasets": fake}):
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    completed_pairs(config)
                directory = Path(root) / "checkpoints" / "same"
                write_json(directory / "config.json", dict(args=args, source=str(source), target=str(target),
                           source_sha256=sha(source), target_sha256=sha(target)))
                write_json(directory / "attack_complete.json", dict(adversarial_path=str(adv), image_sha256=sha(adv)))
                self.assertEqual(len(completed_pairs(config)), 1)
                adv.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    completed_pairs(config)

    def test_failed_judge_never_counts_as_failed_attack(self):
        with tempfile.TemporaryDirectory() as root:
            config = notebook_config()
            config["attack"]["output"] = root
            model = "LLaVA ASR"
            directory = Path(root) / "evaluation" / "LLaVA_ASR"
            write_json(directory / "captions.json", {key: dict(status="ok", caption=key) for key in ("s", "t", "a")})
            protocol = SimpleNamespace(KaggleRuntime=SimpleNamespace(secret=lambda _: "fake"),
                                       GPTScorer=lambda *a, **k: SimpleNamespace(compute_similarity=lambda *a: (_ for _ in ()).throw(RuntimeError("offline"))),
                                       safe_error=lambda e: {"error_type": type(e).__name__})
            with patch("evaluation.model_jobs", return_value=({}, {}, [dict(id="1", source="s", target="t", adversarial="a")])):
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    judge(config, [{}], model, protocol, directory)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertIsNone(summary["asr_percent"])
            self.assertEqual(summary["pending"], 1)
            self.assertEqual(export_table(config)[model], "PENDING")

    def test_success_threshold_and_score_cache(self):
        with tempfile.TemporaryDirectory() as root:
            config = notebook_config()
            config["attack"]["output"] = root
            model = "LLaVA ASR"
            directory = Path(root) / "evaluation" / "LLaVA_ASR"
            write_json(directory / "captions.json", {key: dict(status="ok", caption=key) for key in ("s", "t", "a")})
            calls = []
            def score(*texts):
                calls.append(texts)
                return 0.3
            protocol = SimpleNamespace(KaggleRuntime=SimpleNamespace(secret=lambda _: "fake"),
                GPTScorer=lambda *a, **k: SimpleNamespace(compute_similarity=score, last_response={}))
            with patch("evaluation.model_jobs", side_effect=lambda *a: ({}, {}, [dict(id="1", source="s", target="t", adversarial="a")])):
                judge(config, [{}], model, protocol, directory)
                judge(config, [{}], model, protocol, directory)
            self.assertEqual(len(calls), 1)
            summary = json.loads((directory / "summary.json").read_text())
            self.assertEqual(summary["asr_percent"], 100)
            self.assertEqual(export_table(config)[model], 100)


if __name__ == "__main__":
    unittest.main()
