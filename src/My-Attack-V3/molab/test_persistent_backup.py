"""Exercise checkpoint restoration in a new process, without GPU/model downloads."""
import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from persistent_backup import PersistentBackup
from workflow import child_env, read_json, write_json


def restore_in_new_process(root, cache):
    restored = PersistentBackup(root, cache, "cold-process-test").restore()
    assert restored == ["0"]
    marker = read_json(root / "checkpoints/0/attack_complete.json")
    image = Path(marker["adversarial_path"])
    assert hashlib.sha256(image.read_bytes()).hexdigest() == marker["image_sha256"]
    assert (root / "code/example.py").read_text() == "x=1\n"
    print("COLD_PROCESS_RESTORE_OK")


class PersistentBackupTests(unittest.TestCase):
    def test_completed_sample_survives_directory_loss_and_process_exit(self):
        from PIL import Image
        with tempfile.TemporaryDirectory(prefix="n200_backup_test_") as temporary:
            base = Path(temporary)
            root, cache = base / "run", base / "cache"
            for folder in ("source/nips17", "target/1", "run/img/nips17", "run/code"):
                (base / folder).mkdir(parents=True, exist_ok=True)
            for folder in ("source/nips17", "target/1", "run/img/nips17"):
                Image.new("RGB", (8, 8), (10, 20, 30)).save(base / folder / "0.png")
            config = {"attack": dict(cle_data_path=str(base / "source"),
                      tgt_data_path=str(base / "target"), output=str(root), start_index=0, num_samples=1)}
            write_json(root / "molab_config.json", config)
            (root / "code/example.py").write_text("x=1\n")
            image = root / "img/nips17/0.png"
            write_json(root / "checkpoints/0/config.json", {"args": config["attack"]})
            write_json(root / "checkpoints/0/attack_complete.json", dict(
                adversarial_path=str(image), image_sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
            vault = PersistentBackup(root, cache, "cold-process-test")
            self.assertEqual(vault.sync(), 1)
            self.assertEqual(root.parent, base)
            shutil.rmtree(root)
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--restore",
                str(root), str(cache)], env=child_env(), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("COLD_PROCESS_RESTORE_OK", result.stdout)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--restore":
        restore_in_new_process(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        unittest.main()
