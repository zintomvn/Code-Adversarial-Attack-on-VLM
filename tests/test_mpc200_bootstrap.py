"""Worker imports remain valid under MoLab's inherited safe-path Python mode."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('mpc200_worker_pipeline',ROOT/'src/exp/mpc200_comparison/attack_pipeline.py')
PIPELINE=importlib.util.module_from_spec(spec);spec.loader.exec_module(PIPELINE)
spec=importlib.util.spec_from_file_location('mpc200_dependency_inventory',ROOT/'src/exp/mpc200_comparison/stage_sources.py')
STAGE=importlib.util.module_from_spec(spec);spec.loader.exec_module(STAGE)


class BootstrapContracts(unittest.TestCase):
    def test_worker_imports_own_group_core_when_safe_path_excludes_script_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);script=root/'isolated_group/worker.py';script.parent.mkdir()
            (script.parent/'core.py').write_text('VALUE = 42\n')
            script.write_text('import core\nassert core.VALUE == 42\n')
            with patch.dict(os.environ,{'PYTHONSAFEPATH':'1'}):
                result=PIPELINE.run_job(root,'safe_path_fixture',[sys.executable,'-u',str(script)])
            self.assertEqual(result['status'],'complete')

    def test_all_historical_attack_local_dependencies_are_in_inventory(self):
        inventory=STAGE.verify_local_dependencies(ROOT/'src/exp')
        self.assertIn('exp1_osrt_no_ot/core.py',inventory)
        self.assertIn('exp15_18_support_optimization/support_ops.py',inventory)
        self.assertIn('exp15_18_support_optimization/models.py',inventory)
        self.assertEqual(len(inventory),13)


if __name__=='__main__':unittest.main()
