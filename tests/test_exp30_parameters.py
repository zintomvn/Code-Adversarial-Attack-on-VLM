"""CPU fixtures for the parameter-only ERT adapter. No model weights or API."""
import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'experiments/exp30_ert_tuning_20261213'
sys.path.insert(0,str(HERE))
import pilot_parameters as P


class ParameterTests(unittest.TestCase):
    def test_one_independent_parameter_changes_only(self):
        self.assertEqual(len(P.CONFIGS),11)
        for name, change in P.CONFIGS.items():
            values=P.parameters(name)
            independent={key:value for key,value in values.items() if key!='SCENE_MASS' and value!=P.DEFAULTS[key]}
            self.assertEqual(independent,change)
            self.assertAlmostEqual(values['ENTITY_MASS']+values['SCENE_MASS'],1)

    def fixture(self):
        transport=types.SimpleNamespace(**P.DEFAULTS)
        functions={name:object() for name in ('photo','build_views','adv_rects','target_views','target_rects','photo_gains',
                                             'project_update','local_mix','attack_pair')}
        def prepare(*args):
            return dict(models=[{'tau':transport.HEAT_TAU,'mass':transport.ENTITY_MASS}],
                        tau=transport.HEAT_TAU,mass=transport.ENTITY_MASS)
        def er(models,image,context):
            return dict(tau=context['tau'],mass=context['mass'],rel_cost=transport.REL_COST)
        module=types.SimpleNamespace(**functions,T=transport,prepare_context=prepare,er_values=er,
            fixed_panel=lambda *a:dict(panel_G=-1.5),build_protocol=lambda a,h:dict(n_views=10,
            scales=[.25,.5,1,2,4]*2),ARM_SPECS={P.ARM:{'local':'ert'}})
        return module,functions

    def test_all_augmentation_and_actual_update_functions_remain_identical_objects(self):
        for name in P.CONFIGS:
            module,functions=self.fixture()
            P.configure(module,name,'fixture')
            for key,value in functions.items():
                self.assertIs(getattr(module,key),value)
            protocol=module.build_protocol(None,'sha')
            self.assertEqual(protocol['scales'],[.25,.5,1,2,4]*2)
            self.assertEqual(protocol['independent_change'],P.CONFIGS[name])

    def test_measurement_uses_baseline_structure_and_cost_then_restores_training_values(self):
        for name in P.CONFIGS:
            module,_=self.fixture()
            P.configure(module,name,'fixture')
            context=module.prepare_context([],None,None,None,20,None)
            self.assertEqual(context['tau'],P.parameters(name)['HEAT_TAU'])
            self.assertEqual(context['mass'],P.parameters(name)['ENTITY_MASS'])
            measured=module.er_values([],None,context)
            self.assertEqual(measured,dict(tau=.5,mass=.6,rel_cost=.5))
            for key,value in P.parameters(name).items():
                self.assertEqual(getattr(module.T,key),value)

    def test_measurement_restores_constants_on_exception(self):
        transport=types.SimpleNamespace(**P.parameters('rel_cost_low'))
        with self.assertRaises(RuntimeError):
            with P.transport_parameters(transport,P.DEFAULTS):
                self.assertEqual(transport.REL_COST,.5)
                raise RuntimeError('fixture')
        self.assertEqual(transport.REL_COST,.25)

    def test_baseline_constants_are_exact(self):
        source=(ROOT/'src/exp/exp28_head2head/transport.py').read_text()
        tree=ast.parse(source)
        for key,value in P.DEFAULTS.items():
            assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and
                            any(isinstance(t,ast.Name) and t.id==key for t in n.targets))
            self.assertEqual(ast.literal_eval(assignment.value),value)
        module,_=self.fixture()
        P.configure(module,'baseline','fixture')
        self.assertEqual(module.fixed_panel([1,2,3],None,20,None)['panel_D'],.5)

    def test_parameter_scheduler_and_summary_are_separate_from_spatial_grid(self):
        scheduler=(HERE/'scheduler_parameters.py').read_text()
        runner=(HERE/'run_parameters.py').read_text()
        summary=(HERE/'summarize_parameters.py').read_text()
        self.assertIn('from pilot_parameters import CONFIGS, PAIRS, ARM',scheduler)
        self.assertIn("code/pilot_parameters.py",scheduler)
        self.assertNotIn('view_offsets',scheduler)
        self.assertIn('from pilot_parameters import CONFIGS',runner)
        self.assertIn('from pilot_parameters import ARM, CONFIGS, PAIRS',summary)
        self.assertIn("('baseline',)",summary)
        for source in (scheduler,runner,summary):
            ast.parse(source)


if __name__=='__main__':
    unittest.main()
