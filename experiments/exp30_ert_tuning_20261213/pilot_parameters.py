"""Exp30 parameter-only OFAT; all Exp28 photo/crop and update functions stay original."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

from pilot import allow_screen_steps, load_attack

PAIRS = tuple(range(20, 28))
ARM = 'E27C_10V_ERT'
DEFAULTS = dict(RHO_LOCAL=.30, LAMBDA_REL=.50, REL_COST=.50, HEAT_TAU=.50,
                ENTITY_MASS=.60, SCENE_MASS=.40)
CONFIGS = {'baseline': {}}
for prefix, key, low, high in (
        ('rho','RHO_LOCAL',.15,.45), ('lambda','LAMBDA_REL',.25,.75),
        ('rel_cost','REL_COST',.25,.75), ('heat_tau','HEAT_TAU',.25,1.),
        ('entity_mass','ENTITY_MASS',.4,.8)):
    CONFIGS[prefix+'_low'] = {key: low}
    CONFIGS[prefix+'_high'] = {key: high}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parameters(name):
    result = dict(DEFAULTS, **CONFIGS[name])
    if 'ENTITY_MASS' in CONFIGS[name]:
        result['SCENE_MASS'] = 1-result['ENTITY_MASS']
    return result


@contextmanager
def transport_parameters(transport, values):
    old = {key: getattr(transport,key) for key in values}
    try:
        for key,value in values.items():
            setattr(transport,key,value)
        yield
    finally:
        for key,value in old.items():
            setattr(transport,key,value)


def configure(module, name, adapter_sha):
    """Change only declared transport constants; diagnostics use frozen baseline structures."""
    values = parameters(name)
    for key, expected in DEFAULTS.items():
        if getattr(module.T,key) != expected:
            raise ValueError(f'Base constant differs: {key}')
    original_prepare = module.prepare_context
    original_er = module.er_values
    original_panel = module.fixed_panel
    original_protocol = module.build_protocol
    for key,value in values.items():
        setattr(module.T,key,value)
    module.COHORT_PAIRS = PAIRS
    module.ARMS = (ARM,)
    module.ARM_SPECS = {ARM: module.ARM_SPECS[ARM]}
    module.SCHEMA = 'exp30-parameters-ofat-v1'
    module.SAVE_STEPS = ()
    module.DIAG_EVERY = module.PANEL_EVERY = 50

    def prepare(models, source, target, text, pair, graph):
        context = original_prepare(models,source,target,text,pair,graph)
        if values['HEAT_TAU'] == DEFAULTS['HEAT_TAU'] and values['ENTITY_MASS'] == DEFAULTS['ENTITY_MASS']:
            context['_measurement_context'] = dict(context)
        else:
            with transport_parameters(module.T, DEFAULTS):
                context['_measurement_context'] = original_prepare(models,source,target,text,pair,graph)
        return context

    def er(models,image,context):
        with transport_parameters(module.T, DEFAULTS):
            return original_er(models,image,context['_measurement_context'])

    def panel(models,image,pair,context):
        value = original_panel(models,image,pair,context)
        # D=mean(1-cos), panel_G=-sum_model cos averaged over five fixed views.
        value['panel_D'] = 1+value['panel_G']/len(models)
        return value

    def protocol(args,input_sha):
        result = original_protocol(args,input_sha)
        result.update(research_objective=('FOA20-27 parameter-only OFAT of ERT gradient/loss/local feature '
                      'constants. All original Exp28 photo/crops/views/fusion/step/momentum remain unchanged. '
                      'Select only using surrogate fixed-panel D; measure E/R with frozen baseline structure. '
                      'Independent LLaVA bank; downstream clean target reference belongs to each evaluated VLM.'),
                      exp30_config=name, exp30_parameters=values, independent_change=CONFIGS[name],
                      adapter_sha256=adapter_sha, cohort=list(PAIRS), screen_only=True,
                      helper_sha256=sha((Path(__file__).parent/'pilot.py').read_bytes()),
                      measurement_parameters=DEFAULTS,
                      measurement_structure='frozen Exp28 tau=.5, entity=.6 scene=.4, relation cost=.5',
                      selection=dict(primary='fixed_panel.panel_D lower better', heldout_used=False,victims_used=False))
        return result

    module.prepare_context = prepare
    module.er_values = er
    module.fixed_panel = panel
    module.build_protocol = protocol


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-code',type=Path,required=True)
    parser.add_argument('--config',choices=CONFIGS,required=True)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--pairs',nargs='+',type=int,default=list(PAIRS))
    parser.add_argument('--steps',choices=(3,50),type=int,default=3)
    parser.add_argument('--allow-downloads',action='store_true')
    args=parser.parse_args(argv)
    if not args.pairs or len(set(args.pairs))!=len(args.pairs) or not set(args.pairs)<=set(PAIRS):
        raise ValueError('Unique FOA20-27 pairs required')
    module=load_attack(args.base_code)
    allow_screen_steps(module,(args.base_code/'attack.py').read_text(encoding='utf-8'))
    configure(module,args.config,sha(Path(__file__).read_bytes()))
    command=['--input-dir',str(args.input_dir),'--output-dir',str(args.output_root/args.config/f'steps{args.steps}'),
             '--pairs',*map(str,args.pairs),'--arms',ARM,'--steps',str(args.steps)]
    if args.allow_downloads:
        command.append('--allow-downloads')
    return module.main(command)


if __name__=='__main__':
    raise SystemExit(main())
