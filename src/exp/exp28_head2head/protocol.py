"""Exp28 head-to-head protocol (v2, 100 pairs): frozen constants and the exact command lines of the attacked methods.

Research objective (IMPLEMENTATION_SPEC.md section 0 and DESIGN_vi.md sections 0-1): on FOA pairs 0..99, test whether ERT (the
Exp27 arm E27C_10V_ERT) makes each VLM's caption of the adversarial image closer to that same VLM's caption of the clean
target than MPCAttack and PRAF do, when the three methods use the same 224x224 PNG pairs at epsilon 16/255, the same
captioning protocol and the same judge (gpt-4o-mini). The MPCAttack images are the 100 saved MPC200 outputs: they are
verified and bundled, never attacked again. Surrogates optimise; held-out encoders and the VLM captions measure.

Contract: reports/exp28_head2head_20261212/IMPLEMENTATION_SPEC.md (binding). Nothing here loads a model.
"""
from pathlib import Path

SCHEMA = 'exp28-head2head-v2'
PAIRS = tuple(range(0, 100))
LANES = {'a': tuple(range(0, 100, 3)), 'b': tuple(range(1, 100, 3)), 'c': tuple(range(2, 100, 3))}
CHUNK_PAIRS = 9
ATTACK_METHODS = ('ERT', 'PRAF')          # attacked inside MoLab by the lanes
BUNDLED_METHODS = ('MPC',)                # 100 saved images, verified and bundled; no attack run
METHODS = ('ERT', 'MPC', 'PRAF')          # every method that is captioned and judged
METHOD_DIRS = {'ERT': 'E27C_10V_ERT', 'MPC': 'MPC', 'PRAF': 'PRAF'}     # run/<dir>/<pair>/adv.png
ERT_ARM = 'E27C_10V_ERT'
EPSILON = 16
FINAL_STEPS = 300
SMOKE_PAIR = 20
SMOKE_STEPS = 3
MPC_BUNDLE_DIR = 'mpc_adv'                # inputs/mpc_adv/NNNN.png and inputs/mpc_adv/mpc_manifest.json
MPC_MANIFEST = 'mpc_manifest.json'
EXP27_MODELS = ('qwen3_vl', 'internvl')   # the two VLMs of the Exp27 judge rows (reproducibility reference)
CAPTION_MODELS = ('qwen3_vl', 'internvl', 'gemma4_e4b', 'gpt54')
CAPTIONS_PER_MODEL = len(PAIRS) + len(PAIRS) * len(METHODS)          # 100 clean targets + 300 adversarial = 400
RUN_TOTAL = len(ATTACK_METHODS) * len(PAIRS)                          # 200 attack runs (100 per attacked method)
JUDGE_TOTAL = len(CAPTION_MODELS) * len(METHODS) * len(PAIRS)         # 1200
ADV_TOTAL_PER_METHOD = len(PAIRS)
SUBSET_0_19 = tuple(range(0, 20))
SUBSET_20_59 = tuple(range(20, 60))
SUBSET_60_99 = tuple(range(60, 100))
THRESHOLDS = (0.5, 0.7)

# Entity-explicitness exceptions of the frozen graphs (build_bundle.validate_graphs). Exact entity strings, one pair only.
# Pair 11 is the Exp26 graph, kept byte-identical (user decision: graphs stay as before; GRAPH_REVIEW.csv marks all 100 rows y).
# The bank caption is "A train is traveling down a track in a mountainous area." The literal rule that Exp27 applies would
# reject two entities the caption does not state word for word: "a railway track" ("railway" is not stated) and "mountains"
# ("mountainous area" is stated). No other pair, and no other entity string, is exempt.
GRAPH_EXPLICITNESS_EXCEPTIONS = {
    11: {
        'a railway track': 'caption states "a track"; "railway" is not stated (Exp26 graph kept, reviewed)',
        'mountains': 'caption states "a mountainous area"; "mountains" is not stated word for word (Exp26 graph kept, reviewed)',
    },
}

# Surrogate revisions: the full commit hashes that the earlier MPC200 run loaded (src/MPCAttack experiment record,
# experiments/mpc_negative_n200_20261104/source.zip: model_revisions.json) and that Exp27 loaded for the CLIP trio.
# They are pinned in the compat copies and prefetched inside MoLab; the prefetch refuses a repo whose pinned snapshot is absent.
SURROGATE_PINS = {
    'openai/clip-vit-base-patch16': '57c216476eefef5ab752ec549e440a49ae4ae5f3',
    'openai/clip-vit-base-patch32': '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268',
    'laion/CLIP-ViT-G-14-laion2B-s12B-b42K': '4b0305adc6802b2632e11cbe6606a9bdd43d35c9',
    'OpenGVLab/InternVL3-1B-hf': '014c0583a0d4bedf29fbe2dbff4f865eb998e171',
    'facebook/dinov2-base': 'f9e44c814b77203eaa57a6bdbbd535f21ede1415',
}
# The PRAF file spells the same LAION G/14 repository in lower case; it is pinned to the same commit.
SURROGATE_ALIASES = {'laion/CLIP-ViT-g-14-laion2B-s12B-b42K': 'laion/CLIP-ViT-G-14-laion2B-s12B-b42K'}
SURROGATE_IGNORE = ('*.msgpack', '*.h5', '*.ot', '*.onnx', '*.gguf')

HELDOUT_MODELS = (
    dict(name='siglip2_b16', repo='google/siglip2-base-patch16-224', revision=None, prefix='75de2d55', main=True),
    dict(name='siglip_so400m', repo='google/siglip-so400m-patch14-384',
         revision='9fdffc58afc957d1a03a25b10dba0329ab15c2a3', prefix='9fdffc58', main=True),
    dict(name='clip_l336', repo='openai/clip-vit-large-patch14-336',
         revision='ce19dc912ca5cd21c8a653c79e251e808ccabcd1', prefix='ce19dc91', main=True),
)
MAIN_HELDOUT = tuple(m['name'] for m in HELDOUT_MODELS if m['main'])     # M = mean over siglip2 + so400m + clip-l336
REPORTED_HELDOUT = tuple(m['name'] for m in HELDOUT_MODELS)             # each encoder is also reported on its own

# Frozen lexical diagnostics (DESIGN section 2; ANALYSIS_NEXT P5 and P6). Changing these lists changes the metric.
TEXTURE_WORDS = frozenset((
    'pattern', 'patterns', 'patterned', 'mosaic', 'ornate', 'texture', 'textured', 'floral', 'paisley', 'checkered',
    'checkerboard', 'polka', 'swirl', 'swirls', 'striped', 'stripes', 'tiled', 'intricate', 'ornamental', 'decorative'))
COLOUR_WORDS = frozenset((
    'red', 'orange', 'yellow', 'green', 'blue', 'purple', 'violet', 'pink', 'brown', 'black', 'white', 'gray', 'grey',
    'silver', 'gold', 'golden', 'beige', 'tan', 'maroon', 'navy', 'turquoise', 'teal'))
NUMBER_WORDS = frozenset((
    'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'several',
    'many', 'single', 'pair', 'couple', 'dozen', 'group', 'herd', 'flock', 'bunch'))


def bundle_pairs_check(pairs):
    """Refuse any pair outside 0..99 or a duplicate: one place for the cohort rule."""
    values = list(pairs)
    if len(values) != len(set(values)) or not set(values) <= set(PAIRS):
        raise ValueError('Pairs must be unique FOA IDs in 0..99')
    return values


def lane_chunks(lane):
    """The lane's pairs in chunks of CHUNK_PAIRS (the interleaved work order of one lane)."""
    pairs = LANES[lane]
    return [pairs[i:i + CHUNK_PAIRS] for i in range(0, len(pairs), CHUNK_PAIRS)]


# ---------------------------------------------------------------- command lines (attacked methods only)

PRAF_SCRIPT = '1_PRAF-Attack.py'


def praf_official_args(source_root, target_root, output_root, hydra_dir, steps=FINAL_STEPS):
    """Hydra overrides for config ensemble_5models (the script's own config name). epsilon 16 and steps as the spec says;
    everything else is the yaml default. hydra.run.dir and hydra.output_subdir only keep Hydra's own files out of the
    run folder; they do not change the attack."""
    return ['optim.epsilon=16', f'optim.steps={steps}',
            f'data.cle_data_path={source_root}', f'data.tgt_data_path={target_root}',
            f'data.output={output_root}', f'hydra.run.dir={hydra_dir}', 'hydra.output_subdir=null']


def launcher_command(python, method, official_args, bundle_code):
    """The full command: baseline_launch.py puts the compat copies first on sys.path, then runs the official script."""
    launcher = Path(bundle_code) / 'baseline_launch.py'
    return [str(python), '-u', str(launcher), '--method', method, '--', *official_args]


def ert_command(python, input_dir, output_dir, pairs, steps, lane, bundle_code):
    """attack.py arm E27C_10V_ERT through ert_launch.py (same module, pair range widened, diagnostics every 100 steps)."""
    launcher = Path(bundle_code) / 'ert_launch.py'
    return [str(python), '-u', str(launcher), '--input-dir', str(input_dir), '--output-dir', str(output_dir),
            '--pairs', *[str(p) for p in pairs], '--arms', ERT_ARM, '--steps', str(steps), '--lane', lane,
            '--device', 'cuda:0']
