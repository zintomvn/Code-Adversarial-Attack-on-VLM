"""CPU-only preparation of a distinct replacement generation, never old-run recovery."""
import copy
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

RUN_ID='mpc200_scope5_recovery_20261206_r2'
METHODS=['mpc','local_ot','exp1','exp16','cg1_a']


def sha(data):return hashlib.sha256(data).hexdigest()


def make_run_manifest(input_sha,archive_sha):
    return dict(run_id=RUN_ID,generation_type='fresh_replacement_after_artifact_loss',
        execution_status='planned_not_executed',
        research_objective='Compare MPC, historical LocalOT, Exp1, Exp16 and H-CG1 A on the same saved MPC200 pairs',
        methods=list(METHODS),pairs=200,steps=300,epsilon_pixel=16,alpha_pixel=1,sampler_seed=2023,stream_seed=0,
        input_zip_sha256=input_sha,reused_mpc_archive_sha256=archive_sha,
        mpc_attack_regenerated=False,independent_bank='new pinned LLaVA realization, 400 source/target records',
        reference='New own-VLM clean-target caption shared across methods',judge='gpt-4o-mini',
        caption_models=['qwen3_vl','internvl','gpt5'],expected_adversarial_judge_scores=3000,
        prior_generation=dict(run_id='n200_compare_20261206',raw_artifacts='unrecoverable unless actual archive is found',
                              cg1_spent_seconds='UNKNOWN',historical_summary_merged_into_scoring=False),
        new_cg1_budget=dict(max_attempts=200,cap_seconds_per_attempt_including_startup=300,total_cap_seconds=60000,
                            scope='This explicitly new generation only; not a reset of old reservations'),
        scheduling=dict(workers=1,old_operational_observation_only=True,
                        old_exp1_endpoint_seconds=219.290,old_exp16_endpoint_seconds=221.810,
                        old_two_endpoints_sequential_seconds=441.096,old_parallel_seconds=448.734,
                        repeat_timing_experiment=False),
        session_policy=dict(compute_hours=10.5,handoff_hours=11.0,provider_limit_hours=12,
                            cg1_flush_margin_seconds=120,automatic_new_pod=False),
        gates=['verified independent-storage restore','fresh source declaration and review',
               'fresh six-arm GPU smoke and independent review'])


def prepare_cohort(source,destination):
    source=Path(source);destination=Path(destination);target=destination/'cohort'
    original=json.loads((source/'manifest.json').read_text())
    if len(original['rows'])!=200 or [r['pair_id'] for r in original['rows']]!=list(range(200)):
        raise ValueError('Replacement must reuse the exact saved MPC200 ordering')
    marker=destination/'RUN_MANIFEST.json'
    if marker.exists():
        previous=json.loads(marker.read_text())
        if previous.get('run_id')!=RUN_ID:raise ValueError('Refusing to overwrite another run identity')
        if sha((target/'inputs.zip').read_bytes())!=previous['input_zip_sha256']:
            raise ValueError('Prepared replacement cohort changed')
        current=json.loads((target/'manifest.json').read_text())
        with ZipFile(target/'inputs.zip') as archive:
            embedded=json.loads(archive.read('manifest.json'))
        external=copy.deepcopy(current);external.pop('input_zip_sha256',None)
        if external!=embedded:raise ValueError('External cohort manifest differs from the pinned input ZIP')
        if [r['pair_id'] for r in current['rows']]!=list(range(200)):
            raise ValueError('Replacement cohort ordering changed')
        for row,prior in zip(current['rows'],original['rows']):
            if row['images']!=prior['images'] or row['mpc']['sha256']!=prior['mpc']['sha256']:
                raise ValueError('Replacement cohort no longer maps to the original saved MPC bytes')
        if current.get('generation_id')!=RUN_ID or previous!=make_run_manifest(current['input_zip_sha256'],original['source_archive_sha256']):
            raise ValueError('Replacement generation manifest identity changed')
        for row in current['rows']:
            for role in ('source','target'):
                item=row['images'][role];member=Path(item['member'])
                if member.is_absolute() or '..' in member.parts or '\\' in item['member']:
                    raise ValueError('Unsafe cohort image member')
                if sha((target/member).read_bytes())!=item['sha256']:
                    raise ValueError('Prepared replacement clean image changed')
            if sha((target/'mpc'/f'{row["pair_id"]:04d}.png').read_bytes())!=row['mpc']['sha256']:
                raise ValueError('Prepared replacement MPC bytes changed')
        return previous
    if target.exists() and any(target.iterdir()):raise ValueError('New generation requires an empty cohort destination')
    target.mkdir(parents=True,exist_ok=True)
    manifest=copy.deepcopy(original);manifest.pop('input_zip_sha256',None)
    manifest.update(generation_id=RUN_ID,previous_inputs_zip_sha256=original['input_zip_sha256'])
    payloads=[]
    for row in manifest['rows']:
        for role in ('source','target'):
            item=row['images'][role];member=Path(item['member'])
            if member.is_absolute() or '..' in member.parts or '\\' in item['member']:
                raise ValueError('Unsafe cohort image member')
            raw=(source/member).read_bytes()
            if sha(raw)!=item['sha256']:raise ValueError('Saved clean image changed before replacement preparation')
            path=target/item['member'];path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
            payloads.append((item['member'],raw))
        raw=(source/'mpc'/f'{row["pair_id"]:04d}.png').read_bytes()
        if sha(raw)!=row['mpc']['sha256']:raise ValueError('Saved MPC adversarial bytes changed')
        relative=f'mpc/{row["pair_id"]:04d}.png';path=target/relative
        path.parent.mkdir(exist_ok=True);path.write_bytes(raw);row['mpc']['path']=relative
    payloads.append(('manifest.json',json.dumps(manifest,sort_keys=True,indent=2).encode()))
    with ZipFile(target/'inputs.zip','w') as archive:
        for name,raw in payloads:
            info=ZipInfo(name,date_time=(2026,12,6,0,0,0));info.compress_type=ZIP_DEFLATED
            archive.writestr(info,raw)
    manifest['input_zip_sha256']=sha((target/'inputs.zip').read_bytes())
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2))
    result=make_run_manifest(manifest['input_zip_sha256'],manifest['source_archive_sha256'])
    marker.write_text(json.dumps(result,indent=2))
    return result
