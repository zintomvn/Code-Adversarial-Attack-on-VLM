"""Read all locally available early-group artifacts. No encoder or experiment execution."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics as stats

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
C=Path('C:/Users/Mario/Documents/ResearchReports')
A=C/'osrt_ablation_20261201'
R3=C/'osrt_exp3_6_20261201/exp3_deep_analysis/raw'
R41=C/'osrt_exp7_exp41_20261202/raw_results'
OUT={
    'checked_utc':datetime.now(timezone.utc).isoformat(),
    'scope':'Saved valid n20 endpoints only: baseline, E1, E2, E3, E4.1. No models, browser, reruns, invalid arms or n2 pilots.',
    'files':{},'missing_or_changed_prior_inputs':[],'coverage':{},'experiments':{},
}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    OUT['files'][str(path)]={'sha256':sha(path),'bytes':path.stat().st_size,'kind':'json'}
    return json.loads(path.read_text(encoding='utf-8-sig'))


def finite_errors(value):
    if isinstance(value,float):return int(not math.isfinite(value))
    if isinstance(value,dict):return sum(finite_errors(x) for x in value.values())
    if isinstance(value,list):return sum(finite_errors(x) for x in value)
    return 0


prior=read(REPO/'reports/per_experiment_diagnostics_20261204/early_input_manifest.json')
for name,digest in prior['inputs'].items():
    path=Path(name)
    if not path.is_file() or sha(path)!=digest:OUT['missing_or_changed_prior_inputs'].append(name)
OUT['prior_input_manifest_verified_files']=len(prior['inputs'])
metrics=read(REPO/'reports/per_experiment_diagnostics_20261204/early_experiment_metrics.json')
conv=read(A/'convergence_analysis/convergence_metrics.json')
e3=read(REPO/'reports/exp3_deep_analysis_20261202/metrics_partial.json')
e3_manifest=read(REPO/'reports/exp3_deep_analysis_20261202/input_manifest.json')
OUT['E3_prior_source_manifest']={'entries':len(e3_manifest['files']),'mismatches':[]}
for record in e3_manifest['files']:
    path=Path(record['path'])
    if not path.is_file() or sha(path)!=record['sha256']:OUT['E3_prior_source_manifest']['mismatches'].append(str(path))
    elif path.is_file():OUT['files'][str(path)]={'sha256':record['sha256'],'bytes':path.stat().st_size,'kind':'prior-pinned artifact'}

# Source scopes intentionally exclude E7, invalid E4/E5/E6, all n2 smoke/pilot folders and analyzer fixtures.
roots=[A/'raw_evaluation_audit/E1',A/'raw_evaluation_audit/E2',R3/'evaluation/E3_OSRT_text_centroid',
       R41/'evaluation/E41_OSRT_crop_multi_resolution',R41/'production/E41_OSRT_crop_multi_resolution']
parse_counts=Counter();event_failures=[];numeric_errors=0;selected_files=set()
for root in roots:
    for path in root.rglob('*'):
        if not path.is_file() or path.suffix not in ('.json','.jsonl','.png','.log'):continue
        selected_files.add(path)
        OUT['files'][str(path)]={'sha256':sha(path),'bytes':path.stat().st_size,'kind':path.suffix.removeprefix('.')}
        if path.suffix=='.json':
            data=json.loads(path.read_text(encoding='utf-8-sig'));numeric_errors+=finite_errors(data);parse_counts['json']+=1
        elif path.suffix=='.jsonl':
            rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
            numeric_errors+=finite_errors(rows);parse_counts['jsonl_files']+=1;parse_counts['jsonl_rows']+=len(rows)
            for i,row in enumerate(rows,1):
                event=str(row.get('event','')).lower()
                if row.get('status') in ('failed','error') or any(x in event for x in ('failed','error','retry')):
                    event_failures.append({'path':str(path),'line':i,'event':event})
OUT['available_sibling_runtime_logs']={}
for root in roots:
    path=root.parent/(root.name+'.log')
    if not path.is_file():continue
    selected_files.add(path)
    content=path.read_text(encoding='utf-8',errors='replace')
    OUT['files'][str(path)]={'sha256':sha(path),'bytes':path.stat().st_size,'kind':'log'}
    OUT['available_sibling_runtime_logs'][str(path)]={
        'lines':len(content.splitlines()),'traceback_count':content.count('Traceback (most recent call last)'),
        'CUDA_OOM_count':content.lower().count('cuda out of memory'),
        'note':'Text warnings are not counted as numeric or attack failures.'}
    parse_counts['sibling_log_files']+=1
OUT['selected_scope_file_counts']=dict(parse_counts)
OUT['selected_scope_unique_paths']=len(selected_files)
hash_groups=defaultdict(list)
for path in sorted(selected_files):hash_groups[OUT['files'][str(path)]['sha256']].append(str(path))
OUT['duplicate_file_content_groups']=[paths for paths in hash_groups.values() if len(paths)>1]
OUT['duplicate_file_content_extra_copies']=sum(len(x)-1 for x in OUT['duplicate_file_content_groups'])
OUT['nonfinite_numeric_values_in_all_selected_json_jsonl']=numeric_errors
OUT['error_or_retry_events_in_all_selected_jsonl']=event_failures

arm_ids={'BASELINE':'LocalOT_historical','E1':'E1_OSRT_no_OT','E2':'E2_OSRT_visual_anchor','E3':'E3_OSRT_text_centroid','E41':'E41_OSRT_crop_multi_resolution'}
for key,arm in arm_ids.items():
    source='E4_1' if key=='E41' else key
    m=metrics[source]
    OUT['coverage'][key]=m['coverage']
    OUT['experiments'][key]={'arm':arm,'pooled':m['pooled'],'per_model':m['per_model'],
        'pair_rows':[{k:v for k,v in p.items() if k not in ('caption_records','gradient_loss_compact','selected_steps')} for p in m['pairs']],
        'per_model_failures':m['failed_model_outcomes'],'matched_E1_reference_keys_and_text':m['matched_E1_reference_count'],
        'largest_caption_regressions_vs_E1':m['caption_regressions_vs_E1']}

for key in ('E1','E2'):
    arm=arm_ids[key];pair_records=[x for x in conv['pair_results'] if x['arm']==arm]
    sources=[x for x in conv['sources'] if '/'+arm+'/' in x['source']]
    compact={name:value for name,value in conv['summaries'].items() if name.startswith(arm+'/')}
    OUT['coverage'][key].update(compact_summary_groups_read=len(compact),compact_pair_records_read=len(pair_records),
        original_trace_pins=sources,original_trace_unique_sha=len({x['sha256'] for x in sources}),
        duplicate_original_trace_sha=len(sources)-len({x['sha256'] for x in sources}),local_analyzer_fixture_rows_counted=0)
    OUT['experiments'][key]['all_compact_summary_groups']=compact
    OUT['experiments'][key]['convergence_compact']={'mean_final_D':stats.mean(x['distance_final'] for x in pair_records),
        'mean_late50_std':stats.mean(x['late50_std'] for x in pair_records),
        'mean_endpoint_regret':stats.mean(x['endpoint_regret'] for x in pair_records),
        'mean_gain_after100':stats.mean(x['gain_step100_to300'] for x in pair_records)}
    assert len(pair_records)==len(sources)==20

baseline_scores={}
for label,folder in [('E1',A/'raw_evaluation_audit/E1'),('E2',A/'raw_evaluation_audit/E2')]:
    baseline_scores[label]={}
    for model in ('gpt5','internvl','qwen3_vl'):
        for row in json.loads((folder/model/'rows.json').read_text(encoding='utf-8')):
            if row['config_id']=='LocalOT_historical':baseline_scores[label][(model,row['pair_id'])]=row['score']
OUT['E2_baseline_cache_difference']={'changed_scores':[{'model':k[0],'pair_id':k[1],'E1_fixed_baseline':v,'E2_local_baseline':baseline_scores['E2'][k]} for k,v in baseline_scores['E1'].items() if baseline_scores['E2'][k]!=v],
    'E1_fixed_baseline_mean':stats.mean(baseline_scores['E1'].values()),'E2_local_baseline_mean':stats.mean(baseline_scores['E2'].values())}

bank_path=next(Path(x['path']) for x in e3_manifest['files'] if x['sha256']=='77cc37c0e043355bdeb4c53d47c6e502e7745e7aef6c34697e2102bbc50ed2fa')
bank=read(bank_path)
target0=bank['rows']['images/target/0000.png']['captions']
OUT['E3_partial_audit']={'selected_means':e3['selected_means'],'pair_endpoint_records':e3['pairs'],
    'exact_endpoint_snapshots':[dict(pair_id=0,step=300,**e3['endpoint_pair0_step300']),*e3['active_snapshots']],
    'bank_model':bank['model'],'bank_revision':bank['revision'],'pair0_target_bank_captions':[x['text'] for x in target0],
    'pair0_toothbrush_mentions':sum('toothbrush' in x['text'].lower() for x in target0),
    'confound':'T uses the full adversarial image and a five-caption bank; G/O use photo/crop branches and a singleton bank. Pair0 singleton also mentions toothbrush; disagreement is not unique to T.',
    'temporal_alignment':'Losses and text cosine are pre-update; D is post-update. No same-state geometry reconstruction from those scalars.'}
OUT['source_code_pins']={}
for name in ('src/exp/exp1_osrt_no_ot/attack.py','src/exp/exp2_osrt_visual_anchor/attack.py','src/exp/exp3_6_osrt/attack.py','src/exp/exp3_6_osrt/README.md','src/exp/exp7_exp41_osrt/attack.py'):
    path=REPO/name
    OUT['source_code_pins'][name]=sha(path)

all_rows=[];fingerprints=set();keys=set();duplicates=[];perpair=[]
for path in sorted((R41/'production/E41_OSRT_crop_multi_resolution').glob('*/*/trajectory.jsonl')):
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    assert len(rows)==300 and [r['step'] for r in rows]==list(range(1,301))
    for r in rows:
        k=(r['arm'],r['pair_id'],r['step'])
        if k in keys:duplicates.append(k)
        keys.add(k);fingerprints.add(r['fingerprint']);all_rows.append(r)
        assert r['arm']==arm_ids['E41'] and r['pair_id']==int(path.parent.name)
    ds=[x['fixed_distance_after'] for x in rows]
    perpair.append({'pair_id':rows[0]['pair_id'],'D1':ds[0],'D300':ds[-1],
        'minimum_D':min(ds),'best_step':ds.index(min(ds))+1,'endpoint_regret':ds[-1]-min(ds),
        'late50_D_std':stats.pstdev(ds[-50:]),'late50_D_increase_fraction':stats.mean(b>a for a,b in zip(ds[-50:],ds[-49:])),
        'final_bound':rows[-1]['delta_bound_fraction'],'final_G':rows[-1]['raw_losses']['G'],'final_O':rows[-1]['raw_losses']['O']})
assert len(all_rows)==6000 and len(perpair)==20
OUT['coverage']['E41'].update(unique_run_step_keys=len(keys),duplicate_run_step_keys=duplicates,
    distinct_fingerprints=sorted(fingerprints),unique_source_file_sha=len({OUT['files'][str(p)]['sha256'] for p in (R41/'production/E41_OSRT_crop_multi_resolution').glob('*/*/trajectory.jsonl')}))
value=lambda fn,rows=all_rows:stats.mean(fn(r) for r in rows)
OUT['E41_raw_diagnostics']={'all_6000_rows_finite':finite_errors(all_rows)==0,'perpair':perpair,
    'all_steps':{'G_mean':value(lambda r:r['raw_losses']['G']),'O_mean':value(lambda r:r['raw_losses']['O']),
        'gradient_G_O_cosine_mean':value(lambda r:r['gradient_G_O_cosine']),
        'negative_G_O_cosine_fraction':value(lambda r:r['gradient_G_O_cosine']<0),
        'actual_changed_pixel_channel_fraction':value(lambda r:r['coordinate_diagnostics']['actual_changed_fraction']),
        'blocked_outward_pixel_channel_fraction':value(lambda r:r['coordinate_diagnostics']['outward_blocked_fraction']),
        'leave_out_G_update_changed_fraction':value(lambda r:r['coordinate_diagnostics']['leave_one_out']['G']['actual_update_changed_fraction']),
        'leave_out_O_update_changed_fraction':value(lambda r:r['coordinate_diagnostics']['leave_one_out']['O']['actual_update_changed_fraction'])},
    'view_mapping_counts':dict(Counter(str((v['photo_index'],v['scale'],v['resolution'])) for r in all_rows for v in r['views'])),
    'actual_step_dot_available':False,'temporal_gradient_vectors_available':False,
    'confound':'Five fixed scale-resolution pairs couple photometric strength and blur. Only ADV is down/up sampled; target remains historical crop.'}

eval_row_inventory=[]
for folder in roots[:4]:
    for model in ('gpt5','internvl','qwen3_vl'):
        rows=json.loads((folder/model/'rows.json').read_text(encoding='utf-8'))
        ids=[(r['config_id'],r['pair_id'],r['model']) for r in rows]
        assert len(ids)==len(set(ids))==40
        eval_row_inventory.append({'folder':str(folder),'model':model,'rows_in_model_cache':len(rows),'duplicate_logical_rows_within_cache':0})
OUT['evaluation_record_inventory']={'selected_model_cache_files':len(eval_row_inventory),
    'cache_row_occurrences_in_model_files':sum(x['rows_in_model_cache'] for x in eval_row_inventory),
    'independent_outcomes_for_five_included_configs':300,
    'counting_rule':'Each config/pair/model counted once. Repeated historical baseline rows and aggregate rows.json are not extra observations.',
    'files':eval_row_inventory}
OUT['input_hash_verification_passed']=not OUT['missing_or_changed_prior_inputs'] and not OUT['E3_prior_source_manifest']['mismatches']
OUT['file_totals']={'unique_paths_sha_recorded':len(OUT['files']),'unique_content_sha':len({x['sha256'] for x in OUT['files'].values()})}
HERE.mkdir(exist_ok=True)
(HERE/'group_early.json').write_text(json.dumps(OUT,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print(json.dumps({k:OUT[k] for k in ('input_hash_verification_passed','prior_input_manifest_verified_files','selected_scope_unique_paths','selected_scope_file_counts','duplicate_file_content_extra_copies','nonfinite_numeric_values_in_all_selected_json_jsonl','file_totals','E2_baseline_cache_difference')},indent=2))
