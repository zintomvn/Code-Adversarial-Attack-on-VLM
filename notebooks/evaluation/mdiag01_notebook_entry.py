def mdiag_receive_reviewed_files(files):
    from pathlib import Path
    from zipfile import ZipFile
    import hashlib,json,time,subprocess,sys,os
    root=Path('/marimo/mdiag01_endpoint_20261205');root.mkdir(exist_ok=True)
    pins={'mdiag01_code.zip':'82e5d10da50e37e954e3959c8f1242e971624c090a96c966ef752247bb5dd8a1','mdiag01_e16_inputs.zip':'98056100c60d0630b76ed01041eec78733c4131ca872497b68de934f57c56337'}
    for file in files:
        if file.name not in pins:raise ValueError('Unapproved diagnostic file')
        assert hashlib.sha256(file.contents).hexdigest()==pins[file.name]
        (root/file.name).write_bytes(file.contents)
    if not all((root/name).exists() for name in pins):return
    for name,digest in pins.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    with ZipFile(root/'mdiag01_code.zip') as z:
        assert z.testzip() is None
        manifest=json.loads(z.read('BUNDLE_SHA256.json'))
        dest=root/'code';dest.mkdir(exist_ok=True)
        for name,digest in manifest.items():
            assert (dest/name).resolve().is_relative_to(dest.resolve())
            assert hashlib.sha256(z.read(name)).hexdigest()==digest
        z.extractall(dest)
    with ZipFile(root/'mdiag01_e16_inputs.zip') as z:
        assert z.testzip() is None
        manifest=json.loads(z.read('manifest.json'))
        assert manifest['pairs']==[0,6,10]
        assert all(hashlib.sha256(z.read(n)).hexdigest()==d for n,d in manifest['members_sha256'].items())
    if (root/'results/0000.json').exists():return
    launch=root/'smoke_launch.json'
    if launch.exists():
        old=json.loads(launch.read_bytes())
        try:os.kill(old['pid'],0);return
        except ProcessLookupError:pass
    budget_path=root/'budget.json'
    if not budget_path.exists():budget_path.write_text(json.dumps({'started_unix':time.time(),'deadline_unix':time.time()+1200,'limit_seconds':1200},indent=2))
    assert json.loads(budget_path.read_bytes())['deadline_unix']>time.time()
    script=root/'run_smoke.py';script.write_text("from pathlib import Path\nimport subprocess,sys,os,json,time,signal\nroot=Path('/marimo/mdiag01_endpoint_20261205')\nbudget=json.loads((root/'budget.json').read_bytes());deadline=budget['deadline_unix']\ndef write(stage,**kw):\n value=dict(stage=stage,pid=os.getpid(),checked_unix=time.time(),deadline_unix=deadline,**kw)\n tmp=root/'status.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(root/'status.json')\n print(json.dumps(value),flush=True)\ncommand=[sys.executable,'-u',str(root/'code/diagnose.py'),'--molab','--inputs',str(root/'mdiag01_e16_inputs.zip'),'--input-sha256','98056100c60d0630b76ed01041eec78733c4131ca872497b68de934f57c56337','--output-dir',str(root/'results'),'--pairs','0','--deadline-unix',str(deadline)]\nwith (root/'smoke.log').open('a') as log:\n worker=subprocess.Popen(command,cwd=root/'code',stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'})\n write('gpu_smoke',pair=0,worker_pid=worker.pid)\n try:\n  worker.wait(timeout=max(.1,deadline-time.time()))\n except subprocess.TimeoutExpired:\n  os.killpg(worker.pid,signal.SIGTERM)\n  try:worker.wait(timeout=5)\n  except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()\n  write('budget_exhausted',returncode=worker.returncode);raise SystemExit(1)\n if worker.returncode:write('failed',returncode=worker.returncode);raise SystemExit(worker.returncode)\n result=json.loads((root/'results/0000.json').read_bytes())\n assert result['D_logged_abs_error']<=1e-5 and result['target_formula_max_error']<=1e-5\n write('smoke_complete_wait_review',pair=0,elapsed_seconds=result['elapsed_seconds'],D_parity_error=result['D_logged_abs_error'])\n",encoding='utf-8')
    with (root/'supervisor.log').open('a') as log:
        process=subprocess.Popen([sys.executable,'-u',str(script)],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    launch.write_text(json.dumps({'pid':process.pid,'checked_unix':time.time(),'code_sha256':pins['mdiag01_code.zip'],'inputs_sha256':pins['mdiag01_e16_inputs.zip'],'scope':'cached surrogate smoke pair0 only; production attack/caption/judge calls0'},indent=2))
mdiag_upload=e22_ui.ui.file(multiple=True,kind='area',max_size=10000000,label='MDIAG01 reviewed code and saved E16 input ZIP',on_change=mdiag_receive_reviewed_files)
e22_ui.vstack([mdiag_upload,e22_ui.md('Only diagnostic pair0 starts after exact reviewed hashes pass. Remaining6/10 await numerical smoke review; one shared20-minute cap. Exp22 is complete.'),*[e22_ui.download(p.read_bytes(),filename=p.name,label='Download '+p.name) for p in [__import__('pathlib').Path('/marimo/osrt_exp22_slcg_20261204/exports/exp22_evaluation_complete.zip'),__import__('pathlib').Path('/marimo/osrt_exp22_slcg_20261204/exports/exp22_all_results_complete.zip'),__import__('pathlib').Path('/marimo/recovered_e1_20261205/e1_existing_full_raw_recovered.zip')] if p.is_file()]])
