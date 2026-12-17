"""Create separate immutable parameter-only release; preserve old spatial artifacts."""
import hashlib
import base64
import json
from pathlib import Path
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/exp30_ert_tuning_20261213'


def main():
    original=OUT/'exp30_bundle.zip'
    expected='10cf9a9ae52e6190c1b03408e4c45a9145fb5f8dfb49b216432022176998e8de'
    if hashlib.sha256(original.read_bytes()).hexdigest()!=expected:
        raise ValueError('Historical source bundle differs')
    with zipfile.ZipFile(original) as archive:
        files={name:archive.read(name) for name in archive.namelist() if name.startswith(('base/','inputs/'))}
    # pilot supplies only isolated import + exact checked step-admission helpers;
    # none of its spatial configure/build_views code is executed.
    for name in ('pilot.py','pilot_parameters.py','scheduler_parameters.py','summarize_parameters.py',
                 'run_parameters.py'):
        files['code/'+name]=(HERE/name).read_bytes()
    manifest=dict(schema='exp30-parameters-ofat-release-v1',contains_weights=False,
                  source_input_bundle_sha256=expected,
                  files={name:hashlib.sha256(data).hexdigest() for name,data in sorted(files.items())})
    files['MANIFEST.json']=(json.dumps(manifest,indent=2)+'\n').encode()
    target=OUT/'exp30_parameters_bundle.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,(2026,12,13,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,data)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    notebook=(HERE/'notebook_template.py').read_text()
    notebook=notebook.replace('exp30_ert_tuning_20261213','exp30_ert_parameters_20261213')
    notebook=notebook.replace('code/run_pilot.py','code/run_parameters.py')
    notebook=notebook.replace('seven configurations','eleven parameter configurations')
    notebook=notebook.replace('__BUNDLE_SHA__',digest).replace('__BUNDLE_BASE64__',
                            base64.b64encode(target.read_bytes()).decode())
    (OUT/'exp30_parameters_molab_notebook.py').write_text(notebook,encoding='utf-8')
    (OUT/'PARAMETERS_BUILD_MANIFEST.json').write_text(json.dumps(dict(bundle_sha256=digest,**manifest),indent=2)+'\n')
    print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=digest)))


if __name__=='__main__':
    main()
