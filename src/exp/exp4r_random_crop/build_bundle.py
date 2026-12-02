import hashlib
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

root=Path(__file__).parent
files=[root/name for name in ('attack.py','models.py','core.py','artifact_utils.py','evaluation.py','verify_run.py','README.md','build_bundle.py','historical_base.py','view_arms.py','pixel_diagnostics.py','text_centroid.py','PROTOCOL_PLAN.json')]
files+=list((root/'vendor').glob('*.py'))+list((root/'tests').glob('test_*.py'))
manifest={str(p.relative_to(root)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
output=root.parent/'osrt_exp4_random_crop_code.zip'
with ZipFile(output,'w',ZIP_DEFLATED) as z:
    for p in files:z.write(p,str(p.relative_to(root)))
    z.writestr('BUNDLE_SHA256.json',json.dumps(manifest,indent=2))
print(json.dumps(dict(path=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),bytes=output.stat().st_size,files=len(files))))
