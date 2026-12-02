import hashlib
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

root=Path(__file__).parent
files=[root/name for name in ('attack.py','models.py','core.py','artifact_utils.py','evaluation.py','verify_run.py','anchor_only.py','augment.py','phrases.py','README.md','build_bundle.py')]
files+=list((root/'vendor').glob('*.py'))+list((root/'tests').glob('test_*.py'))
manifest={str(p.relative_to(root)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
output=root.parent/'osrt_exp2_code.zip'
with ZipFile(output,'w',ZIP_DEFLATED) as z:
    for p in files:z.write(p,str(p.relative_to(root)))
    z.writestr('BUNDLE_SHA256.json',json.dumps(manifest,indent=2))
print(json.dumps(dict(path=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),bytes=output.stat().st_size,files=len(files))))
