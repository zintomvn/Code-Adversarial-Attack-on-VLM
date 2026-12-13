"""Pack pinned saved inputs and source, never pretrained weights."""
from pathlib import Path
import hashlib,json,zipfile,argparse

def sha(b):return hashlib.sha256(b).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    base=Path('C:/Users/Mario/Documents/ResearchReports/osrt_exp15_18_20261203/raw_attack_complete/production/E16_OSRT_feasible_pixels')
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True);members={}
    for pair in (0,6,10):
        folder=base/'E16_OSRT_feasible_pixels'/f'{pair:04d}'
        receipt=json.loads((folder/'receipt.json').read_bytes())
        for role,path in [('source',base/'clean/source'/f'{pair:04d}.png'),('target',base/'clean/target'/f'{pair:04d}.png'),('adv',folder/'adv.png')]:
            raw=path.read_bytes();key='adversarial' if role=='adv' else role
            assert sha(raw)==receipt['saved_image_sha256'][key]
            members[f'{pair:04d}/{role}.png']=raw
        members[f'{pair:04d}/receipt.json']=(folder/'receipt.json').read_bytes()
        rows=(folder/'trajectory.jsonl').read_bytes().splitlines();assert len(rows)==300
        last=json.loads(rows[-1]);assert last['step']==300
        members[f'{pair:04d}/last_row.json']=rows[-1]+b'\n'
    members['original_protocol.json']=(base/'protocol.json').read_bytes()
    manifest={'original_input_sha256':'3e8cda85c531ef65c1f22ca6294f054930ef8b722b9f55cb96e2430c98117d90',
              'caption_bank_sha256':'37397f35533ae0a71982622ced09799612883cad169a5b922de523500c96cd0e',
              'members_sha256':{k:sha(v) for k,v in members.items()},'pairs':[0,6,10],
              'state':'savedPNG E16 endpoint300, no latent optimizer state'}
    inputs=out/'mdiag01_e16_inputs.zip'
    with zipfile.ZipFile(inputs,'w',zipfile.ZIP_DEFLATED) as z:
        for name,raw in members.items():z.writestr(name,raw)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    root=Path(__file__).parent;files=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in ('.py','.md') and '__pycache__' not in p.parts)
    codes={str(p.relative_to(root)).replace('\\','/'):sha(p.read_bytes()) for p in files}
    code=out/'mdiag01_code.zip'
    with zipfile.ZipFile(code,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(root)))
        z.writestr('BUNDLE_SHA256.json',json.dumps(codes,sort_keys=True,indent=2)+'\n')
    for path in (code,inputs):
        with zipfile.ZipFile(path) as z:assert z.testzip() is None
    receipt={'code_path':str(code),'code_sha256':sha(code.read_bytes()),'inputs_path':str(inputs),'inputs_sha256':sha(inputs.read_bytes()),'input_bytes':inputs.stat().st_size,'code_files':codes}
    (out/'build_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='code_files'}))

if __name__=='__main__':main()
