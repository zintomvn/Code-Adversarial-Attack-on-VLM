import numpy as np,os
from PIL import Image
L=lambda p:np.asarray(Image.open(p).convert('RGB')).astype(int)
r='outputs/exp31_eval_run/inputs/';c='outputs/exp31_ert200_tune100_20261214/canonical_0_199/images/'
print(sorted(os.listdir(c))[:4])
def src(i):
    for n in (f'source_{i:04d}.png',f'{i:04d}_source.png',f'{i:04d}/source.png',f'source/{i:04d}.png'):
        if os.path.exists(c+n): return L(c+n)
for m in ['AttackVLM','FOA-Attack','M-Attack','M-Attack-v2','MPC-Attack','X-Transfer-Paired','Ours-ERT']:
    v=[];a=[]
    for i in range(200):
        s=src(i)
        if s is None: break
        d=abs(L(r+f'{m}/{i:04d}.png')-s);v.append(d.max());a.append(d.mean())
    if v: print(f'{m:18s} n={len(v)} Linf max={max(v)} median={np.median(v)} pairs>16={sum(x>16 for x in v)} mean|d|={np.mean(a):.2f}')
