import torch,math,importlib.util,sys
sys.path.insert(0,'src/exp/exp28_head2head')
from core import orthogonal_source,unit
torch.manual_seed(0);g=[]
for d in (512,1024):
    W=torch.randn(300,d,dtype=torch.float64);u=lambda v:v/v.norm(dim=-1,keepdim=True)
    x=torch.randn(10,300,dtype=torch.float64,requires_grad=True)
    t=u(torch.randn(d,dtype=torch.float64));s=u(.6*t+.8*u(torch.randn(d,dtype=torch.float64)));o=s-(s@t)*t;o=u(o)
    f=u(torch.tanh(x@W))
    a=-(f@t).mean()+(f@o).mean()/3
    ts=(t-o/3)/math.sqrt(10/9)
    b=-(f@ts).mean()*math.sqrt(10/9)
    ga,=torch.autograd.grad(a,x,retain_graph=True);gb,=torch.autograd.grad(b,x,retain_graph=True)
    c=float(s@t);lam=1/(3*math.sqrt(1-c*c)+c)   # plain repulsion weight giving same direction: lam*sin/(1-lam*cos)=1/3
    p=-(f@t).mean()+lam*(f@s).mean();gp,=torch.autograd.grad(p,x)
    print(d,'max|diff|',float((ga-gb).abs().max()),'sign agree plain matched',float((ga.sign()==gp.sign()).double().mean()),'cos s,t',c,'lam',lam)
print('rotation deg',math.degrees(math.atan(1/3)))
