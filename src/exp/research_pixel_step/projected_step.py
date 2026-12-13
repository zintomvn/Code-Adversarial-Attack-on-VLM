"""CPU research prototype: project actual baseline delta step; no model imports."""
import numpy as np


def project_step(delta, gradient_g, gradient_o, alpha=1., epsilon=16., tol=1e-10, max_iters=20000):
    """Euclidean projection onto two descent halfspaces and the feasible step box.

    No sign is applied after projection. Halfspace constraints are first-order
    conditions, not guarantees of finite-step loss decrease or attack transfer.
    Nonconvergence returns a zero step, explicitly recorded in diagnostics.
    """
    delta=np.asarray(delta,dtype=np.float64)
    gradients=[np.asarray(g,dtype=np.float64) for g in (gradient_g,gradient_o)]
    if any(g.shape!=delta.shape for g in gradients):raise ValueError('Shapes differ')
    if not np.isfinite(delta).all() or any(not np.isfinite(g).all() for g in gradients):raise ValueError('Nonfinite input')
    if alpha<=0 or epsilon<=0 or tol<=0 or max_iters<0:raise ValueError('Invalid solver parameter')
    if np.any(np.abs(delta)>epsilon):raise ValueError('Delta outside epsilon box')
    lower=np.maximum(-alpha,-epsilon-delta);upper=np.minimum(alpha,epsilon-delta)
    d0=np.clip(delta-alpha*np.sign(gradients[0]+gradients[1]),-epsilon,epsilon)-delta
    # Unit normals give scale-invariant feasibility tolerances.
    normals=[]
    for g in gradients:
        scale=float(np.max(np.abs(g),initial=0.))
        if scale==0:continue
        unit=g/scale;normals.append(unit/np.linalg.norm(unit.ravel()))

    def residual(x):
        return max([0.,float(np.max(lower-x,initial=0.)),float(np.max(x-upper,initial=0.))]+[float(np.sum(n*x)) for n in normals])

    def finish(x,iterations,converged,fast,fallback):
        return x,dict(iterations=iterations,converged=converged,exact_baseline_fast_path=fast,
                      fallback_zero=fallback,feasible_residual=residual(x),
                      change_l1=float(np.sum(np.abs(x-d0))),
                      dot_before={k:float(np.sum(g*d0)) for k,g in zip(('G','O'),gradients)},
                      dot_after={k:float(np.sum(g*x)) for k,g in zip(('G','O'),gradients)},
                      max_abs_step=float(np.max(np.abs(x),initial=0.)),
                      max_abs_delta_after=float(np.max(np.abs(delta+x),initial=0.)))
    # Strict feasibility avoids declaring a slightly harmful baseline exact.
    if residual(d0)<=0:return finish(d0.copy(),0,True,True,False)
    x=d0.copy();corrections=[np.zeros_like(x) for _ in range(len(normals)+1)]
    for iteration in range(1,max_iters+1):
        previous=x.copy()
        for index,normal in enumerate(normals):
            value=x+corrections[index]
            projected=value-max(0.,float(np.sum(normal*value)))*normal
            corrections[index]=value-projected;x=projected
        value=x+corrections[-1];projected=np.clip(value,lower,upper)
        corrections[-1]=value-projected;x=projected
        if residual(x)<=tol and float(np.max(np.abs(x-previous),initial=0.))<=tol:
            return finish(x,iteration,True,False,False)
    return finish(np.zeros_like(d0),max_iters,False,False,True)
