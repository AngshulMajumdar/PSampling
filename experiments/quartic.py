"""Certified positive tree and matched-accuracy benchmark for a compact quartic chain.
One BLAS thread; NumPy/SciPy. The stored benchmark was generated before the
final normalization safeguards were added; see README for timing provenance.
"""
from pathlib import Path
from dataclasses import dataclass
import json,time,platform,collections
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import eigvalsh
from scipy.special import roots_legendre
P=Path(__file__).resolve().parent
BETA=4.; KAPPA=.5; DOMAIN=3.
def make(n,L,h=None,gauss=False,M=DOMAIN):
    if gauss:
        x,w=roots_legendre(n);x=x*M;w=w*M
    else:
        x=-M+(np.arange(n)+.5)*(2*M/n);w=np.full(n,2*M/n)
    u=BETA/4*(x*x-1)**2
    if h is None: hpot=1.; diff=KAPPA
    else: hpot=h;diff=KAPPA/h
    # symmetric weighted quadrature; dividing one global leaf norm cancels in law
    a=np.sqrt(w)*np.exp(-hpot*u/2)
    K=a[:,None]*a[None,:]*np.exp(-diff*(x[:,None]-x[None,:])**2/2)
    scale=eigvalsh(K,subset_by_index=[n-1,n-1])[0]
    return x,a,K/scale,scale
def ward(A,r):
    n=A.shape[1]
    if r==n:return A.copy()
    # contiguous Ward agglomeration: adjacent group merge minimizing increment in SSE
    means=A.T.copy();sizes=np.ones(n);starts=np.arange(n);ends=starts+1
    while len(sizes)>r:
        d=np.sum(np.diff(means,axis=0)**2,axis=1)*sizes[:-1]*sizes[1:]/(sizes[:-1]+sizes[1:])
        i=int(np.argmin(d)); k=sizes[i]+sizes[i+1]
        means[i]=(sizes[i]*means[i]+sizes[i+1]*means[i+1])/k
        sizes[i]=k;ends[i]=ends[i+1]
        means=np.delete(means,i+1,axis=0);sizes=np.delete(sizes,i+1);starts=np.delete(starts,i+1);ends=np.delete(ends,i+1)
    C=np.empty_like(A)
    for v,i,j in zip(means,starts,ends):C[:,i:j]=v[:,None]
    return C
@dataclass
class Node:
    length:int
    C:np.ndarray
    A:np.ndarray|None=None
    left:object=None
    right:object=None
    local:np.ndarray|None=None
    E:np.ndarray|None=None
    e:float=0.
def build(K,L,r):
    n=len(K);cache={1:Node(1,K)}
    def go(l):
        if l in cache:return cache[l]
        a=go(l//2);b=go(l-l//2);A=a.C@b.C;C=ward(A,r)
        v=Node(l,C,A,a,b,np.abs(A-C));cache[l]=v;return v
    return go(L),cache
class InvalidTree(RuntimeError):
    """Numerically invalid candidate; never emit draws from this tree."""

def checked_weights(w, name, strictly_positive=False):
    w=np.asarray(w)
    if not np.all(np.isfinite(w)) or np.any(w<0) or (strictly_positive and np.any(w<=0)):
        raise InvalidTree(f"{name}: nonfinite, negative, or inadmissible zero weight")
    return w

def positive_normalizer(z,name):
    return checked_weights(z,name,strictly_positive=True)

def stable_probabilities(*factors,axis=-1):
    """Normalize products without first forming potentially underflowing products.
    Structural zero categories are allowed; an all-zero conditional is invalid.
    No clipping of negative or nonfinite inputs is performed.
    """
    if not factors: raise InvalidTree("no categorical weights")
    factors=np.broadcast_arrays(*(checked_weights(f,"categorical factor") for f in factors))
    with np.errstate(divide='ignore'):
        lw=np.log(factors[0])
        for f in factors[1:]: lw=lw+np.log(f)
    m=np.max(lw,axis=axis,keepdims=True)
    if not np.all(np.isfinite(m)): raise InvalidTree("zero or nonfinite categorical normalizer")
    v=np.exp(lw-m)
    z=positive_normalizer(v.sum(axis=axis,keepdims=True),"scaled categorical normalizer")
    return checked_weights(v/z,"categorical probabilities")

def validate_tree(root,a,cache=None):
    """Strict-positive implementation of the finite-matrix theorem.
    Check all stored endpoints, child products and the root normalizer before
    any certificate ratio or any draw (including exact singleton fallback).
    """
    checked_weights(a,"boundary weights",strictly_positive=True)
    n=len(a); seen=set()
    def walk(v):
        if id(v) in seen:return
        seen.add(id(v))
        if v.C.shape!=(n,n):raise InvalidTree("incompatible transfer shape")
        checked_weights(v.C,"stored transfer",strictly_positive=True)
        if v.length>1:
            if v.A is None or v.A.shape!=(n,n):raise InvalidTree("missing child product")
            if v.local is None or v.local.shape!=(n,n):raise InvalidTree("missing residual")
            positive_normalizer(v.A,"child-product normalizer")
            checked_weights(v.local,"local residual")
            walk(v.left);walk(v.right)
    walk(root)
    if cache is not None and {id(v) for v in cache.values()}!=seen:
        raise InvalidTree("inconsistent tree cache")
    with np.errstate(over='raise',invalid='raise'):
        try: z=float(a@root.C@a)
        except FloatingPointError as e:raise InvalidTree("invalid root normalizer arithmetic") from e
    positive_normalizer(z,"root normalizer")
    return z

def select_tree(K,L,a,caps,tol,builder=build):
    """Reject invalid rank attempts; distinct full-width attempt is mandatory.
    If exact singleton storage cannot be validated, fail without any output.
    """
    n=len(K);attempts=[]
    if not 0<=tol<=1:raise ValueError("invalid TV tolerance")
    for r in sorted(set(int(r) for r in caps if 1<=r<=n)|{n}):
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                v,cache=builder(K,L,r)
                d=certificate(v,a,cache)
            attempts.append([r,d['C_weighted']])
            if d['C_weighted']<=tol:return v,cache,r,attempts
            if r==n:raise InvalidTree("exact singleton certificate did not meet tolerance")
        except (InvalidTree,FloatingPointError) as e:
            attempts.append([r,None,str(e)])
            if r==n:raise InvalidTree("exact singleton fallback invalid; no samples emitted") from e
    raise InvalidTree("no accepted tree; no samples emitted")

def certificate(root,a,cache):
    # Reject arithmetic overflow/invalid/division by zero, rather than silently
    # accepting NaNs (e.g. through min(1., nan)).
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        try:return _certificate(root,a,cache)
        except FloatingPointError as e:raise InvalidTree("invalid certificate arithmetic") from e

def _certificate(root,a,cache):
    n=len(a);t=time.perf_counter();Z=validate_tree(root,a,cache)
    for l in sorted(cache):
        v=cache[l]
        if l==1:v.E=np.zeros_like(v.C);v.e=0.;continue
        p,q=v.left,v.right
        # spectral recursion with Frobenius upper bounds (paper equations 15-19)
        v.e=float(np.linalg.norm(v.local,'fro')+p.e*np.linalg.norm(q.C,'fro')+(np.linalg.norm(p.C,'fro')+p.e)*q.e)
        v.E=v.local+p.E@q.C+p.C@q.E+p.E@q.E
        checked_weights(v.E,'residual bound');checked_weights(v.e,'spectral residual bound')
    # Z and every A were checked strictly positive and finite above.
    sr=checked_weights(root.e*a.sum()**2/Z,'root spectral discrepancy')
    er=checked_weights(float(a@root.E@a/Z),'root entrywise discrepancy')
    Cspec=min(1.,float(sr));Cweighted=min(1.,float(er))
    rootm=stable_probabilities(a[:,None],root.C,a[None,:],axis=None)
    ratios=[];condition=[];neg=0;zero=0;parentdiff=0.;stoch=0.
    # Exact propagation of compressed endpoint marginals, not recompressed parents.
    def go(v,M):
        nonlocal Cspec,Cweighted,neg,zero,parentdiff,stoch
        if v.length<=1:return
        p,q=v.left,v.right
        A=v.A;D=p.E@q.C+p.C@q.E+p.E@q.E
        checked_weights(D,"bridge discrepancy");positive_normalizer(A,"bridge normalizer")
        ratio=checked_weights(D/A,"bridge discrepancy ratio")
        Cweighted+=float(np.sum(M*np.minimum(1.,ratio)))
        Ds=p.e*q.C.sum(axis=0)[None,:]+q.e*p.C.sum(axis=1)[:,None]+n*p.e*q.e
        checked_weights(Ds,"spectral bridge discrepancy")
        Cspec+=float(np.max(np.minimum(1.,checked_weights(Ds/A,"spectral discrepancy ratio"))))
        ratios.append(float(np.max(ratio)));condition.append(float(np.sum(M*np.minimum(1.,ratio))))
        parentdiff=max(parentdiff,float(np.max(np.abs(v.C-A)/A)))
        G=checked_weights(M/A,"endpoint ratio");Ml=p.C*(G@q.C.T);Mr=q.C*(p.C.T@G)
        # numerical sanity; no unnormalized midpoint distribution used
        checked_weights(Ml,"left endpoint marginal");checked_weights(Mr,"right endpoint marginal")
        if abs(Ml.sum()-1)>=1e-9 or abs(Mr.sum()-1)>=1e-9:
            raise InvalidTree("stored endpoint marginal failed normalization")
        go(p,Ml);go(q,Mr)
    go(root,rootm)
    # Diagnostic (not part of the theorem): stream one left endpoint at a time,
    # using the actual log-scaled bridge. No n x n x n temporary in this version.
    for v in cache.values():
        if v.length<=1:continue
        for i in range(n):
            p=stable_probabilities(v.left.C[i,:,None],v.right.C,axis=0)
            stoch=max(stoch,float(np.max(np.abs(p.sum(axis=0)-1))))
    return dict(C_spectral=min(1.,Cspec),C_weighted=min(1.,Cweighted),ratio_max=max(ratios,default=0.),weighted_local_max=max(condition,default=0.),parent_rel_max=parentdiff,stochasticity=stoch,negative=neg,zero=zero,certificate_s=time.perf_counter()-t)
def reference(x,a,K,L,jitter=0):
    # Independent left and right contractions; grouped K H H^T is generally
    # nonsymmetric even when K itself is symmetric.
    if L<1:raise ValueError("at least one edge is required")
    checked_weights(K,"reference transfer")
    l=[stable_probabilities(a)];r=[l[0].copy()]
    for i in range(L):
        l.append(stable_probabilities(K.T@l[-1]))
        r.append(stable_probabilities(K@r[-1]))
    p2=0.;nn=0.;occ=0.
    for i in range(L+1):
        p=stable_probabilities(l[i],r[L-i])
        p2+=p@(x*x+jitter);occ+=p@(x>0)
        if i<L:
            q=stable_probabilities(l[i][:,None],K,r[L-i-1][None,:],axis=None)
            nn+=x@q@x
    return np.array([p2/(L+1),nn/L,occ/(L+1)])
def exact_tree_moments(root,a,x,dx):
    p2=np.zeros(root.length+1);occ=np.zeros_like(p2);nn=np.zeros(root.length)
    Z=validate_tree(root,a);M=stable_probabilities(a[:,None],root.C,a[None,:],axis=None)
    f=x*x+dx*dx/12;g=x>0
    p2[0]=M.sum(axis=1)@f;p2[-1]=M.sum(axis=0)@f;occ[0]=M.sum(axis=1)@g;occ[-1]=M.sum(axis=0)@g
    def go(v,M,i):
        if v.length==1:nn[i]=x@M@x;return
        p,q=v.left,v.right;G=M/v.A
        Ml=p.C*(G@q.C.T);Mr=q.C*(p.C.T@G)
        mid=i+p.length;pp=Ml.sum(axis=0);p2[mid]=pp@f;occ[mid]=pp@g
        go(p,Ml,i);go(q,Mr,mid)
    go(root,M,0)
    return np.array([p2.mean(),nn.mean(),occ.mean()])
def diagnostics(root,exact,a):
    # TV of root+actual bridge conditional error averaged under exact endpoint law
    # a posteriori reference bound, not used to select rank.
    Ze=validate_tree(exact,a);Za=validate_tree(root,a)
    M=a[:,None]*exact.C*a[None,:]/Ze;Ma=a[:,None]*root.C*a[None,:]/Za
    actual=float(.5*np.abs(M-Ma).sum());locmax=0.
    def go(v,e,M):
        nonlocal actual,locmax
        if v.length==1:return
        p,q=v.left,v.right; pe,qe=e.left,e.right
        w=p.C[:,:,None]*q.C[None,:,:];we=pe.C[:,:,None]*qe.C[None,:,:]
        tv=.5*np.abs(w/v.A[:,None,:]-we/e.A[:,None,:]).sum(axis=1)
        locmax=max(locmax,float(tv.max()));actual+=float(np.sum(M*tv))
        G=M/e.A;Ml=pe.C*(G@qe.C.T);Mr=qe.C*(pe.C.T@G)
        go(p,pe,Ml);go(q,qe,Mr)
    go(root,exact,M);return min(1.,actual),locmax
def rank_diag(cache):
    nums=[np.linalg.matrix_rank(v.C,tol=np.linalg.norm(v.C,2)*1e-10) for l,v in cache.items() if l>1]
    return (max(nums),nums[-1]) if nums else (0,0)
def run_sweep(n,L,h=None,ranks=None,full_diag=True):
    x,a,K,_=make(n,L,h)
    exact,_=build(K,L,n);validate_tree(exact,a);ref=reference(x,a,K,L,(2*DOMAIN/n)**2/12)
    if ranks is None:ranks=sorted(set([n//4,n//2,3*n//4,n-4,n-2,n-1,n]))
    rows=[]
    for r in ranks:
        t=time.perf_counter()
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                root,cache=build(K,L,r);build_s=time.perf_counter()-t
                diag=certificate(root,a,cache)
        except (InvalidTree,FloatingPointError) as e:
            if r==n:raise InvalidTree("exact singleton fallback invalid; no samples emitted") from e
            rows.append(dict(n=n,L=L,h=h,cap=r,rejected=True,reason=str(e),
                             C_weighted=1.,build_s=time.perf_counter()-t,certificate_s=0.))
            continue
        mr,rr=rank_diag(cache)
        moments=exact_tree_moments(root,a,x,2*DOMAIN/n)
        tvref,localtv=diagnostics(root,exact,a) if full_diag else (None,None)
        rows.append(dict(n=n,L=L,h=h,cap=r,rank_max=mr,root_rank=int(np.linalg.matrix_rank(root.C,tol=np.linalg.norm(root.C,2)*1e-10)),build_s=build_s,local_residual=max(float(np.linalg.norm(v.local,'fro')/np.linalg.norm(v.A,'fro')) for v in cache.values() if v.length>1),reference_tv_bound=tvref,conditional_tv_max=localtv,observable_bias=float(np.max(np.abs(moments-ref))),moments=moments.tolist(),grid_ref=ref.tolist(),**diag))
        print('sweep',n,L,h,r,'C',diag['C_weighted'],diag['C_spectral'],'bias',rows[-1]['observable_bias'],flush=True)
    return rows
def categorical_cdf(p):
    """CDF of normalized weights; trailing zero categories remain at one."""
    p=np.asarray(p);c=np.minimum(np.cumsum(p,axis=-1),1.)
    j=np.arange(p.shape[-1])
    last=np.max(np.where(p>0,j,-1),axis=-1,keepdims=True)
    if np.any(last<0):raise InvalidTree("empty categorical distribution")
    return np.where(j>=last,1.,c)

def cat_prob_rows(p,rng):
    c=categorical_cdf(p)
    u=rng.random(len(p))
    return (c<=u[:,None]).sum(axis=1)

def cat_rows(w,rng,*factors):
    return cat_prob_rows(stable_probabilities(w,*factors),rng)

def tree_draw(root,a,x,B,rng):
    # Preflight before touching the RNG: all candidates (including singleton)
    # must pass strict support checks. No partial batch escapes on failure.
    validate_tree(root,a)
    n=len(x);p=stable_probabilities(a[:,None],root.C,a[None,:],axis=None).ravel()
    cdf=categorical_cdf(p)
    ij=np.searchsorted(cdf,rng.random(B),side='right')
    z=np.empty((B,root.length+1),dtype=np.int32);z[:,0]=ij//n;z[:,-1]=ij%n
    def go(v,i):
        if v.length==1:return
        p,q=v.left,v.right;j=i+p.length;k=i+v.length
        # Compute the product in log scale, not an underflowed raw product.
        z[:,j]=cat_rows(p.C[z[:,i],:],rng,q.C[:,z[:,k]].T)
        go(p,i);go(q,j)
    go(root,0)
    return x[z]+rng.uniform(-DOMAIN/n,DOMAIN/n,z.shape)
def ffbs_setup(K,a,L):
    m=[stable_probabilities(a)]
    for i in range(L):
        q=K@m[-1];m.append(stable_probabilities(q))
    return m
def ffbs_draw(K,a,m,x,L,B,rng):
    z=np.empty((B,L+1),dtype=np.int32)
    c=categorical_cdf(stable_probabilities(a,m[L]));z[:,0]=np.searchsorted(c,rng.random(B),side="right")
    for j in range(1,L+1):
        z[:,j]=cat_rows(K[z[:,j-1],:],rng,m[L-j])
    return x[z]+rng.uniform(-DOMAIN/len(x),DOMAIN/len(x),z.shape)
def tt_setup(K,a,L,r):
    C=ward(K,r)
    # unique group columns in contiguous order, exact on this represented grouped transfer
    boundaries=np.r_[0,np.flatnonzero(np.any(C[:,1:]!=C[:,:-1],axis=0))+1,len(K)]
    U=C[:,boundaries[:-1]]
    label=np.repeat(np.arange(len(boundaries)-1),np.diff(boundaries))
    # Ktt=U H0^T, where H0 has unnormalized group indicators. Bkwd contractions via factor.
    m=[stable_probabilities(a)];group=[]
    for i in range(L):
        g=np.bincount(label,weights=m[-1],minlength=U.shape[1]);group.append(g)
        q=U@g;m.append(stable_probabilities(q))
    # precompute conditional within-group CDFs for each position via original ordered columns
    # dense masked conditional on group only, no O(n^2) overlap during draw
    h=[]
    for v in m[:-1]:
        w=np.zeros((U.shape[1],len(K)));w[label,np.arange(len(K))]=v
        c=categorical_cdf(stable_probabilities(w));h.append(c)
    return U,m,group,h
def tt_draw(model,a,x,L,B,rng):
    U,m,group,h=model
    z=np.empty((B,L+1),dtype=np.int32);cdf=categorical_cdf(stable_probabilities(a,m[L]));z[:,0]=np.searchsorted(cdf,rng.random(B),side="right")
    for j in range(1,L+1):
        g=cat_rows(U[z[:,j-1],:],rng,group[L-j])
        z[:,j]=(h[L-j][g,:]<=rng.random(B)[:,None]).sum(axis=1)
    return x[z]+rng.uniform(-DOMAIN/len(x),DOMAIN/len(x),z.shape)
def obs(X):
    return np.stack([(X*X).mean(axis=-1),(X[...,:-1]*X[...,1:]).mean(axis=-1),(X>0).mean(axis=-1)],axis=-1)
def Vgrad(X):
    d=X[...,1:]-X[...,:-1]; V=(BETA/4*(X*X-1)**2).sum(axis=-1)+KAPPA/2*(d*d).sum(axis=-1)
    G=BETA*X*(X*X-1);G[...,:-1]-=KAPPA*d;G[...,1:]+=KAPPA*d
    return V,G
def mala_step(X,V,G,eps,T,rng):
    # temperatures vector of shape (1,chains,1) and eps scalar, current gradient of untempered V
    drift=-.5*eps**2*G/T
    Y=X+drift+eps*rng.normal(size=X.shape)
    Vy,Gy=Vgrad(Y);dy=-.5*eps**2*Gy/T
    qf=((Y-X-drift)**2).sum(axis=-1)/(2*eps**2);qb=((X-Y-dy)**2).sum(axis=-1)/(2*eps**2)
    loga=(V-Vy)/T[...,0]+qf-qb
    ok=(np.abs(Y)<=DOMAIN).all(axis=-1)&(np.log(rng.random(V.shape))<loga)
    return np.where(ok[...,None],Y,X),np.where(ok,Vy,V),np.where(ok[...,None],Gy,G),ok
def Markov(L,R,budgets,PT,seed):
    rng=np.random.default_rng(seed);T=np.array([1.,1.6,2.56,4.096] if PT else [1.])[None,:,None]
    # Independently randomized starts; reuse them after pooled step-size tuning.
    # Transitions are separately simulated, but common data-dependent tuning
    # means the resulting Markov estimates are not unconditionally independent.
    start=rng.choice([-1.,1.],size=(R,T.shape[1],L+1))+rng.normal(0,.15,size=(R,T.shape[1],L+1))
    start=np.clip(start,-DOMAIN,DOMAIN)
    V,G=Vgrad(start)
    t=time.perf_counter();scores=[]
    for e in [.16,.24,.32,.40,.48]:
        X=start.copy();V,G=Vgrad(X); acc=0.
        for i in range(128):
            X,V,G,ok=mala_step(X,V,G,e,T,rng);acc+=ok[:,0].mean()
        scores.append((abs(acc/128-.57),e,acc/128))
    eps=min(scores)[1];X=start.copy();V,G=Vgrad(X)
    def step(i):
        nonlocal X,V,G
        X,V,G,ok=mala_step(X,V,G,eps,T,rng)
        if PT:
            for k in range(i%2,T.shape[1]-1,2):
                la=(1/T[0,k,0]-1/T[0,k+1,0])*(V[:,k]-V[:,k+1])
                swap=np.log(rng.random(R))<la
                for z in [X,V,G]:
                    a=z[swap,k].copy();z[swap,k]=z[swap,k+1];z[swap,k+1]=a
        return ok[:,0].mean()
    for i in range(1024): step(i)
    setup=time.perf_counter()-t
    results=[];cum=np.zeros((R,3));trace=[];accept=0.;t=time.perf_counter()
    for i in range(max(budgets)):
        accept+=step(i+1024);o=obs(X[:,0,:]);cum+=o;trace.append(o)
        if i+1 in budgets:results.append(dict(B=i+1,setup_s=setup,sampling_s=time.perf_counter()-t,estimates=(cum/(i+1)).tolist(),accept=accept/(i+1),step=eps,replicas=T.shape[1],tuning_steps=640,burn=1024))
    return results,np.array(trace)
def metrics(row,ref,rng):
    a=np.array(row['estimates']);s=(a-ref)**2;R=len(a)
    # Maximum observable RMSE; descriptive joint replicate-vector bootstrap.
    # For Markov rows it omits uncertainty induced by pooled tuning.
    rm=np.sqrt(s.mean(axis=0));boot=np.sqrt(s[rng.integers(0,R,size=(2000,R))].mean(axis=1)).max(axis=1)
    return dict(**row,rmse=rm.tolist(),max_rmse=float(rm.max()),ci95=np.quantile(boot,[.025,.975]).tolist(),total_s=row['setup_s']+row['sampling_s'])
def iid_bench(draw,R,budgets,seed,setup,tag):
    rng=np.random.default_rng(seed);cum=np.zeros((R,3));last=0;t=time.perf_counter();rows=[]
    for B in budgets:
        for start in range(last,B,128):
            k=min(128,B-start)
            X=draw(R*k,rng);cum+=obs(X).reshape(R,k,3).sum(axis=1)
        rows.append(dict(method=tag,B=B,setup_s=setup,sampling_s=time.perf_counter()-t,estimates=(cum/B).tolist()));last=B
    return rows
def main():
    # Main certified sweep; coupled diffusive refinement kept separate from fixed lattice benchmark.
    sweep=run_sweep(64,63)
    refinement=[]
    for L,n in [(8,32),(16,48),(32,64)]:
        refinement +=run_sweep(n,L,h=1/L,ranks=sorted(set([n//2,n-1,n])),full_diag=True)
    (P/'sweep_checkpoint.json').write_text(json.dumps(dict(sweep=sweep,refinement=refinement),default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    n,L=64,63;R=24;budgets=[128,512,2048,8192]
    t=time.perf_counter();x,a,K,_=make(n,L);leaf_s=time.perf_counter()-t
    refs={}
    for M in [3.,4.]:
        for nn in [128,256,512]:
            xx,aa,KK,_=make(nn,L,gauss=True,M=M);refs[f'{M},{nn}']=reference(xx,aa,KK,L).tolist()
    ref=np.array(refs['3.0,512']);gridref=reference(x,a,K,L,(2*DOMAIN/n)**2/12)
    # certify candidate sequence against tolerance .05 (discrete path TV only)
    t=time.perf_counter()
    selected,cache,selr,attempt=select_tree(K,L,a,[n//4,n//2,3*n//4,n-4,n-2,n-1,n],.05)
    setup=time.perf_counter()-t+leaf_s
    rows=iid_bench(lambda B,rng:tree_draw(selected,a,x,B,rng),R,budgets,1201,setup,'Certified positive tree')
    # also genuine lossy candidate with a finite but possibly loose valid certificate, report distinctly
    if selr==n:
        r=n-1;t=time.perf_counter()
        try:
            v,ca=build(K,L,r);d=certificate(v,a,ca);st=time.perf_counter()-t+leaf_s
        except InvalidTree:
            v=None
        if v is not None:rows+=iid_bench(lambda B,rng:tree_draw(v,a,x,B,rng),R,budgets,1202,st,'Lossy tree (cap n-1)')
    t=time.perf_counter();exact,_=build(K,L,n);validate_tree(exact,a);st=time.perf_counter()-t+leaf_s
    rows+=iid_bench(lambda B,rng:tree_draw(exact,a,x,B,rng),R,budgets,1203,st,'Exact balanced tree')
    t=time.perf_counter();m=ffbs_setup(K,a,L);st=time.perf_counter()-t+leaf_s
    rows+=iid_bench(lambda B,rng:ffbs_draw(K,a,m,x,L,B,rng),R,budgets,1204,st,'Serial FFBS')
    t=time.perf_counter();tt=tt_setup(K,a,L,n//2);st=time.perf_counter()-t+leaf_s
    rows+=iid_bench(lambda B,rng:tt_draw(tt,a,x,L,B,rng),R,budgets,1205,st,'Grouped TT')
    (P/'iid_checkpoint.json').write_text(json.dumps(rows,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    for PT,name,seed in [(False,'MALA',1206),(True,'Parallel tempering',1207)]:
        rs,tr=Markov(L,R,budgets,PT,seed)
        for q in rs:q['method']=name
        rows+=rs
        np.savez_compressed(P/('PT_trace.npz' if PT else 'MALA_trace.npz'),observable=tr)
    res=[metrics(q,ref,np.random.default_rng(987+i)) for i,q in enumerate(rows)]
    out=dict(protocol=dict(n=n,L=L,sites=L+1,R=R,bet=BETA,kappa=KAPPA,domain=DOMAIN,budgets=budgets,requested_certificate=.05,selected_rank=selr,attempts=attempt,CPU=platform.processor(),platform=platform.platform(),numpy=np.__version__,leaf_s=leaf_s),references=refs,grid_reference=gridref.tolist(),sweep=sweep,refinement=refinement,matched=res)
    (P/'quartic_results.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    print('matched results',[(q['method'],q['B'],round(q['max_rmse'],5),round(q['total_s'],3)) for q in res],flush=True)
if __name__=='__main__':main()
