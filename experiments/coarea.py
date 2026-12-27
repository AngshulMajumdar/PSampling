"""Reproducible deterministic coarea quadrature and independent Cartesian reference."""
import json, time
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import erf
from numpy.polynomial.legendre import leggauss
HERE=Path(__file__).resolve().parent
b,c=0.7,0.6
S=20.
SQ=np.sqrt(2.)
def field(s,theta):
    q=np.sqrt(s)
    lo=1-q; hi=1+q
    u=np.maximum(lo,0)+(hi-np.maximum(lo,0))*np.sin(theta)**2
    # Summed over x/v signs; transformed shell Jacobian
    w=2*SQ*np.exp(-s)/np.sqrt((1+c*u)*np.where(lo>0,u,u-lo))
    v2=2*np.maximum(s-(u-1)**2,0)
    return w, np.stack([np.ones_like(u),u,b*u,b*b*u+v2/(1+c*u)],axis=-1)
def ref(intervals):
    # Cartesian integration over x >=0, analytically integrate Gaussian v bands.
    def integrand(x, j):
        U=(x*x-1)**2; a=1+c*x*x
        mass=0.; m2=0.
        for lo,hi in intervals:
            l=np.sqrt(2*max(lo-U,0.)); h=np.sqrt(2*max(hi-U,0.))
            if U>=hi: continue
            m=erf(h/SQ)-erf(l/SQ); mass+=m
            m2+=m+np.sqrt(2/np.pi)*(l*np.exp(-l*l/2)- (0 if np.isinf(h) else h*np.exp(-h*h/2)))
        fac=2*np.sqrt(2*np.pi)*np.exp(-U)/np.sqrt(a)
        return fac*[mass,mass*x*x,mass*b*x*x,mass*b*b*x*x+m2/a][j]
    pts=sorted(set([0.,1.]+[np.sqrt(max(1+s*np.sqrt(t),0.)) for lo,hi in intervals for t in [lo,hi] if np.isfinite(t) for s in [-1,1]]))
    pts=[p for p in pts if p>=0]+[np.inf]
    vals=[]
    for j in range(4):
        vals.append(sum(quad(lambda x:integrand(x,j),lo,hi,epsabs=2e-11,epsrel=2e-11,limit=300)[0] for lo,hi in zip(pts[:-1],pts[1:])))
    return np.array(vals)
def grid(delta,n):
    intervals=[(delta,1-delta),(1+delta,S)]
    # allocate equal cell count per band; nonuniform energy edges cluster toward saddle
    vals=[]; total_mass=0; total_mom=np.zeros(4); raw=[]
    for a,h in intervals:
        # quadratically cluster at both ends by cosine edges
        e=a+(h-a)*(1-np.cos(np.linspace(0,np.pi,n+1)))/2
        th=np.linspace(0,np.pi/2,n+1)
        es=(e[:-1]+e[1:])/2; ts=(th[:-1]+th[1:])/2
        ds=np.diff(e)[:,None]; dt=np.diff(th)[None,:]
        w,_=field(es[:,None],ts[None,:]); mass=w*ds*dt
        total_mass+=mass.sum()
        raw.append((e,th,w,mass))
    # Actual continuous reconstruction: histogram density on chart cells, mapped to x,y.
    # Gaussian quadrature within each cell for expectations and L1 TV estimate.
    q,z=leggauss(8); norm_ref=ref(intervals)[0]; dist=0
    for e,th,w,mass in raw:
        es=(e[:-1]+e[1:])/2; ts=(th[:-1]+th[1:])/2
        ds=np.diff(e)[:,None]; dt=np.diff(th)[None,:]
        for i,wi in enumerate(z):
            for j,wj in enumerate(z):
                wf,m=field((es+q[i]*ds[:,0]/2)[:,None],(ts+q[j]*dt[0]/2)[None,:])
                total_mom+=np.sum((mass*wi*wj/4)[...,None]*m,axis=(0,1))
                dist+=np.sum(np.abs(w/total_mass-wf/norm_ref)*ds*dt)*wi*wj/4
    # Independently verify mass propagation down a balanced occupation tree.
    weights=np.concatenate([m.sum(axis=1) for e,th,w,m in raw])
    probs=np.empty(len(weights))
    def go(i,j,p):
        if j-i==1:probs[i]=p;return
        k=(i+j)//2; a=weights[i:k].sum(); b=weights[k:j].sum()
        go(i,k,p*a/(a+b));go(k,j,p*b/(a+b))
    go(0,len(weights),1.)
    return total_mass,total_mom/total_mass,dist/2,float(np.max(np.abs(probs-weights/weights.sum())))
def main():
    full=ref([(0.,np.inf)])
    rows=[]
    for d in [0.05,0.01,0.0025]:
        intervals=[(d,1-d),(1+d,S)]
        rr=ref(intervals); target=rr/rr[0]
        for n in [16,32,64,128]:
            t=time.perf_counter(); Z,m,tv,tree_err=grid(d,n)
            rows.append(dict(delta=d,n=n,retained_mass=rr[0],omitted=1-rr[0]/full[0],relative_Z=abs(Z-rr[0])/rr[0],moments=m.tolist(),reference_moments=target.tolist(),max_retained_moment_error=float(np.max(np.abs(m[1:]-target[1:]))),tv_reconstruction_estimate=tv,full_tv_upper_estimate=min(1.,tv+1-rr[0]/full[0]),tree_branch_error=tree_err,seconds=time.perf_counter()-t))
    out=dict(b=b,c=c,smax=S,full_Z=full[0],full_moments=(full/full[0]).tolist(),rows=rows)
    (HERE/'coarea_results.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
