"""Additional controlled quadrature reference, rank selection vs tolerance, and bridge sample times."""
from quartic import *
def main():
    out=[]
    for L,n in [(8,24),(16,48),(32,96),(64,192)]:
        h=1/L
        refs=[]
        for qn in [256,512]:
            xx,aa,KK,_=make(qn,L,h,gauss=True)
            refs.append(reference(xx,aa,KK,L))
        t0=time.perf_counter();x,a,K,_=make(n,L,h);leaf_s=time.perf_counter()-t0;gref=reference(x,a,K,L,(2*DOMAIN/n)**2/12)
        s=run_sweep(n,L,h,ranks=sorted(set([n//2,3*n//4,n-4,n-2,n-1,n])),full_diag=False)
        for row in s:
            row['grid_moment_error']=float(np.max(np.abs(gref-refs[-1])))
            row['refinement_reference_delta']=float(np.max(np.abs(refs[0]-refs[1])))
        # adaptive schedule starts at n//2; sums prior build/certification attempts
        for tol in [.05,.001,.00001]:
            charge=0
            for row in s:
                charge+=row['build_s']+row['certificate_s']
                if not row.get('rejected',False) and row['C_weighted']<=tol:
                    r=row['cap'];v,cache=build(K,L,r);validate_tree(v,a,cache)
                    rng=np.random.default_rng(154+L);t=time.perf_counter()
                    _=tree_draw(v,a,x,1024,rng);draw=time.perf_counter()-t
                    out.append(dict(n=n,L=L,h=h,tol=tol,selected_cap=r,numerical_rank=row['rank_max'],root_rank=row['root_rank'],certificate=row['C_weighted'],fallback=r==n,adaptive_build_cert_s=charge+leaf_s,draw1024_s=draw,total_s=charge+leaf_s+draw,leaf_s=leaf_s,grid_moment_error=row['grid_moment_error'],reference_delta=row['refinement_reference_delta'],compression_moment_error=row['observable_bias'],attempts=sum(1 for p in s if p['cap']<=r)))
                    break
        print('finished',n,L,flush=True)
    (P/'refinement_extra_results.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
if __name__=='__main__':main()
