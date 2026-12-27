import json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent.parent; e=p/'experiments'; t=p/'tables'
def load(n): return json.load(open(e/(n+'_results.json')))
def f(x): return ('0' if x==0 else f'{x:.3g}')
def table(name,caption,heads,rows,align=None):
    s=r'\begin{table}[!htbp]\centering'+'\n'+r'\rev\caption{'+caption+r'}\label{tab:'+name+'}\n'+r'\small\setlength{\tabcolsep}{3.5pt}'+'\n'+r'\begin{tabular}{'+(align or 'l'+'r'*(len(heads)-1))+'}'+r'\toprule'+'\n'+' & '.join(heads)+r'\\\midrule'+'\n'
    s+='\n'.join(' & '.join(map(str,row))+r'\\' for row in rows)+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n'
    (t/(name+'.tex')).write_text(s)
q=load('quartic'); c=load('coarea'); checks=load('checks'); sp=load('spectral'); r=sp['refinement']; g=load('gaussian_direct'); sc=load('scale')
ss=[v for v in q['sweep'] if v['cap'] in [16,32,48,64]]
table('coarea','Coupled coarea reconstruction on two retained energy bands. $n$ cells per coordinate per band, $p_{\\rm omit}$ omitted probability (including tail), $e_Z$ relative retained normalizer error, $e_f$ maximum absolute retained moment error, $d_{\\rm cond}$ conditional chart TV estimated by within-cell integration. The final column adds omission; it is an estimate of a TV upper bound, not an interval-arithmetic certificate.',[r'$\delta$',r'$n$',r'$p_{\rm omit}$',r'$e_Z$',r'$e_f$',r'$d_{\rm cond}$',r'$p_{\rm omit}+d_{\rm cond}$'],[[v['delta'],v['n'],*[f(v[k]) for k in ['omitted','relative_Z','max_retained_moment_error','tv_reconstruction_estimate','full_tv_upper_estimate']]] for v in c['rows']])
table('adaptive','Quartic lattice: positive group cap, maximum internal numerical rank (relative threshold $10^{-10}$), maximum local relative Frobenius and spectral residuals, spectral-recursion certificate $C$, entrywise weighted certificate $C_w$, independent reference endpoint-sum upper bound $C_{\\rm ref}$, and maximum reconstructed observable bias against the exact grid. Zero denotes exact singleton storage (round-off-scale moment error).',[r'Cap',r'$r_{\rm num}$',r'Frob. res.',r'Spec. res.',r'$C$',r'$C_w$',r'$C_{\rm ref}$',r'Bias'],[[v['cap'],v['rank_max'],f(v['local_residual']),f(next(a['relative_spectral'] for a in sp['lattice'] if a['cap']==v['cap'])),*[f(v[k]) for k in ['C_spectral','C_weighted','reference_tv_bound','observable_bias']]] for v in ss])
table('bridge','Bridge diagnostics on the same quartic grid, in the common leaf-normalized scale. $A$ is the child product; $d_p$ is the maximum entrywise parent/child-product relative mismatch; $d_b$ is the maximum actual conditional TV discrepancy against exact children. Stochasticity is the maximum absolute error of bridge probability sums. There were no zero normalizers or negative weights at any listed cap.',[r'Cap',r'$\min A$',r'$\widetilde Z_{\rm root}$',r'$d_p$',r'$d_b$',r'Stochasticity'],[[v['cap'],f(s['min_A']),f(s['root_Z']),f(v['parent_rel_max']),f(v['conditional_tv_max']),f(v['stochasticity'])] for v,s in zip(ss,sc)])
table('toy','Exhaustive full-path enumeration: five sites, eight cells per site, $8^5$ paths. The exact-grid and stored-tree path probabilities are evaluated directly, independently of the certificate.', ['Group cap','Full path TV',r'$C$',r'$C_w$'],[[v['rank'],f(v['exact_tv']),f(v['C_spectral']),f(v['C_weighted'])] for v in checks['toy']])
ref=np.array(q['references']['3.0,512']); grid=np.array(q['grid_reference'])
table('bias','Separate error components on the compact quartic target. Deterministic reconstructed expectations; differences shown relative to the preceding exact grid where appropriate.', ['Law or difference',r'$\mathbb E[f_1]$',r'$\mathbb E[f_2]$',r'$\mathbb E[f_3]$'],[['Continuous reference',*[f'{x:.9f}' for x in ref]],['Exact reconstructed grid',*[f'{x:.9f}' for x in grid]],['Grid minus reference',*[f(x) for x in grid-ref]],['Certified tree minus grid',*[f(x) for x in checks['tree_discrete_bias']]],['Grouped TT minus grid',*[f(x) for x in checks['TT_discrete_bias']]]])
tags=['Certified positive tree','Exact balanced tree','Serial FFBS','Grouped TT','MALA','Parallel tempering']
short=['Certified tree','Exact tree','FFBS','Grouped TT','MALA','PT']
lookup={(v['method'],v['B']):v for v in q['matched']}
rows=[]
for tag,sh in zip(tags,short):
    for B in q['protocol']['budgets']:
        v=lookup[tag,B];rows.append([sh,B,f(v['setup_s']),f(v['sampling_s']),f(v['total_s']),f(v['max_rmse']),f"[{f(v['ci95'][0])}, {f(v['ci95'][1])}]"])
table('matched','Quartic matched-observable comparison (24 replicate estimates per budget). Times in seconds for the complete batch, with setup shared. Point error is maximum observable RMSE; brackets are nominal pointwise 95\\% replicate-bootstrap intervals, descriptive for Markov trajectories under shared tuning (not unconditional confidence bounds). Setup includes construction, rank search and certification, or Markov tuning and burn-in. Times are from the recorded benchmark, before final guard corrections.','Method|$B$|Setup|Draw|Total|RMSE|95\\% interval'.split('|'),rows)
rows=[]
for tag,sh in zip(tags,short):
    for tol in [.02,.01,.005,.0025]:
        vs=[lookup[tag,B] for B in q['protocol']['budgets']]
        hit=next((v for v in vs if v['max_rmse']<=tol),None)
        if hit: rows.append([sh,f(tol),hit['B'],f(hit['max_rmse']),f(hit['total_s'])])
        else: rows.append([sh,f(tol),r'$>8192$',f(vs[-1]['max_rmse']),r'--'])
table('matchedsel','Operating points: first tested budget whose point RMSE is at or below the requested tolerance (not a confidence-certified match). A dash means the target was not attained in the tested budget; the error at $B=8192$ is shown for context.', ['Method','Tolerance','Budget','RMSE','Total (s)'],rows)
table('refine','Coupled spatial and time-sliced refinement, $h=1/L$. $r$ is accepted group cap; $r_{\\rm num}$ is the maximum internal numerical rank at relative threshold $10^{-10}$. Exact fallback is indicated by $r=n$. Maximum deterministic reconstructed moment bias is evaluated relative to the exact grid; the grid error is relative to independent 512-node Gauss quadrature at the same $h$. Total time charges all attempts, leaf generation, certification and 1024 completed draws.', ['$L$','$n$','Tolerance','$r$','$r_{\\rm num}$','Spec. res.','$C_w$','Grid err.','Comp. err.','Time (s)'],[[v['L'],v['n'],f(v['tol']),v['selected_cap'],v['numerical_rank'],f(v['relative_spectral']),f(v['certificate']),f(v['grid_moment_error']),f(v['compression_moment_error']),f(v['total_s'])] for v in r])
table('direct','New iid direct-sampling calibration, $B=2048$ per replicate, 24 replicates, $r=8$. Covariance error is root mean squared relative Frobenius error with known mean; mixture mode error refers to the known latent component frequency. Draw times are medians for one replicate and exclude separately reported common Gaussian setup.', ['$d$','Setup (s)','Gaussian (s)','Cov. RMSE','iid floor','Mixture (s)','Mode RMSE'],[[v['d'],f(v['setup_s']),f(v['gaussian_s']),f(v['cov_rmse']),f(v['iid_floor']),f(v['mixture_s']),f(v['mode_rmse'])] for v in g])
