"""Explore mask changes with a fixed temporal model. Compare solvers within each domain."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,json,sys
from pathlib import Path
import numpy as np,nibabel as nib
ROOT=Path(os.environ.get('BIOE485_WORKSPACE',str(Path(__file__).resolve().parents[2])))
sys.path.insert(0,str(ROOT/'outputs/real_demo'))
from run_real import sparse_admm
from solvers import Grid,Problem,pdhg,soft


def main():
    parser=argparse.ArgumentParser();parser.add_argument('variant',choices=['eroded_6mm','T1_coverage'])
    args=parser.parse_args();here=Path(__file__).resolve().parent
    out=here/args.variant;out.mkdir(exist_ok=True)
    shared=np.load(here/'shared_temporal_model.npz')
    image=nib.load(here/f'{args.variant}_mask.nii.gz');mask=image.get_fdata()>0
    original_mask=shared['mask'];fullb=np.zeros(mask.shape);fullb[original_mask]=shared['b']
    assert np.all(~mask|original_mask)
    alpha=float(shared['alpha']);problem=Problem(Grid(mask.shape,(6.,6.,6.),mask),fullb[mask],alpha,
        float(shared['lambda1']),float(shared['lambdaTV']))
    original=ROOT/'outputs/real_demo/results'
    print(args.variant,'retained voxels',int(mask.sum()),flush=True)
    ad=sparse_admm(problem,rho=alpha,iterations=6000)
    pd=pdhg(problem,ratio=1/alpha**2,iterations=6000)
    first=next((r['iteration'] for r in pd['history'] if r['relative_gap']<=1e-6 and r['kkt_residual']<=1e-5),None)
    oldad=nib.load(original/'l1tv_admm_effect_psc.nii.gz').get_fdata()[mask]
    estimates={'GLM':problem.b,'L1':soft(problem.b,problem.l1/alpha),'ADMM':ad['x'],'PDHG':pd['x']}
    metrics={}
    for name,beta in estimates.items():
        metrics[name]=dict(n=int(len(beta)),positive_ge1=int(np.sum(beta>=1)),negative_le_minus1=int(np.sum(beta<=-1)),
            absolute_ge1=int(np.sum(np.abs(beta)>=1)),fraction_abs_ge1=float(np.mean(np.abs(beta)>=1)),
            mean_abs_beta=float(np.mean(np.abs(beta))),max_abs_beta=float(np.max(np.abs(beta))),
            isotropic_tv=float(np.linalg.norm(problem.grid.D(beta),axis=0).sum()))
        a=np.zeros(mask.shape,np.float32);a[mask]=beta
        nib.save(nib.Nifti1Image(a,image.affine),out/f'{name.lower()}_effect_psc.nii.gz')
    summaries={}
    for name,run in [('ADMM',ad),('PDHG',pd)]:
        final=run['history'][-1]
        assert final['relative_gap']<=1e-6 and final['kkt_residual']<=1e-5,(args.variant,name,final)
        summaries[name]=dict(final=final,first_common_tolerance_iteration=final['iteration'] if name=='ADMM' else first,
                              parameters=run['parameters'])
        with (out/f'{name.lower()}_history.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(run['history'][0]));writer.writeheader();writer.writerows(run['history'])
    def clean(o):
        if isinstance(o,dict):return {k:clean(v) for k,v in o.items()}
        if isinstance(o,float) and not np.isfinite(o):return None
        return o
    summary=dict(variant=args.variant,n_voxels=int(mask.sum()),alpha=alpha,lambda1=problem.l1,lambdaTV=problem.tv,
        shared_ar1_fixed=float(shared['ar1']),temporal_model_reestimated=False,iterations_limit=6000,
        metrics=metrics,solvers=summaries,
        solver_agreement=dict(relative_l2=float(np.linalg.norm(ad['x']-pd['x'])/max(1,np.linalg.norm(ad['x']))),
            max_abs=float(np.max(np.abs(ad['x']-pd['x'])))),
        retained_domain_comparison_to_original=dict(relative_l2=float(np.linalg.norm(ad['x']-oldad)/max(1,np.linalg.norm(oldad))),
            max_abs=float(np.max(np.abs(ad['x']-oldad))),positive_ge1_set_flips=int(np.sum((ad['x']>=1)!=(oldad>=1)))),
        interpretation='Exploratory change of spatial domain, not an independently validated corrected brain mask.')
    (out/'summary.json').write_text(json.dumps(clean(summary),indent=2,allow_nan=False),encoding='utf-8')
    bound=sum(np.sqrt(2*max(0,r['history'][-1]['gap'])/alpha) for r in (ad,pd))
    assert np.linalg.norm(ad['x']-pd['x'])<=bound+1e-7
    print(json.dumps(clean(summary),indent=2),flush=True)


if __name__=='__main__':main()
