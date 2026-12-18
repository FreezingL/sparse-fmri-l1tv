"""Audit the original analysis domain without changing original estimates.

Reconstruct the shared temporal model; inspect extreme coefficients, true T1
acquisition coverage, temporal variability and deletion of acquired volumes.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy import ndimage,linalg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(os.environ.get('BIOE485_WORKSPACE',str(Path(__file__).resolve().parents[2])))
OUT=Path(__file__).resolve().parent
SOURCE=ROOT/'outputs/real_demo/results'


def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def run():
    prep=np.load(ROOT/'work/data/spm_auditory/preprocessed_v1.npz')
    data=prep['data'];mean=data.mean(axis=3);sd=data.std(axis=3,ddof=1)
    maskimg=nib.load(SOURCE/'analysis_mask.nii.gz');mask=maskimg.get_fdata()>0
    maps={k:nib.load(SOURCE/f'{v}_effect_psc.nii.gz').get_fdata()[mask] for k,v in
          [('GLM','glm'),('L1','l1'),('ADMM','l1tv_admm'),('PDHG','l1tv_pdhg')]}
    with (SOURCE/'design.csv').open() as f:rows=list(csv.DictReader(f))
    x=np.array([float(r['task_hrf']) for r in rows]);nt=len(x)
    c=np.array([[float(r[f'nuisance_{j}']) for j in range(16)] for r in rows])
    design=np.column_stack([x,c]);y=100*(data[mask].T/mean[mask]-1.)
    original=json.loads((SOURCE/'summary.json').read_text())
    ar=original['model']['common_ar1'];alpha=original['model']['alpha']
    w=np.eye(nt)-ar*np.eye(nt,k=-1);w[0,0]=np.sqrt(1-ar*ar)
    wc=w@c;u,s,_=np.linalg.svd(wc,full_matrices=False);rank=int(np.linalg.matrix_rank(wc));q=u[:,:rank]
    wy=w@y;wx=w@x;yt=wy-q@(q.T@wy);xt=wx-q@(q.T@wx)
    b=yt.T@xt/(xt@xt)
    assert abs((xt@xt)/(nt-rank)-alpha)<1e-12
    np.testing.assert_allclose(b,maps['GLM'],atol=1e-6,rtol=1e-6)
    coeff=np.linalg.lstsq(w@design,wy,rcond=None)[0]
    fitted=design@coeff;residual=y-fitted
    tstd=sd[mask]/mean[mask]*100
    tsnr=mean[mask]/sd[mask]
    residual_sd=np.std(residual,axis=0,ddof=1)
    # This distance is between voxel centers, with 6 mm lattice spacing.
    distance=ndimage.distance_transform_edt(np.pad(mask,1),sampling=6.)[1:-1,1:-1,1:-1][mask]
    vox=np.array(np.nonzero(mask)).T
    world=nib.affines.apply_affine(maskimg.affine,vox)
    tx=sitk.ReadTransform(str(ROOT/'outputs/figure2_t1/EPI_to_T1_rigid.tfm'))
    flip=np.diag([-1.,-1.,1.])
    raw=nib.as_closest_canonical(nib.load(ROOT/'work/data/spm_auditory/MoAEpilot/sub-01/anat/sub-01_T1w.nii'))
    t1points=np.array([flip@np.array(tx.TransformPoint(tuple(flip@p))) for p in world])
    t1vox=nib.affines.apply_affine(np.linalg.inv(raw.affine),t1points)
    coverage=np.all((t1vox>=0)&(t1vox<=np.array(raw.shape)-1),axis=1)
    t1value=ndimage.map_coordinates(raw.get_fdata(),t1vox.T,order=1,mode='constant',cval=0)
    edge=distance<=6.+1e-8
    absb=np.abs(b)
    # Select illustrative diagnostics explicitly, not as independent validation data.
    extreme=int(absb.argmax());positive=int(b.argmax());interior=int(distance.argmax())
    selected=list(dict.fromkeys([extreme,positive,interior]))
    # Leave out one ORIGINAL acquired volume with stationary AR(1) covariance
    # subsetting; this is not deletion of a whitened innovation row.
    lag=np.abs(np.arange(nt)[:,None]-np.arange(nt)[None,:])
    covariance=ar**lag/(1-ar*ar)
    deleted=np.empty((nt,len(selected)))
    for t in range(nt):
        keep=np.arange(nt)!=t
        chol=np.linalg.cholesky(covariance[np.ix_(keep,keep)])
        xx=linalg.solve_triangular(chol,design[keep],lower=True)
        yy=linalg.solve_triangular(chol,y[keep][:,selected],lower=True)
        deleted[t]=np.linalg.lstsq(xx,yy,rcond=None)[0][0]
    diagnostics=[]
    for j in selected:
        k=selected.index(j)
        diagnostics.append(dict(selection='largest_absolute' if j==extreme else ('largest_positive' if j==positive else 'deepest_mask_interior'),
            flat_mask_index=j,voxel_index=vox[j].tolist(),epi_RAS_mm=world[j].tolist(),
            glm_beta_psc=float(b[j]),mean_signal=float(mean[mask][j]),temporal_sd_psc=float(tstd[j]),
            temporal_snr=float(tsnr[j]),residual_sd_psc=float(residual_sd[j]),
            distance_to_mask_background_centers_mm=float(distance[j]),T1_source_covers_center=bool(coverage[j]),
            transformed_raw_T1_voxel=t1vox[j].tolist(),T1_intensity=float(t1value[j]),
            leave_one_acquired_volume_out_beta_min=float(deleted[:,k].min()),
            leave_one_acquired_volume_out_beta_max=float(deleted[:,k].max()),
            largest_case_deletion_change=float(np.max(np.abs(deleted[:,k]-b[j]))),
            most_influential_volume_zero_based=int(np.argmax(np.abs(deleted[:,k]-b[j])))))
    # Report the top 30 absolute coefficients; include exposure and boundary labels.
    top=[]
    for j in np.argsort(-absb)[:30]:
        top.append(dict(rank=len(top)+1,mask_index=int(j),i=int(vox[j,0]),j=int(vox[j,1]),k=int(vox[j,2]),
            x_mm=float(world[j,0]),y_mm=float(world[j,1]),z_mm=float(world[j,2]),beta_psc=float(b[j]),
            mean_signal=float(mean[mask][j]),temporal_sd_psc=float(tstd[j]),temporal_snr=float(tsnr[j]),
            residual_sd_psc=float(residual_sd[j]),edge=bool(edge[j]),T1_coverage=bool(coverage[j])))
    save_csv(OUT/'top_30_coefficients.csv',top)
    per_volume=[]
    times=np.arange(nt)*7.
    for t in range(nt):
        r=dict(volume_zero_based=t,time_seconds=float(times[t]),task_hrf=float(x[t]),whitened_residualized_task=float(xt[t]))
        for k,j in enumerate(selected):
            prefix=diagnostics[k]['selection']
            r.update({prefix+'_signal_psc':float(y[t,j]),prefix+'_full_fit_psc':float(fitted[t,j]),
                prefix+'_residual_psc':float(residual[t,j]),prefix+'_leave_one_out_beta':float(deleted[t,k])})
        per_volume.append(r)
    save_csv(OUT/'selected_timeseries.csv',per_volume)
    def group_stats(which):
        return dict(n=int(np.sum(which)),median_abs_glm=float(np.median(absb[which])),
                    p99_abs_glm=float(np.percentile(absb[which],99)),max_abs_glm=float(np.max(absb[which])),
                    median_temporal_snr=float(np.median(tsnr[which])),
                    n_abs_beta_ge_5=int(np.sum(absb[which]>=5)),n_abs_beta_ge_2=int(np.sum(absb[which]>=2)))
    groups={'all':group_stats(np.ones(len(b),bool)),'edge_layer':group_stats(edge),'interior':group_stats(~edge),
            'T1_covered':group_stats(coverage),'outside_T1_acquisition':group_stats(~coverage)}
    # Two fixed spatial perturbations; neither uses coefficients to choose voxels.
    eroded=ndimage.binary_erosion(mask,structure=ndimage.generate_binary_structure(3,1),iterations=1,border_value=0)
    covered=np.zeros(mask.shape,bool);covered[mask]=coverage
    for name,variant in [('eroded_6mm',eroded),('T1_coverage',covered)]:
        assert variant.any() and np.all(~variant|mask)
        nib.save(nib.Nifti1Image(variant.astype(np.uint8),maskimg.affine),OUT/f'{name}_mask.nii.gz')
    summary=dict(original_mask_voxels=int(mask.sum()),reconstruction_max_coefficient_error=float(np.max(abs(b-maps['GLM']))),
        common_ar1_fixed=ar,alpha_fixed=alpha,diagnostic_voxels=diagnostics,spatial_groups=groups,
        sensitivity_mask_sizes=dict(eroded_6mm=int(eroded.sum()),T1_coverage=int(covered.sum())),
        T1_coverage_definition='Original T1 field-of-view coverage of each EPI voxel center; not a brain tissue label',
        case_deletion_definition='One acquired time point omitted; stationary AR(1) covariance is subset, rho fixed',
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCE.glob('*effect_psc.nii.gz')})
    (OUT/'audit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    np.savez_compressed(OUT/'shared_temporal_model.npz',b=b,mask=mask,alpha=alpha,ar1=ar,
        lambda1=original['model']['lambda1'],lambdaTV=original['model']['lambdaTV'])
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(len(selected),3,figsize=(14,3.2*len(selected)),layout='constrained',squeeze=False)
    for k,j in enumerate(selected):
        for ax in axes[k]:
            for onset in np.arange(42,547,84):ax.axvspan(onset,onset+42,color='#f7dc6f',alpha=.25)
        axes[k,0].plot(times,y[:,j],label='Observed PSC',color='#1f618d')
        axes[k,0].plot(times,fitted[:,j],label='Full GLS fit',color='#c0392b')
        axes[k,0].set_title(f"{diagnostics[k]['selection']}: beta={b[j]:.2f}%")
        axes[k,0].set_ylabel('Signal / temporal mean (%)');axes[k,0].legend(fontsize=8)
        axes[k,1].plot(times,yt[:,j],label='Whitened + nuisance residualized',color='#1f618d')
        axes[k,1].plot(times,xt*b[j],label='Residualized task contribution',color='#c0392b')
        axes[k,1].set_title('Shared temporal model');axes[k,1].legend(fontsize=8)
        axes[k,2].plot(times,deleted[:,k],color='#117864')
        axes[k,2].axhline(b[j],ls='--',color='black',label='All scans')
        axes[k,2].set_title('Leave one acquired scan out');axes[k,2].set_ylabel('Refitted task coefficient (%)')
        for ax in axes[k]:ax.set_xlabel('Time from first stored scan (s)');ax.grid(alpha=.2)
    fig.suptitle('Original-data quality audit | nuisance model and AR(1) are fixed')
    fig.savefig(OUT/'01_timeseries_and_influence.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    axes[0].hist([absb[edge],absb[~edge]],bins=np.linspace(0,5,41),density=True,label=['Boundary layer','Interior'],histtype='step',lw=1.5)
    axes[0].set(xlabel='Absolute GLM coefficient (%)',ylabel='Density in shown 0-5% range',title='Boundary versus interior');axes[0].legend(fontsize=8)
    axes[1].scatter(mean[mask],absb,s=3,alpha=.3);axes[1].scatter(mean[mask][extreme],absb[extreme],s=50,marker='x',color='red')
    axes[1].set(xlabel='Temporal mean signal (scanner units)',ylabel='Absolute GLM coefficient (%)',title='Signal baseline and coefficient')
    axes[2].scatter(tsnr,absb,s=3,alpha=.3);axes[2].scatter(tsnr[extreme],absb[extreme],s=50,marker='x',color='red')
    axes[2].set(xlabel='Temporal SNR (mean / SD)',ylabel='Absolute GLM coefficient (%)',title='Temporal stability')
    fig.savefig(OUT/'02_spatial_and_signal_qc.png',dpi=180);plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':run()
