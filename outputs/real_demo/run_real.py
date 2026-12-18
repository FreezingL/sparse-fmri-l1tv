"""Reproducible SPM Auditory demonstration. Raw data stay in --cache.

Run from the project bundle with math_demo as a sibling directory.
python run_real.py --cache /path/to/local_data
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys
from time import perf_counter
import urllib.request
import zipfile
import numpy as np
import scipy
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from scipy.stats import gamma
import nibabel as nib
import SimpleITK as sitk
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'math_demo'))
from solvers import Grid, Problem, soft, shrink, record, pdhg, admm

URL='https://www.fil.ion.ucl.ac.uk/spm/download/data/MoAEpilot/MoAEpilot.bids.zip'
SHA='2c759a73e2b065acd24509c2ef246caee9fd6ca4fd2619b3653391c3d93a7d72'


def fetch(cache):
    cache.mkdir(parents=True,exist_ok=True)
    archive=cache/'MoAEpilot.bids.zip'
    if not archive.exists():
        print('Downloading official SPM BIDS archive',flush=True)
        with urllib.request.urlopen(URL,timeout=120) as response:
            payload=response.read()
        assert hashlib.sha256(payload).hexdigest()==SHA,'Archive version differs; inspect metadata before proceeding'
        archive.write_bytes(payload)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==SHA
    with zipfile.ZipFile(archive) as z:
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
        if not (cache/'MoAEpilot'/'sub-01'/'func'/'sub-01_task-auditory_bold.nii').exists():
            z.extractall(cache)
    return cache/'MoAEpilot'


def to_sitk(array,affine):
    im=sitk.GetImageFromArray(np.asarray(array,dtype=np.float32).transpose(2,1,0))
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    lps=np.diag([-1.,-1.,1.])
    im.SetSpacing(tuple(spacing))
    im.SetOrigin(tuple(lps@affine[:3,3]))
    im.SetDirection(tuple((lps@affine[:3,:3]/spacing).ravel()))
    return im


def largest_component(mask):
    labels,n=ndimage.label(mask)
    if n==0: raise ValueError('Empty image mask')
    counts=np.bincount(labels.ravel());counts[0]=0
    return labels==counts.argmax()


def preprocess(img,cache):
    """Rigid realignment in physical coordinates, common 6 mm analysis grid."""
    arr=img.get_fdata(dtype=np.float32)
    affine=img.affine
    prep=cache/'preprocessed_v1.npz'
    if prep.exists():
        a=np.load(prep)
        return {key:a[key] for key in a.files}
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    refindex=arr.shape[3]//2
    fixed=to_sitk(arr[...,refindex],affine)
    threshold=.2*np.percentile(arr[...,refindex],98)
    fmask=largest_component(ndimage.binary_fill_holes(arr[...,refindex]>threshold))
    fm=to_sitk(fmask.astype(np.float32),affine)>0
    target=sitk.Image([int(np.ceil(v/2)) for v in arr.shape[:3]],sitk.sitkFloat32)
    target.SetSpacing(tuple(2*np.array(fixed.GetSpacing())))
    target.SetOrigin(fixed.GetOrigin());target.SetDirection(fixed.GetDirection())
    output=np.empty(tuple(target.GetSize())+(arr.shape[3],),np.float32)
    motion=[];ncc=[];before=[];stops=[]
    transforms=cache/'rigid_transforms';transforms.mkdir(exist_ok=True)
    for t in range(arr.shape[3]):
        moving=to_sitk(arr[...,t],affine)
        tx=sitk.Euler3DTransform()
        tx.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint(tuple((np.array(fixed.GetSize())-1)/2)))
        if t!=refindex:
            reg=sitk.ImageRegistrationMethod()
            reg.SetMetricAsCorrelation();reg.SetMetricFixedMask(fm)
            reg.SetInterpolator(sitk.sitkLinear)
            reg.SetOptimizerAsRegularStepGradientDescent(learningRate=.5,minStep=.002,
                numberOfIterations=80,relaxationFactor=.5,gradientMagnitudeTolerance=1e-6)
            reg.SetOptimizerScalesFromPhysicalShift()
            reg.SetShrinkFactorsPerLevel([2,1]);reg.SetSmoothingSigmasPerLevel([1.,0.])
            reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
            reg.SetInitialTransform(tx,inPlace=True)
            reg.Execute(fixed,moving)
            stops.append(reg.GetOptimizerStopConditionDescription())
        else: stops.append('Reference volume; identity transform')
        sitk.WriteTransform(tx,str(transforms/f'volume_{t:03d}.tfm'))
        aligned=sitk.Resample(moving,fixed,tx,sitk.sitkLinear,0.,sitk.sitkFloat32)
        raw=arr[...,t][fmask]
        ali=sitk.GetArrayFromImage(aligned).transpose(2,1,0)[fmask]
        reference=arr[...,refindex][fmask]
        before.append(float(np.corrcoef(raw,reference)[0,1]))
        ncc.append(float(np.corrcoef(ali,reference)[0,1]))
        # Common low-pass filtering before spatial decimation, applied to all models.
        filtered=sitk.SmoothingRecursiveGaussian(moving,1.5)
        resampled=sitk.Resample(filtered,target,tx,sitk.sitkLinear,0.,sitk.sitkFloat32)
        output[...,t]=sitk.GetArrayFromImage(resampled).transpose(2,1,0)
        motion.append(tx.GetParameters())
        if t%10==0: print(f'Realigned {t+1}/{arr.shape[3]} volumes',flush=True)
    newaffine=affine@np.diag([2,2,2,1])
    np.savez_compressed(prep,data=output,affine=newaffine,motion=np.array(motion),
                        ncc_before=np.array(before),ncc_after=np.array(ncc),reference=refindex)
    (cache/'registration_stops.json').write_text(json.dumps(stops,indent=2),encoding='utf-8')
    return dict(data=output,affine=newaffine,motion=np.array(motion),ncc_before=np.array(before),
                ncc_after=np.array(ncc),reference=refindex)


def task_regressor(events,nt,tr):
    dt=tr/16
    times=np.arange(nt)*tr
    dense=np.arange(0,nt*tr+32,dt)
    box=np.zeros_like(dense)
    for e in events:
        start=float(e['onset']);end=start+float(e['duration'])
        box[(dense>=start)&(dense<end)]=1
    ht=np.arange(0,32,dt)
    h=gamma.pdf(ht,6)-gamma.pdf(ht,16)/6
    h/=h.sum()*dt  # Unit area: sustained neural box has unit steady-state gain.
    conv=np.convolve(box,h)[:len(dense)]*dt
    return np.interp(times,dense,conv),times,box[:nt*16]


def sparse_D(grid):
    rows=[];cols=[];values=[]
    for axis,(a,c,h) in enumerate(grid.edges):
        r=axis*grid.v+a
        rows.extend([r,r]);cols.extend([a,c]);values.extend([-np.ones(len(a))/h,np.ones(len(a))/h])
    return sparse.coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                             shape=(grid.ndim*grid.v,grid.v)).tocsc()


def sparse_admm(problem,rho,iterations=6000,tolerance=1e-6,relaxation=1.0):
    """Same two-block updates as math_demo, replacing dense by sparse direct solve.
    problem.alpha may hold one weight per voxel; relaxation=1 is the original method."""
    g=problem.grid;t0=perf_counter();d=sparse_D(g)
    mat=sparse.diags(np.broadcast_to(problem.alpha+rho,(g.v,)).astype(float),format='csc')+rho*(d.T@d)
    lu=splu(mat.tocsc());setup=perf_counter()-t0
    x=np.zeros(g.v);z=x.copy();uz=x.copy();q=np.zeros((g.ndim,g.v));uq=q.copy()
    ax=x.copy();ap=q.copy();rows=[];best=np.inf;elapsed=0.;maxlin=0.
    for k in range(1,iterations+1):
        t0=perf_counter();zo,qo=z,q
        rhs=problem.alpha*problem.b+rho*(z-uz+d.T@(q-uq).ravel())
        x=lu.solve(rhs);dx=(d@x).reshape(g.ndim,g.v)
        xr=relaxation*x+(1-relaxation)*zo;dr=relaxation*dx+(1-relaxation)*qo  # Equal to x, dx when relaxation=1.
        z=soft(xr+uz,problem.l1/rho);q=shrink(dr+uq,problem.tv/rho)
        uz=uz+xr-z;uq=uq+dr-q
        elapsed+=perf_counter()-t0
        p=rho*uq;ax+=(x-ax)/k;ap+=(p-ap)/k
        r=float(np.sqrt(np.sum((x-z)**2)+np.sum((dx-q)**2)))
        s=float(rho*np.linalg.norm(z-zo+d.T@(q-qo).ravel()))
        maxlin=max(maxlin,float(np.linalg.norm(mat@x-rhs)/max(1,np.linalg.norm(rhs))))
        row,best=record(problem,k,x,p,ax,ap,best,elapsed,primal_residual=r,dual_residual=s)
        rows.append(row)
        if k%200==0:print('ADMM',k,'relative gap',row['relative_gap'],flush=True)
        if row['relative_gap']<=tolerance and row['kkt_residual']<=1e-5:break
    return dict(x=x,p=p,average_x=ax,average_p=ap,history=rows,setup_seconds=setup,
                max_linear_residual=maxlin,factor_nonzeros=int(lu.L.nnz+lu.U.nnz),
                sparse_matrix_nonzeros=int(mat.nnz),label='ADMM sparse direct',parameters=dict(rho=rho,relaxation=relaxation))


def prepare_problem(prep,events,tr):
    data=prep['data'];nt=data.shape[3]
    mean=data.mean(axis=3)
    mask=mean>.25*np.percentile(mean,98)
    mask=ndimage.binary_opening(mask,iterations=1)
    mask=largest_component(ndimage.binary_fill_holes(mask))
    temporal_sd=data.std(axis=3)
    mask &= (temporal_sd>0)&(temporal_sd/np.maximum(mean,1)<.3)
    y=100*(data[mask].T/mean[mask]-1.)
    x,times,_=task_regressor(events,nt,tr)
    drift_n=int(np.floor(2*nt*tr/128.))
    nuisance=[np.ones(nt)]
    names=['intercept']
    for j in range(1,drift_n+1):
        nuisance.append(np.cos(np.pi*(np.arange(nt)+.5)*j/nt));names.append(f'dct_{j}')
    motion=np.asarray(prep['motion'])
    for j,name in enumerate(('rx_rad','ry_rad','rz_rad','tx_mm','ty_mm','tz_mm')):
        col=motion[:,j]-motion[:,j].mean()
        if col.std()>1e-10:nuisance.append(col/col.std());names.append(name+'_standardized')
    c=np.column_stack(nuisance)
    design=np.column_stack([x,c])
    residual=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    voxel_ar=np.sum(residual[1:]*residual[:-1],axis=0)/np.maximum(np.sum(residual[:-1]**2,axis=0),1e-20)
    ar=float(np.clip(np.median(voxel_ar),-.8,.8))
    w=np.eye(nt)-ar*np.eye(nt,k=-1);w[0,0]=np.sqrt(1-ar**2)
    wc=w@c
    u,s,_=np.linalg.svd(wc,full_matrices=False)
    rank=int(np.sum(s>s[0]*max(wc.shape)*np.finfo(float).eps));q=u[:,:rank]
    wy=w@y;wx=w@x
    yt=wy-q@(q.T@wy);xt=wx-q@(q.T@wx)
    n=nt-rank;alpha=float(xt@xt/n);b=yt.T@xt/(xt@xt)
    # Full GLS and reduced coefficients must coincide (Frisch-Waugh-Lovell).
    fullcoef=np.linalg.lstsq(w@design,wy,rcond=None)[0][0]
    np.testing.assert_allclose(b,fullcoef,atol=1e-8,rtol=1e-8)
    # Verify completion of the square up to a beta-independent constant.
    rng=np.random.default_rng(485);candidate=b+.1*rng.normal(size=len(b))
    constant=np.sum((yt-xt[:,None]*b[None,:])**2)/(2*n)
    direct=np.sum((yt-xt[:,None]*candidate[None,:])**2)/(2*n)
    reduced=alpha/2*np.sum((candidate-b)**2)+constant
    assert abs(direct-reduced)/max(1,abs(direct))<1e-12
    spacing=tuple(nib.affines.voxel_sizes(prep['affine']))
    grid=Grid(mask.shape,spacing,mask)
    # Prespecified illustrative model, in percentage-point effect units.
    l1=.05*alpha
    tv=.15*alpha*float(np.mean(spacing))
    problem=Problem(grid,b,alpha,l1,tv)
    rng=np.random.default_rng(51);v=rng.normal(size=grid.v);p=rng.normal(size=(grid.ndim,grid.v))
    assert abs(np.sum(grid.D(v)*p)-v@grid.DT(p))<1e-10
    np.testing.assert_allclose(sparse_D(grid)@v,grid.D(v).ravel(),atol=1e-12)
    info=dict(n_volumes=nt,n_voxels=grid.v,nuisance_rank=rank,residual_temporal_dimension=n,
        full_design_rank=int(np.linalg.matrix_rank(design)),nuisance_names=names,
        common_ar1=ar,median_voxel_ar1_initial=float(np.median(voxel_ar)),alpha=alpha,
        lambda1=l1,lambdaTV=tv,lambda1_over_alpha=.05,lambdaTV_over_alpha_over_spacing=.15,
        glm_reduction_max_error=float(np.max(np.abs(b-fullcoef))),
        square_completion_relative_error=float(abs(direct-reduced)/max(1,abs(direct))))
    return problem,mask,mean,x,times,c,xt,info


def save_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path(__file__).resolve().parent/'local_data')
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--iterations',type=int,default=6000)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    data_root=fetch(args.cache)
    bold=data_root/'sub-01/func/sub-01_task-auditory_bold.nii'
    metadata=json.loads((data_root/'task-auditory_bold.json').read_text())
    with (data_root/'sub-01/func/sub-01_task-auditory_events.tsv').open() as f:
        events=list(csv.DictReader(f,delimiter='\t'))
    original=nib.load(bold);img=nib.as_closest_canonical(original)
    # This exact archive has already discarded 12 volumes; do not discard twice.
    assert img.shape==(64,64,64,84)
    assert metadata['NumberOfVolumesDiscardedByUser']==12
    assert [float(e['onset']) for e in events]==list(np.arange(42,547,84))
    assert all(float(e['duration'])==42 for e in events)
    tr=float(metadata['RepetitionTime']);assert tr==7
    print('Verified: 84 stored volumes; 12 already discarded; seven events; no extra shift',flush=True)
    prep=preprocess(img,args.cache)
    prob,mask,mean,x,times,c,xt,info=prepare_problem(prep,events,tr)
    print('Problem',info,flush=True)
    # Independent tiny-case equivalence check of the sparse ADMM backend.
    tiny=Problem(Grid((4,5)),np.linspace(-1,1,20))
    sparse_check=sparse_admm(tiny,1.,iterations=100,tolerance=-1.)
    dense_check=admm(tiny,1.,iterations=100)
    np.testing.assert_allclose(sparse_check['x'],dense_check['x'],atol=1e-11,rtol=0)
    ad=sparse_admm(prob,rho=prob.alpha,iterations=args.iterations)
    print('Running PDHG',flush=True)
    # Common normalization F/alpha is an equivalent problem; balanced step ratio
    # has tau*alpha ~= .95/L_D for the original objective.
    ratio=1/prob.alpha**2
    pd=pdhg(prob,ratio=ratio,iterations=args.iterations)
    # Retain exactly the first point meeting the same two tolerances.
    first=next((r['iteration'] for r in pd['history'] if r['relative_gap']<=1e-6 and r['kkt_residual']<=1e-5),None)
    # PDHG full trajectory remains available; final maps use its final iterate.
    save_csv(args.out/'admm_history.csv',ad['history']);save_csv(args.out/'pdhg_history.csv',pd['history'])
    for name,values in [('glm',prob.b),('l1',soft(prob.b,prob.l1/prob.alpha)),('l1tv_admm',ad['x']),('l1tv_pdhg',pd['x'])]:
        volume=np.zeros(mask.shape,np.float32);volume[mask]=values
        nib.save(nib.Nifti1Image(volume,prep['affine']),args.out/f'{name}_effect_psc.nii.gz')
    nib.save(nib.Nifti1Image(mask.astype(np.uint8),prep['affine']),args.out/'analysis_mask.nii.gz')
    nib.save(nib.Nifti1Image(mean,prep['affine']),args.out/'mean_bold.nii.gz')
    save_csv(args.out/'design.csv',[dict(time_seconds=float(times[i]),task_hrf=float(x[i]),
                 residualized_whitened_task=float(xt[i]),**{f'nuisance_{j}':float(c[i,j]) for j in range(c.shape[1])}) for i in range(len(times))])
    save_csv(args.out/'motion.csv',[dict(volume=i,**{name:float(prep['motion'][i,j]) for j,name in enumerate(('rx_rad','ry_rad','rz_rad','tx_mm','ty_mm','tz_mm'))},
                ncc_before=float(prep['ncc_before'][i]),ncc_after=float(prep['ncc_after'][i])) for i in range(len(times))])
    summary=dict(source_url=URL,archive_sha256=SHA,source_shape=list(original.shape),
        source_orientation=list(nib.aff2axcodes(original.affine)),analysis_shape=list(mask.shape),
        analysis_spacing_mm=list(prob.grid.spacing),n_extra_discarded=0,event_onsets_seconds=[float(e['onset']) for e in events],
        duration_seconds=42,metadata=metadata,model=info,
        preprocessing=dict(reference_volume=int(prep['reference']),rigid_degrees_of_freedom=6,
            antialias_gaussian_sigma_mm=1.5,analysis_space='individual EPI, RAS+ canonical axes',
            slice_timing='not performed; slice timings unavailable',spatial_normalization='not performed',
            motion_ncc_median_before=float(np.median(prep['ncc_before'])),motion_ncc_median_after=float(np.median(prep['ncc_after'])),
            maximum_rotation_degrees=float(np.max(np.abs(prep['motion'][:,:3]))*180/np.pi),
            maximum_translation_mm=float(np.max(np.abs(prep['motion'][:,3:])))),
        accuracy_rule=dict(relative_gap=1e-6,common_kkt_residual=1e-5,max_iterations=args.iterations),
        admm=dict(final=ad['history'][-1],setup_seconds=ad['setup_seconds'],parameters=ad['parameters'],
                  max_linear_residual=ad['max_linear_residual'],factor_nonzeros=ad['factor_nonzeros']),
        pdhg=dict(final=pd['history'][-1],parameters=pd['parameters'],first_common_tolerance_iteration=first),
        agreement=dict(norm_difference=float(np.linalg.norm(ad['x']-pd['x'])),
            relative_norm_difference=float(np.linalg.norm(ad['x']-pd['x'])/max(1,np.linalg.norm(ad['x']))),
            max_absolute_difference_psc=float(np.max(np.abs(ad['x']-pd['x'])))),
        checks=dict(sparse_dense_admm_error=float(np.max(np.abs(sparse_check['x']-dense_check['x'])))),
        environment=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,nibabel=nib.__version__,
                         SimpleITK=sitk.Version_VersionString(),platform=platform.platform()))
    def clean(o):
        if isinstance(o,dict):return {k:clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)):return [clean(v) for v in o]
        if isinstance(o,float) and not np.isfinite(o):return None
        return o
    (args.out/'summary.json').write_text(json.dumps(clean(summary),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    assert ad['max_linear_residual']<1e-10
    assert ad['history'][-1]['relative_gap']<=1e-6 and ad['history'][-1]['kkt_residual']<=1e-5
    assert pd['history'][-1]['relative_gap']<=1e-6 and pd['history'][-1]['kkt_residual']<=1e-5
    bound=sum(np.sqrt(2*max(0,r['history'][-1]['gap'])/prob.alpha) for r in (ad,pd))
    assert np.linalg.norm(ad['x']-pd['x'])<=bound+1e-7
    from plot_real import make_plots
    make_plots(prob,mask,mean,prep,events,x,times,c,ad,pd,args.out)
    print('Real-data analysis finished:',args.out.resolve(),flush=True)


if __name__=='__main__':main()
