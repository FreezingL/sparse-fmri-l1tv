"""Rigid anatomical coregistration using NMI on a fixed set of EPI samples.

All samples contribute, including out-of-FOV T1 samples assigned zero. This
avoids rewarding a transform for excluding poorly matching samples from overlap.
No effect coefficients participate in transform estimation.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import numpy as np
import nibabel as nib
from scipy import ndimage,optimize
from scipy.spatial.transform import Rotation
import SimpleITK as sitk
from prepare_t1 import to_sitk,RAW,EPI,OUT


def run():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    fixed=nib.load(EPI);moving=nib.as_closest_canonical(nib.load(RAW))
    a=fixed.get_fdata();b=moving.get_fdata()
    mk=a>.2*np.percentile(a,98)
    mk=ndimage.binary_fill_holes(mk)
    labels,n=ndimage.label(mk);counts=np.bincount(labels.ravel());counts[0]=0;mk=labels==counts.argmax()
    mk=ndimage.binary_erosion(mk,iterations=1)
    vox=np.array(np.nonzero(mk)).T
    rng=np.random.default_rng(485)
    if len(vox)>40000:vox=vox[rng.choice(len(vox),40000,replace=False)]
    points=nib.affines.apply_affine(fixed.affine,vox)
    fv=a[tuple(vox.T)]
    flo,fhi=np.percentile(fv,[1,99]);fscaled=np.clip((fv-flo)/(fhi-flo),0,1)
    mhi=np.percentile(b[b>0],99)
    inv=np.linalg.inv(moving.affine)
    center=nib.affines.apply_affine(fixed.affine,(np.array(fixed.shape)-1)/2)
    bins=48
    def score_matrix(matrix,translation):
        transformed=(points-center)@matrix.T+center+translation
        coords=nib.affines.apply_affine(inv,transformed).T
        values=ndimage.map_coordinates(b,coords,order=1,mode='constant',cval=0,prefilter=False)
        scaled=np.clip(values/mhi,0,1)
        h=np.histogram2d(fscaled,scaled,bins=bins,range=[[0,1],[0,1]])[0]
        h=ndimage.gaussian_filter(h,1.,mode='constant');h=h/h.sum()
        hx=h.sum(axis=1);hy=h.sum(axis=0)
        entropy=lambda p:float(-np.sum(p[p>0]*np.log(p[p>0])))
        nmi=(entropy(hx)+entropy(hy))/entropy(h)
        return nmi
    def cost(p):return -score_matrix(Rotation.from_euler('xyz',p[:3],degrees=True).as_matrix(),p[3:])
    candidates=[]
    for tx in [-10.,0.,10.]:
        for ty in np.arange(-40.,41.,10.):
            for tz in np.arange(-40.,11.,10.):
                p=np.array([0.,0.,0.,tx,ty,tz]);candidates.append((cost(p),p))
    candidates.sort(key=lambda z:z[0]);best=candidates[0]
    print('Best coarse NMI',-best[0],'parameters',best[1],flush=True)
    results=[]
    for _,start in candidates[:3]:
        result=optimize.minimize(cost,start,method='Powell',bounds=[(-15,15)]*3+[(-30,30),(-55,55),(-55,25)],
            options=dict(xtol=.001,ftol=1e-7,maxiter=100,maxfev=12000))
        results.append(result)
        print('Refined NMI',-result.fun,'parameters',result.x,'success',result.success,flush=True)
    result=min(results,key=lambda r:r.fun)
    f=np.diag([-1.,-1.,1.]);r=Rotation.from_euler('xyz',result.x[:3],degrees=True).as_matrix()
    transform=sitk.Euler3DTransform();transform.SetCenter(tuple(f@center));transform.SetMatrix(tuple((f@r@f).ravel()))
    transform.SetTranslation(tuple(f@result.x[3:]))
    old=sitk.ReadTransform(str(OUT/'EPI_to_T1_rigid.tfm'))
    oldmatrix=np.asarray(sitk.Euler3DTransform(old).GetMatrix()).reshape(3,3)
    oldt=np.array(sitk.Euler3DTransform(old).GetTranslation())
    oldscore=score_matrix(f@oldmatrix@f,f@oldt)
    sitk.WriteTransform(transform,str(OUT/'EPI_to_T1_rigid.tfm'))
    fixedim=to_sitk(a,fixed.affine);movingim=to_sitk(b,moving.affine)
    target=sitk.Image([256,288,64],sitk.sitkFloat32);target.SetSpacing((1.,1.,3.));target.SetOrigin((128.,144.,-84.));target.SetDirection(fixedim.GetDirection())
    res=sitk.Resample(movingim,target,transform,sitk.sitkLinear,0.,sitk.sitkFloat32)
    affine=np.diag([1.,1.,3.,1.]);affine[:3,3]=[-128.,-144.,-84.]
    nib.save(nib.Nifti1Image(sitk.GetArrayFromImage(res).transpose(2,1,0),affine),OUT/'T1_in_EPI_space.nii.gz')
    low=sitk.Resample(movingim,fixedim,transform,sitk.sitkLinear,0.,sitk.sitkFloat32)
    nib.save(nib.Nifti1Image(sitk.GetArrayFromImage(low).transpose(2,1,0),fixed.affine),OUT/'T1_QC_3mm.nii.gz')
    previous=json.loads((OUT/'registration_manifest.json').read_text())
    if 'iteration_count' in previous:
        previous['initial_gradient_iteration_count']=previous.pop('iteration_count')
    previous['initial_mattes_registration']=dict(parameters=previous['parameters'],metric_before=previous['metric_before'],metric_after=previous['metric_after'])
    previous.update(metric='normalized mutual information, fixed EPI sample set; all samples retained',
        nmi_at_header_identity=-cost(np.zeros(6)),nmi_at_previous_transform=oldscore,nmi_final=-result.fun,
        metric_before=-cost(np.zeros(6)),metric_after=-result.fun,display_T1_shape=[256,288,64],
        sample_count=len(points),histogram_bins=bins,histogram_gaussian_sigma_bins=1,
        optimizer_stop=str(result.message),optimizer_success=bool(result.success),
        optimizer_function_evaluations=int(result.nfev),parameters=list(transform.GetParameters()),
        fixed_parameters=list(transform.GetFixedParameters()),
        optimized_RAS_xyz_degrees_translation_mm=result.x.tolist())
    (OUT/'registration_manifest.json').write_text(json.dumps(previous,indent=2),encoding='utf-8')
    assert result.success
    print('Final NMI',-result.fun,'previous',oldscore,flush=True)


if __name__=='__main__':run()
