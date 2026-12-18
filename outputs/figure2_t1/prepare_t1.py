"""Register the subject's actual T1 to the established EPI coordinate frame.

Run refine_nmi.py afterwards for the final fixed-sample NMI refinement.
The transform maps EPI physical points to T1 physical points (LPS in SimpleITK).
Only the display anatomy is resampled. Existing effect NIfTI files stay unchanged.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import hashlib
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy import ndimage

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
RAW=ROOT/'work/data/spm_auditory/MoAEpilot/sub-01/anat/sub-01_T1w.nii'
EPI=ROOT/'outputs/figure2_updated/mean_epi_display_3mm.nii.gz'


def to_sitk(a,affine):
    im=sitk.GetImageFromArray(np.asarray(a,np.float32).transpose(2,1,0))
    h=np.linalg.norm(affine[:3,:3],axis=0);lps=np.diag([-1.,-1.,1.])
    im.SetSpacing(tuple(h));im.SetOrigin(tuple(lps@affine[:3,3]))
    im.SetDirection(tuple((lps@affine[:3,:3]/h).ravel()))
    return im


def run():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    t1=nib.as_closest_canonical(nib.load(RAW));epi=nib.load(EPI)
    moving=to_sitk(t1.get_fdata(dtype=np.float32),t1.affine)
    fixed=to_sitk(epi.get_fdata(dtype=np.float32),epi.affine)
    a=epi.get_fdata();mask=ndimage.binary_fill_holes(a>.2*np.percentile(a,98))
    labs,n=ndimage.label(mask);counts=np.bincount(labs.ravel());counts[0]=0;mask=labs==counts.argmax()
    maskimg=to_sitk(mask,epi.affine)>0
    tx=sitk.Euler3DTransform()
    tx.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint(tuple((np.array(fixed.GetSize())-1)/2)))
    reg=sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(50);reg.SetMetricFixedMask(maskimg)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.,minStep=.0005,
        numberOfIterations=250,relaxationFactor=.5,gradientMagnitudeTolerance=1e-7)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4,2,1]);reg.SetSmoothingSigmasPerLevel([2.,1.,0.])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn();reg.SetInitialTransform(tx,inPlace=True)
    metric0=float(reg.MetricEvaluate(fixed,moving))
    iterations=[]
    reg.AddCommand(sitk.sitkIterationEvent,lambda:iterations.append(float(reg.GetMetricValue())))
    reg.Execute(fixed,moving)
    coarse_stop=reg.GetOptimizerStopConditionDescription()
    # Finish at a finer physical step rather than stopping at the pyramid budget.
    refine=sitk.ImageRegistrationMethod()
    refine.SetMetricAsMattesMutualInformation(50);refine.SetMetricFixedMask(maskimg)
    refine.SetInterpolator(sitk.sitkLinear)
    refine.SetOptimizerAsRegularStepGradientDescent(learningRate=.1,minStep=.0001,
        numberOfIterations=1000,relaxationFactor=.5,gradientMagnitudeTolerance=1e-7)
    refine.SetOptimizerScalesFromPhysicalShift();refine.SetInitialTransform(tx,inPlace=True)
    refine.AddCommand(sitk.sitkIterationEvent,lambda:iterations.append(float(refine.GetMetricValue())))
    refine.Execute(fixed,moving)
    refine_stop=refine.GetOptimizerStopConditionDescription()
    # Powell refinement gives an independent derivative-free termination check.
    polish=sitk.ImageRegistrationMethod()
    polish.SetMetricAsMattesMutualInformation(50);polish.SetMetricFixedMask(maskimg)
    polish.SetInterpolator(sitk.sitkLinear)
    polish.SetOptimizerAsPowell(numberOfIterations=50,maximumLineIterations=60,
        stepLength=.1,stepTolerance=.0001,valueTolerance=1e-6)
    polish.SetOptimizerScalesFromPhysicalShift();polish.SetInitialTransform(tx,inPlace=True)
    polish.Execute(fixed,moving)
    metric1=float(polish.MetricEvaluate(fixed,moving))
    sitk.WriteTransform(tx,str(OUT/'EPI_to_T1_rigid.tfm'))
    # Retain the T1's 1 mm in-plane detail, with its original 3 mm through-plane sampling.
    target=sitk.Image([256,288,64],sitk.sitkFloat32)
    target.SetSpacing((1.,1.,3.));target.SetOrigin((128.,144.,-84.));target.SetDirection(fixed.GetDirection())
    res=sitk.Resample(moving,target,tx,sitk.sitkLinear,0.,sitk.sitkFloat32)
    volume=sitk.GetArrayFromImage(res).transpose(2,1,0)
    affine=epi.affine.copy();affine[:3,:3]=np.diag([1.,1.,3.]);affine[:3,3]=[-128.,-144.,-84.]
    nib.save(nib.Nifti1Image(volume,affine),OUT/'T1_in_EPI_space.nii.gz')
    # A same-grid anatomical copy is only used for visual registration QC.
    low=sitk.Resample(moving,fixed,tx,sitk.sitkLinear,0.,sitk.sitkFloat32)
    nib.save(nib.Nifti1Image(sitk.GetArrayFromImage(low).transpose(2,1,0),epi.affine),OUT/'T1_QC_3mm.nii.gz')
    info=dict(source_T1=str(RAW),source_T1_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest(),
        source_T1_shape=list(t1.shape),source_T1_spacing_mm=list(nib.affines.voxel_sizes(t1.affine)),
        fixed_epi=str(EPI),transform='Euler3D rigid, 6 degrees of freedom',
        transform_direction='EPI LPS physical points to T1 LPS physical points',
        parameters=list(tx.GetParameters()),fixed_parameters=list(tx.GetFixedParameters()),
        metric='negative Mattes mutual information, 50 histogram bins',
        metric_before=metric0,metric_after=metric1,coarse_optimizer_stop=coarse_stop,
        gradient_refine_stop=refine_stop,optimizer_stop=polish.GetOptimizerStopConditionDescription(),
        iteration_count=len(iterations),display_T1_shape=list(volume.shape),display_T1_affine=affine.tolist(),
        output_spacing_mm=[1,1,3],effect_maps_resampled_on_disk=False)
    (OUT/'registration_manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info,indent=2),flush=True)


if __name__=='__main__':run()
