"""Render saved effect maps without refitting or changing their coefficients.

python create_figure2.py --input ../real_demo/results --native-cache ../../work/data/spm_auditory
Native-cache is optional. Without it, use the supplied matching 6 mm mean EPI.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

NAMES=['glm_effect_psc.nii.gz','l1_effect_psc.nii.gz',
       'l1tv_admm_effect_psc.nii.gz','l1tv_pdhg_effect_psc.nii.gz']
TITLES=['GLM','GLM + L1','GLM + L1 + TV (ADMM)','GLM + L1 + TV (PDHG)']
LETTERS=['A','B','C','D']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def native_mean(cache):
    """Reapply saved rigid transforms for a display background, not a new fit."""
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    raw=cache/'MoAEpilot/sub-01/func/sub-01_task-auditory_bold.nii'
    im=nib.as_closest_canonical(nib.load(raw))
    array=im.get_fdata(dtype=np.float32)
    affine=im.affine
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    lps=np.diag([-1.,-1.,1.])
    def image(a):
        v=sitk.GetImageFromArray(np.asarray(a,np.float32).transpose(2,1,0))
        v.SetSpacing(tuple(spacing));v.SetOrigin(tuple(lps@affine[:3,3]))
        v.SetDirection(tuple((lps@affine[:3,:3]/spacing).ravel()))
        return v
    reference=image(array[...,42]);mean=np.zeros(array.shape[:3],np.float64)
    for t in range(array.shape[3]):
        tx=sitk.ReadTransform(str(cache/'rigid_transforms'/f'volume_{t:03d}.tfm'))
        aligned=sitk.Resample(image(array[...,t]),reference,tx,sitk.sitkLinear,0.,sitk.sitkFloat32)
        mean+=sitk.GetArrayFromImage(aligned).transpose(2,1,0)/array.shape[3]
    return nib.Nifti1Image(mean.astype(np.float32),affine)


def main():
    parser=argparse.ArgumentParser()
    here=Path(__file__).resolve().parent
    parser.add_argument('--input',type=Path,default=here.parent/'real_demo/results')
    parser.add_argument('--out',type=Path,default=here)
    parser.add_argument('--native-cache',type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    files=[args.input/n for n in NAMES]
    hashes={p.name:sha(p) for p in files}
    mean=nib.load(args.input/'mean_bold.nii.gz')
    mask=nib.load(args.input/'analysis_mask.nii.gz')
    images=[nib.load(p) for p in files]
    for im in images+[mask]:
        assert im.shape==mean.shape
        np.testing.assert_allclose(im.affine,mean.affine,atol=1e-10)
    assert nib.aff2axcodes(mean.affine)==('R','A','S')
    assert np.allclose(mean.affine[:3,:3],np.diag([6.,6.,6.]))
    background=mean
    native_path=args.out/'mean_epi_display_3mm.nii.gz'
    if args.native_cache is not None:
        background=native_mean(args.native_cache)
        nib.save(background,native_path)
        print('Prepared native 3 mm background using existing rigid transforms',flush=True)
    elif native_path.exists():
        background=nib.load(native_path)
    assert nib.aff2axcodes(background.affine)==('R','A','S')

    # All figures use the same display lattice and crop. Only displayed copies
    # are linearly interpolated; input files and original coefficient grids stay fixed.
    xs=np.arange(-96.,96.+1e-8,1.)
    ys=np.arange(-96.,102.+1e-8,1.)
    xx,yy=np.meshgrid(xs,ys,indexing='ij')
    extent=(xs[0]-.5,xs[-1]+.5,ys[0]-.5,ys[-1]+.5)
    bg=background.get_fdata(dtype=np.float32)
    effects=[im.get_fdata(dtype=np.float64) for im in images]
    mk=mask.get_fdata()>0
    invbg=np.linalg.inv(background.affine);inveffect=np.linalg.inv(mean.affine)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    cmap=plt.get_cmap('RdBu_r');norm=Normalize(-2,2,clip=True)
    bgmax=float(np.percentile(bg[bg>0],99.))
    bgnorm=Normalize(0,bgmax,clip=True)
    opacity=.64

    def samples(z):
        world=np.stack([xx.ravel(),yy.ravel(),np.full(xx.size,z),np.ones(xx.size)])
        bc=(invbg@world)[:3]
        ec=(inveffect@world)[:3]
        anatomical=ndimage.map_coordinates(bg,bc,order=1,mode='constant',cval=0).reshape(xx.shape).T
        # The overlay is clipped to the original analysis mask, with no effect threshold.
        active=ndimage.map_coordinates(mk.astype(float),ec,order=0,mode='constant',cval=0).reshape(xx.shape).T>.5
        values=[ndimage.map_coordinates(a,ec,order=1,mode='nearest').reshape(xx.shape).T for a in effects]
        brain=anatomical>bgmax*.09
        labels,n=ndimage.label(ndimage.binary_fill_holes(brain))
        if n:
            counts=np.bincount(labels.ravel());counts[0]=0
            brain=labels==counts.argmax()
        return anatomical,active,values,brain

    planes={z:samples(z) for z in (0.,18.,36.)}
    def draw(ax,index,z=18.,panel=True):
        anatomical,active,values,brain=planes[z]
        ax.set_facecolor('white')
        bg_rgba=plt.get_cmap('gray')(bgnorm(anatomical));bg_rgba[...,3]=brain
        ax.imshow(bg_rgba,origin='lower',extent=extent,interpolation='nearest')
        color=cmap(norm(values[index]));color[...,3]=opacity*active
        ax.imshow(color,origin='lower',extent=extent,interpolation='nearest')
        # Side markers follow the RAS+ neurological display, x increasing L to R.
        markers=dict(va='center',fontsize=10,color='#333333',path_effects=[pe.withStroke(linewidth=2.5,foreground='white')])
        ax.text(.015,.52,'L',transform=ax.transAxes,ha='left',**markers)
        ax.text(.985,.52,'R',transform=ax.transAxes,ha='right',**markers)
        if panel:ax.set_title(f'({LETTERS[index]}) {TITLES[index]}',fontsize=12,pad=7)
        ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.set_aspect('equal');ax.axis('off')
    def colorbar(fig,cax):
        cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,ticks=[-2,-1,0,1,2])
        cb.set_label('Task effect (% of temporal mean)',fontsize=11,labelpad=9)
        cb.ax.tick_params(labelsize=10)
    def export(fig,name):
        fig.savefig(args.out/f'{name}.png',dpi=300,facecolor='white')
        fig.savefig(args.out/f'{name}.pdf',dpi=300,facecolor='white')
        fig.savefig(args.out/f'{name}.svg',dpi=300,facecolor='white')
        plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(9.2,9.1))
    fig.subplots_adjust(left=.025,right=.84,top=.90,bottom=.075,hspace=.13,wspace=.035)
    for i,ax in enumerate(axes.ravel()):draw(ax,i)
    fig.suptitle('Figure 2. Comparison of task fMRI effect maps',fontsize=16,y=.973)
    fig.text(.435,.929,'Individual EPI space  •  Axial z = 18 mm  •  Shared color scale',ha='center',fontsize=11,color='#444444')
    colorbar(fig,fig.add_axes([.875,.23,.025,.53]))
    fig.text(.435,.025,'Unthresholded effects. Display interpolation only; estimated maps remain at 6 mm.',ha='center',fontsize=10,color='#555555')
    export(fig,'Figure2_2x2')

    fig,axes=plt.subplots(1,4,figsize=(17.8,5.1))
    fig.subplots_adjust(left=.015,right=.925,top=.80,bottom=.12,wspace=.035)
    for i,ax in enumerate(axes):draw(ax,i)
    fig.suptitle('Figure 2. Comparison of task fMRI effect maps',fontsize=17,y=.965)
    fig.text(.47,.875,'Same subject, slice and color scale  •  z = 18 mm in individual EPI space',ha='center',fontsize=12,color='#444444')
    colorbar(fig,fig.add_axes([.948,.22,.012,.49]))
    fig.text(.47,.045,'Unthresholded effects over the aligned mean EPI. Native effect-map resolution: 6 mm.',ha='center',fontsize=11,color='#555555')
    export(fig,'Figure2_1x4')

    fig,axes=plt.subplots(4,3,figsize=(10.5,13.0))
    fig.subplots_adjust(left=.12,right=.85,top=.91,bottom=.055,hspace=.12,wspace=.045)
    for row in range(4):
        for col,z in enumerate((0.,18.,36.)):
            draw(axes[row,col],row,z,panel=False)
            if row==0:axes[row,col].set_title(f'z = {z:g} mm',fontsize=13,pad=9)
        axes[row,0].text(-.13,.5,f'({LETTERS[row]}) {TITLES[row]}',transform=axes[row,0].transAxes,
                          rotation=90,ha='right',va='center',fontsize=12)
    fig.suptitle('Comparison across axial slices',fontsize=17,y=.972)
    fig.text(.48,.937,'Individual EPI space  •  Identical slices and display settings across methods',ha='center',fontsize=11,color='#444444')
    colorbar(fig,fig.add_axes([.89,.26,.021,.47]))
    fig.text(.48,.018,'Unthresholded effect maps; these coordinates are not MNI atlas coordinates.',ha='center',fontsize=10,color='#555555')
    export(fig,'Figure2_multislice')

    for i in range(4):
        fig,ax=plt.subplots(figsize=(5.3,5.0));fig.subplots_adjust(left=.025,right=.83,top=.89,bottom=.06)
        draw(ax,i);colorbar(fig,fig.add_axes([.88,.20,.025,.60]))
        fig.text(.43,.025,'Axial z = 18 mm in individual EPI space',ha='center',fontsize=10)
        export(fig,f'Figure2_{LETTERS[i]}')

    assert hashes=={p.name:sha(p) for p in files},'Input coefficient files changed'
    manifest=dict(input_files={str(p.resolve()):hashes[p.name] for p in files},
        affine=mean.affine.tolist(),input_shape=list(mean.shape),effect_spacing_mm=[6.,6.,6.],
        background_spacing_mm=nib.affines.voxel_sizes(background.affine).tolist(),
        background_method='Aligned 3 mm mean from existing transforms' if background is not mean else 'Existing 6 mm mean EPI',
        slices_mm=[0,18,36],main_slice_mm=18,color_range=[-2,2],cmap='RdBu_r',
        constant_overlay_opacity=opacity,threshold=None,display_sampling_mm=1,
        interpolation='linear, display only',mask_interpolation='nearest',input_files_unchanged=True,
        display_extent_mm=list(extent),
        interpretation='unthresholded effect estimates, no significance claim',
        clipped_fraction_in_mask={NAMES[i]:float(np.mean(np.abs(effects[i][mk])>2)) for i in range(4)})
    (args.out/'figure2_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Created figures; source maps unchanged. Folder:',args.out.resolve())


if __name__=='__main__':main()
