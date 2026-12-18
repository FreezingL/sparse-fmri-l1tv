"""T1-backed displays of the saved GLM/L1/TV estimates, without model refitting."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import hashlib,json
import numpy as np
import nibabel as nib
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

HERE=Path(__file__).resolve().parent
INPUT=HERE.parent/'real_demo/results'
NAMES=['glm_effect_psc.nii.gz','l1_effect_psc.nii.gz','l1tv_admm_effect_psc.nii.gz','l1tv_pdhg_effect_psc.nii.gz']
TITLES=['GLM','GLM + L1','GLM + L1 + TV (ADMM)','GLM + L1 + TV (PDHG)']
LETTERS='ABCD'
SLICES=list(range(-12,55,6))
THRESHOLD=1.0


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    files=[INPUT/n for n in NAMES];hashes={p.name:sha(p) for p in files}
    t1=nib.load(HERE/'T1_in_EPI_space.nii.gz');anatomy=t1.get_fdata(dtype=np.float32)
    maps=[nib.load(p) for p in files];arrays=[a.get_fdata() for a in maps]
    mask_img=nib.load(INPUT/'analysis_mask.nii.gz');mask=mask_img.get_fdata()>0
    for a in maps:
        np.testing.assert_allclose(a.affine,mask_img.affine,atol=1e-10);assert a.shape==mask.shape
    x,y=np.meshgrid(np.arange(-105.,106.),np.arange(-110.,136.),indexing='ij')
    extent=(-105.5,105.5,-110.5,135.5)
    invt=np.linalg.inv(t1.affine);inve=np.linalg.inv(maps[0].affine)
    vmax=float(np.percentile(anatomy[anatomy>0],99.3))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})

    def plane(z):
        points=np.stack([x.ravel(),y.ravel(),np.full(x.size,z),np.ones(x.size)])
        ac=(invt@points)[:3];ec=(inve@points)[:3]
        base=ndimage.map_coordinates(anatomy,ac,order=1,mode='constant',cval=0).reshape(x.shape).T
        mk=ndimage.map_coordinates(mask.astype(float),ec,order=0,mode='constant',cval=0).reshape(x.shape).T>.5
        values=[ndimage.map_coordinates(a,ec,order=0,mode='constant',cval=0).reshape(x.shape).T for a in arrays]
        # Conservative head silhouette for display, not a brain tissue segmentation.
        head=ndimage.binary_fill_holes(ndimage.binary_closing(base>.06*vmax,iterations=1))
        labels,n=ndimage.label(head)
        if n:
            counts=np.bincount(labels.ravel());counts[0]=0;head=labels==counts.argmax()
        return base,mk&head,values
    planes={float(z):plane(z) for z in set(SLICES+[0,18,36])}

    def draw(ax,index,z,style='hot',title=True,coordinate=False):
        base,mk,values=planes[float(z)];v=values[index]
        ax.set_facecolor('black')
        ax.imshow(base,origin='lower',extent=extent,cmap='gray',vmin=0,vmax=vmax,interpolation='nearest')
        if style=='hot':
            visible=mk&(v>=THRESHOLD);cm=plt.get_cmap('autumn');norm=Normalize(THRESHOLD,2,clip=True);opacity=.95
        elif style=='signed':
            visible=mk&(np.abs(v)>=THRESHOLD);cm=plt.get_cmap('RdBu_r');norm=Normalize(-2,2,clip=True);opacity=.95
        else:
            visible=mk;cm=plt.get_cmap('RdBu_r');norm=Normalize(-2,2,clip=True);opacity=.35
        color=cm(norm(v));color[...,3]=opacity*visible
        ax.imshow(color,origin='lower',extent=extent,interpolation='nearest')
        ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.invert_xaxis();ax.axis('off')
        if title:ax.set_title(f'({LETTERS[index]}) {TITLES[index]}',color='white',fontsize=12,pad=8)
        ax.text(.02,.96,'R',transform=ax.transAxes,color='white',ha='left',va='top',fontsize=9)
        ax.text(.98,.96,'L',transform=ax.transAxes,color='white',ha='right',va='top',fontsize=9)
        if coordinate:ax.text(.035,.025,f'{z:+g} mm',transform=ax.transAxes,color='white',fontsize=10,ha='left',va='bottom')

    def cb(fig,rect,style):
        if style=='hot':cm='autumn';lo,hi=THRESHOLD,2;ticks=[1,1.25,1.5,1.75,2];extend='max';label='Positive task effect (% of temporal mean)'
        else:cm='RdBu_r';lo,hi=-2,2;ticks=[-2,-1,0,1,2];extend='both';label='Task effect (% of temporal mean)'
        cax=fig.add_axes(rect)
        bar=fig.colorbar(ScalarMappable(norm=Normalize(lo,hi),cmap=cm),cax=cax,ticks=ticks,extend=extend)
        bar.set_label(label,color='white',fontsize=10,labelpad=8);bar.ax.tick_params(colors='white',labelsize=9)
        bar.outline.set_edgecolor('white')

    def save(fig,name):
        fig.savefig(HERE/f'{name}.png',dpi=300,facecolor='black')
        fig.savefig(HERE/f'{name}.pdf',dpi=300,facecolor='black')
        plt.close(fig)

    for style,extra in [('hot','Positive effects shown at β ≥ 1% for display'),('signed','Signed effects shown at |β| ≥ 1% for display'),('unthresholded','Unthresholded effects with constant overlay opacity 0.35')]:
        fig,axes=plt.subplots(2,2,figsize=(9.3,9.2),facecolor='black')
        fig.subplots_adjust(left=.015,right=.845,top=.875,bottom=.10,hspace=.14,wspace=.025)
        for i,ax in enumerate(axes.ravel()):draw(ax,i,18,style)
        fig.suptitle('Task fMRI effects on aligned T1 anatomy',color='white',fontsize=17,y=.975)
        fig.text(.435,.93,'Same axial slice at z = 18 mm in individual EPI space',color='white',ha='center',fontsize=11)
        cb(fig,[.885,.25,.023,.47],style)
        fig.text(.435,.055,extra,color='white',ha='center',fontsize=10)
        fig.text(.435,.023,'6 mm effect estimates. Display thresholds do not indicate statistical significance.',color='#dddddd',ha='center',fontsize=9)
        save(fig,'Figure2_T1_'+style+'_2x2')

    fig,axes=plt.subplots(1,4,figsize=(18,5.3),facecolor='black')
    fig.subplots_adjust(left=.015,right=.925,top=.80,bottom=.135,wspace=.025)
    for i,ax in enumerate(axes):draw(ax,i,18,'hot')
    fig.suptitle('Task fMRI effects on aligned T1 anatomy',color='white',fontsize=17,y=.96)
    fig.text(.46,.865,'Positive effects β ≥ 1%  ·  Same z = 18 mm slice and color scale',color='white',ha='center',fontsize=12)
    cb(fig,[.95,.24,.012,.43],'hot')
    fig.text(.46,.045,'Display threshold only. Individual EPI coordinates. Effect-map resolution remains 6 mm.',color='#dddddd',ha='center',fontsize=10)
    save(fig,'Figure2_T1_hot_1x4')

    for method in range(4):
        fig,axes=plt.subplots(3,4,figsize=(11.5,9.2),facecolor='black')
        fig.subplots_adjust(left=.015,right=.91,top=.88,bottom=.065,hspace=.025,wspace=.025)
        for ax,z in zip(axes.ravel(),SLICES):draw(ax,method,z,'hot',title=False,coordinate=True)
        fig.suptitle(f'({LETTERS[method]}) {TITLES[method]}',color='white',fontsize=17,y=.974)
        fig.text(.465,.93,'Aligned T1 background  ·  Positive effect display β ≥ 1%',color='white',ha='center',fontsize=11)
        cb(fig,[.94,.28,.018,.42],'hot')
        fig.text(.465,.022,'Slice labels are individual EPI coordinates, not MNI coordinates. No significance threshold is applied.',ha='center',color='#dddddd',fontsize=9)
        save(fig,f'Figure2_T1_hot_montage_{LETTERS[method]}')

    # Registration QC: broad EPI intensity contours are an inspection aid only.
    epi=nib.load(HERE.parent/'figure2_updated/mean_epi_display_3mm.nii.gz');ed=epi.get_fdata();ie=np.linalg.inv(epi.affine)
    fig,axes=plt.subplots(2,3,figsize=(11,8),facecolor='black')
    fig.subplots_adjust(left=.02,right=.98,top=.84,bottom=.07,hspace=.05,wspace=.025)
    for col,z in enumerate([0,18,36]):
        base,_,_=planes[float(z)]
        points=np.stack([x.ravel(),y.ravel(),np.full(x.size,z),np.ones(x.size)])
        e=ndimage.map_coordinates(ed,(ie@points)[:3],order=1,mode='constant',cval=0).reshape(x.shape).T
        for row in range(2):
            ax=axes[row,col];ax.set_facecolor('black')
            a=base if row==0 else e
            ax.imshow(a,origin='lower',extent=extent,cmap='gray',vmin=0,vmax=vmax if row==0 else np.percentile(ed[ed>0],99))
            if row==0:ax.contour(e,levels=[.2*np.percentile(ed[ed>0],98)],colors=['#00d5ff'],linewidths=.55,origin='lower',extent=extent)
            ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.invert_xaxis();ax.axis('off')
            if row==0:ax.set_title(f'z = {z} mm',color='white',fontsize=12)
    fig.suptitle('Coregistration QC',color='white',fontsize=16,y=.975)
    fig.text(.5,.915,'Top: aligned T1 with EPI contours. Bottom: corresponding mean EPI.',color='white',ha='center',fontsize=11)
    fig.text(.5,.025,'Visual alignment check only; no landmark-based registration accuracy was estimated.',color='#dddddd',ha='center',fontsize=10)
    save(fig,'Coregistration_QC')

    assert hashes=={p.name:sha(p) for p in files}
    original=json.loads((HERE.parent/'figure2_updated/figure2_manifest.json').read_text())
    assert all(hashes[Path(p).name]==h for p,h in original['input_files'].items())
    manifest=dict(input_coefficients_sha256=hashes,coefficients_unchanged=True,models_refitted=False,
        display_anatomy='actual subject T1 rigidly coregistered to EPI physical frame',
        T1_source_resolution_mm=[1,1,3],effect_resolution_mm=[6,6,6],display_sampling_xy_mm=1,
        primary_positive_display_threshold_psc=THRESHOLD,primary_color_range_psc=[THRESHOLD,2],
        signed_display_threshold_abs_psc=THRESHOLD,signed_color_range_psc=[-2,2],
        threshold_interpretation='illustrative effect-size display cutoff, not p, t, z, FWE or FDR inference',
        negative_effects_in_primary='not displayed; see signed companion',
        main_slice_epi_mm=18,montage_slices_epi_mm=SLICES,orientation='radiological, R on left and L on right',
        T1_interpolation='linear, display resampling',effect_interpolation='nearest, display only',
        primary_opacity=.95,unthresholded_opacity=.35)
    manifest['display_mask']='common analysis mask intersected with a conservative T1 head silhouette, identical across methods'
    (HERE/'visualization_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('T1 figures saved; coefficients and previous source hashes unchanged',flush=True)


if __name__=='__main__':main()
