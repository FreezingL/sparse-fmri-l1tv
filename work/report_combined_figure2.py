"""Display the unchanged coefficient maps with unthresholded EPI and T1 views."""
from pathlib import Path
import json, hashlib
import numpy as np
import nibabel as nib
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/real_demo/results'
OUT=ROOT/'outputs/report_figures';OUT.mkdir(exist_ok=True)
names=['glm_effect_psc.nii.gz','l1_effect_psc.nii.gz','l1tv_admm_effect_psc.nii.gz','l1tv_pdhg_effect_psc.nii.gz']
titles=['GLM','GLM + L1','L1 + TV (ADMM)','L1 + TV (PDHG)']
images=[nib.load(SOURCE/n) for n in names]
hashes={n:hashlib.sha256((SOURCE/n).read_bytes()).hexdigest() for n in names}
mean=nib.load(SOURCE/'mean_bold.nii.gz')
mask_img=nib.load(SOURCE/'analysis_mask.nii.gz')
mask=mask_img.get_fdata()>0
t1=nib.load(ROOT/'outputs/figure2_t1/T1_in_EPI_space.nii.gz')
anatomy=t1.get_fdata(dtype=np.float32)
x,y=np.meshgrid(np.arange(-105.,106.),np.arange(-110.,136.),indexing='ij')
points=np.stack([x.ravel(),y.ravel(),np.full(x.size,18.),np.ones(x.size)])
extent=(-105.5,105.5,-110.5,135.5)
ec=(np.linalg.inv(mean.affine)@points)[:3]
tc=(np.linalg.inv(t1.affine)@points)[:3]
def sample(a,c,order):return ndimage.map_coordinates(a,c,order=order,mode='constant',cval=0).reshape(x.shape).T
epi=sample(mean.get_fdata(),ec,0)
base=sample(anatomy,tc,1)
mk=sample(mask.astype(float),ec,0)>.5
values=[sample(im.get_fdata(),ec,0) for im in images]
t1max=float(np.percentile(anatomy[anatomy>0],99.3))
head=ndimage.binary_fill_holes(ndimage.binary_closing(base>.06*t1max,iterations=1))
labels,n=ndimage.label(head)
if n:
 counts=np.bincount(labels.ravel());counts[0]=0;head=labels==counts.argmax()
hotmask=mk&head
epimax=float(np.percentile(mean.get_fdata()[mask],99))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'pdf.fonttype':42})
fig=plt.figure(figsize=(13,6.9),facecolor='white')
grid=fig.add_gridspec(2,5,left=.025,right=.935,bottom=.04,top=.91,
                     width_ratios=[1,1,1,1,.045],hspace=.24,wspace=.07)
for row in [0,1]:
 for col,(v,title) in enumerate(zip(values,titles)):
  ax=fig.add_subplot(grid[row,col]);ax.set_facecolor('black')
  ax.imshow(epi if row==0 else base,origin='lower',extent=extent,cmap='gray',vmin=0,
            vmax=epimax if row==0 else t1max,interpolation='nearest')
  if row==0:
   overlay=np.ma.array(v,mask=~mk)
   ax.imshow(overlay,origin='lower',extent=extent,cmap='RdBu_r',vmin=-2,vmax=2,alpha=.88,interpolation='nearest')
  else:
   rgba=plt.get_cmap('autumn')(Normalize(1,2,clip=True)(v))
   rgba[...,3]=.95*(hotmask&(v>=1))
   ax.imshow(rgba,origin='lower',extent=extent,interpolation='nearest')
  ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.invert_xaxis();ax.axis('off')
  ax.text(.025,.965,'R',color='white',transform=ax.transAxes,va='top',fontsize=11)
  ax.text(.975,.965,'L',color='white',transform=ax.transAxes,va='top',ha='right',fontsize=11)
  if row==0:ax.set_title(title,fontsize=14,pad=7)
 cax=fig.add_subplot(grid[row,4])
 norm=Normalize(-2,2) if row==0 else Normalize(1,2)
 cm='RdBu_r' if row==0 else 'autumn'
 bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=cax,extend='both' if row==0 else 'max')
 bar.set_ticks([-2,-1,0,1,2] if row==0 else [1,1.5,2]);bar.ax.tick_params(labelsize=12)
 bar.set_label('Effect (% of temporal mean)',fontsize=12,labelpad=8)
fig.text(.025,.98,'(A) Unthresholded effects on mean EPI',fontsize=15,va='top')
fig.text(.025,.475,'(B) Positive effects ≥ 1% on aligned T1',fontsize=15,va='bottom')
fig.savefig(OUT/'Figure2_EPI_T1_Comparison.png',dpi=250)
fig.savefig(OUT/'Figure2_EPI_T1_Comparison.pdf')
plt.close(fig)
assert hashes=={n:hashlib.sha256((SOURCE/n).read_bytes()).hexdigest() for n in names}
(OUT/'Figure2_manifest.json').write_text(json.dumps(dict(source_hashes=hashes,models_refitted=False,
    slice_epi_mm=18,coefficient_spacing_mm=6,orientation='radiological R left L right',
    top='unthresholded signed effects, common -2 to 2 scale, saturation outside range, opacity .88',
    bottom='positive effects >=1%, common 1 to 2 scale, saturation above 2, opacity .95',
    meaning='Display thresholds and color saturation only; no significance inference'),indent=2),encoding='utf-8')
print('Combined Figure 2 created; source coefficient maps unchanged.')
