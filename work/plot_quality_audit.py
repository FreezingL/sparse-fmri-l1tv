from pathlib import Path
import csv,json,sys,hashlib,zipfile,ast
import numpy as np,nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/quality_audit';SOURCE=ROOT/'outputs/real_demo/results'
sys.path.insert(0,str(ROOT/'outputs/math_demo'))
from solvers import Grid
audit=json.loads((OUT/'audit_summary.json').read_text())
source=json.loads((SOURCE/'summary.json').read_text())
maskimg=nib.load(SOURCE/'analysis_mask.nii.gz');mask=maskimg.get_fdata()>0
g=Grid(mask.shape,(6.,6.,6.),mask)
original_metrics={}
for key,name in [('GLM','glm'),('L1','l1'),('ADMM','l1tv_admm'),('PDHG','l1tv_pdhg')]:
    a=nib.load(SOURCE/f'{name}_effect_psc.nii.gz').get_fdata()[mask]
    original_metrics[key]=dict(n=len(a),positive_ge1=int(np.sum(a>=1)),absolute_ge1=int(np.sum(abs(a)>=1)),
        mean_abs_beta=float(np.mean(abs(a))),max_abs_beta=float(np.max(abs(a))),
        isotropic_tv=float(np.linalg.norm(g.D(a),axis=0).sum()))
variants=[dict(variant='original',n_voxels=int(mask.sum()),metrics=original_metrics,
              solver_agreement=dict(relative_l2=source['agreement']['relative_norm_difference']),
              solvers=dict(ADMM=dict(first_common_tolerance_iteration=4105),PDHG=dict(first_common_tolerance_iteration=2495)))]
for name in ['T1_coverage','eroded_6mm']:
    variants.append(json.loads((OUT/name/'summary.json').read_text()))
table=[]
for v in variants:
    a=v['metrics']['ADMM'];l=v['metrics']['L1']
    table.append(dict(domain=v['variant'],n_voxels=v['n_voxels'],GLM_max_abs_psc=v['metrics']['GLM']['max_abs_beta'],
        L1TV_positive_ge1=a['positive_ge1'],L1TV_absolute_ge1=a['absolute_ge1'],
        L1TV_fraction_abs_ge1=a['absolute_ge1']/v['n_voxels'],L1TV_mean_abs_psc=a['mean_abs_beta'],
        paired_TV_reduction_vs_L1=1-a['isotropic_tv']/l['isotropic_tv'],
        solver_relative_l2=v['solver_agreement']['relative_l2'],
        ADMM_first_pass=v['solvers']['ADMM']['first_common_tolerance_iteration'],
        PDHG_first_pass=v['solvers']['PDHG']['first_common_tolerance_iteration']))
with (OUT/'sensitivity_comparison.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
mean=nib.load(SOURCE/'mean_bold.nii.gz').get_fdata()
eroded=nib.load(OUT/'eroded_6mm_mask.nii.gz').get_fdata()>0
covered=nib.load(OUT/'T1_coverage_mask.nii.gz').get_fdata()>0
extent=(-99.,93.,-96.,96.)
fig,axes=plt.subplots(1,3,figsize=(12,4.6))
fig.subplots_adjust(left=.015,right=.985,bottom=.17,top=.84,wspace=.025)
for ax,z in zip(axes,[-42,-30,18]):
    k=int(round((z-maskimg.affine[2,3])/6))
    ax.imshow(mean[:,:,k].T,origin='lower',extent=extent,cmap='gray',vmin=0,vmax=np.percentile(mean[mask],99))
    if mask[:,:,k].any():ax.contour(mask[:,:,k].T,levels=[.5],colors=['#00c7df'],linewidths=.9,origin='lower',extent=extent)
    if eroded[:,:,k].any():ax.contour(eroded[:,:,k].T,levels=[.5],colors=['#f59e0b'],linewidths=.9,origin='lower',extent=extent)
    outside=mask[:,:,k]&~covered[:,:,k]
    ax.imshow(np.ma.masked_where(~outside.T,np.ones(outside.T.shape)),origin='lower',extent=extent,cmap='Purples',vmin=0,vmax=1,alpha=.65)
    for point in audit['diagnostic_voxels'][:2]:
        if point['epi_RAS_mm'][2]==z:
            xx,yy,_=point['epi_RAS_mm'];ax.scatter([xx],[yy],marker='x',s=70,color='#ff2e42',linewidth=2)
    ax.set(title=f'Individual EPI z={z} mm');ax.axis('off');ax.invert_xaxis()
fig.suptitle('Spatial QC: original mask, one-voxel erosion and original T1 coverage',y=.98)
fig.legend(handles=[Line2D([0],[0],color='#00c7df',label='Original computational mask'),
                    Line2D([0],[0],color='#f59e0b',label='Eroded mask'),
                    Line2D([0],[0],color='#9853af',lw=5,label='Outside acquired T1 field of view'),
                    Line2D([0],[0],marker='x',ls='',color='#ff2e42',label='Selected coefficient extreme')],
           loc='lower center',ncol=2,fontsize=8)
fig.savefig(OUT/'03_mask_geometry.png',dpi=200);plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for ax,v in zip(axes,variants):
    original=v['variant']=='original'
    folder=SOURCE if original else OUT/v['variant']
    for solver,color in [('admm','#117a65'),('pdhg','#ca6f1e')]:
        path=folder/(solver+'_history.csv')
        with path.open() as f:history=list(csv.DictReader(f))
        ax.loglog([int(float(r['iteration'])) for r in history],
                  np.maximum([float(r['relative_gap']) for r in history],1e-14),label=solver.upper(),color=color)
    ax.axhline(1e-6,color='gray',ls='--',lw=1)
    ax.set(title=f"{v['variant']} ({v['n_voxels']:,} voxels)",xlabel='Iteration',ylabel='Common relative gap')
    ax.grid(alpha=.2,which='both');ax.legend(fontsize=8)
fig.suptitle('Three distinct spatial domains | compare solvers within each panel')
fig.savefig(OUT/'04_mask_solver_convergence.png',dpi=180);plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
names=['Original','T1 coverage','Eroded 6 mm']
for model,color in [('GLM','#6c7a89'),('L1','#3498db'),('ADMM','#117864')]:
    values=[v['metrics'][model]['absolute_ge1']/v['n_voxels']*100 for v in variants]
    axes[0].plot(names,values,marker='o',color=color,label=model if model!='ADMM' else 'L1 + TV')
axes[0].set(ylabel='Percent of domain with |beta| >= 1%',title='Display-size threshold, not significance');axes[0].legend()
for model,color in [('GLM','#6c7a89'),('L1','#3498db'),('ADMM','#117864')]:
    values=[v['metrics'][model]['isotropic_tv']/v['metrics']['GLM']['isotropic_tv'] for v in variants]
    axes[1].plot(names,values,marker='o',color=color,label=model if model!='ADMM' else 'L1 + TV')
axes[1].set(ylabel='TV / GLM TV in the same domain',title='Spatial regularization effect persists');axes[1].legend()
for ax in axes:ax.grid(alpha=.2)
fig.savefig(OUT/'05_mask_model_sensitivity.png',dpi=200);plt.close(fig)


print('Quality comparison table and figures saved to',OUT)
