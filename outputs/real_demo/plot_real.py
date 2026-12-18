"""Scientific figures for the audited single-subject demonstration."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from solvers import soft


def make_plots(prob,mask,mean,prep,events,x,times,c,ad,pd,out):
    out=Path(out)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,1,figsize=(11,8),layout='constrained')
    for event in events:
        onset=float(event['onset']);duration=float(event['duration'])
        for ax in axes:ax.axvspan(onset,onset+duration,color='#f7dc6f',alpha=.3)
    axes[0].plot(times,x,color='#1f618d',label='Unit-area double-gamma HRF regressor')
    axes[0].set(ylabel='Task regressor',title='84 stored scans; seven 42 s listening blocks; no additional discard')
    axes[0].legend(fontsize=8)
    motion_lines=axes[1].plot(times,prep['motion'][:,3:]);axes[1].set(ylabel='Translation (mm)')
    axes[1].legend(motion_lines,['x','y','z'],fontsize=8,ncol=3)
    axes[2].plot(times,prep['ncc_before'],label='Before realignment')
    axes[2].plot(times,prep['ncc_after'],label='After realignment')
    axes[2].set(ylabel='Correlation to reference',xlabel='Time from first stored volume (s)')
    axes[2].legend(fontsize=8)
    fig.savefig(out/'01_timing_motion_qc.png',dpi=170);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for r,color in [(ad,'#117a65'),(pd,'#ca6f1e')]:
        h=r['history'];k=[v['iteration'] for v in h]
        axes[0].loglog(k,np.maximum([v['relative_gap'] for v in h],1e-15),color=color,label=r['label'])
        axes[1].loglog(k,np.maximum([v['kkt_residual'] for v in h],1e-15),color=color,label=r['label'])
    for key,name in [('primal_residual','ADMM primal'),('dual_residual','ADMM dual')]:
        axes[2].loglog([v['iteration'] for v in ad['history']],np.maximum([v[key] for v in ad['history']],1e-15),label=name)
    axes[0].axhline(1e-6,color='gray',ls='--',lw=1)
    axes[1].axhline(1e-5,color='gray',ls='--',lw=1)
    for ax,title in zip(axes,['Common relative gap','Common KKT residual','ADMM split residuals']):
        ax.set(title=title,xlabel='Iteration');ax.grid(alpha=.2,which='both');ax.legend(fontsize=8)
    fig.suptitle('Same real-data L1 + TV objective | full trajectories shown; different run lengths')
    fig.savefig(out/'02_real_convergence.png',dpi=170);fig.savefig(out/'02_real_convergence.pdf');plt.close(fig)

    # Select three axial coordinates anatomically, independently of fitted effects.
    affine=prep['affine'];zcoords=np.array([0.,18.,36.])
    zs=[int(np.clip(round((z-affine[2,3])/affine[2,2]),0,mask.shape[2]-1)) for z in zcoords]
    estimates=[prob.b,soft(prob.b,prob.l1/prob.alpha),ad['x'],pd['x']]
    names=['GLM','GLM + L1','GLM + L1 + TV (ADMM)','GLM + L1 + TV (PDHG)']
    # Symmetric common scale selected once from all model coefficients.
    limit=max(.5,float(np.percentile(np.abs(np.concatenate(estimates)),98)))
    fig,axes=plt.subplots(4,3,figsize=(10,11),layout='constrained')
    for row,(values,name) in enumerate(zip(estimates,names)):
        full=np.zeros(mask.shape);full[mask]=values
        for col,z in enumerate(zs):
            ax=axes[row,col]
            ax.imshow(mean[:,:,z].T,origin='lower',cmap='gray',vmin=0,vmax=np.percentile(mean[mask],99))
            overlay=np.ma.array(full[:,:,z].T,mask=~mask[:,:,z].T)
            im=ax.imshow(overlay,origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit,alpha=.88)
            if row==0:ax.set_title(f'EPI coordinate z={affine[2,3]+z*affine[2,2]:.0f} mm')
            if col==0:ax.set_ylabel(name,fontsize=9)
            ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.6,label='Effect (% of temporal mean; common scale)')
    fig.suptitle('Individual EPI space, 6 mm | RAS+ axes (left-to-right: L to R)\nUnthresholded effect maps; coordinates are not MNI atlas coordinates')
    fig.savefig(out/'03_real_effect_maps.png',dpi=170);plt.close(fig)

    z=zs[1]
    fig,axes=plt.subplots(2,2,figsize=(8,7),layout='constrained')
    for ax,values,name in zip(axes.ravel(),estimates,names):
        full=np.zeros(mask.shape);full[mask]=values
        ax.imshow(mean[:,:,z].T,origin='lower',cmap='gray',vmin=0,vmax=np.percentile(mean[mask],99))
        im=ax.imshow(np.ma.array(full[:,:,z].T,mask=~mask[:,:,z].T),origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit,alpha=.88)
        ax.set_title(name,fontsize=11);ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.72,label='Effect (% of temporal mean)')
    fig.suptitle('Single subject, 6 mm EPI space, z=18 mm\nUnthresholded maps with one common color scale',fontsize=12)
    fig.savefig(out/'05_report_effect_maps.png',dpi=200);plt.close(fig)

    diff=ad['x']-pd['x']
    full=np.zeros(mask.shape);full[mask]=diff
    fig,axes=plt.subplots(1,3,figsize=(10,3.7),layout='constrained')
    limit=max(1e-12,float(np.max(np.abs(diff))))
    for ax,z in zip(axes,zs):
        im=ax.imshow(np.ma.array(full[:,:,z].T,mask=~mask[:,:,z].T),origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set(title=f'EPI z={affine[2,3]+z*affine[2,2]:.0f} mm');ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(im,ax=axes,label='ADMM minus PDHG (percentage points)',shrink=.8)
    fig.suptitle('Solver agreement: separate difference scale')
    fig.savefig(out/'04_solver_difference.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    raise SystemExit('Run through run_real.py to use the audited input and estimates.')
