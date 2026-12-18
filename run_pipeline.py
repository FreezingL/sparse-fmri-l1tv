"""Run stages from any working directory using the active Python environment.

Scientific dependencies: numpy, scipy, nibabel, SimpleITK, matplotlib.
Examples: python run_pipeline.py math; python run_pipeline.py all.
The real stage downloads the pinned public SPM archive into work/data locally.
anatomy requires real; audit requires real and anatomy; figures requires anatomy.
weighted (noise-weighted extension, needs nilearn) requires real, anatomy and audit.
The other scripts in work include historical document and layout utilities.
Those utilities require their original document inputs; some require Windows/Office.
They are not additional numerical experiments and are not called by this pipeline.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage',choices=['math','real','anatomy','audit','figures','weighted','all'])
    args=parser.parse_args()
    env=os.environ.copy()
    env['BIOE485_WORKSPACE']=str(ROOT)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):env[key]='1'
    env.setdefault('MPLBACKEND','Agg')
    def run(script,*arguments):
        print('Running',script,flush=True)
        subprocess.run([sys.executable,str(ROOT/script),*map(str,arguments)],cwd=ROOT,env=env,check=True)
    def require(relative):
        if not (ROOT/relative).exists():
            parser.error('Missing '+relative+'; run the prerequisite stages first.')
    stages=['math','real','anatomy','audit','figures','weighted'] if args.stage=='all' else [args.stage]
    for stage in stages:
        if stage=='math':
            run('outputs/math_demo/run_demo.py')
            run('outputs/math_demo/verify_proofs.py')
        elif stage=='real':
            run('outputs/real_demo/run_real.py','--cache',ROOT/'work/data/spm_auditory')
        elif stage=='anatomy':
            require('outputs/real_demo/results/mean_bold.nii.gz')
            require('work/data/spm_auditory/MoAEpilot/sub-01/anat/sub-01_T1w.nii')
            run('outputs/figure2_updated/create_figure2.py','--native-cache',ROOT/'work/data/spm_auditory')
            run('outputs/figure2_t1/prepare_t1.py')
            run('outputs/figure2_t1/refine_nmi.py')
            run('outputs/figure2_t1/render_t1_figures.py')
        elif stage=='audit':
            require('outputs/figure2_t1/EPI_to_T1_rigid.tfm')
            require('work/data/spm_auditory/preprocessed_v1.npz')
            run('outputs/quality_audit/audit_timeseries.py')
            run('outputs/quality_audit/run_mask_sensitivity.py','T1_coverage')
            run('outputs/quality_audit/run_mask_sensitivity.py','eroded_6mm')
            run('work/plot_quality_audit.py')
        elif stage=='figures':
            require('outputs/figure2_t1/T1_in_EPI_space.nii.gz')
            run('work/report_combined_figure2.py')
        elif stage=='weighted':
            require('outputs/quality_audit/eroded_6mm_mask.nii.gz')
            for script in ('reference_glm.py','run_weighted.py','efficiency_sweep.py','run_highres.py','make_figures.py'):
                run('outputs/noise_weighted/'+script)

if __name__=='__main__':main()
