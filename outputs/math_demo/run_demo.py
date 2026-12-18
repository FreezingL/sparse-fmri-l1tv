"""Run from any directory: python run_demo.py [--out results] [--iterations 4000]."""
import os
# Fix requested BLAS thread counts before NumPy import; actual runtime info is saved.
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import io
import json
import platform
from pathlib import Path
import contextlib
import sys
import numpy as np
from solvers import Grid, Problem, admm, pdhg, soft


def checks(problem):
    rng = np.random.default_rng(39)
    cases = [problem.grid, Grid((5, 6), (1.2, 2.3), rng.random((5, 6)) > .3),
             Grid((3, 4, 3), (1., 1.5, 2.))]
    errors = []
    for g in cases:
        x, p = rng.normal(size=g.v), rng.normal(size=(g.ndim, g.v))
        lhs, rhs = np.sum(g.D(x)*p), x @ g.DT(p)
        errors.append(abs(lhs-rhs) / max(1, abs(lhs), abs(rhs)))
        assert errors[-1] < 1e-12
        np.testing.assert_allclose(g.D(x).ravel(), g.dense_D() @ x, atol=1e-12)
        np.testing.assert_allclose(g.D(np.ones(g.v)), 0, atol=1e-12)
    tiny = Grid((4, 5))
    b = rng.normal(size=tiny.v)
    errors_l1 = {}
    # Proximal optimality for isotropic shrinkage: v-q=t*p, p in d||q||_2,1.
    v = rng.normal(size=(2, 20))
    v[:, :3] *= .001
    from solvers import shrink
    q = shrink(v, .3)
    subgradient = (v-q)/.3
    qnorm = np.linalg.norm(q, axis=0)
    active = qnorm > 1e-12
    np.testing.assert_allclose(subgradient[:, active], q[:, active]/qnorm[active], atol=1e-12)
    assert np.all(np.linalg.norm(subgradient[:, ~active], axis=0) <= 1+1e-12)
    # Nontrivial exact solution: spatial penalty disabled, L1 remains active.
    for l1 in (0., .08):
        p = Problem(tiny, b, alpha=.7, l1=l1, tv=0.)
        exact = soft(b, l1/p.alpha)
        for name, result in [('admm', admm(p, iterations=600)), ('pdhg', pdhg(p, iterations=600))]:
            err = float(np.linalg.norm(result['x']-exact))
            assert err < 1e-8
            errors_l1[f'{name}_l1_{l1}'] = err
    return dict(adjoint_relative_errors=errors, closed_form_errors=errors_l1,
                isotropic_shrinkage_subgradient_check='passed')


def save_plots(problem, truth, runs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 170})
    colors = ['#1f77b4', '#17a589', '#7866b5', '#e67e22', '#c0392b']
    floor = 1e-13  # Display only; raw CSV values are never clipped.
    def curve(ax, run, key, **kw):
        h = run['history']
        ax.loglog([r['iteration'] for r in h], np.maximum([r[key] for r in h], floor), **kw)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), layout='constrained')
    for run, c in zip(runs, colors):
        curve(axes[0], run, 'gap', label=run['label'], color=c)
        curve(axes[1], run, 'average_gap', label=run['label'], color=c)
    k = np.arange(1, len(runs[0]['history'])+1)
    anchor = runs[3]['history'][99]['average_gap']*100
    axes[1].loglog(k, anchor/k, 'k--', lw=1, label='1/k shape reference (not a bound)')
    for ax, title in zip(axes, ['Last-iterate certificate', 'Ergodic-average certificate']):
        ax.set(xlabel='Iteration', ylabel='Absolute primal-dual gap', title=title, ylim=(floor, None))
        ax.grid(alpha=.2, which='both')
        ax.legend(fontsize=8)
    fig.suptitle('Same L1 + isotropic TV objective | 16 x 16 | float64')
    fig.savefig(out/'01_common_gap.png'); fig.savefig(out/'01_common_gap.pdf'); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for run, c in zip(runs[:3], colors):
        curve(axes[0], run, 'primal_residual', color=c, label=run['label'])
        curve(axes[1], run, 'dual_residual', color=c, label=run['label'])
    for run, c in zip(runs, colors):
        curve(axes[2], run, 'kkt_residual', color=c, label=run['label'])
    for ax, title in zip(axes, ['ADMM primal feasibility ||r||', 'ADMM dual residual ||s||', 'Common normalized KKT residual']):
        ax.set(xlabel='Iteration', ylabel='Residual norm', title=title)
        ax.grid(alpha=.2, which='both'); ax.legend(fontsize=7)
    fig.savefig(out/'02_residuals.png'); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7), layout='constrained')
    imgs = [truth, problem.b, soft(problem.b, problem.l1/problem.alpha), runs[1]['x'], runs[3]['x'], runs[1]['x']-runs[3]['x']]
    titles = ['Synthetic truth', 'GLM effect estimate b', 'L1 closed-form estimate', 'L1 + TV: ADMM rho=1', 'L1 + TV: PDHG ratio=1', 'ADMM minus PDHG (separate scale)']
    for i, (ax, x, title) in enumerate(zip(axes.ravel(), imgs, titles)):
        limit = max(1e-14, float(np.max(np.abs(x)))) if i == 5 else 1.2
        im = ax.imshow(np.asarray(x).reshape(problem.grid.shape), cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
        if i in (4, 5): fig.colorbar(im, ax=ax, shrink=.78)
    fig.suptitle('Truth is not the regularized minimizer; no significance threshold is applied')
    fig.savefig(out/'03_maps.png'); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--iterations', type=int, default=4000)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    if args.iterations < 100: parser.error('Use at least 100 iterations')
    args.out.mkdir(parents=True, exist_ok=True)
    grid = Grid((16, 16))
    truth = np.zeros(grid.shape)
    truth[4:12, 5:11] = 1
    rng = np.random.default_rng(485)
    b = truth.ravel() + .2*rng.normal(size=grid.v)
    problem = Problem(grid, b)
    check_results = checks(problem)
    runs = []
    for rho in (.1, 1., 10.):
        runs.append(admm(problem, rho=rho, iterations=args.iterations))
        print(runs[-1]['label'], 'gap=', runs[-1]['history'][-1]['gap'], flush=True)
    for ratio in (1., 4.):
        runs.append(pdhg(problem, ratio=ratio, iterations=args.iterations))
        print(runs[-1]['label'], 'gap=', runs[-1]['history'][-1]['gap'], flush=True)
    # Select by a computable certificate, not by proximity to synthetic truth.
    ref = min(runs, key=lambda r: r['history'][-1]['gap'])
    ref_gap = ref['history'][-1]['gap']
    assert abs(ref_gap) < 1e-9, 'Increase iterations for the certificate reference'
    comparisons = {}
    for i, run in enumerate(runs):
        h = run['history']
        with (args.out/f'run_{i+1}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(h[0])); writer.writeheader(); writer.writerows(h)
        comparisons[run['label']] = dict(parameters=run['parameters'], final=h[-1],
            solution_difference_to_reference=float(np.linalg.norm(run['x']-ref['x'])),
            first_iteration_gap_1e_6=next((r['iteration'] for r in h if r['gap']<=1e-6), None),
            first_iteration_kkt_1e_5=next((r['iteration'] for r in h if r['kkt_residual']<=1e-5), None),
            setup_seconds=run['setup_seconds'],
            max_linear_residual=run.get('max_linear_residual'))
        if 'max_linear_residual' in run: assert run['max_linear_residual'] < 1e-11
        # Strong convexity plus two certificates bounds distance between solutions.
        bound = np.sqrt(2*max(0, h[-1]['gap'])/problem.alpha)+np.sqrt(2*max(0, ref_gap)/problem.alpha)
        assert np.linalg.norm(run['x']-ref['x']) <= bound+1e-6
    check_results['reference_label'] = ref['label']
    check_results['common_solution_max_norm_difference'] = max(v['solution_difference_to_reference'] for v in comparisons.values())
    check_results['reference_certificate_gap'] = ref_gap
    # Baseline configurations must agree tightly; slow parameter settings remain
    # in the sensitivity study and are judged using their own error certificates.
    np.testing.assert_allclose(runs[1]['x'], runs[3]['x'], atol=1e-4, rtol=0)
    # PDHG theorem: evaluate at exact max/min responses of averaged iterates.
    bounds = {}
    for run in runs[3:]:
        x, p = run['average_x'], run['average_p']
        dx = grid.D(x)
        norm = np.linalg.norm(dx, axis=0)
        pmax = problem.tv*dx/np.maximum(norm, np.finfo(float).tiny)
        xmin = soft(b-grid.DT(p)/problem.alpha, problem.l1/problem.alpha)
        par = run['parameters']
        bound = (np.sum(xmin*xmin)/(2*par['tau'])+np.sum(pmax*pmax)/(2*par['sigma']))/args.iterations
        gap = run['history'][-1]['average_gap']
        assert gap <= bound+1e-9
        bounds[run['label']] = dict(average_gap=gap, evaluated_ergodic_upper_bound=float(bound))
    check_results['pdhg_ergodic_bounds'] = bounds
    info = io.StringIO()
    with contextlib.redirect_stdout(info): np.show_config()
    summary = dict(config=dict(shape=grid.shape, spacing=grid.spacing, seed=485, noise_sd=.2,
        alpha=problem.alpha, lambda1=problem.l1, lambdaTV=problem.tv, iterations=args.iterations,
        initialization='all primal and dual variables zero', dtype='float64', norm_D_bound=grid.norm_bound),
        checks=check_results, runs=comparisons,
        environment=dict(python=sys.version, numpy=np.__version__, platform=platform.platform(),
                         requested_blas_threads=1, numpy_config=info.getvalue()))
    # CSV contains NaN for ADMM-only quantities on PDHG rows; JSON uses null instead.
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, float) and not np.isfinite(o): return None
        return o
    (args.out/'summary.json').write_text(json.dumps(clean(summary), indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    np.savez(args.out/'arrays.npz', truth=truth, b=b,
             **{f'run_{i+1}_{key}':run[key] for i,run in enumerate(runs) for key in ('x','p','average_x','average_p')})
    if not args.no_plots: save_plots(problem, truth, runs, args.out)
    print('All correctness checks passed. Results:', args.out.resolve())


if __name__ == '__main__': main()
