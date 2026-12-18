"""Audit report inequalities on real solver iterates; run after run_demo.py.

Numerical checks with a certified approximate saddle point do not prove a theorem.
The observers use the existing solver updates, not independent reimplementations.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import csv
import json
from pathlib import Path
import numpy as np
from solvers import Grid, Problem, admm, pdhg


def sq(x): return float(np.sum(x*x))


def main():
    root = Path(__file__).resolve().parent
    results = root/'results'
    summary = json.loads((results/'summary.json').read_text(encoding='utf-8'))
    arrays = np.load(results/'arrays.npz')
    cfg = summary['config']
    g = Grid(cfg['shape'], cfg['spacing'])
    prob = Problem(g, arrays['b'], cfg['alpha'], cfg['lambda1'], cfg['lambdaTV'])
    n = cfg['iterations']
    keys = list(summary['runs'])
    reference = summary['checks']['reference_label']
    idx = keys.index(reference)+1
    xs = arrays[f'run_{idx}_x']
    ps = prob.project(arrays[f'run_{idx}_p'])
    ss = np.clip(prob.alpha*prob.b-g.DT(ps), -prob.l1, prob.l1)
    ws = np.r_[xs, g.D(xs).ravel()]
    ds = np.r_[ss, ps.ravel()]
    ref_kkt = prob.certificate(xs, ps)['kkt_residual']
    assert ref_kkt < 1e-9
    out = results/'proof_checks'
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    # Arbitrary comparison points test the VI algebra beyond a saddle point.
    vi_tests = [(xs, ws, ds), (np.zeros(g.v), np.zeros_like(ws), np.zeros_like(ds)),
                (rng.normal(size=g.v), rng.normal(size=ws.size), rng.normal(size=ds.size))]
    rows_by_name = {}
    numerical = dict(reference=reference, reference_gap=prob.certificate(xs,ps)['gap'],
                     reference_kkt_residual=ref_kkt, iterations=n, tolerance=1e-8)

    def theta(x, w):
        return prob.alpha/2*sq(x-prob.b)+prob.l1*np.abs(w[:g.v]).sum()+prob.tv*np.linalg.norm(w[g.v:].reshape(g.ndim,g.v),axis=0).sum()

    for run_index, rho in enumerate((.1, 1., 10.), 1):
        records = []
        def observe(st):
            x = st['x']
            w = np.r_[st['z'], st['q'].ravel()]
            wo = np.r_[st['z_old'], st['q_old'].ravel()]
            d = rho*np.r_[st['uz'], st['uq'].ravel()]
            do = rho*np.r_[st['uz_old'], st['uq_old'].ravel()]
            kx = np.r_[x, g.D(x).ravel()]
            r, e = kx-w, w-wo
            td = do+rho*(kx-wo)
            potential_old = sq(do-ds)/rho+rho*sq(wo-ws)
            potential_new = sq(d-ds)/rho+rho*sq(w-ws)
            dissipation = rho*(sq(r)+sq(e))
            # Strong-convexity refinement, derived in the report appendix.
            strong_defect = potential_new-potential_old+dissipation+2*rho*(r@e)+2*prob.alpha*sq(x-xs)
            identity = prob.alpha*(x-prob.b)+d[:g.v]+g.DT(d[g.v:].reshape(g.ndim,g.v))
            sval = -rho*(e[:g.v]+g.DT(e[g.v:].reshape(g.ndim,g.v)))
            vi_defects = []
            for xc, wc, dc in vi_tests:
                rc = np.r_[xc, g.D(xc).ravel()]-wc
                lhs = theta(x,w)-theta(xc,wc)+dc@r-td@rc
                old_dist = rho*sq(wc-wo)+sq(dc-do)/rho
                new_dist = rho*sq(wc-w)+sq(dc-d)/rho
                vi_defects.append(float(lhs-(old_dist-new_dist)/2+rho*sq(r+e)/2))
            records.append(dict(iteration=st['iteration'], potential=potential_new,
                descent_defect=potential_new-potential_old+dissipation,
                strong_descent_defect=strong_defect,
                successive_subgradient_inner_product=float(r@e),
                stationarity_identity_error=float(np.linalg.norm(identity-sval)),
                vi_one_step_defect=max(vi_defects)))
        run = admm(prob, rho=rho, iterations=n, observer=observe)
        np.testing.assert_allclose(run['x'], arrays[f'run_{run_index}_x'], atol=1e-12, rtol=0)
        label = f'admm_rho_{rho:g}'
        rows_by_name[label] = records
        stats = {key:float(max(r[key] for r in records)) for key in
                 ('descent_defect','strong_descent_defect','stationarity_identity_error','vi_one_step_defect')}
        stats['minimum_successive_subgradient_inner_product'] = float(min(r['successive_subgradient_inner_product'] for r in records))
        assert all(stats[key] < 1e-8 for key in stats if key.startswith(('descent','strong','stationarity','vi')))
        assert stats['minimum_successive_subgradient_inner_product'] > -1e-10
        numerical[label] = stats
        print(label, stats, flush=True)

    def G(x): return prob.alpha/2*sq(x-prob.b)+prob.l1*np.abs(x).sum()
    # Include a nonsolution comparison point. One-step inequalities are universal.
    pd_tests = [(xs, ps), (rng.normal(size=g.v), prob.project(rng.normal(size=ps.shape)))]
    for run_index, ratio in ((4,1.), (5,4.)):
        records = []
        def observe(st):
            x,p,xo,po = st['x'],st['p'],st['x_old'],st['p_old']
            dx,dp = x-xo,p-po
            tau,sigma,c = st['tau'],st['sigma'],st['c']
            def potential(xx,pp,delta,xc,pc):
                return sq(xx-xc)/(2*tau)+sq(pp-pc)/(2*sigma)+np.sum(g.D(delta)*(pp-pc))+c*sq(delta)/(2*tau)
            defects = []
            dissipation = (1-c)*(sq(dx)/(2*tau)+sq(dp)/(2*sigma))
            for xc,pc in pd_tests:
                old = potential(xo,po,st['delta_old'],xc,pc)
                new = potential(x,p,dx,xc,pc)
                lhs = G(x)-G(xc)+np.sum(g.D(x)*pc)-np.sum(g.D(xc)*p)
                defects.append(float(lhs+new-old+dissipation))
            old = potential(xo,po,st['delta_old'],xs,ps)
            new = potential(x,p,dx,xs,ps)
            lower = sq(x-xs)/(2*tau)+(1-c)*sq(p-ps)/(2*sigma)
            records.append(dict(iteration=st['iteration'], potential=new,
                                one_step_defect=max(defects),
                                descent_defect=new-old+dissipation,
                                potential_lower_bound_defect=lower-new))
        run = pdhg(prob, ratio=ratio, iterations=n, observer=observe)
        np.testing.assert_allclose(run['x'], arrays[f'run_{run_index}_x'], atol=1e-12, rtol=0)
        label = f'pdhg_ratio_{ratio:g}'
        rows_by_name[label] = records
        stats = {key:float(max(r[key] for r in records)) for key in
                 ('one_step_defect','descent_defect','potential_lower_bound_defect')}
        assert all(v < 1e-8 for v in stats.values())
        numerical[label] = stats
        print(label, stats, flush=True)
    for label, rows in rows_by_name.items():
        with (out/f'{label}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'summary.json').write_text(json.dumps(numerical, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for label,rows in rows_by_name.items():
        ax = axes[0 if label.startswith('admm') else 1]
        ax.loglog([r['iteration'] for r in rows], np.maximum([r['potential'] for r in rows],1e-14),label=label.replace('_',' '))
    for ax,title in zip(axes,['ADMM potential V (approximate saddle)','PDHG potential Psi (approximate saddle)']):
        ax.set(title=title,xlabel='Iteration',ylabel='Potential');ax.grid(alpha=.2,which='both');ax.legend(fontsize=8)
    fig.suptitle('Numerical proof audit | dual optima may be nonunique')
    fig.savefig(out/'04_potentials.png',dpi=170)
    plt.close(fig)
    print('All proof audits passed. Numerical evidence complements the written proof.')


if __name__ == '__main__': main()
