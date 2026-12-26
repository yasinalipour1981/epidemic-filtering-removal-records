"""Section 7.4: what each part of the method contributes, and what happens when the model is not exactly right."""
import sys
from lab import *
st = Store('parts')
def one(X, o, logs=True):
    """Scores over the paths on which the method runs to the end; the others are counted.  Also the median width of the smoother intervals and the percentage of their upper limits above N."""
    ok = o[:, 5, 1:].min(1) > 0; J = X[0][ok, 1:]; N = X[0][0, 0]+X[1][0, 0]; B = bands(o[ok], logs)
    return dict({nm: score(J, c[:, 1:], lo[:, 1:], hi[:, 1:]) for nm, (c, lo, hi) in B.items()}, unfinished=int(np.sum(~ok)), median_width=float(np.median((B['smoother'][2]-B['smoother'][1])[:, 1:])), above_N=float(100*np.mean(B['smoother'][2][:, 1:] > N)))
def ablation(name):
    p = SETS[name]; M = 1000; X = data(p, M, 9000); m0, M0, P0 = prior(p, M); r = {}
    for nm, kw in (('full method', {}), ('without the size of dR and dD', dict(size=False)), ('without the within-step variance', dict(inner_var=False)), ('without the explicit backward pass', dict(explicit=False)), ('Euler step in place of the exact flow', dict(euler=True))):
        kw = dict(kw); eu = kw.pop('euler', False); r[nm] = one(X, filters(p, X, m0, M0, P0, ('reduced',), eu, **kw)['reduced'])
    r['readings only (reference filter)'] = one(X, filters(p, X, m0, M0, P0, ('reference',))['reference'], False); return r

p = SETS['daily']; N0 = p['S0']+p['I0']; n = p['n']
KS, TS = np.array([1e-6, .01, .02, .04, .08]), np.array([0., .01, .02, .04, .08, .16])
def departure(kind, val):
    M = 300; q = dict(p); k = np.arange(n); be = p['b']*(1+val*np.sin(2*np.pi*k/45) if kind == 'wave' else np.where(k < 30, 1, 1-val) if kind == 'drop' else np.ones(n))
    X = list(simulate(M, n, 40, 1., be, p['a'], p['g'], p['s1'], p['s2'], p['S0'], p['I0'], p['rho'], 9000, val if kind == 'tau' else 0.)); I, S, R, D, y = X; R, D = R.copy(), D.copy(); N = N0; rng = np.random.default_rng(1)
    if kind == 'round': R, D = np.round(R), np.round(D)
    if kind == 'noise': R[:, 1:] += val*rng.normal(size=R[:, 1:].shape)
    if kind == 'missed': R = R*(1-val)
    if kind == 'population': N = N0*val
    if kind.startswith('week'):                           # a share of the weekend removals is recorded on Monday
        for A in (R, D):
            d = np.diff(A, axis=1); w = np.arange(n) % 7
            for k in range(n):
                if w[k] >= 5: mv = val*d[:, k]; d[:, k] -= mv; d[:, min(k+(7-w[k]), n-1)] += mv
            A[:, 1:] = np.cumsum(d, 1)
            if kind == 'week, interpolated':     # the totals of Saturday and Sunday are replaced by the line from Friday to Monday
                for k in range(n-2):
                    if w[k] == 5: z = (A[:, k+3]-A[:, k])/3; A[:, k+1] = A[:, k]+z; A[:, k+2] = A[:, k]+2*z
    m0, M0, P0 = prior(p, M); o = np.zeros((2, M, 10, n+1)); T = np.zeros((2, M)); ref = np.zeros((M, 6, n+1)); F = np.zeros((2, M))
    def go(i):
        th0, lb = start_values(y[i], R[i], D[i], N, 1.)
        for z in range(2): th, kp, T[z, i], ll, _ = fit_free(y[i], R[i], D[i], N, 1., th0, KS, TS, m0[i], CV, lb, .7, *G9, *G5, o[z, i], z == 0, False, 2, 1e-3, True); F[z, i] = np.isfinite(ll)
        Y = y[i].copy(); Y[0] = M0[i]; a, g, b = reference_ls(Y, R[i], D[i], p['S0'], 1.); c = reference_ml(Y, R[i], D[i], p['S0'], 1., 2*p['rho'])
        A = np.concatenate([[0.], np.cumsum(np.maximum(Y[:-1], 0))]); reference_filter(y[i], p['S0']*np.exp(-b*A), np.full(n, b), a, g, (c[3]+c[4])**2, p['rho'], 1., M0[i], P0[i], ref[i])
    pmap(go, M); return {'reduced': one(X, o[0, :, :6]), 'reduced, no sizes': one(X, o[1, :, :6]), 'reference': one(X, ref, False), 'tau': np.median(T, 1).tolist(), 'failed': (M-F.sum(1)).tolist()}
JOBS = {'exact model': ('none', 0), 'transmission noise 0.02': ('tau', .02), 'transmission noise 0.04': ('tau', .04), 'transmission noise 0.08': ('tau', .08), 'rate changes by 40 percent in waves': ('wave', .4), 'rate falls by half on day 30': ('drop', .5), 'recorded counts rounded': ('round', 0), 'recording error, sd 5': ('noise', 5.), 'recording error, sd 20': ('noise', 20.), '10 percent of recoveries missed': ('missed', .1), '30 percent of recoveries missed': ('missed', .3), 'half of the weekend counts late': ('week', .5), 'half of the weekend counts late, weekend totals interpolated': ('week, interpolated', .5), 'population taken 50 percent too large': ('population', 1.5), 'population taken twice too large': ('population', 2.)}
if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'ablation':
        st = Store('ablation')
        for nm in ('set1', 'set2', 'daily'): st.run(nm, lambda: ablation(nm))
    elif len(sys.argv) > 1:
        a, b = map(int, sys.argv[1].split('/')); st = Store(f'departures{a}')
        for i, (k, v) in enumerate(JOBS.items()):
            if i % b == a: st.run(k, lambda: departure(*v))
