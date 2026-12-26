"""Section 7.2: error against the time step, next to the bound of Theorem 2.  Constants known, reading noise fixed."""
import sys
from lab import *
from bound import bound
st = Store('orders'); CASES = {'set2': (1., .4, (25, 50, 100, 200, 400, 800, 1600)), 'daily': (150., 60., (75, 150, 300, 600, 1200, 2400, 4800))}
def limits(name, n, p, k):
    """The two lower bounds, stored on their own because they take longest."""
    return {q: v for q, v in Store('orders_bound_'+name).run(f'{name}_{n}', lambda: dict(bound_filter=bound(p, k, k, 20000, 8 if n > 1000 else 16), bound_smoother=bound(p, k, n, 20000, 8 if n > 1000 else 16))).items() if q != 'seconds'}
def block(name, n):
    T, t, _ = CASES[name]; p = dict(SETS[name], n=n, dt=T/n); M = 1500 if n < 1000 else 800; inner = max(8, min(64, 6400//n)); X = data(p, M, 500, inner); m0, M0, P0 = prior(p, M); k = int(round(t/p['dt']))
    out = filters(p, X, m0, M0, P0, ('reference', 'reduced')); I = X[0]; r = {}
    for nm, o in out.items():
        for law, (c, lo, hi) in bands(o, nm == 'reduced').items(): r[f'{nm}_{law}'] = score(I[:, k], c[:, k], lo[:, k], hi[:, k])
    Z = X[2]+X[3]; A, B = fits(X, p); r['monotone'] = dict(rmse=float(np.sqrt(np.mean((B[:, k-1]-I[:, k])**2)))); r['terminal'] = dict(rmse=float(np.sqrt(np.mean((A[:, k-1]-I[:, k])**2))), largest=float(np.sqrt(np.mean(np.max(np.abs(A-I[:, 1:]), 1)**2))))
    N = p['S0']+p['I0']; W = np.zeros((M, 6, n+1)); F = np.zeros(M); non = np.full(n+1, np.nan)
    def go(i):
        reduced(non, X[2][i], X[3][i], N, np.full(n, p['b']), p['a'], p['g'], p['s1'], p['s2'], p['rho'], p['dt'], m0[i], CV, *G15, W[i]); x = np.log(p['I0'])
        for j in range(k): x = flow(x, p['b'], p['dt'], N-Z[i, j], N-Z[i, j+1])
        F[i] = np.exp(x)
    pmap(go, M); c, lo, hi = bands(W, True)['smoother']; r['no_reading_smoother'] = score(I[:, k], c[:, k], lo[:, k], hi[:, k]); ok = np.isfinite(F); r['record_only'] = dict(rmse=float(np.sqrt(np.mean((F-I[:, k])[ok]**2))), median=float(np.median(np.abs(F-I[:, k])[ok])), failed=int(M-ok.sum()), paths=M); r['unfinished'] = int(np.sum(out['reduced'][:, 5, 1:].min(1) <= 0))
    r.update(limits(name, n, p, k)); return r
if __name__ == '__main__':
    for name in sys.argv[1:] or CASES:
        ns = CASES[name][2]; st = Store('orders_'+name)
        for n in ns: st.run(f'{name}_{n}', lambda: block(name, n))
        g = lambda f: [round(float(f(st.d[f'{name}_{n}'])), 4) for n in ns]; sl = lambda v: round(float(np.polyfit(np.log(1/np.array(ns[2:])), np.log(v[2:]), 1)[0]), 2); print(name, ns)
        for lab, f in (('bound, filter', lambda r: r['bound_filter']), ('reference filter', lambda r: r['reference_filter']['rmse']), ('bound, smoother', lambda r: r['bound_smoother']), ('reference smoother', lambda r: r['reference_smoother']['rmse']), ('isotonic regression', lambda r: r['monotone']['rmse']), ('terminal fit', lambda r: r['terminal']['rmse']), ('terminal fit, largest error', lambda r: r['terminal']['largest']), ('reduced filter', lambda r: r['reduced_filter']['rmse']), ('reduced smoother', lambda r: r['reduced_smoother']['rmse']), ('no reading, smoother', lambda r: r['no_reading_smoother']['rmse']), ('record only, S0 known', lambda r: r['record_only']['rmse'])): v = g(f); print(f'  {lab:28s}', v, 'slope', sl(v))
        print('   coverage of the reduced smoother', g(lambda r: r['reduced_smoother']['cover'])); print('   forward solution fails on', g(lambda r: r['record_only']['failed']), 'of', g(lambda r: r['record_only']['paths']), ' unfinished runs', g(lambda r: r['unfinished']))
