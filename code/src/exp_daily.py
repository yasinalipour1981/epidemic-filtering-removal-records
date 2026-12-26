"""Section 7.3: daily records in a population of 10,000, first with known and then with unknown constants."""
import sys
from lab import *
st = Store('daily'); p = SETS['daily']; N = p['S0']+p['I0']; TR = np.array([p['a'], p['g'], p['b'], p['s1'], p['s2']])
SB0 = .7; K0 = 14                                # prior sd of log beta; first day of the daily estimation
def known():
    M = 1000; X = data(p, M, 9000); m0, M0, P0 = prior(p, M); out = filters(p, X, m0, M0, P0, members=500); r = {nm: scores(nm, o, X, p) for nm, o in out.items()}; A, B = fits(X, p); J = X[0][:, 1:]
    for nm, T in (('terminal', A), ('monotone', B)): e = np.mean((T-J)**2, 1); r[nm] = dict(smoother=dict(rmse=float(np.sqrt(e.mean())), se=float(e.std()/np.sqrt(M)/(2*np.sqrt(e.mean())))))
    o = out['reduced']; r['checks'] = dict(rejected_nodes=float(o[:, 6].sum()/(M*p['n'])), steps_with_rejection=float(np.mean(o[:, 6, :-1] > 0)), inverse_fallback=int(o[:, 7].sum()), unfinished=int(np.sum(o[:, 5, 1:].min(1) <= 0))); return r

NAMES = ('reference, LS', 'reference, ML', 'record_ekf', 'record_ekf_20', 'ensemble', 'reduced')
@njit(cache=True, nogil=True, error_model='numpy')
def estimates(y, R, D, N, S0, rho, m0, M0, sb0, X9, W9, X5, W5, o):
    """Constants from the series that is handed over: least squares and likelihood estimates of the reference paper (rows 0, 1) and the constants of the reduced method (row 2), each as alpha, gamma, beta, sigma1, sigma2; row 2 ends with rho.
    o: output of the reduced method, with the variance that comes from the estimated constants."""
    T = np.zeros((3, 6)); Y = y.copy(); Y[0] = M0; a, g, b = reference_ls(Y, R, D, S0, 1.0); q = reference_ml(Y, R, D, S0, 1.0, 2*rho); T[0,:5] = np.array([a, g, b, q[3], q[4]]); T[1,:5] = np.array([q[0], q[1], q[2], q[3], q[4]])
    th, lb = start_values(y, R, D, N, 1.0); th[5:] = 0; ll, it = em(y, R, D, N, 1.0, th, 1e-6, m0, CV, lb, sb0, X9, W9, X5, W5, o); spread(y, R, D, N, 1.0, th, 1e-6, m0, CV, lb, sb0, X9, W9, X5, W5, o)
    T[2] = np.array([th[0], th[1], np.exp(o[8,-1]), th[2], th[3], th[4]]); return T, ll, it

@njit(cache=True, nogil=True, error_model='numpy')
def others(y, R, D, N, S0, rho, m0, M0, P0, T, Me, seed, e, r, q, w):
    """The reference method with rows 0, 1 of T (outputs r) and the two other methods that use the record with row 2 (e: ensemble filter, q and w: extended Kalman filter with 1 and 20 steps)."""
    n1 = len(y); A = np.zeros(n1)
    for k in range(1, n1): A[k] = A[k-1]+max(M0 if k == 1 else (y[k-1] if np.isfinite(y[k-1]) else 0.0), 0.0)
    for u in range(2): reference_filter(y, S0*np.exp(-T[u,2]*A), np.full(n1-1, T[u,2]), T[u,0], T[u,1], (T[u,3]+T[u,4])**2, rho, 1.0, M0, P0, r[u])
    b = np.full(n1-1, T[2,2]); record_ekf(y, R, D, N, b, T[2,0], T[2,1], T[2,3], T[2,4], T[2,5], 1.0, M0, P0, q); record_ekf_fine(y, R, D, N, b, T[2,0], T[2,1], T[2,3], T[2,4], T[2,5], 1.0, M0, P0, 20, w); ensemble(y, R, D, N, b, T[2,0], T[2,1], T[2,3], T[2,4], T[2,5], 1.0, m0, CV, Me, 4, seed, e)

def whole():
    """Smoothers when the constants are estimated from the whole series."""
    M = 1000; X = data(p, M, 9000); I, S, R, D, y = X; m0, M0, P0 = prior(p, M); n1 = I.shape[1]; o = np.zeros((M, 10, n1)); C = np.zeros((M, 3, 6)); it = np.zeros(M); ll = np.zeros(M); E = np.zeros((M, 8, n1)); Q = np.zeros((M, 6, n1)); W = np.zeros((M, 8, n1)); F = np.zeros((M, 2, 6, n1))
    def go(i): C[i], ll[i], it[i] = estimates(y[i], R[i], D[i], N, p['S0'], p['rho'], m0[i], M0[i], SB0, *G9, *G5, o[i]); others(y[i], R[i], D[i], N, p['S0'], p['rho'], m0[i], M0[i], P0[i], C[i], 500, 7+i, E[i], F[i], Q[i], W[i])
    pmap(go, M); r = {}; J = I[:, 1:]; med = lambda e: np.median(np.abs(e/TR-1), 0).tolist(); rel = lambda e: np.sqrt(np.mean((e/TR-1)**2, 0)).tolist()
    for nm, z, lg in ((NAMES[0], F[:, 0], False), (NAMES[1], F[:, 1], False), ('record_ekf', Q, False), ('record_ekf_20', W, False), ('ensemble', E, True), ('reduced', o, True)):
        c, lo, hi = bands(z, lg)['smoother']; r[nm] = dict(smoother=score(J, c[:, 1:], lo[:, 1:], hi[:, 1:]), late=score(J[:, K0:], c[:, K0+1:], lo[:, K0+1:], hi[:, K0+1:]))
    r['constants'] = {nm: dict(median=med(C[:, u, [0, 1, 2, 3, 4]]), rmse=rel(C[:, u, [0, 1, 2, 3, 4]])) for u, nm in enumerate(('LS', 'ML', 'reduced'))}; r['passes'] = float(np.median(it)); r['unfinished'] = int(np.sum(~np.isfinite(ll))); return r

@njit(cache=True, nogil=True, error_model='numpy')
def online_path(y, R, D, N, S0, rho, a0, m0, M0, P0, sb0, X9, W9, X5, W5, k0, Me, seed, F, A, C):
    """Every day k >= k0, all constants are estimated again from the data up to day k.  F: law of I (or log I) on day k given these data; A: law on day k + 1 given the same data; rows as in NAMES.  Returns the number of failed fits."""
    n = len(y)-1; bad = 0
    for k in range(k0, n+1):
        o = np.zeros((10, k+1)); T, ll, it = estimates(y[:k+1].copy(), R[:k+1].copy(), D[:k+1].copy(), N, S0, rho, m0, M0, sb0, X9, W9, X5, W5, o); C[k] = T
        if not np.isfinite(ll): bad += 1
        u = min(k+1, n); yy = y[:u+1].copy(); RR = R[:u+1].copy(); DD = D[:u+1].copy()
        if u > k: yy[u] = np.nan; RR[u] = R[k]; DD[u] = D[k]             # nothing of day k + 1 is handed over
        e = np.zeros((8, u+1)); q = np.zeros((6, u+1)); w = np.zeros((8, u+1)); r = np.zeros((2, 6, u+1)); others(yy, RR, DD, N, S0, rho, m0, M0, P0, T, Me, seed, e, r, q, w)
        F[0,0,k], F[0,1,k], F[1,0,k], F[1,1,k], F[2,0,k], F[2,1,k], F[3,0,k], F[3,1,k], F[4,0,k], F[4,1,k], F[5,0,k], F[5,1,k] = r[0,0,k], r[0,1,k], r[1,0,k], r[1,1,k], q[0,k], q[1,k], w[0,k], w[1,k], e[0,k], e[1,k], o[4,k], o[5,k]
        if u > k:
            for z in range(2): A[z,0,u], A[z,1,u] = r[z,2,u], r[z,3,u]
            c = N-R[k]-D[k]; a = T[2,0]+T[2,1]; v = T[2,3]**2+T[2,4]**2; b = T[2,2]; m, P = q[0,k], q[1,k]; A[2,0,u] = m+(b*(c-m)-a)*m; A[2,1,u] = (1+b*(c-2*m)-a)**2*P+v*(m*m+P); A[3,0,u], A[3,1,u] = w[6,u], w[7,u]; A[4,0,u], A[4,1,u] = e[6,u], e[7,u]
            z = np.zeros((11, k+1)); reduced_beta(y[:k+1].copy(), R[:k+1].copy(), D[:k+1].copy(), N, T[2,0], T[2,1], T[2,3], T[2,4], T[2,5], 1e-6, 1.0, m0, CV, np.log(b), sb0, X9, W9, X5, W5, z)
            x, P = o[4,k], o[5,k]; I = np.exp(x); S = max(c-I, 0.0); g = b*S-a; Sm = S*np.exp(-b*I*(1+g/4)/2); h = 1-b*I; A[5,0,u] = x+b*Sm-a-v/2; A[5,1,u] = h*h*P+2*h*b*S*z[10,k]+(b*S)**2*z[7,k]+v
    return bad

def online():
    """Filter and one-step forecast when the constants are estimated every day from the past only."""
    M = int(os.environ.get("PATHS", 1000)); X = data(p, M, 9000); I, S, R, D, y = X; m0, M0, P0 = prior(p, M); n1 = I.shape[1]; F = np.full((M, 6, 2, n1), np.nan); A = np.full((M, 6, 2, n1), np.nan); C = np.zeros((M, n1, 3, 6)); bad = np.zeros(M)
    def go(i): bad[i] = online_path(y[i], R[i], D[i], N, p['S0'], p['rho'], TR[0], m0[i], M0[i], P0[i], SB0, *G9, *G5, K0, 500, 7+i, F[i], A[i], C[i])
    pmap(go, M); r = {}; J = I[:, K0+1:]; med = lambda e: np.median(np.abs(e/TR-1), 0).tolist()
    for u, nm in enumerate(NAMES): r[nm] = {l: score(J, *law(Z[:, u, 0, K0+1:], Z[:, u, 1, K0+1:], u > 3)) for l, Z in (('forecast', A), ('filter', F))}
    r['failed_fits'] = int(bad.sum()); r['constants'] = {str(k): {nm: med(C[:, k, u, :5]) for u, nm in enumerate(('LS', 'ML', 'reduced'))} for k in (K0, 20, 30, 45, 60, 90)}
    r['by_day'] = {nm: [float(np.sqrt(np.nanmean((law(F[:, u, 0, k], F[:, u, 1, k], u > 3)[0]-I[:, k])**2))) for k in range(K0, n1)] for u, nm in enumerate(NAMES)}; return r
def timing():
    X = data(p, 4, 9000); m0, M0, P0 = prior(p, 4); y, R, D, S = X[4][0], X[2][0], X[3][0], X[1][0]; n1 = len(y); b = np.full(n1-1, p['b']); o = np.zeros((10, n1)); a6 = np.zeros((6, n1)); a8 = np.zeros((8, n1)); c = (p['a'], p['g'], p['s1'], p['s2'], p['rho'], 1.)
    fs = dict(reference=lambda: reference_filter(y, S, b, p['a'], p['g'], .0081, 100., 1., M0[0], P0[0], a6), record_ekf=lambda: record_ekf(y, R, D, N, b, *c, M0[0], P0[0], a6), record_ekf_20=lambda: record_ekf_fine(y, R, D, N, b, *c, M0[0], P0[0], 20, a8), ensemble=lambda: ensemble(y, R, D, N, b, *c, m0[0], CV, 500, 4, 1, a6), reduced=lambda: reduced(y, R, D, N, b, *c, m0[0], CV, *G15, a6), em=lambda: em(y, R, D, N, 1., start_values(y, R, D, N, 1.)[0]*np.array([1, 1, 1, 1, 1, 0, 0]), 1e-6, m0[0], CV, start_values(y, R, D, N, 1.)[1], SB0, *G9, *G5, o), spread=lambda: spread(y, R, D, N, 1., np.array([.1, .01, .08, .01, 100., 0., 0.]), 1e-6, m0[0], CV, np.log(3e-5), SB0, *G9, *G5, o)); r = {}
    for nm, f in fs.items():
        f(); k = 200 if nm in ('reference', 'record_ekf', 'record_ekf_20', 'reduced') else 10; v = []
        for _ in range(5):
            t = time.perf_counter()
            for _ in range(k): f()
            v.append((time.perf_counter()-t)/k*1e3)
        r[nm] = float(np.median(v))
    return r
def limits():
    from bound import bound
    n = p['n']; f = lambda s: float(np.sqrt(np.mean(np.square(s)))); K = range(3, n+1, 3); return dict(filter=f([bound(p, k, k, 50000, 8) for k in K]), smoother=f([bound(p, k, n, 50000, 8) for k in K]))
JOBS = {'bound': limits, 'known': known, 'whole': whole, 'online': online, 'time_ms': timing}
if __name__ == '__main__':
    for k in sys.argv[1:] or JOBS:
        st = Store('daily_'+k); r = st.run('daily', JOBS[k]); print(k)
        for nm, v in r.items():
            if isinstance(v, dict) and any(l in v for l in ('smoother', 'filter')): print(f'  {nm:15s}', ' | '.join(f"{l[:4]} {q['rmse']:.1f} {q.get('cover', 0):.1f} {q.get('score', 0):.1f}" for l, q in v.items()))
            elif nm == 'by_day': pass
            else: print('  ', nm, v)
