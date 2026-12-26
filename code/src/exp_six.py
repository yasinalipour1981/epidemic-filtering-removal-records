"""Section 7.5, six countries: numbers quoted beside the table.  Needs the results of `exp_real.py six` and `exp_real.py bars`.
usage: exp_six.py [job ...]"""
import sys
from lab import *
from local import *
from exp_real import six, POP, PHI, WIN, DRAWS, EVALS
NAMES = {'reference, LS, 14 days': "('reference, LS', 14)", 'reference, ML, 14 days': "('reference, ML', 14)", 'reference, LS, 28 days': "('reference, LS', 28)", 'reference, ML, 28 days': "('reference, ML', 28)", 'reference, LS, all days': "('reference, LS', 1000000)", 'reference, ML, all days': "('reference, ML', 1000000)",
         'last week': 'last week', 'last week, damped': 'last week, damped', 'growth, damped': 'growth, damped', 'reduced': 'reduced', 'reduced, trend': 'reduced, trend', 'reduced, no trend': 'reduced, no trend'}
def errors(c):
    """Relative errors (method, starting day, variable, horizon), names, starting days, and the saved arrays of one country."""
    z = np.load(os.path.join(RES, f'real_six_{c}.npz')); n = list(z['names']); F, Y = z['F'], z['Y']; return {k: ((F[n.index(v)]-Y)/np.maximum(Y, 1)) for k, v in NAMES.items()}, z
def ratio_limits(x, y, rng, B=28, draws=100000):
    """95 percent limits of sqrt(mean x / mean y) for squared errors x, y of overlapping forecasts: circular bootstrap with blocks of B starting days; every day has the same weight."""
    T = len(x); k = T//B; rest = T-k*B; st = rng.integers(0, T, (draws, k+1))
    def total(v): C = np.concatenate([[0.], np.cumsum(np.concatenate([v, v[:B]]))]); return (C[st[:, :k]+B]-C[st[:, :k]]).sum(1)+C[st[:, k]+rest]-C[st[:, k]]
    return [float(v) for v in np.quantile(np.sqrt(total(x)/total(y)), (.025, .975))]
def splits(cuts=(30, 45, 60, 75, 90)):
    """Active cases: errors seven days ahead without the first n starting days, with the distance (percent) of the reduced method from the smallest error; the reduced method against least squares (14 days)
    for Italy after 20 April 2020; the largest single share of the squared errors 14 days ahead and the error without this starting day."""
    M = [m for m in NAMES if m not in ('reduced, trend', 'reduced, no trend')]; out = {}
    for c in POP:
        e, z = errors(c); out[c] = {}
        for n in cuts: r = {m: 100*rms(e[m][n:, 0, 6]) for m in M}; b = min(r, key=r.get); out[c][str(n)] = {'smallest': b, 'distance': 100*(r['reduced']/r[b]-1), 'errors': r}
        v = e['reduced'][:, 0, 13]**2; i = int(v.argmax()); out[c]['14 days'] = {'error': 100*float(np.sqrt(v.mean())), 'starting day with the largest error': str(z['dates'][z['T'][i]]), 'share of the squares': 100*float(v[i]/v.sum()), 'error without this day': 100*float(np.sqrt(np.delete(v, i).mean()))}
        if c == 'Italy': late = z['dates'][z['T']] > '2020-04-20'; x, y = (e[m][late, 0, 6]**2 for m in ('reduced', 'reference, LS, 14 days')); out[c]['after 20 April 2020'] = {'days': int(late.sum()), 'ratio': float(np.sqrt(x.mean()/y.mean())), 'limits': ratio_limits(x, y, np.random.default_rng(1))}
    return out
def blocks(B=28, draws=100000):
    """Ratio of the errors, reduced method over other method, with 95 percent limits from a circular block bootstrap (blocks of 28 starting days; every starting day has the same weight);
    errors on the first 60 and on the later starting days; Italy without the days with which the settings were chosen."""
    rng = np.random.default_rng(1); out = {}
    for c in POP:
        e, z = errors(c); T = len(e['reduced']); k = T//B; rest = T-k*B; st = rng.integers(0, T, (draws, k+1)); out[c] = {'starting days': T}
        def total(v): C = np.concatenate([[0.], np.cumsum(np.concatenate([v, v[:B]]))]); return (C[st[:, :k]+B]-C[st[:, :k]]).sum(1)+C[st[:, k]+rest]-C[st[:, k]]
        for m in NAMES:
            r = out[c][m] = {}
            for q, v in enumerate('IRD'):
                for h in (1, 7, 14):
                    x, y = e['reduced'][:, q, h-1]**2, e[m][:, q, h-1]**2; b = np.sqrt(total(x)/total(y)) if m != 'reduced' else np.ones(2)
                    r[f'{v}{h}'] = dict(ratio=float(np.sqrt(x.mean()/y.mean())), lo=float(np.quantile(b, .025)), hi=float(np.quantile(b, .975)), first=100*float(np.sqrt(y[:60].mean())), later=100*float(np.sqrt(y[60:].mean())), first_mean=100*float(e[m][:60, q, h-1].mean()))
        if c == 'Italy': late = z['dates'][z['T']] > '2020-04-20'; out['Italy, starting days after 20 April 2020'] = {'starting days': int(late.sum()), 'first starting day': str(z['dates'][z['T'][0]]), 'starting days up to 20 April': int((~late).sum()), 'of the first 60': int((~late[:60]).sum()), **{m: {f'{v}7': 100*rms(e[m][late, q, 6]) for q, v in enumerate('IRD')} for m in NAMES}}
    return out
def records(gaps=(3, 7)):
    """Only every g-th number of active cases is used, the days between are reconstructed; relative errors in percent (rms and median; `later`: without the first 60 days).
    plain: monotone cubic for log I; record: the same for log(I + R + D), then the recorded R + D is subtracted; reduced: smoother of Section 6 with a moving rate."""
    from scipy.interpolate import PchipInterpolator
    d = six(); jobs = [(c, g, j) for c in POP for g in gaps for j in range(g)]; res = [None]*len(jobs)
    def go(i):
        c, g, j = jobs[i]; _, I, R, D = d[c]; n = len(I); N = POP[c]; s = np.arange(j, n, g); h = np.array([t for t in range(s[0], s[-1]) if (t-j) % g]); f = lambda X: np.exp(PchipInterpolator(s, np.log(X[s]))(h)); y = np.full(n, np.nan); y[s] = I[s]
        w = slice(s[0], s[-1]+1); y, r, m = y[w].copy(), R[w].copy(), D[w].copy(); o = np.zeros((11, len(y))); lb0 = np.log(max(np.log(y[g]/y[0])/g+.03, .005)/(N-r[0]-m[0]-y[0])); q, _ = search(y, r, m, N, lb0, *G9, *G5, o, EVALS); path_loglik(q, y, r, m, N, lb0, *G9, *G5, o)
        res[i] = h, dict(plain=f(I)/I[h]-1, record=(f(I+R+D)-R[h]-D[h])/I[h]-1, reduced=(np.exp(o[4])/I[w]-1)[h-j])
    pmap(go, len(jobs)); out = {}
    for c in POP:
        _, I, R, D = d[c]; part = lambda v: 100*float(np.sqrt(np.mean((v[2:]-2*v[1:-1]+v[:-2])[60:]**2)/6)); out[c] = {'irregular part per day after 60 days, percent of I': dict(removals=part(np.diff(R+D)/I[:-1]), new=part(np.diff(I+R+D)/I[:-1]))}
        for g in gaps:
            z = [r for r, k in zip(res, jobs) if k[:2] == (c, g)]; H = np.concatenate([a for a, _ in z]) >= 60; out[c][str(g)] = {}
            for k in ('plain', 'record', 'reduced'): e = np.abs(np.concatenate([b[k] for _, b in z])); out[c][str(g)][k] = dict(rms=100*rms(e), median=100*float(np.median(e)), later=100*rms(e[H]), later_median=100*float(np.median(e[H])))
    return out
@njit(cache=True, nogil=True, error_model='numpy')
def week(x, b, v, e, tn, c, g, path):
    """g days with the changes v of log beta (v[i]: before day i) and the noise e of the motion inside a day; c: the sum S + I at the start and after every day.
    Returns log I on the last day (-inf: I would fall by more than 95 percent on one day) and log beta of the last day."""
    for i in range(g):
        b += v[i]; I = np.exp(x); S = c[i]-I; be = np.exp(b); E, B = load(be, 1.0, c[i], c[i+1]); J = c[i+1]-S/(E-B*S) if E > B*S else -1.0
        if not J > FLOOR*I: return -np.inf, b
        x = min(np.log(J)+S*I/J*np.sqrt((.03**2+.005**2)*be*be/12+tn*tn)*e[i], np.log(c[i+1])-1e-9); path[i] = x
    return x, b
@njit(cache=True, nogil=True, error_model='numpy')
def weekly_particles(y, R, D, N, lb0, rho, kap, tau, n, M, seed, med, g=7):
    """Conditional median of I on the days 0 to n for the model of the reduced smoother without the normal approximation; measurements on every g-th day.
    In every week the changes of log beta are drawn from their law except for one direction, in which the path is led to a value drawn from the law of the new measurement; the weight is the density
    of this direction over the slope.  The particles are resampled with these weights and traced back.  Returns the number of different starting values that are left."""
    np.random.seed(seed); c = N-R-D; W = n//g; X = np.empty((n+1, M), np.float32); A = np.empty((W, M), np.int32); x = np.empty(M); b = np.full(M, lb0); u = np.empty(M); q = np.empty(M); z = np.empty(g); v = np.empty(g); e = np.empty(g); path = np.empty(g); d = np.empty(g); tn = tau/N
    for i in range(M):
        t = np.random.normal(); x[i] = np.log(y[0]*max(1+rho*t, .01)); I = np.exp(x[i]); q[i] = t*t/2-(x[i]-np.log(y[0]))**2/(2*.3**2)-2*x[i]-(y[0]-I)**2/(2*(rho*I)**2); X[0, i] = x[i]
    for w in range(W):
        k = g*w; sd = np.full(g, kap); sd[0] = 1.0 if w == 0 else kap
        for i in range(g): d[i] = (g-i)*sd[i]
        d /= np.sqrt(np.sum(d*d)); cc = c[k:k+g+1]; ly = y[k+g]
        for i in range(M):
            if q[i] == -np.inf: X[k+1:k+g+1, i] = x[i]; continue
            for j in range(g): z[j] = np.random.normal(); e[j] = np.random.normal()
            t = np.random.normal(); J = ly*max(1+rho*t, .01); goal = np.log(J); a = np.sum(z*d); z -= a*d; lo, hi = -60.0, 60.0; flo = fhi = np.nan; f = np.nan
            for it in range(80):
                v[:] = sd*(z+a*d); r, bb = week(x[i], b[i], v, e, tn, cc, g, path); f = r-goal
                if abs(f) < 1e-9: break
                if f < 0: lo, flo = a, f
                else: hi, fhi = a, f
                if np.isfinite(flo) and np.isfinite(fhi) and it % 3 < 2: a = lo-flo*(hi-lo)/(fhi-flo)
                elif hi == 60.0: a = lo+max(1.0, .5*abs(lo))
                elif lo == -60.0: a = hi-max(1.0, .5*abs(hi))
                else: a = (lo+hi)/2
                if hi-lo < 1e-13 or abs(a) > 59: break
            if not abs(f) < 1e-6: q[i] = -np.inf; X[k+1:k+g+1, i] = x[i]; continue
            X[k+1:k+g+1, i] = path; h = 1e-4; v[:] = sd*(z+(a+h)*d); r1, _ = week(x[i], b[i], v, e, tn, cc, g, path); v[:] = sd*(z+(a-h)*d); r0, _ = week(x[i], b[i], v, e, tn, cc, g, path); s = (r1-r0)/(2*h); x[i] = r; b[i] = bb
            q[i] += -a*a/2-np.log(s)-r-(r+(ly-J)**2/(2*(rho*J)**2))+t*t/2 if s > 0 and np.isfinite(s) else -np.inf        # prior of the direction, slope dI/da = I s, density of the measurement over that of the drawn value
        top = q.max(); p = np.exp(q-top); p /= p.sum(); U = np.random.random()/M; C = p[0]; j = 0
        for i in range(M):
            while C < U+i/M and j < M-1: j += 1; C += p[j]
            A[w, i] = j
        u[:] = x; x[:] = u[A[w]]; u[:] = b; b[:] = u[A[w]]; q[:] = 0.0
    idx = np.arange(M).astype(np.int32)
    for w in range(W-1, -1, -1):
        idx = A[w][idx]
        for k in range(g*w+1, g*w+g+1): med[k] = np.exp(np.median(X[k][idx]))
    med[0] = np.exp(np.median(X[0][idx])); return len(np.unique(idx))
def weekly_exact(n=42, M=5*10**5):
    """Counts on every seventh day: errors on the hidden days when the smoother of the first 42 days is replaced by the median of the conditional law (two independent runs)."""
    d = six(); jobs = [(c, j) for c in POP for j in range(7)]; res = [None]*len(jobs)
    def go(i):
        c, j = jobs[i]; _, I, R, D = d[c]; N = POP[c]; s = np.arange(j, len(I), 7); y = np.full(len(I), np.nan); y[s] = I[s]; w = slice(s[0], s[-1]+1); y, r, m = y[w].copy(), R[w].copy(), D[w].copy(); o = np.zeros((11, len(y)))
        lb0 = np.log(max(np.log(y[7]/y[0])/7+.03, .005)/(N-r[0]-m[0]-y[0])); q, _ = search(y, r, m, N, lb0, *G9, *G5, o, EVALS); path_loglik(q, y, r, m, N, lb0, *G9, *G5, o); P = np.empty((2, n+1)); left = [weekly_particles(y, r, m, N, lb0, *np.exp(q), n, M, z+1, P[z]) for z in range(2)]
        h = np.array([t for t in range(len(y)) if t % 7]); a = (np.exp(o[4])/I[w]-1); e = [a.copy(), a.copy()]
        for z in range(2): e[z][:n+1] = P[z]/I[w][:n+1]-1
        res[i] = dict(program=a[h], exact=e[0][h], again=e[1][h], first=h <= n, left=min(left), gap=float(np.abs(np.log(P[0]/P[1])).max()))
    pmap(go, len(jobs))
    out = {}
    for c in POP:
        z = [r for r, k in zip(res, jobs) if k[0] == c]; f = np.concatenate([r['first'] for r in z]); out[c] = dict(starting_values_left=min(r['left'] for r in z), largest_log_difference_of_two_runs=max(r['gap'] for r in z))
        for k in ('program', 'exact', 'again'): e = np.concatenate([r[k] for r in z]); out[c][k] = dict(all_days=100*rms(e), first_42=100*rms(e[f]))
    return out
def windows(H=10):
    """Figure 8 of the reference paper on all windows of ten days: mean square error of I, R, and D, each divided by its largest value in the window; mean over the windows."""
    out = {}
    for c in POP:
        z = np.load(os.path.join(RES, f'real_six_{c}.npz')); n = list(z['names']); Y = z['Y'][:, :, :H]; M = np.maximum(Y.max(2, keepdims=True), 1); out[c] = {k: np.mean(((z['F'][n.index(v)][:, :, :H]-Y)/M)**2, (0, 2)).tolist() for k, v in NAMES.items()}
    return out
@njit(cache=True, nogil=True, error_model='numpy')
def model_paths(I, S, a, g, b, s1, s2, H, M, seed, O):
    """Paths of the stochastic model from today's counts, one Euler step per day as in its fit; O[path, (I, dR, dD), day]."""
    np.random.seed(seed)
    for i in range(M):
        x, s, r, d = I, S, 0.0, 0.0
        for k in range(H): f = min(b*s*x, s); u = x*(a+s1*np.random.normal()); w = x*(g+s2*np.random.normal()); s -= f; x = max(x+f-u-w, 1e-3*x); r += u; d += w; O[i,0,k], O[i,1,k], O[i,2,k] = x, r, d
def cover(H=14, M=DRAWS):
    """Share of the reported numbers inside the 95 percent limits and interval score in percent of the reported number: stochastic model with the likelihood estimates of the reference method from the last 14 days, and the reduced method."""
    d = six(); out = {}
    for c in POP:
        _, I, R, D = d[c]; N = POP[c]; T = np.arange(14, len(I)-H); L = np.empty((len(T), 2, 3, H))
        def go(i):
            t = T[i]; s = slice(t-14, t+1); y, r, m = I[s], R[s], D[s]; S = N-r-m-y; a, g, b, s1, s2 = reference_ml(y, r, m, S[0], 1.); O = np.empty((M, 3, H)); model_paths(y[-1], S[-1], a, g, b, s1, s2, H, M, 1+t, O); L[i] = np.quantile(O, (.025, .975), axis=0)+np.array([0., r[-1], m[-1]])[None, :, None]
        pmap(go, len(T)); z = np.load(os.path.join(RES, f'real_six_{c}.npz')); assert np.array_equal(z['T'], T); Y = z['Y']; out[c] = {}
        for k, l in (('reference, ML, 14 days', L), ('reduced', z['B'])):
            y, u, w = Y, l[:, 0], l[:, 1]; hit = (y >= u) & (y <= w); sc = ((w-u)+40*np.maximum(u-y, 0)+40*np.maximum(y-w, 0))/np.maximum(y, 1); out[c][k] = {f'{v}{h}': dict(cover=100*float(np.mean(hit[:, q, h-1])), later=100*float(np.mean(hit[60:, q, h-1])), score=100*float(np.mean(sc[:, q, h-1])), score_median=100*float(np.median(sc[:, q, h-1])), score_later=100*float(np.mean(sc[60:, q, h-1]))) for q, v in enumerate('IRD') for h in (1, 7, 14)}
    return out
@njit(cache=True, nogil=True, error_model='numpy')
def trend_filter(q, y, o):
    """No records: log I moves with a net growth rate that is a random walk.  q = log(rho, kappa, tau); o: filtered level, rate, smoothed rate.  Returns the log likelihood."""
    n = len(y); r, k, t = np.exp(q[0])**2, np.exp(q[1])**2, np.exp(q[2])**2; m0, m1 = np.log(y[0]), max((np.log(y[-1])-np.log(y[0]))/(n-1), -.05); a, b, c = .09, 0.0, .01; ll = 0.0; F = np.empty((n, 5)); Q = np.empty((n, 5))
    for i in range(n):
        Q[i] = m0, m1, a, b, c; V = a+r; e = np.log(y[i])-m0; ll -= .5*(np.log(2*np.pi*V)+e*e/V); g0, g1 = a/V, b/V; m0 += g0*e; m1 += g1*e; c -= g1*b; b -= g0*b; a -= g0*a; F[i] = m0, m1, a, b, c; m0 += m1; a += 2*b+c+t; b += c; c += k
    s0, s1 = F[-1,0], F[-1,1]; o[0], o[1] = F[:,0], F[:,1]; o[2,-1] = s1
    for i in range(n-2, -1, -1):
        A, B, C = F[i,2], F[i,3], F[i,4]; pa, pb, pc = Q[i+1,2], Q[i+1,3], Q[i+1,4]; de = pa*pc-pb*pb; d0, d1 = s0-Q[i+1,0], s1-Q[i+1,1]; u0 = (pc*d0-pb*d1)/de; u1 = (pa*d1-pb*d0)/de; s0 = F[i,0]+(A+B)*u0+B*u1; s1 = F[i,1]+(B+C)*u0+C*u1; o[2,i] = s1
    return ll
def no_records(H=14, back=7):
    """Forecasts of I by the same kind of filter without the records: the net growth rate of log I is a random walk; window, priors, search, and the return of the growth rate to zero are those of the reduced method.  Rms and median relative error in percent."""
    from scipy.optimize import minimize
    d = six(); out = {}; ce = STARTS[0]
    def best(y, o):
        f = lambda q: -trend_filter(q, y, o)+.5*np.sum(((q-ce)/1.5)**2); run = lambda s: minimize(f, s, method='Nelder-Mead', options=dict(maxfev=EVALS, xatol=1e-2, fatol=1e-3)); r = min((run(s) for s in STARTS), key=lambda r: r.fun); return min(r, run(r.x), key=lambda r: r.fun).x
    for c in POP:
        I = d[c][1]; T = np.arange(14, len(I)-H); E = np.empty((len(T), H))
        def go(i):
            t = T[i]; y = np.maximum(I[max(0, t-WIN):t+1], 1.); o = np.empty((3, len(y))); q = best(y, o); trend_filter(q, y, o); E[i] = np.exp(o[0,-1]+np.median(o[2,-back:])*np.cumsum(PHI**np.arange(1, H+1)))/I[t+1:t+1+H]-1
        pmap(go, len(T)); out[c] = {str(h): dict(rms=100*rms(E[:, h-1]), median=100*float(np.median(np.abs(E[:, h-1]))), later=100*rms(E[60:, h-1])) for h in (7, 14)}
    return out
def settings():
    """Reduced method with other factors for the return of the growth rate to zero and with other windows: rms relative error of I seven days ahead, percent."""
    d = six(); out = {}
    for p, w in ((.8, WIN), (.85, WIN), (.95, WIN), (1., WIN), (PHI, 42), (PHI, 168)):
        r = out[f'factor {p}, {w} days'] = {}
        for c in POP:
            _, I, R, D = d[c]; T = np.arange(14, len(I)-14); E = np.empty(len(T))
            def go(i): t = T[i]; s = slice(max(0, t-w), t+1); E[i] = forecast(I[s].copy(), R[s].copy(), D[s].copy(), POP[c], 7, 100, 1+t, *G9, *G5, EVALS, p)[0][0, 0, 6]/I[t+7]-1
            pmap(go, len(T)); r[c] = 100*rms(E)
    return out
def population():
    """Reduced method when N is taken twice too large: rms relative error of I seven days ahead, percent."""
    d = six(); out = {}
    for c in POP:
        _, I, R, D = d[c]; T = np.arange(14, len(I)-14); E = np.empty(len(T))
        def go(i): t = T[i]; s = slice(max(0, t-WIN), t+1); E[i] = forecast(I[s].copy(), R[s].copy(), D[s].copy(), 2*POP[c], 7, 100, 1+t, *G9, *G5, EVALS)[0][0, 0, 6]/I[t+7]-1
        pmap(go, len(T)); out[c] = 100*rms(E)
    return out
def weekdays():
    """Mean relative error of the forecasts of I seven days ahead (percent) by the weekday of the last day of data, Monday to Sunday, without the first 60 starting days."""
    from datetime import date
    out = {}
    for c in POP:
        e, z = errors(c); w = np.array([date.fromisoformat(str(z['dates'][t])).weekday() for t in z['T']])[60:]; out[c] = {m: [100*float(v[60:, 0, 6][w == k].mean()) for k in range(7)] for m, v in e.items()}
    return out
def constant_rate(w=14):
    """Reduced method with a constant transmission rate (kappa = 1e-6), last w days, same forecast step: rms relative error of I seven days ahead, percent."""
    d = six(); out = {}
    for c in POP:
        _, I, R, D = d[c]; T = np.arange(14, len(I)-14); E = np.empty(len(T))
        def go(i): t = T[i]; s = slice(max(0, t-w), t+1); E[i] = forecast(I[s].copy(), R[s].copy(), D[s].copy(), POP[c], 7, 100, 1+t, *G9, *G5, EVALS, PHI, NO, 7, 1e-6)[0][0, 0, 6]/I[t+7]-1
        pmap(go, len(T)); out[c] = dict(rms=100*rms(E), median=100*float(np.median(np.abs(E))), first=100*rms(E[:60]), later=100*rms(E[60:]))
    return out
def likelihood_drift(H=14):
    """Likelihood version of the reference method, last 14 days, with alpha only (as printed) and with alpha + gamma in the drift of I in the formula for beta: rms relative error of I seven days ahead, percent."""
    d = six(); out = {}
    for c in POP:
        _, I, R, D = d[c]; T = np.arange(14, len(I)-H); E = np.empty((len(T), 2))
        for i, t in enumerate(T):
            s = slice(t-14, t+1); y, r, m = I[s], R[s], D[s]; S = POP[c]-r-m-y
            for j in range(2): a, g, b, _, _ = reference_ml(y, r, m, S[0], 1., 0., j == 1); E[i,j] = sird_ahead(y[-1], S[-1], a, g, b, 7)[0,6]/I[t+7]-1
        out[c] = {k: dict(rms=100*rms(E[:,j]), median=100*float(np.median(np.abs(E[:,j])))) for j, k in enumerate(('alpha only', 'alpha + gamma'))}
    return out
rms = lambda v: float(np.sqrt(np.mean(np.asarray(v)**2)))
JOBS = dict(blocks=blocks, splits=splits, records=records, weekly_exact=weekly_exact, windows=windows, cover=cover, no_records=no_records, settings=settings, constant_rate=constant_rate, constant_rate_84=lambda: constant_rate(WIN), likelihood_drift=likelihood_drift, population=population, weekdays=weekdays)
if __name__ == '__main__':
    for k in sys.argv[1:] or JOBS: Store('six_'+k).run('all', JOBS[k])
