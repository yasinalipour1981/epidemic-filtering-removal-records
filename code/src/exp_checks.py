"""Single numbers quoted in the text: the variance term of the reference filter, the fading of the end error, the growth of the error of I in set 1, several readings a day without the record, the damping factor of the Italian forecasts, and the value of the record on hidden Italian counts."""
import sys
from lab import *
st = Store('checks'); rms = lambda e: float(np.sqrt(np.mean(e**2))); est = lambda o, q=4: np.exp(o[:, q])          # median of I under the law of log I
def variance_term():
    """Reference filter with sigma1^2 + sigma2^2 in place of (sigma1 + sigma2)^2: relative change of the errors in percent."""
    r = {}
    for nm in ('set1', 'set2', 'set2_low', 'daily'):
        p = SETS[nm]; M = 1000; X = data(p, M, 1000); m0, M0, P0 = prior(p, M); I, S, R, D, y = X; o = np.zeros((2, M, 6, p['n']+1)); b = np.full(p['n'], p['b'])
        for z, v in enumerate(((p['s1']+p['s2'])**2, p['s1']**2+p['s2']**2)): pmap(lambda i: reference_filter(y[i], S[i], b, p['a'], p['g'], v, p['rho'], p['dt'], M0[i], P0[i], o[z, i]), M)
        r[nm] = {law: 100*(rms(o[1, :, q, 1:]-I[:, 1:])/rms(o[0, :, q, 1:]-I[:, 1:])-1) for law, q in (('forecast', 2), ('filter', 0), ('smoother', 4))}
    return r
def variance_term_estimated():
    """The same change when the constants are estimated (daily example, least squares and likelihood)."""
    from fit import reference_ls, reference_ml
    p = SETS['daily']; M = 1000; X = data(p, M, 9000); m0, M0, P0 = prior(p, M); I, S, R, D, y = X; n1 = I.shape[1]; o = np.zeros((2, 2, M, 6, n1))
    def go(i):
        Y = y[i].copy(); Y[0] = M0[i]; a, g, b = reference_ls(Y, R[i], D[i], p['S0'], 1.); q = reference_ml(Y, R[i], D[i], p['S0'], 1., 2*p['rho']); A = np.concatenate([[0.], np.cumsum(np.maximum(Y[:-1], 0))])
        for u, c in enumerate(((a, g, b), (q[0], q[1], q[2]))):
            for z, v in enumerate(((q[3]+q[4])**2, q[3]**2+q[4]**2)): reference_filter(y[i], p['S0']*np.exp(-c[2]*A), np.full(n1-1, c[2]), c[0], c[1], v, p['rho'], 1., M0[i], P0[i], o[u, z, i])
    pmap(go, M); f = lambda u, z, q: rms(o[u, z, :, q, 1:]-I[:, 1:]); return {nm: {law: 100*(f(u, 1, q)/f(u, 0, q)-1) for law, q in (('forecast', 2), ('filter', 0), ('smoother', 4))} for u, nm in enumerate(('least squares', 'likelihood'))}
def euler_weights():
    """Data with one Euler step per record: smoother errors of the reduced method with and without the weights for the sizes of the increments, and of the extended Kalman filter with the record."""
    r = {}
    for nm in ('set1', 'set2', 'set2_low'):
        p = SETS[nm]; M = 3000; X = data(p, M, 1000, 1); m0, M0, P0 = prior(p, M); f = lambda which, log, **kw: float(score(X[0][:, 1:], *(z[:, 1:] for z in bands(filters(p, X, m0, M0, P0, (which,), euler=True, inner_var=False, **kw)[which], log)['smoother']))['rmse'])
        r[nm] = {'reduced': f('reduced', True), 'reduced, no weights': f('reduced', True, size=False), 'record_ekf': f('record_ekf', False)}
    return r
@njit(cache=True)
def first_power(y, S, b, a, g, var, rho, dt, m, P):
    """Filter of the reference method with the first power of m in the predicted variance."""
    o = np.empty(len(y)-1)
    for k in range(len(y)-1): w = 1+(b*S[k]-a-g)*dt; P = w*w*P+var*max(m, 0.0)*dt; m = w*m; K = P/(P+rho*rho); m += K*(y[k+1]-m); P *= 1-K; o[k] = m
    return o
def power():
    r = {}
    for nm in ('set1', 'set2', 'set2_low', 'daily'):
        p = SETS[nm]; M = 1000; I, S, R, D, y = data(p, M, 1000); m0, M0, P0 = prior(p, M); v = (p['s1']+p['s2'])**2; e = np.array([first_power(y[i], S[i], p['b'], p['a'], p['g'], v, p['rho'], p['dt'], M0[i], P0[i])-I[i, 1:] for i in range(M)]); r[nm] = {'filter error with m in place of m^2': rms(e)}
    return r
def mean_or_median():
    """Mean exp(m + P/2) in place of the median exp(m) as the estimate of I, constants known: change of the errors of the reduced method in percent."""
    r = {}
    for nm in ('set1', 'set2', 'set2_low', 'daily'):
        p = SETS[nm]; M = 1000 if nm == 'daily' else 3000; X = data(p, M, 9000 if nm == 'daily' else 1000); m0, M0, P0 = prior(p, M); o = filters(p, X, m0, M0, P0, ('reduced',))['reduced']; I, S, R, D, y = X; J = I[:, 1:]; r[nm] = {}
        a, _, _ = ahead('reduced', o, p['S0']+p['I0']-R-D, p['b'], p['a']+p['g'], p['s1']**2+p['s2']**2, p['dt']); m, P = reduced_ahead(o[:, 0, :-1], o[:, 1, :-1], (p['S0']+p['I0']-R-D)[:, :-1], p['b'], p['a']+p['g'], p['s1']**2+p['s2']**2, p['dt']); r[nm]['forecast'] = 100*(rms(np.exp(m+P/2)-J)/rms(a-J)-1)
        for l, q in (('filter', 0), ('smoother', 4)): r[nm][l] = 100*(rms(np.exp(o[:, q, 1:]+o[:, q+1, 1:]/2)-J)/rms(np.exp(o[:, q, 1:])-J)-1)
    return r
def past_only():
    """Every record and reading after day k is changed; largest change of filter and forecast up to day k, over all methods and examples (known constants)."""
    r = {}
    for nm in ('set1', 'set2', 'set2_low', 'daily'):
        p = SETS[nm]; M = 60; X = data(p, M, 1000); m0, M0, P0 = prior(p, M); a = filters(p, X, m0, M0, P0); n = p['n']
        for k in (5, n//2, n-3):
            I, S, R, D, y = [z.copy() for z in X]; dR = np.diff(R, axis=1); dD = np.diff(D, axis=1); dR[:, k:] *= .6; dD[:, k:] *= 1.3; R[:, 1:] = np.cumsum(dR, 1); D[:, 1:] = np.cumsum(dD, 1); y[:, k+1:] = y[::-1][:, k+1:]; b = filters(p, (I, S, R, D, y), m0, M0, P0)
            for w in a: r[w] = max(r.get(w, 0.), float(np.nanmax(np.abs(a[w][:, :4, :k+1]-b[w][:, :4, :k+1]))))
    return r
def fading():
    """Daily example run to day 150, as in Section 7.2: factor exp(-int beta (S - I)) between day 60 and day 150, and the error of the end value."""
    p = dict(SETS['daily'], n=150); M = 1000; X = data(p, M, 500); m0, M0, P0 = prior(p, M); I, S = X[0], X[1]; o = filters(p, X, m0, M0, P0, ('reduced',))['reduced']; w = filters(p, X, m0, M0, P0, ('reduced',), size=False)['reduced']; f = np.exp(-p['b']*np.sum((S-I)[:, 60:150]+(S-I)[:, 61:151], 1)/2)
    return dict(factor_median=float(np.median(f)), factor_90=float(np.percentile(f, 90)), end_error=rms(est(o)[:, -1]-I[:, -1]), end_error_without_sizes=rms(est(w)[:, -1]-I[:, -1]), day60_error_without_sizes=rms(est(w)[:, 60]-I[:, 60]), end_infected=float(np.median(I[:, -1])), day60_error=rms(est(o)[:, 60]-I[:, 60]))
def more_readings():
    """Daily example without the record: several readings a day, each with the same error; errors at the end of each day, extended Kalman filter for (S, I)."""
    r = {}
    for j in (1, 4, 16, 64):
        p = dict(SETS['daily'], n=90*j, dt=1/j); M = 600; X = data(p, M, 9000, max(2, 48//j)); m0, M0, P0 = prior(p, M); o = filters(p, X, m0, M0, P0, ('readings_ekf',))['readings_ekf']; e = lambda q: rms(o[:, q, j::j]-X[0][:, j::j]); r[str(j)] = dict(filter=e(0), smoother=e(4))
    return r
def set1_growth():
    p = SETS['set1']; M = 3000; X = data(p, M, 1000); m0, M0, P0 = prior(p, M); o = filters(p, X, m0, M0, P0, ('reduced',))['reduced']; e = est(o)-X[0]; return {str(k): rms(e[:, k]) for k in (1, 5, 10, 20, 30, 40, 50)}
def damping():
    """Italian counts: error of the seven-day forecast of I (percent) for several damping factors of the trend."""
    from exp_real import italy, POP, WIN, DRAWS, EVALS, forecast, G9, G5
    _, I, R, D = italy()['Italy']; T = list(range(14, len(I)-7)); ph = (0., .7, .8, .9, .95, 1.); e = np.zeros((len(T), len(ph)))
    def go(i): t = T[i]; s = slice(max(0, t-WIN), t+1); e[i] = forecast(I[s].copy(), R[s].copy(), D[s].copy(), POP['Italy'], 7, DRAWS, 1+t, *G9, *G5, EVALS, PHI, np.array(ph))[1][:, 0, 0, 6]/I[t+7]-1
    pmap(go, len(T)); return {str(p): 100*rms(e[:, j]) for j, p in enumerate(ph)}
def hidden_counts(GA=None, GB=None):
    """Italian counts: only every g-th count of infected people is used, the days between are reconstructed; relative error in percent.
    interpolation: monotone cubic for log I; record: the same for log(I + R + D), then the recorded R + D is subtracted; reduced: the method of Section 6 with a moving rate (GA, GB: other quadrature nodes)."""
    from scipy.interpolate import PchipInterpolator
    from exp_real import italy, POP, EVALS, G9, G5, search, path_loglik
    GA, GB = GA or G9, GB or G5
    _, I, R, D = italy()['Italy']; n = len(I); N = POP['Italy']; out = {}; pct = lambda v: 100*rms(np.concatenate(v))
    for g in (2, 3, 7):
        late = ', after the first gap'; E = {k+z: [] for k in ('interpolation', 'record', 'reduced') for z in ('', late)}
        for j in range(g):
            s = np.arange(j, n, g); h = np.array([t for t in range(s[0], s[-1]) if (t-j)%g]); f = lambda X: np.exp(PchipInterpolator(s, np.log(X[s]))(h)); e1 = f(I)/I[h]-1; e2 = (f(I+R+D)-R[h]-D[h])/I[h]-1
            y = np.full(n, np.nan); y[s] = I[s]; w = slice(s[0], s[-1]+1); y, r, d = y[w].copy(), R[w].copy(), D[w].copy(); o = np.zeros((11, len(y))); lb0 = np.log(max(np.log(y[g]/y[0])/g+.03, .005)/(N-r[0]-d[0]-y[0]))
            q, _ = search(y, r, d, N, lb0, *GA, *GB, o, EVALS); path_loglik(q, y, r, d, N, lb0, *GA, *GB, o); e3 = (np.exp(o[4])/I[w]-1)[h-j]
            for k, e in (('interpolation', e1), ('record', e2), ('reduced', e3)): E[k].append(e); E[k+late].append(e[h-j > g])
        out[str(g)] = {k: pct(v) for k, v in E.items()}
    part = lambda v: 100*float(np.sqrt(np.mean((v[2:]-2*v[1:-1]+v[:-2])**2)/6)); out['irregular part per day, percent of I'] = {'removals': part(np.diff(R+D)/I[:-1]), 'new cases': part(np.diff(I+R+D)/I[:-1])}; return out
def italy_blocks():
    """Forecasts of the Italian counts: 95 percent limits of the error ratio (reduced method over other method) from a moving-block bootstrap over the 30 starting days, blocks of 7 days, because the forecast windows overlap."""
    z = np.load(os.path.join(RES, 'real_italy_Italy.npz')); nm = list(z['names']); F, Y = z['F'], z['Y']; e = (F-Y)/Y; T = e.shape[1]; rng = np.random.default_rng(0); B = 7; r = {}
    w = np.array([np.concatenate([np.arange(j, j+B) for j in rng.integers(0, T-B+1, T//B+1)])[:T] for _ in range(5000)]); a = nm.index('reduced')
    for k, l in (("('reference, LS', 14)", 'reference, LS, 14 days'), ("('reference, ML', 14)", 'reference, ML, 14 days'), ('last week', 'last week'), ('growth, damped', 'growth, damped')):
        r[l] = {}
        for v, q in zip('IRD', range(3)):
            for h in (1, 3, 7):
                x, y = e[a, :, q, h-1]**2, e[nm.index(k), :, q, h-1]**2; b = np.sqrt(x[w].mean(1)/y[w].mean(1)); r[l][f'{v}{h}'] = [float(np.sqrt(x.mean()/y.mean())), *np.percentile(b, [2.5, 97.5]).tolist()]
    return r
def euler_paths():
    """Section 7.4: error of single paths of set 1 when the exact step is replaced by an Euler step (the variance inside a step is kept)."""
    p = SETS['set1']; M = 1000; X = data(p, M, 9000); m0, M0, P0 = prior(p, M); r = {}
    for nm, eu in (('exact step', False), ('Euler step', True)):
        o = filters(p, X, m0, M0, P0, ('reduced',), eu)['reduced']; ok = o[:, 5, 1:].min(1) > 0; e = np.sqrt(np.mean((np.exp(o[ok, 4, 1:])-X[0][ok, 1:])**2, 1)); r[nm] = dict(unfinished=int(np.sum(~ok)), median=float(np.median(e)), q90=float(np.quantile(e, .9)), largest=float(e.max()), rmse=float(np.sqrt(np.mean(e**2))))
    return r
def known_late():
    """Section 7.3: errors with known parameters on the days 15 to 90 only, the days of the daily estimation."""
    p = SETS['daily']; M = 1000; X = data(p, M, 9000); m0, M0, P0 = prior(p, M); out = filters(p, X, m0, M0, P0, members=500); I, S, R, D, y = X; c = p['S0']+p['I0']-R-D; r = {}
    for nm, o in out.items(): z = ahead(nm, o, c, p['b'], p['a']+p['g'], p['s1']**2+p['s2']**2, p['dt'])[0]; f = bands(o, nm in ('ensemble', 'reduced'))['filter'][0]; r[nm] = dict(forecast=rms(z[:, 14:]-I[:, 15:]), filter=rms(f[:, 15:]-I[:, 15:]))
    return r
def parts_of_weight():
    """Section 7.4 and 7.2: error of the reduced method when no part, only the means, only the scales, or both parts of the weight of the increments depend on the node; last block: daily example to day 150 without any reading."""
    r = {}; K = {'none': 0, 'means': 2, 'scales': 3, 'both': 1}
    for nm in ('set1', 'set2', 'daily'):
        p = SETS[nm]; M = 1000; X = data(p, M, 9000); m0, M0, P0 = prior(p, M); r[nm] = {}
        for k, z in K.items(): o = filters(p, X, m0, M0, P0, ('reduced',), size=z)['reduced']; r[nm][k] = [rms(np.exp(o[:, q, 1:])-X[0][:, 1:]) for q in (0, 4)]
    p = dict(SETS['daily'], n=150); M = 1000; X = data(p, M, 500); m0, M0, P0 = prior(p, M); I = X[0]
    for tag, y in (('to day 150', X[4]), ('to day 150, no reading', np.full_like(X[4], np.nan))):
        r[tag] = {}
        for k, z in K.items(): e = est(filters(p, (*X[:4], y), m0, M0, P0, ('reduced',), size=z)['reduced'])-I; r[tag][k] = dict(day60=rms(e[:, 60]), day60_median=float(np.median(np.abs(e[:, 60]))), day150=rms(e[:, 150]))
    return r
def small_noise():
    """Daily example with both noise levels of the removals divided by 4, 8, and 16, constants known: rmse and coverage of filter and smoother."""
    r = {}
    for z in (4, 8, 16):
        p = dict(SETS['daily'], s1=SETS['daily']['s1']/z, s2=SETS['daily']['s2']/z); M = 1000; X = data(p, M, 9000); m0, M0, P0 = prior(p, M); o = filters(p, X, m0, M0, P0, ('reduced',))['reduced']; r[f'divided by {z}'] = {l: {k: float(v) for k, v in score(X[0][:, 1:], *[q[:, 1:] for q in bands(o, True)[l]]).items()} for l in ('filter', 'smoother')}
    return r
@njit(cache=True, error_model='numpy')
def readings_ekf_fine(y, N, b, a, g, v, rho, h, sub, m0, P0, o):
    """readings_ekf with `sub` Euler steps of length h between two readings.  o: filter and smoother of I."""
    n = len(y)-1; m = np.array([N-m0, m0]); P = P0*np.array([[1., -1.], [-1., 1.]]); mf = np.empty((n+1, 2)); Pf = np.empty((n+1, 2, 2)); mp = np.empty((n+1, 2)); Pp = np.empty((n+1, 2, 2)); FF = np.empty((n, 2, 2)); mf[0] = m; Pf[0] = P; mp[0] = m; Pp[0] = P
    for k in range(n):
        A = np.eye(2)
        for _ in range(sub):
            S, I = m; q = b*h; F = np.array([[1-q*I, -q*S], [q*I, 1+q*S-(a+g)*h]]); f = q*S*I; V = v*(I*I+P[1,1])*h; m = np.array([S-f, I+f-(a+g)*I*h]); P = F@P@F.T; P[1,1] += V; A = F@A
        FF[k] = A; mp[k+1] = m; Pp[k+1] = P; K = P[:, 1]/(P[1,1]+rho*rho); m = m+K*(y[k+1]-m[1]); P = P-np.outer(K, P[1]); mf[k+1] = m; Pf[k+1] = P
    m = mf[n].copy(); o[1,n] = m[1]
    for k in range(n-1, -1, -1): m = mf[k]+Pf[k]@FF[k].T@np.linalg.inv(Pp[k+1])@(m-mp[k+1]); o[1,k] = m[1]
    o[0] = mf[:, 1]
def readings_steps():
    """Extended Kalman filter for (S, I) with the readings only: change of the errors of filter and smoother in percent when 20 Euler steps replace one."""
    r = {}
    for nm in ('set1', 'set2', 'set2_low', 'daily'):
        p = SETS[nm]; M = 1000 if nm == 'daily' else 3000; X = data(p, M, 9000 if nm == 'daily' else 1000); m0, M0, P0 = prior(p, M); I, S, R, D, y = X; N = p['S0']+p['I0']; e = []
        for sub in (1, 20):
            o = np.zeros((M, 2, p['n']+1)); pmap(lambda i: readings_ekf_fine(y[i], N, p['b'], p['a'], p['g'], p['s1']**2+p['s2']**2, p['rho'], p['dt']/sub, sub, M0[i], P0[i], o[i]), M); e.append([rms(o[:, q, 1:]-I[:, 1:]) for q in (0, 1)])
        r[nm] = [100*(b/a-1) for a, b in zip(*e)]
    return r
@njit(cache=True)
def first_try_fails(seed, n, dt, b, a, g, s1, s2, S0, I0):
    np.random.seed(seed); s, x, q = S0, I0, np.sqrt(dt)
    for k in range(n):
        dr = a*x*dt+s1*x*q*np.random.normal(); dd = g*x*dt+s2*x*q*np.random.normal(); c = s+x-dr-dd; s -= b*s*x*dt; x = c-s
        if x <= 0 or s <= 0: return True
    return False
def redraws():
    """Data with a single Euler step per observation: number of the 3000 paths that are drawn again because a population became nonpositive."""
    return {nm: int(sum(first_try_fails(1000+i, p['n'], p['dt'], p['b'], p['a'], p['g'], p['s1'], p['s2'], p['S0'], p['I0']) for i in range(3000))) for nm, p in ((q, SETS[q]) for q in ('set1', 'set2', 'set2_low'))}
def constant_rate():
    """Italian counts: errors of the forecasts of I (percent, 1, 3, and 7 days ahead) of the reduced method with a constant transmission rate (kappa = 1e-6, no trend) and the last 14 days or all days."""
    from exp_real import italy, POP, DRAWS, EVALS, forecast, G9, G5
    _, I, R, D = italy()['Italy']; T = list(range(14, len(I)-7)); out = {}
    for w in (14, 10**6):
        e = np.zeros((len(T), 7))
        def go(i):
            t = T[i]; s = slice(max(0, t-w), t+1); e[i] = forecast(I[s].copy(), R[s].copy(), D[s].copy(), POP['Italy'], 7, DRAWS, 1+t, *G9, *G5, EVALS, PHI, np.array([0.]), 7, 1e-6)[1][0, 0, 0]/I[t+1:t+8]-1
        pmap(go, len(T)); out['last 14 days' if w == 14 else 'all days'] = [100*rms(e[:, h-1]) for h in (1, 3, 7)]
    return out
def record_steps():
    """Extended Kalman filter with the records, constants known: rmse of forecast, filter, and smoother with 20 and with 100 Euler steps between two records."""
    r = {}
    for nm in ('set1', 'set2', 'set2_low', 'daily'):
        p = SETS[nm]; M = 1000 if nm == 'daily' else 3000; X = data(p, M, 9000 if nm == 'daily' else 1000); m0, M0, P0 = prior(p, M); I, S, R, D, y = X; N = p['S0']+p['I0']; b = np.full(p['n'], p['b']); r[nm] = {}
        for sub in (20, 100):
            o = np.zeros((M, 8, p['n']+1)); pmap(lambda i: record_ekf_fine(y[i], R[i], D[i], N, b, p['a'], p['g'], p['s1'], p['s2'], p['rho'], p['dt'], M0[i], P0[i], sub, o[i]), M); r[nm][str(sub)] = [rms(o[:, q, 1:]-I[:, 1:]) for q in (6, 0, 4)]
    return r
@njit(cache=True, nogil=True, error_model='numpy')
def likelihood_path(y, R, D, S0, rho, M0, P0, k0, both, F, A, Z):
    """Reference method with its likelihood estimates, estimated again every day k >= k0 from the data up to day k (F: filter mean of day k, A: forecast mean of day k + 1) and from the whole series (Z: smoother mean)."""
    n = len(y)-1
    for k in range(k0, n+1):
        Y = y[:k+1].copy(); Y[0] = M0; a, g, b, s1, s2 = reference_ml(Y, R[:k+1].copy(), D[:k+1].copy(), S0, 1.0, 2*rho, both); u = min(k+1, n); yy = y[:u+1].copy(); C = np.zeros(u+1); r = np.zeros((6, u+1))
        if u > k: yy[u] = np.nan
        for j in range(1, u+1): C[j] = C[j-1]+max(M0 if j == 1 else y[j-1], 0.0)
        reference_filter(yy, S0*np.exp(-b*C), np.full(u, b), a, g, (s1+s2)**2, rho, 1.0, M0, P0, r); F[k] = r[0,k]
        if u > k: A[u] = r[2,u]
        else: Z[:] = r[4]
def likelihood_drift(k0=14, M=1000):
    """Daily example: errors of the likelihood version of the reference method with alpha only (as printed) and with alpha + gamma in the drift of I in the formula for beta."""
    p = SETS['daily']; X = data(p, M, 9000); I, S, R, D, y = X; m0, M0, P0 = prior(p, M); n1 = I.shape[1]; out = {}
    for both in (False, True):
        F, A, Z = (np.full((M, n1), np.nan) for _ in range(3)); pmap(lambda i: likelihood_path(y[i], R[i], D[i], p['S0'], p['rho'], M0[i], P0[i], k0, both, F[i], A[i], Z[i]), M)
        out['alpha + gamma' if both else 'alpha only'] = dict(forecast=rms(A[:, k0+1:]-I[:, k0+1:]), filter=rms(F[:, k0+1:]-I[:, k0+1:]), smoother_whole_series=rms(Z[:, 1:]-I[:, 1:]))
    return out
JOBS = dict(hidden_counts_nodes=lambda: hidden_counts(gauss(15), gauss(9)), record_steps=record_steps, parts_of_weight=parts_of_weight, small_noise=small_noise, readings_steps=readings_steps, redraws=redraws, likelihood_drift=likelihood_drift, constant_rate=constant_rate, variance_term=variance_term, variance_term_estimated=variance_term_estimated, power=power, euler_weights=euler_weights, mean_or_median=mean_or_median, past_only=past_only, fading=fading, set1_growth=set1_growth, more_readings=more_readings, damping=damping, hidden_counts=hidden_counts, italy_blocks=italy_blocks, euler_paths=euler_paths, known_late=known_late)
if __name__ == '__main__':
    for k in sys.argv[1:] or JOBS: st = Store('checks_'+k); print(k, st.run(k, JOBS[k]))
