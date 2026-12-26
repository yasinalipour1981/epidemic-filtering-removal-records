"""Shared helpers: results are written after every block, so a stopped run continues where it ended."""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import json, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import fresh
from kernels import *
from fit import em, spread, fit_free, start_values, reference_ls, reference_ml
RES = os.environ.get('RES_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); CPU = int(os.environ.get('CPU', 16))
G15 = gauss(15); G9 = gauss(9); G5 = gauss(5)
SETS = {'set1': dict(a=.34, b=.9, g=.02, s1=1., s2=1., rho=1., S0=10., I0=2.5, n=50, dt=.02), 'set2': dict(a=1.04, b=1.2, g=2., s1=.4, s2=1., rho=1., S0=10., I0=.5, n=50, dt=.02),
        'daily': dict(a=.1, b=3e-5, g=.01, s1=.08, s2=.01, rho=100., S0=9900., I0=100., n=90, dt=1.)}
SETS['set2_low'] = dict(SETS['set2'], rho=float(np.sqrt(.1)))
CV = .5                                          # sd of log I(0) in the prior

class Store:
    def __init__(self, name): self.path = os.path.join(RES, name+'.json'); self.d = json.load(open(self.path)) if os.path.exists(self.path) else {}
    def run(self, key, fn, force=False):
        """Runs fn() unless the block is on disk already."""
        if key in self.d and not force: return self.d[key]
        t = time.time(); v = fn(); v['seconds'] = round(time.time()-t, 2); self.d[key] = v
        tmp = self.path+'.tmp'; json.dump(self.d, open(tmp, 'w'), indent=0, default=float); os.replace(tmp, self.path); print(f'{os.path.basename(self.path)}: {key} done in {v["seconds"]} s', flush=True); return v

def pmap(f, M):
    f(0)
    with ThreadPoolExecutor(CPU) as ex: list(ex.map(f, range(M)))

def score(J, c, lo, hi):
    """rmse with its Monte Carlo standard error, mean width, coverage (percent), and interval score of 95 percent intervals."""
    s = (hi-lo)+40*np.maximum(lo-J, 0)+40*np.maximum(J-hi, 0); e = (c-J)**2; e = e.mean(1) if e.ndim > 1 else e; r = np.sqrt(e.mean())
    return dict(rmse=r, se=e.std()/np.sqrt(len(e))/(2*r), width=np.mean(hi-lo), cover=100*np.mean((J >= lo) & (J <= hi)), score=np.mean(s))

def law(m, P, log):
    """Point estimate and 95 percent limits of a normal law, for I itself or for log I.  For log I, the estimate is the median exp(m); the mean exp(m + P/2) is not reliable when P is large."""
    P = np.maximum(P, 0); h = 1.96*np.sqrt(P); return (np.exp(m), np.exp(m-h), np.exp(m+h)) if log else (m, m-h, m+h)

def bands(o, log):
    """Estimates and limits from the rows of a filter output (paths, rows, times).  update: the record of the step is known, the reading is not."""
    return {nm: law(o[:, q], o[:, q+1], log) for nm, q in (('update', 2), ('filter', 0), ('smoother', 4))}

def reduced_ahead(x, P, c, b, a, v, dt, cov=0., varb=0.):
    """Law of log I one step ahead from the filter law N(x, P) of log I, the recorded sum c and the rate b (log b with variance varb, covariance cov): nothing of the next step is known.
    Returns mean and variance of log I; the share of S that is lost during the step enters at second order."""
    I = np.exp(x); S = np.maximum(c-I, 0); g = b*S-a; Sm = S*np.exp(-b*I*(1+g*dt/4)*dt/2); return x+(b*Sm-a-v/2)*dt, (1-b*I*dt)**2*P+2*(1-b*I*dt)*b*S*dt*cov+(b*S*dt)**2*varb+v*dt

def ahead(nm, o, c, b, a, v, dt):
    """One step ahead for every method: estimate and limits at the times 1..n from the data up to the step before.  c: recorded sum at the times 0..n."""
    if nm.startswith('reference') or nm == 'readings_ekf': return law(o[:, 2, 1:], o[:, 3, 1:], False)
    if nm in ('record_ekf_20', 'ensemble'): return law(o[:, 6, 1:], o[:, 7, 1:], nm == 'ensemble')
    x, P, z = o[:, 0, :-1], o[:, 1, :-1], c[:, :-1]
    if nm == 'record_ekf': return law(x+(b*(z-x)-a)*x*dt, (1+(b*(z-2*x)-a)*dt)**2*P+v*(x*x+P)*dt, False)
    return law(*reduced_ahead(x, P, z, b, a, v, dt), True)

def scores(nm, o, X, p):
    """Forecast, filter, and smoother of one method, constants known: scores over all paths and the times 1..n."""
    I, S, R, D, y = X; J = I[:, 1:]; c = p['S0']+p['I0']-R-D; B = bands(o, nm in ('ensemble', 'reduced')); r = {}
    for l, z in (('forecast', ahead(nm, o, c, p['b'], p['a']+p['g'], p['s1']**2+p['s2']**2, p['dt'])), ('filter', [q[:, 1:] for q in B['filter']]), ('smoother', [q[:, 1:] for q in B['smoother']])):
        r[l] = dict(score(J, *z), widths=np.mean(z[2]-z[1], 0)[1:11].tolist(), covers=(100*np.mean((J >= z[1]) & (J <= z[2]), 0))[1:11].tolist())
    return r

def fits(X, p, known=True):
    """The two estimates of Theorem 3 at the times 1..n: least squares for the end value (beta and N known) and isotonic regression (no constant known)."""
    I, S, R, D, y = X; M, n1 = I.shape; N = p['S0']+p['I0']; b = np.full(n1-1, p['b']); T = np.zeros((M, n1))
    if known: pmap(lambda i: terminal_fit(y[i], R[i], D[i], N, b, p['dt'], T[i]), M)
    return T[:, 1:], np.array([increasing_fit((y[i]+R[i]+D[i])[1:]) for i in range(M)])-(R+D)[:, 1:]

def plain_ahead(I, P, c, b, a, v, dt):
    """One step of the model without noise from the estimate I with the variance P; the variance of the noise of the step is added."""
    S = c-I; Sm = S*np.exp(-b*I*(1+(b*S-a)*dt/4)*dt/2); return I*np.exp((b*Sm-a)*dt), (1+(b*(c-2*I)-a)*dt)**2*P+v*I*I*dt

def fit_scores(X, p, M0, P0):
    """Forecast, filter, and smoother of the two estimates of Theorem 3, constants known.  Filter: last value of the fit to the data up to this time; at t_0, the mean of the starting law.  Isotonic regression has no intervals."""
    I, S, R, D, y = X; M, n1 = I.shape; N = p['S0']+p['I0']; b = np.full(n1-1, p['b']); J = I[:, 1:]; c = N-R-D; k = (c[:, :-1], p['b'], p['a']+p['g'], p['s1']**2+p['s2']**2, p['dt']); o = np.zeros((M, 4, n1))
    pmap(lambda i: terminal_laws(y[i], R[i], D[i], N, b, p['rho'], p['dt'], M0[i], P0[i], o[i]), M); Z = (R+D)[:, 1:]; z = y[:, 1:]+Z; last = np.array([increasing_last(u) for u in z])-Z
    def point(A): e = np.mean((A-J)**2, 1); q = np.sqrt(e.mean()); return dict(rmse=float(q), se=float(e.std()/np.sqrt(M)/(2*q)))
    return {'terminal': {l: score(J, *law(m, V, False)) for l, (m, V) in (('forecast', plain_ahead(o[:, 0, :-1], o[:, 1, :-1], *k)), ('filter', (o[:, 0, 1:], o[:, 1, 1:])), ('smoother', (o[:, 2, 1:], o[:, 3, 1:])))},
            'monotone': {'forecast': point(plain_ahead(np.column_stack([M0, last[:, :-1]]), 0., *k)[0]), 'filter': point(last), 'smoother': point(np.array([increasing_fit(u) for u in z])-Z)}}

def prior(p, M, seed=3):
    m0 = np.log(p['I0'])+CV*np.random.default_rng(seed).normal(size=M); M0 = np.exp(m0+CV*CV/2); return m0, M0, M0**2*(np.exp(CV*CV)-1)

def data(p, M, seed, inner=50, tau=0., corr=0.): return simulate(M, p['n'], inner, p['dt'], np.full(p['n'], p['b']), p['a'], p['g'], p['s1'], p['s2'], p['S0'], p['I0'], p['rho'], seed, tau, corr)

def filters(p, X, m0, M0, P0, which=('reference', 'readings_ekf', 'record_ekf', 'record_ekf_20', 'ensemble', 'reduced'), euler=False, **kw):
    """Known constants.  Returns {name: output of shape (paths, 6, n+1)} ."""
    I, S, R, D, y = X; M, n1 = I.shape; N = p['S0']+p['I0']; b = np.full(n1-1, p['b']); out = {w: np.zeros((M, 8 if w in ('record_ekf_20', 'ensemble', 'reduced') else 6, n1)) for w in which}
    def go(i):
        if 'reference' in out: reference_filter(y[i], S[i], b, p['a'], p['g'], (p['s1']+p['s2'])**2, p['rho'], p['dt'], M0[i], P0[i], out['reference'][i])
        if 'readings_ekf' in out: readings_ekf(y[i], N, b, p['a'], p['g'], p['s1']**2+p['s2']**2, p['rho'], p['dt'], M0[i], P0[i], out['readings_ekf'][i])
        if 'record_ekf' in out: record_ekf(y[i], R[i], D[i], N, b, p['a'], p['g'], p['s1'], p['s2'], p['rho'], p['dt'], M0[i], P0[i], out['record_ekf'][i])
        if 'record_ekf_20' in out: record_ekf_fine(y[i], R[i], D[i], N, b, p['a'], p['g'], p['s1'], p['s2'], p['rho'], p['dt'], M0[i], P0[i], 20, out['record_ekf_20'][i])
        if 'ensemble' in out: ensemble(y[i], R[i], D[i], N, b, p['a'], p['g'], p['s1'], p['s2'], p['rho'], p['dt'], m0[i], CV, kw.get('members', 200), kw.get('inner', 4), 7+i, out['ensemble'][i])
        if 'reduced' in out: reduced(y[i], R[i], D[i], N, b, p['a'], p['g'], p['s1'], p['s2'], p['rho'], p['dt'], m0[i], CV, *G15, out['reduced'][i], int(kw.get('size', 1)), kw.get('inner_var', True), kw.get('explicit', True), euler, False, kw.get('tau', 0.0))
    pmap(go, M); return out
