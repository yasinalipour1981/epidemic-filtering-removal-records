"""Section 6.4: distance of the reduced filter and smoother from the conditional mean, which is the optimal estimate.
The conditional law of the simulated model is computed by a particle filter that takes the same small steps as the simulation and is led through the
recorded values of R and D (guided proposal of Durham and Gallant).  For the smoother the particles are resampled with a look-ahead weight taken from the reduced
method, which changes the efficiency but not the limit.  Two independent runs per path remove the Monte Carlo error: E (A - I)(B - I) is the mean square error of the exact conditional mean."""
import sys
from lab import *
st = Store('exact'); INNER = 50; RUNS = {'set1': (1200, 4000), 'set2': (1200, 4000), 'set2_low': (1200, 4000), 'daily': (600, 8000)}      # paths, particles of the filter (the smoother needs a quarter)
@njit(cache=True, nogil=True, error_model='numpy')
def particles(y, R, D, N, b, a, g, s1, s2, rho, dt, m0, sd0, inner, M, seed, guide, wide, out):
    """guide: rows filter mean and variance, smoother mean and variance of log I; wide > 0: look-ahead with the smoother variance times `wide` (rows 1 to 4 of out), wide = 0: plain filter.
    out rows: filter mean of I; smoother mean of I; smoother mean and sd of log I; number of distinct ancestors."""
    np.random.seed(seed); n = len(y)-1; h = dt/inner; q = np.sqrt(h); H = np.empty((n+1, M)); anc = np.empty((n, M), np.int32); s = np.empty(M); lw = np.zeros(M); w = np.empty(M); new = np.empty(M); G = np.zeros(M)
    c0 = N-R[0]-D[0]
    for i in range(M):
        while True:
            l = guide[2, 0]+np.sqrt(wide*guide[3, 0])*np.random.normal() if wide > 0 else m0+sd0*np.random.normal(); x = np.exp(l)
            if x < c0: break
        if wide > 0: lw[i] = (l-guide[2, 0])**2/(2*wide*guide[3, 0])-(l-m0)**2/(2*sd0*sd0)
        s[i] = c0-x; H[0, i] = s[i]
    for k in range(n):
        c0 = N-R[k]-D[k]; best = -np.inf
        for i in range(M):
            S = s[i]; c = c0; x = c-S; l = lw[i]; u = R[k+1]-R[k]; v = D[k+1]-D[k]
            for j in range(inner):
                r = inner-j; p1 = s1*x*q; p2 = s2*x*q; f = (r-1)/r
                if r > 1:
                    e1 = np.random.normal(); e2 = np.random.normal(); t = np.sqrt(f); dr = u/r+p1*t*e1; dd = v/r+p2*t*e2
                    l += np.log(f)+(e1*e1+e2*e2)/2-(((dr-a*x*h)/p1)**2+((dd-g*x*h)/p2)**2)/2        # target density over proposal density
                else: dr = u; dd = v; l += -np.log(p1)-np.log(p2)-(((dr-a*x*h)/p1)**2+((dd-g*x*h)/p2)**2)/2
                u -= dr; v -= dd; c -= dr+dd; p = c-S*np.exp(-b*x*h); S *= np.exp(-b*h*(x+max(p, 0.0))/2); x = c-S
                if not x > 0: l = -np.inf; break
            s[i] = S; lw[i] = l-(y[k+1]-x)**2/(2*rho*rho) if x > 0 else -np.inf; best = max(best, lw[i])
        if best == -np.inf: out[:] = np.nan; return
        t = 0.0; c = N-R[k+1]-D[k+1]; m = 0.0; z = 0.0
        look = wide > 0 and k < n-1 and wide*guide[3, k+1] < guide[1, k+1]; top = -np.inf
        for i in range(M):
            if look and lw[i] > -np.inf: l = np.log(c-s[i]); G[i] = (l-guide[0, k+1])**2/(2*guide[1, k+1])-(l-guide[2, k+1])**2/(2*wide*guide[3, k+1])
            else: G[i] = 0.0
            top = max(top, lw[i]+G[i])
        for i in range(M): w[i] = np.exp(lw[i]+G[i]-top); t += w[i]
        for i in range(M): w[i] /= t; m += w[i]*(c-s[i]) if w[i] > 0 else 0.0; z += w[i]*w[i]
        out[0, k+1] = m                          # the filter mean when wide = 0
        if 1/z < M/2 and k < n-1:                # systematic resampling
            U = np.random.random()/M; C = w[0]; j = 0
            for i in range(M):
                while C < U+i/M and j < M-1: j += 1; C += w[j]
                anc[k, i] = j; new[i] = s[j]; H[k+1, i] = -G[j]
            s[:] = new; lw[:] = H[k+1]
        else:
            for i in range(M): anc[k, i] = i; lw[i] -= best
        H[k+1] = s
    idx = np.arange(M)
    for k in range(n, -1, -1):
        c = N-R[k]-D[k]; m = e = v = 0.0; last = -1; cnt = 0
        for i in range(M):
            if w[i] > 0: x = c-H[k, idx[i]]; l = np.log(x); m += w[i]*x; e += w[i]*l; v += w[i]*l*l
            if idx[i] != last: cnt += 1; last = idx[i]
        out[1, k] = m; out[2, k] = e; out[3, k] = np.sqrt(max(v-e*e, 0.0)); out[4, k] = cnt
        if k > 0:
            for i in range(M): idx[i] = anc[k-1, idx[i]]
def block(name, drawn=False, scale=1.):
    """scale: number of particles against the usual number, to see how much the result depends on it.
    drawn: log I(0) follows the starting law, whose centre is fixed.  Otherwise the true value is fixed and the centre is drawn, as in all other runs."""
    M, NP = RUNS[name]; NP = int(NP*scale); p = SETS[name]; N = p['S0']+p['I0']; m0, M0, P0 = prior(p, M)
    if drawn:
        rng = np.random.default_rng(5); I0 = p['I0']*np.exp(CV*rng.normal(size=M))
        while np.any(I0 >= N): I0 = np.where(I0 >= N, p['I0']*np.exp(CV*rng.normal(size=M)), I0)
        X = tuple(np.concatenate(z) for z in zip(*(data(dict(p, I0=x, S0=N-x), 1, 9000+i, INNER) for i, x in enumerate(I0)))); m0[:] = np.log(p['I0']); M0 = np.exp(m0+CV*CV/2); P0 = M0**2*(np.exp(CV*CV)-1)
    else: X = data(p, M, 9000, INNER)
    I, S, R, D, y = X; c = (p['b'], p['a'], p['g'], p['s1'], p['s2'], p['rho'], p['dt'])
    o = filters(p, X, m0, M0, P0, ('reduced',))['reduced']; G = np.zeros((4, M, 5, p['n']+1)); J = I[:, 1:]; r = dict(particles=NP)
    def go(i):
        for z in range(4):
            for more in (1, 10, 100):            # more particles when all of them left the admissible range
                G[z, i] = 0; particles(y[i], R[i], D[i], N, *c, m0[i], CV, INNER, more*(NP if z < 2 else NP//4), 10**6*(z+1)+i, o[i][[0, 1, 4, 5]], 0. if z < 2 else 4., G[z, i])
                if np.isfinite(G[z, i]).all(): break
    pmap(go, M); ok = np.isfinite(G).all((0, 2, 3)); r['paths'] = int(ok.sum()); r['left_out'] = int(M-ok.sum())
    for law, q, u, z in (('filter', 0, 0, 0), ('smoother', 4, 2, 1)):
        A, B, C = G[u, ok, z, 1:]-J[ok], G[u+1, ok, z, 1:]-J[ok], np.exp(o[ok, q, 1:])-J[ok]; opt = np.mean(A*B, 1); red = np.mean(C*C, 1); mc = np.mean((A-B)**2)/2; rng = np.random.default_rng(0)
        bt = [red[i].mean()/opt[i].mean() for i in (rng.integers(0, len(red), len(red)) for _ in range(2000))]
        r[law] = dict(optimal=float(np.sqrt(opt.mean())), reduced=float(np.sqrt(red.mean())), ratio=float(np.sqrt(red.mean()/opt.mean())), lo=float(np.sqrt(np.percentile(bt, 2.5))), hi=float(np.sqrt(np.percentile(bt, 97.5))), mc_share=float(mc/opt.mean()))
    s = np.maximum((G[2, ok, 3, 1:]+G[3, ok, 3, 1:])/2, 1e-300); q = np.sqrt(o[ok, 5, 1:])/s; r['sd_ratio'] = float(np.median(q)); r['sd_range'] = np.percentile(q, [10, 90]).tolist(); r['ancestors'] = float(np.median(G[2:, ok, 4, 1].min(0))); return r
JOBS = {nm+z: (nm, *a) for z, a in (('', (False,)), ('_drawn', (True,)), ('_half', (False, .5)), ('_drawn_half', (True, .5))) for nm in ('set1', 'set2', 'set2_low', 'daily')}
if __name__ == '__main__':
    for k in sys.argv[1:] or JOBS: print(k, st.run(k, lambda: block(*JOBS[k])))
