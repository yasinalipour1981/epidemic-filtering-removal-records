"""Quick checks: inverse flow, agreement of the 1-D and 2-D filters, coverage with constant and with changing beta."""
import numpy as np, time
from numba import njit, prange
from kernels import *
GX, GW = gauss(15); HX, HW = gauss(5)
@njit(parallel=True)
def batch(y, R, D, N, a, g, s1, s2, rho, kap, dt, m0, sd0, lb0, sb0, GX, GW, HX, HW, size):
    M, n1 = y.shape; o = np.zeros((M, 10, n1)); ll = np.empty(M)
    for i in prange(M): ll[i] = reduced_beta(y[i], R[i], D[i], N, a, g, s1, s2, rho, kap, dt, m0[i], sd0, lb0, sb0, GX, GW, HX, HW, o[i], size)
    return o, ll
x = 5.; h = 1e-5; e_, B_, d_, q_ = load_slopes(3e-5, 1., 9000., 8950.); E1, B1 = load(3e-5*np.exp(1e-5), 1., 9000., 8950.); E0, B0 = load(3e-5*np.exp(-1e-5), 1., 9000., 8950.); print('slopes in log b', d_-(E1-E0)/2e-5, q_-(B1-B0)/2e-5); print('slope check', slope(x, flow(x, 3e-5, 1., 9000., 8950.), 3e-5, 1., 9000., 8950., load(3e-5, 1., 9000., 8950.)[0])-(flow(x+h, 3e-5, 1., 9000., 8950.)-flow(x-h, 3e-5, 1., 9000., 8950.))/(2*h), slope(x, flow(x, 3e-5, 1., 9000., 8950., True), 3e-5, 1., 9000., 8950., 0., True)-(flow(x+h, 3e-5, 1., 9000., 8950., True)-flow(x-h, 3e-5, 1., 9000., 8950., True))/(2*h))
x = 5.; b, dt, c0, c1 = 3e-5, 1., 9000., 8950.; print('inverse flow error', inverse_flow(flow(x, b, dt, c0, c1), b, dt, c0, c1)-x, ' Euler', inverse_flow(flow(x, b, dt, c0, c1, True), b, dt, c0, c1, True)-x)
def score(tag, I, o, beta):
    s = tag
    for q in (2, 0, 4):
        c = o[:, q, 1:]; h = 1.96*np.sqrt(o[:, q+1, 1:]); J = I[:, 1:]; s += f"  {np.sqrt(np.mean((np.exp(c)-J)**2)):8.4g} {100*np.mean(np.abs(np.log(J)-c) <= h):5.1f}"
    e = np.abs(np.log(beta)-o[:, 8, :-1]) <= 1.96*np.sqrt(o[:, 9, :-1]); print(s, f"  log beta: rmse {np.sqrt(np.mean((np.log(beta)-o[:,8,:-1])**2)):.3f} cover {100*e.mean():.1f}  failed {int(np.sum(~np.isfinite(o[:,4]).all(1)))}")
t = time.time(); n = 150; M = 600; bc = np.full(n, 3e-5); I, S, R, D, y = simulate(M, n, 40, 1., bc, .1, .01, .08, .01, 9900., 100., 100., 1)
m0 = np.log(100)+.5*np.random.default_rng(1).normal(size=M); print('rmse and coverage: prediction, filter, smoother')
for size in (True, False):
    o, ll = batch(y, R, D, 1e4, .1, .01, .08, .01, 100., 1e-4, 1., m0, .5, np.log(3e-5), .3, GX, GW, HX, HW, size); score(f"constant beta, unknown value, size={size}", I, o, bc)
n = 400; tt = np.arange(n); bv = 2.2e-5*np.exp(.45*np.sin(2*np.pi*tt/130)); I, S, R, D, y = simulate(M, n, 40, 1., bv, .1, .01, .08, .01, 99900., 100., 100., 1); bv = bv
I, S, R, D, y = simulate(M, n, 40, 1., bv/10, .1, .01, .08, .01, 99900., 100., 100., 1); print('waves: median peak', np.median(I.max(1)).round(0), 'median final S', np.median(S[:,-1]).round(0))
print('changing beta, each path cut at the first day with fewer than one infected person (below about 1e-9 of N the sum c no longer resolves I in double precision)')
for kap in (.04, .06, .09, .13, .2):
    e, f, z, zb, w = [], [], [], [], []
    for i in range(M):
        q = np.where(I[i] < 1)[0]; m = int(q[0]) if len(q) else n; o = np.zeros((10, m+1)); ll = reduced_beta(y[i,:m+1], R[i,:m+1], D[i,:m+1], 1e5, .1, .01, .08, .01, 100., kap, 1., m0[i], .5, np.log(2.2e-6), .3, GX, GW, HX, HW, o, True); J = I[i,1:m+1]
        e.append(np.exp(o[4,1:])-J); f.append(np.exp(o[0,1:])-J); z.append(np.abs(np.log(J)-o[4,1:]) <= 1.96*np.sqrt(o[5,1:])); zb.append(np.abs(np.log(bv[:m]/10)-o[8,:-1]) <= 1.96*np.sqrt(o[9,:-1])); w.append(np.sqrt(np.mean(e[-1]**2)) if np.isfinite(ll) else np.inf)
    r = lambda v: np.sqrt(np.mean(np.concatenate(v)**2)); print(f"  kappa {kap}: rmse filter {r(f):.1f} smoother {r(e):.1f}, cover {100*np.concatenate(z).mean():.1f}, cover of log beta {100*np.concatenate(zb).mean():.1f}, worst path {max(w):.1f}")
print('time', round(time.time()-t, 1))
one = np.zeros((10, n+1)); reduced_beta(y[0], R[0], D[0], 1e5, .1, .01, .08, .01, 100., .02, 1., 4.6, .5, np.log(2.2e-6), .3, GX, GW, HX, HW, one); reduced(y[0], R[0], D[0], 1e5, bv/10, .1, .01, .08, .01, 100., 1., 4.6, .5, GX, GW, np.zeros((6, n+1))); t = time.perf_counter()
for _ in range(50): reduced_beta(y[0], R[0], D[0], 1e5, .1, .01, .08, .01, 100., .02, 1., 4.6, .5, np.log(2.2e-6), .3, GX, GW, HX, HW, one)
t2 = time.perf_counter(); o1 = np.zeros((6, n+1)); 
for _ in range(50): reduced(y[0], R[0], D[0], 1e5, bv/10, .1, .01, .08, .01, 100., 1., 4.6, .5, GX, GW, o1)
print(f"one pass, n=400: 2-D {1e3*(t2-t)/50:.2f} ms, 1-D {1e3*(time.perf_counter()-t2)/50:.3f} ms")
