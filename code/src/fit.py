"""Estimation of the unknown constants.
em:        closed-form updates of alpha, gamma, sigma1, sigma2, rho from the smoothed law of I (the closed forms of the reference paper, averaged).
reference_ls, reference_ml: the estimators of the reference paper, which treat the reported I as exact."""
import numpy as np
from numba import njit, prange
from kernels import *

@njit(cache=True, error_model='numpy')
def em(y, R, D, N, dt, th, kap, m0, sd0, lb0, sb0, GX, GW, HX, HW, o, iters=60, size=True, rel=False, tol=1e-4, tau=0.0, wfit=False, cold=True):
    """th = (alpha, gamma, sigma1, sigma2, rho, w1, w2), changed in place; w1, w2 are the recording variances of the increments, updated when wfit.
    cold: the first pass does not use the sizes of dR and dD, so rough start values cannot spoil it.  Returns log likelihood and passes."""
    n = len(y)-1; good = th.copy(); last = -np.inf; q5 = len(HX); cap = 1.5*th[4]
    for it in range(iters):
        first = cold and it == 0
        ll = reduced_beta(y, R, D, N, th[0], th[1], th[2], th[3], th[4], kap, dt, m0, sd0, lb0, sb0, GX, GW, HX, HW, o, size and not first, rel, tau, th[5], th[6])
        if not np.isfinite(ll): th[:] = good; return last, it+1       # step back to the last admissible values
        good[:] = th; last = ll; old = th.copy(); v = th[2]**2+th[3]**2
        for q in range(2):
            A = R if q == 0 else D; a1 = a2 = a3 = ww = 0.0; rate = old[q]; s2 = old[2+q]**2
            for k in range(n):
                m, P = o[4,k], o[5,k]; x = A[k+1]-A[k]; be = np.exp(o[8,k]); sd = np.sqrt(P); c = N-R[k]-D[k]
                for j in range(q5):
                    I = np.exp(m+sd*HX[j]); r = be*(c-I)-old[0]-old[1]; e1 = I*dt*(1+r*dt/2); e2 = I*I*dt*(1+(r+v/2)*dt); V = s2*e2+old[5+q]; G = s2*e2/V
                    u = rate*e1+G*(x-rate*e1); z = (1-G)*s2*e2; a1 += HW[j]*u*e1/e2; a2 += HW[j]*e1*e1/e2; a3 += HW[j]*(u*u+z)/e2; ww += HW[j]*((x-u)**2+z)
            rate = max(a1/a2, 1e-10); th[q] = rate; th[2+q] = np.sqrt(max(a3-2*rate*a1+rate*rate*a2, 1e-300)/n)
            if wfit: th[5+q] = ww/n
        e = 0.0; c = 0
        for k in range(1, n+1):
            if np.isfinite(y[k]):
                m, P = o[4,k], o[5,k]; I = np.exp(m+P/2); d = (y[k]-I)**2+I*I*(np.exp(P)-1); e += d/(I*I) if rel else d; c += 1
        th[4] = min(np.sqrt(e/c), cap)           # the start value comes from second differences, which bound the reading error
        if not first and np.max(np.abs(np.log(th[:5]/old[:5]))) < tol: break
    return ll, it+1

@njit(cache=True, error_model='numpy')
def spread(y, R, D, N, dt, th, kap, m0, sd0, lb0, sb0, GX, GW, HX, HW, o, size=True, rel=False, h=0.05, tau=0.0, add=False):
    """Adds the part of the variance that comes from the estimated constants (law of total variance, linear in log th).
    add = False: o is filled first at th; add = True: the variances already in o are increased.  Returns the covariance of log th."""
    d = 5; n1 = len(y); E = np.zeros((2*d, 10, n1)); F = np.empty(2*d); base = np.zeros((10, n1)); G = np.zeros((d, 10, n1)); H = np.zeros((d, d)); ok = np.ones(d)
    f = lambda t, u: reduced_beta(y, R, D, N, t[0], t[1], t[2], t[3], t[4], kap, dt, m0, sd0, lb0, sb0, GX, GW, HX, HW, u, size, rel, tau, t[5], t[6])
    f0 = f(th, base)
    for i in range(d):
        for s in range(2):
            t = th.copy(); t[i] *= np.exp(h if s else -h); F[2*i+s] = f(t, E[2*i+s])
        if np.isfinite(F[2*i]+F[2*i+1]): G[i] = (E[2*i+1]-E[2*i])/(2*h); H[i,i] = -(F[2*i+1]+F[2*i]-2*f0)/h**2
        else: ok[i] = 0.0; H[i,i] = 1e6           # one side is not admissible: this constant is held fixed
    tmp = np.zeros((10, n1))
    for i in range(d):
        for j in range(i):
            if ok[i]*ok[j] == 0: continue
            t = th.copy(); t[i] *= np.exp(h); t[j] *= np.exp(h); a = f(t, tmp); t = th.copy(); t[i] *= np.exp(-h); t[j] *= np.exp(-h); b = f(t, tmp)
            if np.isfinite(a+b): H[i,j] = H[j,i] = -(a+b-2*f0-(F[2*i+1]+F[2*i]-2*f0)-(F[2*j+1]+F[2*j]-2*f0))/(2*h*h)
    for i in range(d): H[i,i] += 0.25          # weak normal prior with sd 2 on every log constant
    for i in range(d):
        for j in range(d):
            if not np.isfinite(H[i,j]): return np.zeros((d, d))
    w, V = np.linalg.eigh(H); w = np.maximum(w, 0.25); C = V@np.diag(1/w)@V.T
    if not add: o[:] = base
    for q in (0, 2, 4, 6, 8):
        for k in range(n1):
            g = G[:, q, k].copy(); o[q+1,k] += g@C@g
    return C

@njit(cache=True, nogil=True, error_model='numpy')
def fit_once(y, R, D, N, dt, th0, KS, TS, m0, sd0, lb0, sb0, GX, GW, HX, HW, o, size=True, rel=False, sweeps=2, tol=1e-3, wfit=False):
    """All constants unknown.  kappa (day-to-day change of log beta) and tau (white transmission noise) run over the grids KS, TS.
    The grid is scanned once at the start values, so that a poor setting cannot push the constants away; the other constants come from em.  The output averages the smoothed laws over the grid with likelihood weights.
    Returns constants, best kappa, best tau, log likelihood, covariance of the log constants."""
    nk, nt = len(KS), len(TS); LL = np.full((nk, nt), -np.inf); th = th0.copy(); ll = -np.inf; bk, bt = nk//2, nt//2; tmp = np.zeros_like(o); C = np.zeros((5, 5))
    for s in range(sweeps+1):
        if s > 0: ll, _ = em(y, R, D, N, dt, th, KS[bk], m0, sd0, lb0, sb0, GX, GW, HX, HW, tmp, 60 if s == 1 else 15, size, rel, tol, TS[bt], wfit, s == 1)
        if s > 0 and not np.isfinite(ll):        # start again with the most flexible setting, then without the sizes
            th = th0.copy(); bk, bt = nk-1, nt-1; ll, _ = em(y, R, D, N, dt, th, KS[bk], m0, sd0, lb0, sb0, GX, GW, HX, HW, tmp, 60, size, rel, tol, TS[bt], wfit)
            if not np.isfinite(ll) and size: size = False; th = th0.copy(); ll, _ = em(y, R, D, N, dt, th, KS[bk], m0, sd0, lb0, sb0, GX, GW, HX, HW, tmp, 60, size, rel, tol, TS[bt], wfit)
            if not np.isfinite(ll): return th, KS[bk], TS[bt], ll, C
        for i in range(nk):
            for j in range(nt): LL[i,j] = reduced_beta(y, R, D, N, th[0], th[1], th[2], th[3], th[4], KS[i], dt, m0, sd0, lb0, sb0, GX, GW, HX, HW, tmp, size, rel, TS[j], th[5], th[6])
        best = -np.inf
        for i in range(nk):
            for j in range(nt):
                if np.isfinite(LL[i,j]) and LL[i,j] > best: best = LL[i,j]; bk, bt = i, j
    if best == -np.inf: return th0.copy(), KS[bk], TS[bt], best, C
    A = np.zeros_like(o); t = 0.0
    for i in range(nk):
        for j in range(nt):
            if not (np.isfinite(LL[i,j]) and LL[i,j] > best-7): continue
            reduced_beta(y, R, D, N, th[0], th[1], th[2], th[3], th[4], KS[i], dt, m0, sd0, lb0, sb0, GX, GW, HX, HW, tmp, size, rel, TS[j], th[5], th[6]); w = np.exp(LL[i,j]-best); t += w
            for q in (0, 2, 4, 6, 8):
                for k in range(o.shape[1]): A[q,k] += w*tmp[q,k]; A[q+1,k] += w*(tmp[q+1,k]+tmp[q,k]**2)
    for q in (0, 2, 4, 6, 8):
        for k in range(o.shape[1]): o[q,k] = A[q,k]/t; o[q+1,k] = max(A[q+1,k]/t-o[q,k]**2, 1e-14)
    C = spread(y, R, D, N, dt, th, KS[bk], m0, sd0, lb0, sb0, GX, GW, HX, HW, o, size, rel, 0.05, TS[bt], True)
    for q in (0, 2, 4):                          # the recorded c carries an error of variance (w1 + w2)/2
        for k in range(o.shape[1]): o[q+1,k] += (th[5]+th[6])/2*np.exp(-2*o[q,k])
    return th, KS[bk], TS[bt], best, C

@njit(cache=True, nogil=True, error_model='numpy')
def fit_free(y, R, D, N, dt, th0, KS, TS, m0, sd0, lb0, sb0, GX, GW, HX, HW, o, size=True, rel=False, sweeps=2, tol=1e-3, wfit=False):
    """fit_once; when the sizes of dR and dD contradict the model everywhere on the grid, the fit is repeated without them."""
    r = fit_once(y, R, D, N, dt, th0, KS, TS, m0, sd0, lb0, sb0, GX, GW, HX, HW, o, size, rel, sweeps, tol, wfit)
    if size and not np.isfinite(r[3]): r = fit_once(y, R, D, N, dt, th0, KS, TS, m0, sd0, lb0, sb0, GX, GW, HX, HW, o, False, rel, sweeps, tol, wfit)
    return r

@njit(cache=True, error_model='numpy')
def reference_ls(I, R, D, S0, dt):
    """Least squares, eq. (8) of the reference paper: alpha, gamma in closed form, beta by a one-dimensional search."""
    n = len(I)-1; qq = sr = sd = 0.0; A = np.zeros(n+1)
    for k in range(n): qq += I[k]**2; sr += I[k]*(R[k+1]-R[k]); sd += I[k]*(D[k+1]-D[k]); A[k+1] = A[k]+I[k]*dt
    a, g = sr/(qq*dt), sd/(qq*dt)
    def f(lb):
        b = np.exp(lb); e = 0.0
        for k in range(n): e += (I[k+1]-I[k]-(b*S0*np.exp(-b*A[k])-a-g)*I[k]*dt)**2
        return e
    G = np.linspace(-16, 1, 400)-np.log(S0)+4; best = G[0]; fb = f(best)
    for q in G:
        v = f(q)
        if v < fb: best, fb = q, v
    lo, hi = best-.1, best+.1
    for _ in range(60):
        u, w = lo+(hi-lo)*.382, lo+(hi-lo)*.618
        if f(u) < f(w): hi = w
        else: lo = u
    return a, g, np.exp((lo+hi)/2)

@njit(cache=True, error_model='numpy')
def reference_ml(I, R, D, S0, dt, low=0.0, both=False):
    """Maximum likelihood of the reference paper: closed forms for alpha, sigma1, gamma, sigma2; beta from the I equation given alpha.
    Steps that start from a reading not above `low` are left out, because the formulas divide by the reading.
    both: the drift of I in the formula for beta contains alpha + gamma; in eq. (9) of the reference paper, it contains alpha only."""
    n = len(I)-1; A = np.zeros(n+1); a = g = v1 = v2 = 0.0; w = np.zeros(n); u = I[:-1] > low; c = max(u.sum(), 1)
    for k in range(n):
        A[k+1] = A[k]+max(I[k], 0.0)*dt
        if u[k]: a += (R[k+1]-R[k])/(I[k]*dt)/c; g += (D[k+1]-D[k])/(I[k]*dt)/c
    for k in range(n):
        if u[k]: v1 += dt/c*((R[k+1]-R[k])/(I[k]*dt)-a)**2; v2 += dt/c*((D[k+1]-D[k])/(I[k]*dt)-g)**2; w[k] = (I[k+1]-I[k])/(I[k]*dt)+a+(g if both else 0.0)
    def f(lb):
        b = np.exp(lb); e = 0.0
        for k in range(n):
            if u[k]: e += (w[k]-b*S0*np.exp(-b*A[k]))**2
        return e
    G = np.linspace(-16, 1, 400)-np.log(S0)+4; best = G[0]; fb = f(best)
    for q in G:
        v = f(q)
        if v < fb: best, fb = q, v
    lo, hi = best-.1, best+.1
    for _ in range(60):
        l, v = lo+(hi-lo)*.382, lo+(hi-lo)*.618
        if f(l) < f(v): hi = v
        else: lo = l
    return a, g, np.exp((lo+hi)/2), np.sqrt(v1), np.sqrt(v2)

@njit(cache=True, error_model='numpy')
def start_values(y, R, D, N, dt):
    """Start values from the least squares formulas of the reference paper; the reading error comes from second differences."""
    z = y.copy(); z[0] = max(z[1], 1.0) if not np.isfinite(z[0]) else z[0]; z = np.maximum(z, 1.0); n = len(z)-1
    a, g, b = reference_ls(z, R, D, N-R[0]-D[0]-z[0], dt); d = z[1:-1]-(z[:-2]+z[2:])/2; q = np.sum(z[:-1]**2)*dt
    s1 = np.sqrt(np.sum((np.diff(R)-a*z[:-1]*dt)**2)/q); s2 = np.sqrt(np.sum((np.diff(D)-g*z[:-1]*dt)**2)/q)
    # errors in the recorded totals make neighbouring increments negatively correlated; look at the days with few infected
    r1 = np.diff(R)-a*z[:-1]*dt; r2 = np.diff(D)-g*z[:-1]*dt; low = z[:-2] <= np.median(z); w = np.array([max(-2*np.sum(r[:-1]*r[1:]*low)/np.sum(low), 1/6) for r in (r1, r2)])
    return np.array([max(a, 1e-6), max(g, 1e-6), max(s1, 1e-6), max(s2, 1e-6), np.sqrt(np.mean(d*d)/1.5), w[0], w[1]]), np.log(b)
