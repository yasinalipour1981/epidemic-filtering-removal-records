"""Real counts: the constants of the model change slowly.  The path (log I, log beta) needs only c = N - R - D and the readings;
alpha and gamma are found afterwards from the increments of R and D, each as a slow random walk."""
import numpy as np
from numba import njit, prange
from kernels import *

@njit(cache=True, nogil=True, error_model='numpy')
def path_loglik(q, y, R, D, N, lb0, GX, GW, HX, HW, o):
    """q = log(rho, kappa, tau); relative reading error, sizes of dR and dD not used."""
    return reduced_beta(y, R, D, N, .02, .001, .03, .005, np.exp(q[0]), np.exp(q[1]), 1.0, np.log(max(y[0], 1.0)), .3, lb0, 1.0, GX, GW, HX, HW, o, False, True, np.exp(q[2]))

@njit(cache=True, nogil=True, error_model='numpy')
def simplex(q0, y, R, D, N, lb0, GX, GW, HX, HW, o, evals, kap=0.0):
    """Nelder-Mead search for the three noise levels (weak normal prior on their logs keeps them in a sensible range).  kap > 0: kappa is held at this value."""
    c = np.array([np.log(.01), np.log(.05), np.log(.05)]); d = 3
    def f(q):
        u = q.copy()
        if kap > 0: u[1] = np.log(kap)
        v = path_loglik(u, y, R, D, N, lb0, GX, GW, HX, HW, o)-.5*np.sum(((q-c)/1.5)**2)
        return -v if np.isfinite(v) else 1e12
    X = np.empty((d+1, d)); F = np.empty(d+1); X[0] = q0; F[0] = f(q0); e = 1
    for i in range(d): X[i+1] = q0; X[i+1, i] += .5; F[i+1] = f(X[i+1]); e += 1
    while e < evals:
        s = np.argsort(F); X = X[s]; F = F[s]
        if F[d]-F[0] < 1e-3: break
        m = (X[0]+X[1]+X[2])/3; r = 2*m-X[d]; fr = f(r); e += 1
        if fr < F[0]:
            z = 3*m-2*X[d]; fz = f(z); e += 1
            if fz < fr: X[d] = z; F[d] = fz
            else: X[d] = r; F[d] = fr
        elif fr < F[d-1]: X[d] = r; F[d] = fr
        else:
            z = (m+(r if fr < F[d] else X[d]))/2; fz = f(z); e += 1
            if fz < min(fr, F[d]): X[d] = z; F[d] = fz
            else:
                for i in range(1, d+1): X[i] = (X[0]+X[i])/2; F[i] = f(X[i]); e += 1
    u = X[np.argmin(F)].copy()
    if kap > 0: u[1] = np.log(kap)
    return u, -F.min()

STARTS = np.log(np.array([[.01, .05, .05], [.01, .15, .01], [.01, .01, .15], [.05, .05, .02], [.002, .1, .1]]))
@njit(cache=True, nogil=True, error_model='numpy')
def search(y, R, D, N, lb0, GX, GW, HX, HW, o, evals, kap=0.0):
    """Highest value of the criterion over several fixed starting points, then a second search from the best point."""
    u, best = simplex(STARTS[0], y, R, D, N, lb0, GX, GW, HX, HW, o, evals, kap)
    for i in range(1, len(STARTS)+1):
        q, v = simplex(STARTS[i] if i < len(STARTS) else u, y, R, D, N, lb0, GX, GW, HX, HW, o, evals, kap)
        if v > best: u, best = q, v
    return u, best

@njit(cache=True, nogil=True, error_model='numpy')
def rate(inc, I, qs):
    """Local level model: inc_k / I_k = r_k + s e_k, r_{k+1} = r_k + q s w_k; q on a grid by likelihood, s in closed form.
    Returns level, its variance, s, q at the end of the series."""
    n = len(inc); best = -np.inf; out = np.zeros(4); x = inc/I
    for q in qs:
        m, P, a, l, c = x[0], 1.0, 0.0, 0.0, 0
        for k in range(1, n):
            P += q*q; V = P+1; e = x[k]-m; a += e*e/V; l += np.log(V); c += 1; K = P/V; m += K*e; P *= 1-K
        s2 = a/c+1e-18; ll = -.5*(l+c*np.log(s2))
        if ll > best: best = ll; out[:] = m, P*s2, np.sqrt(s2), q
    return out

@njit(cache=True, nogil=True, error_model='numpy')
def ahead(x, P, S, N, th, ra, rg, H, M, seed, OI, OR, OD, drift=0.0, phi=0.0):
    """Paths of the next H days with the exact step of the filter.  x, P: law of (log I, log beta) today; th = (rho, kappa, tau); ra, rg from `rate`.
    drift: recent daily change of log beta, continued with damping phi."""
    np.random.seed(seed); l11 = np.sqrt(max(P[0], 0)); l21 = P[1]/l11 if l11 > 0 else 0.0; l22 = np.sqrt(max(P[2]-l21*l21, 0))
    for i in range(M):
        z = np.random.normal(); lx = x[0]+l11*z; lb = x[1]+l21*z+l22*np.random.normal(); I = np.exp(lx); s = S-(I-np.exp(x[0])); r = d = 0.0; c = s+I
        a = ra[0]+np.sqrt(ra[1])*np.random.normal(); g = rg[0]+np.sqrt(rg[1])*np.random.normal()
        for h in range(H):
            z = np.random.normal(); lb += drift*phi**(h+1)+(th[1]*z if h > 0 else 0.0)      # the filtered law of log beta already contains the change for the first step
            a += ra[2]*ra[3]*np.random.normal(); g += rg[2]*rg[3]*np.random.normal(); a1, g1 = max(a, 0.0), max(g, 0.0)
            e = th[2]/N*I*np.random.normal(); u = I*(a1+ra[2]*np.random.normal()); w = I*(g1+rg[2]*np.random.normal()); c1 = c-u-w; E, B = load(np.exp(lb), 1.0, c, c1)
            s = min(s/(E-B*s)*np.exp(-e), s) if E > B*s else s; r += u; d += w; c = c1; I = max(c-s, 1e-3*I)
            OI[i,h] = I*(1+th[0]*np.random.normal()); OR[i,h] = r; OD[i,h] = d

@njit(cache=True, nogil=True, error_model='numpy')
def balanced(x, P, b0, S, N, th, ra, rg, psi, H, M, seed, OI, OR, OD, mid):
    """The next H days when the net growth rate beta S - alpha - gamma starts from its value for the transmission rate b0 and returns to zero by the factor psi a day.  Arguments as in `ahead`.
    mid[variable, day]: path of the model without noise.  OI, OR, OD: paths in which log beta deviates from this course by the error of the filter today and by a random walk with the step kappa."""
    np.random.seed(seed); l11 = np.sqrt(max(P[0], 0)); l21 = P[1]/l11 if l11 > 0 else 0.0; l22 = np.sqrt(max(P[2]-l21*l21, 0)); I0 = np.exp(x[0]); a0, g0 = max(ra[0], 0.0), max(rg[0], 0.0); net = b0*S-a0-g0; lb = np.empty(H); I, s, r, d = I0, S, 0.0, 0.0
    for h in range(H):
        net *= psi; lb[h] = np.log(max(a0+g0+net, 1e-9)/s); c = s+I; u = I*a0; w = I*g0; c1 = c-u-w; E, B = load(np.exp(lb[h]), 1.0, c, c1)
        s = min(s/(E-B*s), s) if E > B*s else s; r += u; d += w; I = max(c1-s, 1e-3*I); mid[0,h], mid[1,h], mid[2,h] = I, r, d
    for i in range(M):
        z = np.random.normal(); I = np.exp(x[0]+l11*z); xi = l21*z+l22*np.random.normal(); s = S-(I-I0); r = d = 0.0; c = s+I
        a = ra[0]+np.sqrt(ra[1])*np.random.normal(); g = rg[0]+np.sqrt(rg[1])*np.random.normal()
        for h in range(H):
            z = np.random.normal(); xi += th[1]*z if h > 0 else 0.0                         # the filtered law of log beta already contains the change for the first step
            a += ra[2]*ra[3]*np.random.normal(); g += rg[2]*rg[3]*np.random.normal(); a1, g1 = max(a, 0.0), max(g, 0.0)
            e = th[2]/N*I*np.random.normal(); u = I*(a1+ra[2]*np.random.normal()); w = I*(g1+rg[2]*np.random.normal()); c1 = c-u-w; E, B = load(np.exp(lb[h]+xi), 1.0, c, c1)
            s = min(s/(E-B*s)*np.exp(-e), s) if E > B*s else s; r += u; d += w; c = c1; I = max(c-s, 1e-3*I)
            OI[i,h] = I*(1+th[0]*np.random.normal()); OR[i,h] = r; OD[i,h] = d

QS = np.array([0., .01, .02, .05, .1, .2, .4, .8]); PSI = .9; NO = np.empty(0)
@njit(cache=True, nogil=True, error_model='numpy')
def fitted(y, R, D, N, GX, GW, HX, HW, evals, kap=0.0):
    """Noise levels, filter and smoother (rows of `reduced_beta`), and removal rates for the given window."""
    n = len(y); o = np.zeros((11, n)); g = max(np.log(y[-1]/y[0])/(n-1), -.05)+.03; lb0 = np.log(max(g, .005)/(N-R[0]-D[0]-y[0])); q, ll = search(y, R, D, N, lb0, GX, GW, HX, HW, o, evals, kap)
    path_loglik(q, y, R, D, N, lb0, GX, GW, HX, HW, o); I = np.exp(o[4]); return o, q, rate(R[1:]-R[:-1], I[:-1], QS), rate(D[1:]-D[:-1], I[:-1], QS)

@njit(cache=True, nogil=True, error_model='numpy')
def forecast(y, R, D, N, H, M, seed, GX, GW, HX, HW, evals, psi=PSI, phis=NO, back=7, kap=0.0):
    """Fit on the given window, then forecasts of I, R, D for the next H days.
    out[variable, (path without noise, lower, upper 95 percent limit), day]: the net growth rate starts from the median of the smoothed transmission rate of the last `back` days and returns to zero by the factor psi a day.
    old[damping factor, variable, (median, lower, upper), day]: first version of this step, which continued the mean change of the smoothed log beta over the last `back` days with every damping factor in phis."""
    n = len(y); o, q, ra, rg = fitted(y, R, D, N, GX, GW, HX, HW, evals, kap); k = min(back, n-1); drift = (o[8,-1]-o[8,-1-k])/k; x = np.array([o[0,-1], o[6,-1]]); P = np.array([o[1,-1], o[10,-1], o[7,-1]]); S = N-R[-1]-D[-1]-np.exp(x[0])
    OI = np.empty((M, H)); OR = np.empty((M, H)); OD = np.empty((M, H)); mid = np.empty((3, H)); out = np.empty((3, 3, H)); old = np.empty((len(phis), 3, 3, H))
    for i in range(-1, len(phis)):
        if i < 0: balanced(x, P, np.median(np.exp(o[8,-min(back, n):])), S, N, np.exp(q), ra, rg, psi, H, M, seed, OI, OR, OD, mid)
        else: ahead(x, P, S, N, np.exp(q), ra, rg, H, M, seed, OI, OR, OD, drift, phis[i])
        for j in range(3):
            A = OI if j == 0 else (OR if j == 1 else OD); b = 0.0 if j == 0 else (R[-1] if j == 1 else D[-1]); w = out if i < 0 else old[i]
            for h in range(H): v = np.sort(A[:, h]); w[j,0,h] = b+(mid[j,h] if i < 0 else v[M//2]); w[j,1,h] = b+v[int(.025*M)]; w[j,2,h] = b+v[int(.975*M)]
    return out, old, q, ra, rg

@njit(cache=True, nogil=True, error_model='numpy')
def sird_ahead(I, S, a, g, b, H, inner=1):
    """Path of the model without noise for the next H days; increments of R and D from today.  One Euler step per day, as in the fit of the reference method."""
    out = np.empty((3, H)); r = d = 0.0; h = 1/inner
    for k in range(H):
        for _ in range(inner): f = b*S*I*h; u = a*I*h; w = g*I*h; S -= f; I += f-u-w; r += u; d += w
        out[0,k], out[1,k], out[2,k] = I, r, d
    return out
