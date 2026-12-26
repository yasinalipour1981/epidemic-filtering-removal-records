"""Theorem 2, computed: the information bound for every estimator that sees the readings only."""
import numpy as np
from numba import njit, prange

@njit(parallel=True, cache=True)
def tangent(M, k0, last, inner, dt, a, b, g, sig, S0, I0, w, seed):
    """D = d I / d eps for the shift h(s) = exp(-|s-t|/w), t = k0 dt.  Returns E D_t, sum over readings 1..last of E D^2, int h'^2."""
    h = dt/inner; q = np.sqrt(h); t = k0*dt; m = max(last, k0); A = np.zeros(M); B = np.zeros(M); H = 0.0
    for j in range(m*inner):
        s = (j+.5)*h; e = np.exp(-abs(t-s)/w)/w
        if s < t or last > k0: H += e*e*h
    for i in prange(M):
        np.random.seed(seed+i); S, x, xi, z = S0, np.log(I0), 0.0, 0.0
        for k in range(1, m+1):
            for j in range(inner):
                s = ((k-1)*inner+j+.5)*h; I = np.exp(x); d = np.exp(-abs(t-s)/w)/w*(1 if s < t else -1); u = xi+(b*z+d)*h
                z -= b*I*(z+S*xi)*h; xi = u; x += (b*S-a-g-sig*sig/2)*h-sig*q*np.random.normal(); S *= np.exp(-b*I*h)
            if k <= last: B[i] += (np.exp(x)*xi)**2
            if k == k0: A[i] = np.exp(x)*xi
    return A.mean(), B.mean(), H

def bound(p, k0, last, M=2000, inner=16, seed=77):
    """Lower bound for the rmse at record time k0 when readings 1..last are used."""
    sig = np.hypot(p['s1'], p['s2']); A, B, _ = tangent(400, k0, k0, inner, p['dt'], p['a']+p['g'], p['b'], 0., sig, p['S0'], p['I0'], 1e9*p['dt'], seed); w0 = p['rho']*np.sqrt(p['dt'])/(sig*max(p['I0'], 1.)); best = 0.
    for w in np.geomspace(.02*w0, 5*w0, 16):
        A, B, H = tangent(M, k0, last, inner, p['dt'], p['a']+p['g'], p['b'], 0., sig, p['S0'], p['I0'], w, seed); best = max(best, A*A/(H/sig**2+B/p['rho']**2))
    return float(np.sqrt(best))
