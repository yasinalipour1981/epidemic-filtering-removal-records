"""Numerical kernels: simulation, the reference filter, an extended Kalman filter that uses the record,
and the reduced filter and smoother.  All loops are compiled; each filter pass costs O(n).

Notation: c = N - R - D = S + I is known at the record times.  u = 1/S solves the linear equation u' = beta c u - beta."""
import numpy as np
from numba import njit, prange

def gauss(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w/w.sum()

FLOOR = 0.05                                     # nodes for which I would fall by more than 95 percent in one step are not admissible
Z3 = (0.1127016653792583, 0.5, 0.8872983346207417); W3 = (5/18, 8/18, 5/18)

@njit(cache=True, error_model='numpy')
def load(b, dt, c0, c1):
    """E = exp(int beta c) and F = int beta exp(int_s^dt beta c) ds over one step, c linear between two records.
    F is split into its value for the constant c1, which is explicit, and a remainder of the relative size (c0-c1)/c1, for which the three-point rule is used.
    So I = c - S keeps its accuracy when N is a million times I."""
    x = b*dt*c1; h = b*dt*(c0-c1)/2; B = 0.0
    for i in range(3):
        t = 1-Z3[i]; B += W3[i]*np.exp(x*t)*np.expm1(h*t*t)
    return np.exp(x+h), np.expm1(x)/c1+b*dt*B

@njit(cache=True, error_model='numpy')
def load_slopes(b, dt, c0, c1):
    """The two integrals of `load` and their derivatives with respect to log b."""
    x = b*dt*c1; h = b*dt*(c0-c1)/2; e = np.exp(x+h); B = d = 0.0
    for i in range(3):
        t = 1-Z3[i]; w = W3[i]*np.exp(x*t); r = h*t*t; m = np.expm1(r); B += w*m; d += w*(m*(1+x*t)+(1+m)*r)
    return e, np.expm1(x)/c1+b*dt*B, e*(x+h), b*dt*(np.exp(x)+d)

@njit(cache=True, error_model='numpy')
def flow(x, b, dt, c0, c1, euler=False):
    """log I at the next record time, given x = log I now; nan when the value is not admissible."""
    S = c0-np.exp(x)
    if S <= 0: return np.nan
    if euler: I1 = c1-S*(1-b*dt*np.exp(x))
    else:
        e, B = load(b, dt, c0, c1); u = e/S-B
        if u <= 0: return np.nan
        I1 = c1-1/u
    return np.log(I1) if I1 > 0 else np.nan

@njit(cache=True, error_model='numpy')
def inverse_flow(x1, b, dt, c0, c1, euler=False):
    """log I at the previous record time.  The formula is a sum of positive terms."""
    S1 = c1-np.exp(x1)
    if S1 <= 0: return np.nan
    if euler:                                   # smaller root of S (1 - b dt (c0 - S)) = S1
        p = 1-b*dt*c0; S = 2*S1/(p+np.sqrt(p*p+4*b*dt*S1))
    else:
        e, B = load(b, dt, c0, c1); S = e/(1/S1+B)
    return np.log(c0-S) if S < c0 else np.nan

@njit(cache=True, error_model='numpy')
def slope(x, x1, b, dt, c0, c1, e, euler=False):
    """d log I(next) / d log I(now) along the flow."""
    S, S1 = c0-np.exp(x), c1-np.exp(x1)
    return (1+b*dt*(S-np.exp(x)) if euler else e*(S1/S)**2)*np.exp(x-x1)

@njit(cache=True, error_model='numpy')
def record_loglik(x, S, b, a, g, s1, s2, dR, dD, dt, w1=0.0, w2=0.0):
    """Log density of the recorded increments given log I at the start of the step (growth inside the step included).
    w1, w2: variances of the two increments that come from the recording itself (0 for an exact record, 1/6 for whole numbers)."""
    I = np.exp(x); r = b*S-a-g; e1 = I*dt*(1+r*dt/2); e2 = I*I*dt*(1+(r+(s1*s1+s2*s2)/2)*dt)
    v1 = s1*s1*e2+w1; v2 = s2*s2*e2+w2
    return -(np.log(v1)+np.log(v2)+(dR-a*e1)**2/v1+(dD-g*e1)**2/v2)/2

@njit(cache=True, error_model='numpy')
def part_loglik(x, xr, c0, b, a, g, s1, s2, dR, dD, dt, kind):
    """The same density when only the means (kind 2) or only the scales (kind 3) of the increments depend on x; the other part is held at xr."""
    x1, x2 = (x, xr) if kind == 2 else (xr, x); I = np.exp(x1); r = b*(c0-I)-a-g; e1 = I*dt*(1+r*dt/2); I = np.exp(x2); r = b*(c0-I)-a-g; e2 = I*I*dt*(1+(r+(s1*s1+s2*s2)/2)*dt)
    return -(np.log(s1*s1*e2)+np.log(s2*s2*e2)+(dR-a*e1)**2/(s1*s1*e2)+(dD-g*e1)**2/(s2*s2*e2))/2

@njit(cache=True, error_model='numpy')
def centre(m, P, c0, b, a, g, s1, s2, dR, dD, dt, w1=0.0, w2=0.0, kind=1):
    """Maximum of N(x; m, P) times the weight of the two increments, and the inverse of 1/P plus the Fisher information of the weight there: centre and variance of the nodes.
    The growth inside the step is held at its value for x = m; the weights themselves are exact at the nodes.
    kind: 1 the full weight, 2 only the means depend on x, 3 only the scales depend on x (see part_loglik)."""
    r = b*max(c0-np.exp(m), 0.0)-a-g; k1 = dt*(1+r*dt/2); k2 = dt*(1+(r+(s1*s1+s2*s2)/2)*dt); x = m; top = np.log(c0)
    if not (k1 > 0 and k2 > 0): return m, P
    for _ in range(50):
        I = np.exp(x); d = (m-x)/P; f = 1/P; I1 = np.exp(m) if kind == 3 else I; I2 = np.exp(m) if kind == 2 else I
        for z, A, B, w in ((dR, a*k1, s1*s1*k2, w1), (dD, g*k1, s2*s2*k2, w2)):
            V = B*I2*I2+w; e = z-A*I1; q = B*I2*I2/V if kind != 2 else 0.0; h = A*I1 if kind != 3 else 0.0; d += -q+e*h/V+e*e*q/V; f += 2*q*q+h*h/V
        h = min(max(d/f, -1.0), 1.0)
        if x+h >= top: h = (top-x)/2
        x += h
        if abs(h) < 1e-8: break
    return (x, 1/f) if np.isfinite(x+f) else (m, P)

@njit(cache=True, error_model='numpy')
def reading_loglik(x, y, rho, rel):
    s = rho*np.exp(x) if rel else rho
    return -(y-np.exp(x))**2/(2*s*s)-np.log(s)

@njit(cache=True, error_model='numpy')
def read(m, P, y, rho, rel, GX, GW):
    """Update of x ~ N(m, P) with a reading y of exp(x).  The nodes are centred at the mode, so sharp readings are resolved.
    Returns mean, variance, and log evidence."""
    x = m
    if y > 0 and P*y*y > rho*rho: x = np.log(y) if not rel else (m*rho*rho+np.log(y)*P)/(P+rho*rho)
    for _ in range(30):                          # Newton steps with the expected curvature
        I = np.exp(x); s2 = (rho*I)**2 if rel else rho*rho
        gr = -(x-m)/P+I*(y-I)/s2+((y-I)**2/s2-1 if rel else 0.0); cu = 1/P+I*I/s2+(2.0 if rel else 0.0); d = gr/cu
        d = min(max(d, -1.0), 1.0); x += d
        if abs(d) < 1e-8: break
    I = np.exp(x); s2 = (rho*I)**2 if rel else rho*rho; sd = 1/np.sqrt(1/P+I*I/s2+(2.0 if rel else 0.0)); q = len(GX); L = np.empty(q); best = -np.inf
    for j in range(q):
        z = x+sd*GX[j]; L[j] = reading_loglik(z, y, rho, rel)-(z-m)**2/(2*P)+GX[j]**2/2; best = max(best, L[j])
    t = a = v = 0.0
    for j in range(q): L[j] = GW[j]*np.exp(L[j]-best); t += L[j]; a += L[j]*(x+sd*GX[j])
    a /= t
    for j in range(q): v += L[j]/t*(x+sd*GX[j]-a)**2
    e = best+np.log(t)+np.log(sd)-np.log(P)/2
    return (a, max(v, 1e-14), e) if np.isfinite(a+v+e) else (m, P, -np.inf)

# ------------------------------------------------------------------ simulation
@njit(parallel=True, cache=True, error_model='numpy')
def simulate(M, n, inner, dt, beta, a, g, s1, s2, S0, I0, rho, seed, tau=0.0, corr=0.0):
    """Paths of the stochastic model with `inner` steps per record (inner = 1 gives the plain Euler scheme).  beta has length n (one value per record step).
    tau: white noise in the transmission rate, not recorded: beta S I dt + tau (S/N) I dW; corr: its correlation with the recovery noise."""
    I = np.empty((M, n+1)); S = np.empty((M, n+1)); R = np.zeros((M, n+1)); D = np.zeros((M, n+1)); y = np.full((M, n+1), np.nan)
    N = S0+I0; h = dt/inner; q = np.sqrt(h); cc = np.sqrt(1-corr*corr)
    for i in prange(M):
        np.random.seed(seed+i)
        while True:
            s, x, r, d, ok = S0, I0, 0.0, 0.0, True; I[i,0], S[i,0] = x, s
            for k in range(1, n+1):
                for _ in range(inner):
                    w1 = np.random.normal(); dr = a*x*h+s1*x*q*w1; dd = g*x*h+s2*x*q*np.random.normal(); r += dr; d += dd; c = s+x-dr-dd
                    z = tau/N*x*q*(corr*w1+cc*np.random.normal()) if tau > 0 else 0.0
                    if inner == 1: s -= beta[k-1]*s*x*h+s*z
                    else:
                        z += (tau/N*x)**2*h/2; p = c-s*np.exp(-beta[k-1]*x*h-z); s *= np.exp(-beta[k-1]*h*(x+max(p, 0.0))/2-z)
                    x = c-s
                if x <= 0 or s <= 0: ok = False; break
                I[i,k], S[i,k], R[i,k], D[i,k] = x, s, r, d
            if ok: break
        for k in range(1, n+1): y[i,k] = I[i,k]+rho*np.random.normal()
    return I, S, R, D, y

# ------------------------------------------------------------------ reference filter (readings only)
@njit(cache=True, error_model='numpy')
def reference_filter(y, S, b, a, g, var, rho, dt, m0, P0, o):
    """Extended Kalman filter and smoother of the reference paper.  o rows: filter, prediction, smoother (mean, variance)."""
    n = len(y)-1; m, P = m0, P0; o[0,0], o[1,0], o[2,0], o[3,0] = m, P, m, P
    for k in range(n):
        w = 1+(b[k]*S[k]-a-g)*dt; P = w*w*P+var*m*m*dt; m = w*m; o[2,k+1], o[3,k+1] = m, P
        if np.isfinite(y[k+1]):
            K = P/(P+rho*rho); m += K*(y[k+1]-m); P *= 1-K
        o[0,k+1], o[1,k+1] = m, P
    o[4,n], o[5,n] = m, P
    for k in range(n-1, -1, -1):
        w = 1+(b[k]*S[k]-a-g)*dt; l = w*o[1,k]/o[3,k+1]
        o[4,k] = o[0,k]+l*(o[4,k+1]-o[2,k+1]); o[5,k] = o[1,k]+l*l*(o[5,k+1]-o[3,k+1])

# ------------------------------------------------------------------ extended Kalman filter for (S, I), readings only
@njit(cache=True, error_model='numpy')
def readings_ekf(y, N, b, a, g, v, rho, dt, m0, P0, o):
    """Extended Kalman filter and smoother for the pair (S, I) that sees nothing but the readings; the constants, N, R(0) = D(0) = 0 are known, S(0) = N - I(0).
    v = sigma1^2 + sigma2^2.  o rows as in the reference filter, for I."""
    n = len(y)-1; m = np.array([N-m0, m0]); P = P0*np.array([[1., -1.], [-1., 1.]]); mf = np.empty((n+1, 2)); Pf = np.empty((n+1, 2, 2)); mp = np.empty((n+1, 2)); Pp = np.empty((n+1, 2, 2)); FF = np.empty((n, 2, 2))
    mf[0] = m; Pf[0] = P; mp[0] = m; Pp[0] = P
    for k in range(n):
        S, I = m; q = b[k]*dt; F = np.array([[1-q*I, -q*S], [q*I, 1+q*S-(a+g)*dt]]); FF[k] = F; f = q*S*I; m = np.array([S-f, I+f-(a+g)*I*dt])
        P = F@P@F.T; P[1,1] += v*(I*I+Pf[k,1,1])*dt; mp[k+1] = m; Pp[k+1] = P
        if np.isfinite(y[k+1]):
            K = P[:, 1]/(P[1,1]+rho*rho); m = m+K*(y[k+1]-m[1]); P = P-np.outer(K, P[1])
        mf[k+1] = m; Pf[k+1] = P
    m = mf[n].copy(); P = Pf[n].copy(); o[4,n], o[5,n] = m[1], P[1,1]
    for k in range(n-1, -1, -1):
        G = Pf[k]@FF[k].T@np.linalg.inv(Pp[k+1]); m = mf[k]+G@(m-mp[k+1]); P = Pf[k]+G@(P-Pp[k+1])@G.T; o[4,k], o[5,k] = m[1], P[1,1]
    o[0], o[1], o[2], o[3] = mf[:, 1], Pf[:, 1, 1], mp[:, 1], Pp[:, 1, 1]

# ------------------------------------------------------------------ extended Kalman filter with the record
@njit(cache=True, error_model='numpy')
def record_ekf(y, R, D, N, b, a, g, s1, s2, rho, dt, m0, P0, o, tau=0.0):
    """The usual linearised filter when R and D are treated as further readings and the shared noise is taken into account."""
    n = len(y)-1; J = np.empty(n); mc = np.empty(n); Pc = np.empty(n); m, P = m0, P0; o[0,0], o[1,0], o[2,0], o[3,0] = m, P, m, P
    for k in range(n):
        E2 = m*m+P                              # second moment, so the noise size stays positive
        for inc, r, s in ((R[k+1]-R[k], a, s1), (D[k+1]-D[k], g, s2)):
            h = r*dt; V = s*s*E2*dt; K = P*h/(h*h*P+V); m += K*(inc-h*m); P *= 1-K*h
        c0 = N-R[k]-D[k]; F = 1+b[k]*dt*(c0-2*m); mc[k], Pc[k] = m, P
        m = m+b[k]*(c0-m)*m*dt-(R[k+1]-R[k])-(D[k+1]-D[k]); Q = (tau*(c0-mc[k])/N*mc[k])**2*dt+1e-14; J[k] = P*F/(F*F*P+Q); P = F*F*P+Q; o[2,k+1], o[3,k+1] = m, P
        if np.isfinite(y[k+1]):
            K = P/(P+rho*rho); m += K*(y[k+1]-m); P *= 1-K
        o[0,k+1], o[1,k+1] = m, P
    o[4,n], o[5,n] = m, P
    for k in range(n-1, -1, -1):
        o[4,k] = mc[k]+J[k]*(o[4,k+1]-o[2,k+1]); o[5,k] = Pc[k]+J[k]**2*(o[5,k+1]-o[3,k+1])

@njit(cache=True, error_model='numpy')
def record_ekf_fine(y, R, D, N, b, a, g, s1, s2, rho, dt, m0, P0, sub, o):
    """The same filter with `sub` Euler steps between two records.  State: I at the last record time, I now, and the increments of R and D since then; S = c - I - r - d.
    The increments are observed exactly at the next record time.  o rows as in record_ekf; rows 6, 7: one step ahead, nothing of the step is known."""
    n = len(y)-1; h = dt/sub; m, P = m0, P0; J = np.empty(n); mc = np.empty(n); Pc = np.empty(n); C = np.empty((4, 4)); F = np.eye(4); K = np.empty((4, 2)); o[0,0], o[1,0], o[2,0], o[3,0] = m, P, m, P
    for k in range(n):
        c = N-R[k]-D[k]; I, r, d = m, 0.0, 0.0; C[:] = 0.0; C[0,0] = C[0,1] = C[1,0] = C[1,1] = P
        for _ in range(sub):
            S = c-I-r-d; q1 = s1*s1*(I*I+C[1,1])*h; q2 = s2*s2*(I*I+C[1,1])*h
            F[1,1] = 1+(b[k]*(S-I)-a-g)*h; F[1,2] = F[1,3] = -b[k]*I*h; F[2,1] = a*h; F[3,1] = g*h
            r += a*I*h; d += g*I*h; I += (b[k]*S-a-g)*I*h; C = F@C@F.T
            C[1,1] += q1+q2; C[2,2] += q1; C[3,3] += q2; C[1,2] -= q1; C[2,1] -= q1; C[1,3] -= q2; C[3,1] -= q2
        o[6,k+1], o[7,k+1] = I, C[1,1]; de = C[2,2]*C[3,3]-C[2,3]**2; e1 = R[k+1]-R[k]-r; e2 = D[k+1]-D[k]-d
        for i in range(4): K[i,0] = (C[i,2]*C[3,3]-C[i,3]*C[2,3])/de; K[i,1] = (C[i,3]*C[2,2]-C[i,2]*C[2,3])/de
        mc[k] = m+K[0,0]*e1+K[0,1]*e2; Pc[k] = max(C[0,0]-K[0,0]*C[2,0]-K[0,1]*C[3,0], 1e-14); m = I+K[1,0]*e1+K[1,1]*e2; P = max(C[1,1]-K[1,0]*C[2,1]-K[1,1]*C[3,1], 1e-14)
        J[k] = (C[0,1]-K[0,0]*C[2,1]-K[0,1]*C[3,1])/P; o[2,k+1], o[3,k+1] = m, P
        if np.isfinite(y[k+1]):
            G = P/(P+rho*rho); m += G*(y[k+1]-m); P *= 1-G
        o[0,k+1], o[1,k+1] = m, P
    o[4,n], o[5,n] = m, P
    for k in range(n-1, -1, -1):
        o[4,k] = mc[k]+J[k]*(o[4,k+1]-o[2,k+1]); o[5,k] = max(Pc[k]+J[k]**2*(o[5,k+1]-o[3,k+1]), 1e-14)

# ------------------------------------------------------------------ ensemble Kalman filter and smoother with the record
@njit(cache=True, error_model='numpy')
def ensemble(y, R, D, N, b, a, g, s1, s2, rho, dt, m0, sd0, Me, inner, seed, o, logs=True):
    """Stochastic ensemble filter on (S, I, R, D); observed at each record time: R and D exactly, I with error.
    The smoother applies every gain to the stored past states.  o rows as in the reference filter, for I (or log I when logs)."""
    np.random.seed(seed); n = len(y)-1; h = dt/inner; q = np.sqrt(h); X = np.empty((n+1, Me)); I = np.exp(m0+sd0*np.random.standard_normal(Me)); S = N-R[0]-D[0]-I
    X[0] = np.log(I) if logs else I; o[0,0] = o[2,0] = X[0].mean(); o[1,0] = o[3,0] = X[0].var()
    r = np.empty(Me); d = np.empty(Me); top = N-R-D; top = np.log(top)-1e-6 if logs else top*(1-1e-6)        # 0 < I < N - R - D
    for k in range(n):
        for i in range(Me):
            x, s, rr, dd = I[i], S[i], 0.0, 0.0
            for _ in range(inner):
                u = a*x*h+s1*x*q*np.random.normal(); w = g*x*h+s2*x*q*np.random.normal(); f = min(b[k]*s*x*h, s); s -= f; x = max(x+f-u-w, 1e-3*x); rr += u; dd += w
            I[i], S[i], r[i], d[i] = x, s, rr, dd
        X[k+1] = np.log(I) if logs else I
        if o.shape[0] > 6: o[6,k+1], o[7,k+1] = X[k+1].mean(), X[k+1].var()              # one step ahead: nothing of this step is known
        for stage in range(2):                   # first R and D, then the reading
            if stage == 1:
                o[2,k+1], o[3,k+1] = X[k+1].mean(), X[k+1].var()
                if not np.isfinite(y[k+1]): break
            if stage == 0:
                A = r-r.mean(); B = d-d.mean(); c11 = (A*A).mean(); c22 = (B*B).mean(); c12 = (A*B).mean(); de = c11*c22-c12*c12+1e-300
                e1 = R[k+1]-R[k]-r; e2 = D[k+1]-D[k]-d; z1 = (c22*e1-c12*e2)/de; z2 = (c11*e2-c12*e1)/de
            else:
                V = np.exp(X[k+1]) if logs else X[k+1]; A = V-V.mean(); z1 = (y[k+1]+rho*np.random.standard_normal(Me)-V)/((A*A).mean()+rho*rho)
            for j in range(k+1, -1, -1):
                Y = X[j]-X[j].mean(); X[j] += (Y*A).mean()*z1
                if stage == 0: X[j] += (Y*B).mean()*z2
                X[j] = np.minimum(np.maximum(X[j], top[j]-30 if logs else 1e-9), top[j])
        o[0,k+1], o[1,k+1] = X[k+1].mean(), X[k+1].var(); I = np.exp(X[k+1]) if logs else X[k+1].copy(); S = np.maximum(N-R[k+1]-D[k+1]-I, 1e-9)
    for k in range(n+1): o[4,k], o[5,k] = X[k].mean(), X[k].var()

# ------------------------------------------------------------------ reduced filter, beta known
@njit(cache=True, error_model='numpy')
def reduced(y, R, D, N, b, a, g, s1, s2, rho, dt, m0, sd0, GX, GW, o, size=True, inner_var=True, explicit=True, euler=False, rel=False, tau=0.0, w1=0.0, w2=0.0):
    """State x = log I.  o rows: filter, prediction (record of the step known, reading not yet), smoother: mean, variance of x.
    size: use the size of dR and dD (0 no, 1 yes, 2 only the means, 3 only the scales); inner_var: variance left inside a step; explicit: inverse flow in the backward pass.
    Returns the log likelihood of readings and recorded increments, constants dropped."""
    n = len(y)-1; q = len(GX); v = s1*s1+s2*s2; J = np.empty(n); mc = np.empty(n); Pc = np.empty(n); E = np.empty(n)
    X = np.empty(q); L = np.empty(q); Y = np.empty(q); m, P = m0, sd0*sd0; ll = 0.0
    if o.shape[0] > 6: o[6:8] = 0.0
    for k in range(n+1):
        o[2,k], o[3,k] = m, P; c0 = N-R[k]-D[k]
        if np.isfinite(y[k]):
            m, P, e = read(m, P, y[k], rho, rel, GX, GW); ll += e
            if e == -np.inf: return e
        o[0,k], o[1,k] = m, P
        if k == n: break
        c1 = N-R[k+1]-D[k+1]; best = -np.inf; e, B = load(b[k], dt, c0, c1); E[k] = e
        x0, V0 = centre(m, P, c0, b[k], a, g, s1, s2, R[k+1]-R[k], D[k+1]-D[k], dt, w1, w2, int(size)) if size else (m, P); sd = np.sqrt(V0)       # nodes as in `read`
        for j in range(q):
            X[j] = x0+sd*GX[j]; S = c0-np.exp(X[j]); Y[j] = np.nan
            if S > 0:
                I1 = c1-(S*(1-b[k]*dt*(c0-S)) if euler else S/(e-B*S)) if euler or e > B*S else -1.0
                if I1 > FLOOR*np.exp(X[j]): Y[j] = np.log(I1)
            if not np.isfinite(Y[j]): L[j] = -np.inf; Y[j] = X[j]
            elif size: L[j] = (record_loglik(X[j], c0-np.exp(X[j]), b[k], a, g, s1, s2, R[k+1]-R[k], D[k+1]-D[k], dt, w1, w2) if size == 1 else part_loglik(X[j], m, c0, b[k], a, g, s1, s2, R[k+1]-R[k], D[k+1]-D[k], dt, size))+(GX[j]**2-(X[j]-m)**2/P+np.log(V0/P))/2
            else: L[j] = 0.0
            best = max(best, L[j])
        if best == -np.inf: return -np.inf
        if o.shape[0] > 6:
            for j in range(q): o[6,k] += (L[j] == -np.inf)/q
        t = a1 = z1 = a2 = z2 = xz = ff = 0.0
        for j in range(q): L[j] = GW[j]*np.exp(L[j]-best); t += L[j]; a1 += L[j]*X[j]; z1 += L[j]*Y[j]
        a1 /= t; z1 /= t; ll += best+np.log(t)
        for j in range(q):
            w = L[j]/t; a2 += w*(X[j]-a1)**2; z2 += w*(Y[j]-z1)**2; xz += w*(X[j]-a1)*(Y[j]-z1); f = (c0-np.exp(X[j]))*np.exp(X[j]-Y[j]); ff += w*f*f
        mc[k], Pc[k] = a1, max(a2, 1e-14); m = z1; P = z2+ff*((v*b[k]**2*dt**3/12 if inner_var else 0.0)+(tau/N)**2*dt)+1e-14; J[k] = xz/P
    o[4,n], o[5,n] = m, P
    for k in range(n-1, -1, -1):
        c0 = N-R[k]-D[k]; c1 = N-R[k+1]-D[k+1]; x = inverse_flow(o[4,k+1], b[k], dt, c0, c1, euler) if explicit else np.nan
        if np.isfinite(x):
            G = slope(x, o[4,k+1], b[k], dt, c0, c1, E[k], euler); f = (c0-np.exp(x))*np.exp(x-o[4,k+1])
            Q = f*f*((v*b[k]**2*dt**3/12 if inner_var else 0.0)+(tau/N)**2*dt)+1e-14
            H = G*G*Pc[k]+Q; j = Pc[k]*G/H; o[4,k] = x+Q/H*(mc[k]-x); o[5,k] = Pc[k]*Q/H+j*j*o[5,k+1]; continue
        if explicit and o.shape[0] > 6: o[7,k] = 1.0
        o[4,k] = mc[k]+J[k]*(o[4,k+1]-o[2,k+1]); o[5,k] = max(Pc[k]+J[k]**2*(o[5,k+1]-o[3,k+1]), 1e-14)
    return ll

# ------------------------------------------------------------------ reduced filter, log beta is a random walk
@njit(cache=True, error_model='numpy')
def reduced_beta(y, R, D, N, a, g, s1, s2, rho, kap, dt, m0, sd0, lb0, sb0, GX, GW, HX, HW, o, size=True, rel=False, tau=0.0, w1=0.0, w2=0.0):
    """State (log I, log beta).  o rows 0..5 as in `reduced`, rows 6, 7 filtered and rows 8, 9 smoothed log beta (mean, variance),
    row 10, if present, the filtered covariance."""
    n = len(y)-1; q, p = len(GX), len(HX); v = s1*s1+s2*s2; qp = q*p
    X = np.empty(qp); B = np.empty(qp); L = np.empty(qp); Y = np.empty(qp); W = np.empty(qp)
    MC = np.empty((n, 2)); PC = np.empty((n, 3)); mx, mb, pxx, pxb, pbb = m0, lb0, sd0*sd0, 0.0, sb0*sb0; ll = 0.0
    for j in range(p):
        for i in range(q): W[j*q+i] = HW[j]*GW[i]
    for k in range(n+1):
        o[2,k], o[3,k] = mx, pxx; c0 = N-R[k]-D[k]
        if np.isfinite(y[k]):                    # the reading depends on log I only; log beta follows by regression
            m1, p1, e = read(mx, pxx, y[k], rho, rel, GX, GW); r = pxb/pxx; ll += e
            if e == -np.inf: return e
            mb += r*(m1-mx); pbb -= r*r*(pxx-p1); pxb = r*p1; mx, pxx = m1, p1
        o[0,k], o[1,k], o[6,k], o[7,k] = mx, pxx, mb, pbb
        if o.shape[0] > 10: o[10,k] = pxb
        if k == n: break
        c1 = N-R[k+1]-D[k+1]; r = pxb/pxx; sb = np.sqrt(max(pbb-r*pxb, 1e-16)); best = -np.inf
        x0, V0 = centre(mx, pxx, c0, np.exp(mb), a, g, s1, s2, R[k+1]-R[k], D[k+1]-D[k], dt, w1, w2) if size else (mx, pxx); sx = np.sqrt(V0)
        for i in range(q):
            xi = x0+sx*GX[i]; Ii = np.exp(xi); S = c0-Ii; li = (GX[i]**2-(xi-mx)**2/pxx+np.log(V0/pxx))/2 if size else 0.0
            for j in range(p):
                e = j*q+i; X[e] = Y[e] = xi; B[e] = mb+r*(xi-mx)+sb*HX[j]; L[e] = -np.inf
                if S > 0:
                    be = np.exp(B[e]); ej, Bj = load(be, dt, c0, c1)
                    if ej > Bj*S:
                        I1 = c1-S/(ej-Bj*S)
                        if I1 > FLOOR*Ii: Y[e] = np.log(I1); L[e] = li+(record_loglik(xi, S, be, a, g, s1, s2, R[k+1]-R[k], D[k+1]-D[k], dt, w1, w2) if size else 0.0)
                best = max(best, L[e])
        if best == -np.inf: return -np.inf
        t = mx = mb = mz = 0.0
        for e in range(qp): L[e] = W[e]*np.exp(L[e]-best); t += L[e]; mx += L[e]*X[e]; mb += L[e]*B[e]; mz += L[e]*Y[e]
        mx /= t; mb /= t; mz /= t; ll += best+np.log(t); pxx = pxb = pbb = pzz = pzb = ff = 0.0
        for e in range(qp):
            w = L[e]/t; dx = X[e]-mx; db = B[e]-mb; dz = Y[e]-mz; pxx += w*dx*dx; pxb += w*dx*db; pbb += w*db*db
            pzz += w*dz*dz; pzb += w*dz*db; f = (c0-np.exp(X[e]))*np.exp(X[e]-Y[e]); ff += w*f*f*(v*np.exp(2*B[e])*dt**3/12+(tau/N)**2*dt)
        MC[k,0], MC[k,1] = mx, mb; PC[k,0], PC[k,1], PC[k,2] = max(pxx, 1e-14), pxb, pbb
        mx = mz; pxx = pzz+ff+1e-14; pxb = pzb; pbb += kap*kap*dt
    o[4,n], o[5,n], o[8,n], o[9,n] = mx, pxx, mb, pbb; u, d, z = pxx, pxb, pbb        # u, d, z: smoothed variances and covariance
    for k in range(n-1, -1, -1):
        c0 = N-R[k]-D[k]; c1 = N-R[k+1]-D[k+1]; bs = o[8,k+1]; xs = o[4,k+1]; be = np.exp(bs); e, BB, de, dB = load_slopes(be, dt, c0, c1); S1 = c1-np.exp(xs); p, r, t = PC[k,0], PC[k,1], PC[k,2]
        S = e/(1/S1+BB) if S1 > 0 else c0; fx, fb, q0 = 1.0, 0.0, 1e-14; target = xs
        if not S < c0:                           # the inverse step leaves the admissible range: linearise at the filtered value
            S = c0-np.exp(MC[k,0]); S1 = 1/(e/S-BB) if S > 0 and e > BB*S else c1
            if S1 < c1: target = np.log(c1-S1)
        x = MC[k,0]
        if 0 < S < c0 and S1 < c1:
            x = np.log(c0-S); I1 = c1-S1; f = S*np.exp(x)/I1; fx = e*(S1/S)**2*np.exp(x)/I1; fb = S1*S1*(de/S-dB)/I1; q0 = f*f*(v*be*be*dt**3/12+(tau/N)**2*dt)+1e-14
        a00 = fx*p+fb*r; a01 = fx*r+fb*t; h00 = a00*fx+a01*fb+q0; h11 = t+kap*kap*dt+1e-14; de = h00*h11-a01*a01
        k00 = (a00*h11-r*a01)/de; k01 = (r*h00-a00*a01)/de; k10 = (a01*h11-t*a01)/de; k11 = (t*h00-a01*a01)/de
        d0 = xs-(target+fx*(MC[k,0]-x)+fb*(MC[k,1]-bs)); d1 = bs-MC[k,1]; o[4,k] = MC[k,0]+k00*d0+k01*d1; o[8,k] = MC[k,1]+k10*d0+k11*d1
        m0_, m1_, m2_ = u-h00, d-a01, z-h11; u, d, z = p+k00*k00*m0_+2*k00*k01*m1_+k01*k01*m2_, r+k00*k10*m0_+(k00*k11+k01*k10)*m1_+k01*k11*m2_, t+k10*k10*m0_+2*k10*k11*m1_+k11*k11*m2_
        if not (np.isfinite(o[4,k]) and np.isfinite(o[8,k]) and np.isfinite(u+d+z)): o[4,k], o[8,k], u, d, z = MC[k,0], MC[k,1], p, r, t
        u = max(u, 1e-14); z = max(z, 1e-14); o[5,k], o[9,k] = u, z
    return ll

# ------------------------------------------------------------------ monotone fit: no model constant at all
@njit(cache=True, error_model='numpy')
def increasing_fit(x):
    n = len(x); v = np.empty(n); w = np.empty(n); j = -1; out = np.empty(n)
    for i in range(n):
        j += 1; v[j] = x[i]; w[j] = 1.0
        while j > 0 and v[j-1] > v[j]:
            v[j-1] = (v[j-1]*w[j-1]+v[j]*w[j])/(w[j-1]+w[j]); w[j-1] += w[j]; j -= 1
    i = 0
    for e in range(j+1):
        for _ in range(int(w[e])): out[i] = v[e]; i += 1
    return out

@njit(cache=True, error_model='numpy')
def increasing_last(x):
    """Last value of the increasing fit to x[0], ..., x[i] for every i, in one pass."""
    n = len(x); v = np.empty(n); w = np.empty(n); j = -1; out = np.empty(n)
    for i in range(n):
        j += 1; v[j] = x[i]; w[j] = 1.0
        while j > 0 and v[j-1] > v[j]:
            v[j-1] = (v[j-1]*w[j-1]+v[j]*w[j])/(w[j-1]+w[j]); w[j-1] += w[j]; j -= 1
        out[i] = v[j]
    return out

# ------------------------------------------------------------------ least squares for the end value: beta and N known
@njit(cache=True, error_model='numpy')
def terminal_fit(y, R, D, N, b, dt, out):
    """The estimate of Theorem 3(a): 1/S(t_k) = pi_k/s + theta_k for the interpolated record, s in [0, N] fitted to the readings by least squares.  out: estimate of I at every record time."""
    n = len(y)-1; pi = np.ones(n+1); th = np.zeros(n+1); c = N-R-D
    for k in range(n-1, -1, -1): e, B = load(b[k], dt, c[k], c[k+1]); pi[k] = pi[k+1]/e; th[k] = (th[k+1]+B)/e
    def f(s):
        v = 0.0
        for k in range(1, n+1):
            if np.isfinite(y[k]): v += (y[k]-c[k]+s/(pi[k]+th[k]*s))**2
        return v
    x0 = np.log(pi[0])-12.; m = int((np.log(N)-x0)/.05)+2; q = 160; M = m+q; G = np.empty(M); G[:m] = np.exp(np.linspace(x0, np.log(N), m)); G[m:] = N*np.linspace(0., 1., q); G = np.sort(G); j = 0; best = np.inf   # below pi_0 exp(-12), S(0) and all other values are practically zero
    for i in range(M):
        v = f(G[i])
        if v < best: best, j = v, i
    lo, hi = G[max(j-1, 0)], G[min(j+1, M-1)]
    for _ in range(60):
        u, w = lo+(hi-lo)*.381966, lo+(hi-lo)*.618034
        if f(u) <= f(w): hi = w
        else: lo = u
    s = (lo+hi)/2; s = G[j] if f(G[j]) < f(s) else s
    for k in range(n+1): out[k] = c[k]-s/(pi[k]+th[k]*s)
    return s

@njit(cache=True, error_model='numpy', nogil=True)
def terminal_laws(y, R, D, N, b, rho, dt, M0, P0, o):
    """The fit of Theorem 3(a) as a filter (rows 0, 1: fitted to the data up to t_k only) and as a smoother (rows 2, 3): estimate and variance of I.  At t_0, the filter is the starting law (M0, P0).
    The variances come from the linearization of the fit in the end value s: 1/S(t_j) = pi_j/s + theta_j gives d S(t_j)/d s = pi_j/(pi_j + theta_j s)^2.  The interpolation error is left out."""
    n = len(y)-1; c = N-R-D; w = np.ones(n+1); z = np.empty(n+1); q = 1.0; o[0,0] = M0; o[1,0] = P0
    for k in range(1, n+1):
        s = terminal_fit(y[:k+1], R[:k+1], D[:k+1], N, b[:k], dt, z[:k+1]); pi, th, q = 1.0, 0.0, 1.0; w[k] = 1.0
        for j in range(k-1, -1, -1):
            e, B = load(b[j], dt, c[j], c[j+1]); pi, th = pi/e, (th+B)/e; w[j] = pi/(pi+th*s)**2
            if j > 0: q += w[j]**2
        o[0,k] = c[k]-s; o[1,k] = rho*rho/q
    for j in range(n+1): o[2,j] = z[j]; o[3,j] = (rho*w[j])**2/q
