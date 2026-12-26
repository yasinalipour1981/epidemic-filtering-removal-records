"""Section 7.5, check of the search for the noise levels of the reduced method (all 26 countries, all starting days).
The program uses 9 x 5 nodes and simplex searches from five starting points.  Here, 12 further maxima are found with 15 x 9 nodes (starting points: the best three points of a grid for each of four values of kappa),
all of them and the one of the program are compared with 61 x 31 nodes, and the best three are improved with these nodes.  With few nodes, the likelihood is not accurate for kappa above about 0.8.
usage: exp_search.py            all countries, finished ones are skipped;   exp_search.py table      changes of the errors"""
import sys
from lab import *
import exp_real
from exp_real import six, WIN, EVALS, PHI
from exp_other import GROUP, rms
from local import *
from local import QS
from numpy.polynomial.hermite_e import hermegauss
def nodes(n): x, w = hermegauss(n); return x, w/w.sum()
MID, FINE = (*nodes(15), *nodes(9)), (*nodes(61), *nodes(31)); CEN = STARTS[0]; H = 14
GRID = np.log(np.array([[(r, k, t) for r in (.001, .003, .01, .03, .1) for t in (.001, .005, .02, .1)] for k in (.01, .05, .2, .8)]))
def value(q, a): v = path_loglik(q, *a)-.5*np.sum(((q-CEN)/1.5)**2); return v if np.isfinite(v) else -1e12
def path(q, a):
    """Forecast of I without noise (as in `forecast`) for the noise levels q and the nodes in a."""
    y, R, D, N, o = *a[:4], a[-1]; q = q.copy(); path_loglik(q, *a); I = np.exp(o[4]); mid = np.empty((3, H)); x = np.array([o[0,-1], o[6,-1]]); P = np.array([o[1,-1], o[10,-1], o[7,-1]])
    balanced(x, P, np.median(np.exp(o[8,-min(7, len(y)):])), N-R[-1]-D[-1]-np.exp(x[0]), N, np.exp(q), rate(np.diff(R), I[:-1], QS), rate(np.diff(D), I[:-1], QS), PHI, H, 0, 1, *[np.empty((0, H))]*3, mid); return mid[0]
def one(y, R, D, N):
    n = len(y); lb0 = np.log(max(max(np.log(y[-1]/y[0])/(n-1), -.05)+.03, .005)/(N-R[0]-D[0]-y[0])); a, b, c = ((y, R, D, N, lb0, *G, np.zeros((11, n))) for G in ((*G9, *G5), MID, FINE)); q0 = search(*a, EVALS)[0]; Q = [q0]
    for g in GRID:
        for i in np.argsort([-value(q.copy(), b) for q in g])[:3]: Q.append(simplex(g[i].copy(), *b, 250)[0])
    v = np.array([value(q.copy(), c) for q in Q]); best = max((simplex(Q[i].copy(), *c, 80) for i in np.argsort(-v)[:3]), key=lambda r: r[1]); return path(q0, a), path(best[0], c), best[1]-v[0], np.exp(q0), np.exp(best[0])
def country(c, N, d):
    _, I, R, D = d; T = np.arange(14, len(I)-H); res = [None]*len(T)
    def go(i): t = T[i]; s = slice(max(0, t-WIN), t+1); res[i] = one(I[s].copy(), R[s].copy(), D[s].copy(), N)
    pmap(go, len(T)); Y = np.array([I[t+1:t+1+H] for t in T]); A, B = (np.array([r[k] for r in res]) for k in (0, 1)); gain = np.array([r[2] for r in res]); far = np.abs(np.log(B[:, 6]/A[:, 6])) > .01
    return {'program': {str(h): 100*rms(A[:, h-1]/Y[:, h-1]-1) for h in (7, 14)}, 'fine': {str(h): 100*rms(B[:, h-1]/Y[:, h-1]-1) for h in (7, 14)}, 'starting days': len(T), 'gain above 0.5': int((gain > .5).sum()), 'largest gain': float(gain.max()), 'forecast changed by more than 1 percent': int(far.sum()),
            'days': [[int(T[i]), float(gain[i]), *res[i][3].tolist(), *res[i][4].tolist(), float(A[i, 6]), float(B[i, 6]), float(Y[i, 6])] for i in np.where(far | (gain > .5))[0]]}
if __name__ == '__main__':
    ALL = {**exp_real.POP, **GROUP['test']}; exp_real.POP = ALL; st = Store('search')
    if sys.argv[1:] == ['table']:
        r = {c: st.run(c, None) for c in ALL}
        for c, v in r.items(): print(f"{c:20s}", '  '.join(f"{h:>2s} days {v['program'][h]:6.2f} {v['fine'][h]:6.2f}" for h in ('7', '14')), f"  gain above 0.5 on {v['gain above 0.5']:3d} of {v['starting days']} days, at most {v['largest gain']:.1f}; forecast changed by more than 1 percent on {v['forecast changed by more than 1 percent']} days")
        print('largest change', {h: max((abs(v['fine'][h]-v['program'][h]), c) for c, v in r.items()) for h in ('7', '14')})
    else:
        d = six()
        for c in ALL: st.run(c, lambda: country(c, ALL[c], d[c]))
