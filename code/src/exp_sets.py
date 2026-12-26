"""Section 7.1: the two simulated data sets of the reference paper (constants known, as there).
usage: exp_sets.py [set1 set2 set2_low]"""
import sys
from lab import *
from bound import bound
LOW = 50000
def block(name, euler):
    p = SETS[name]; M = 3000; X = data(p, M, 1000, 1 if euler else 50); m0, M0, P0 = prior(p, M); out = filters(p, X, m0, M0, P0, euler=euler, inner_var=not euler); J = X[0][:, 1:]
    r = {nm: scores(nm, o, X, p) for nm, o in out.items()}; rm = lambda A: dict(smoother=dict(rmse=float(np.sqrt(np.mean((A-J)**2))), se=float(np.mean((A-J)**2, 1).std()/np.sqrt(M)/(2*np.sqrt(np.mean((A-J)**2))))))
    A, B = fits(X, p); r['terminal'], r['monotone'] = rm(A), rm(B); o = out['reduced']
    r['checks'] = dict(rejected_nodes=float(o[:, 6].sum()/(M*p['n'])), steps_with_rejection=float(np.mean(o[:, 6, :-1] > 0)), inverse_fallback=int(o[:, 7].sum()), unfinished=int(np.sum(o[:, 5, 1:].min(1) <= 0))); return r
def bounds(name):
    p = SETS[name]; n = p['n']; K = range(1, n+1); f = lambda s: float(np.sqrt(np.mean(np.square(s))))
    return dict(forecast=f([bound(p, k, k-1, LOW) for k in K]), filter=f([bound(p, k, k, LOW) for k in K]), smoother=f([bound(p, k, n, LOW) for k in K]))
if __name__ == '__main__':
    for name in sys.argv[1:] or ('set1', 'set2', 'set2_low'):
        st = Store('sets_'+name); st.run('data', lambda: block(name, False)); st.run('euler', lambda: block(name, True)); st.run('bound', lambda: bounds(name))
        for z in ('data', 'euler'):
            print(name, z, st.d[z]['checks'])
            for nm, v in st.d[z].items():
                if isinstance(v, dict) and 'smoother' in v: print(f'  {nm:13s}', ' | '.join(f"{l[:4]} {q['rmse']:.3f} {q.get('cover', 0):.1f} {q.get('score', 0):.3f}" for l, q in v.items()))
        print('  bound', st.d['bound'])
