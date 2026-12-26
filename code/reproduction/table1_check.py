"""Does our version of the reference filter reproduce Table 1 of the reference paper?
(1) the printed filter widths follow from the printed prediction widths; (2) the printed smoother widths follow from the other two columns;
(3) the printed widths, which come from one simulated path, lie inside the range of widths of 3000 paths of our program."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from lab import *
T = {'set1': [[5.208,6.665,9.185,6.429,3.901,3.601,3.277,3.128,2.925,2.715], [3.172,3.429,3.667,3.396,2.792,2.676,2.535,2.464,2.361,2.246], [2.759,3.121,2.804,1.366,1.565,1.325,1.238,1.091,1.103,1.266]],
     'set2': [[4.781,4.188,3.781,3.491,3.261,3.101,2.886,2.819,2.780,3.032], [3.067,2.892,2.747,2.630,2.527,2.451,2.340,2.304,2.283,2.416], [1.847,1.595,1.416,1.292,1.240,1.218,1.355,1.467,1.617,1.713]]}
out = {}
for name, (p_, f_, s_) in T.items():
    p, f, s = [(np.array(v)/4)**2 for v in (p_, f_, s_)]; F = 4*np.sqrt(p/(p+1)); print(name, 'largest difference, filter width from prediction width:', np.abs(F-np.array(f_)).max().round(4))
    q = SETS[name]; M = 3000; X = data(q, M, 1000, 1); m0, M0, P0 = prior(q, M); o = filters(q, X, m0, M0, P0, ('reference',))['reference']; W = 4*np.sqrt(np.stack([o[:, 3], o[:, 1], o[:, 5]], 1))[:, :, 2:12]; lo, hi = np.percentile(W, [2.5, 97.5], axis=0); V = np.array([p_, f_, s_]); inside = (V >= lo) & (V <= hi)
    print('   printed widths inside the 95 percent range of our paths:', inside.sum(1), 'of 10 for prediction, filter, smoother'); print('   our mean widths'); print(W.mean(0).round(2)); out[name] = dict(filter_diff=float(np.abs(F-np.array(f_)).max()), inside=inside.sum(1).tolist(), mean=W.mean(0).tolist())
json.dump(out, open(os.path.join(RES, 'reproduction.json'), 'w'), indent=0)
