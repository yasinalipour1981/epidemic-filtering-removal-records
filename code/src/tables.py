"""Writes the rows of every table of the paper from the saved results, so no number is typed by hand."""
import json, os
import numpy as np
from lab import RES
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'paper', 'tables'); os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(os.path.join(RES, n+'.json')))
def write(name, rows): open(os.path.join(OUT, name+'.tex'), 'w', newline='\n').write('\n'.join(rows)+'\n'); print('\n%% '+name); print('\n'.join(rows))
row = lambda *c: ' & '.join(c)+r'\\'
LAWS = ('forecast', 'filter', 'smoother'); SETN = ('set1', 'set2', 'set2_low'); s = {q: J('sets_'+q) for q in SETN}
# 1: widths, as in Table 1 of the reference paper
write('widths', [row(str(k+2), *[f'{s[d]["data"][m][l]["widths"][k]:.2f}' for d in ('set1', 'set2') for m in ('reference', 'reduced') for l in LAWS]) for k in range(10)])
# 2, 3: accuracy.  The smallest error and the smallest score of a block are bold; the bound is not a method and stays plain
ONLY, PART, BOTH = (r'\multicolumn{10}{l}{\quad '+t+r'}\\' for t in ('without removal records', 'removal records only in the parameter estimates', 'with removal records'))
def block(rows, p, bound=None):
    """rows: (label, results of one method or None for a heading)."""
    get = lambda r, l, q: r[l][q] if r and l in r and q in r[l] else None; best = {(l, q): min([round(get(r, l, q), p) for _, r in rows if get(r, l, q) is not None], default=None) for l in LAWS for q in ('rmse', 'score')}; out = []
    def cell(r, l, q):
        v = get(r, l, q)
        if q == 'cover': return f'{v:.1f}'
        t = f'{v:.{p}f}'; return r'\textbf{'+t+'}' if round(v, p) == best[l, q] else t
    for n, r in rows:
        if r is None: out.append(n)
        elif n == 'bound': out.append(row(r'\qquad Lower bound of Theorem~\ref{thm:readings}', *[f'{bound[l]:.{p}f}' for l in LAWS], r'\multicolumn{6}{c}{(bound for the error only)}'))
        else: out.append(row(r'\qquad '+n, *[cell(r, l, 'rmse') for l in LAWS], *([cell(r, l, q) for q in ('cover', 'score') for l in LAWS] if 'cover' in r['smoother'] else [r'\multicolumn{6}{c}{(no intervals)}'])))
    return out
def known(d, b, p): return block([(ONLY, None), ('bound', {}), (r'Reference method (true $S$ given)', d['reference']), ('Extended Kalman filter', d['readings_ekf']), (BOTH, None), ('Extended Kalman filter, 1 step', d['record_ekf']), ('Extended Kalman filter, 20 steps', d['record_ekf_20']), ('Ensemble filter', d['ensemble']), ('Isotonic regression', d['monotone']), (r'Least squares fit \eqref{eq:ls}', d['terminal']), ('Reduced method', d['reduced'])], p, b)
R = []
for q, t in zip(SETN, (r'Set 1, $\rho^2=1$', r'Set 2, $\rho^2=1$', r'Set 2, $\rho^2=0.1$')):
    R += [r'\multicolumn{10}{l}{\emph{'+t+r'}}\\'] + [x for x in known(s[q]['data'], s[q]['bound'], 3)] + ([r'\addlinespace[2pt]'] if q != 'set2_low' else [])
write('sets', R)
k, u, w, bd, tm = (J('daily_'+q)['daily'] for q in ('known', 'whole', 'online', 'bound', 'time_ms'))
def free(d, z): return block([(PART, None), ('Reference method, least squares', d['reference, LS']), ('Reference method, likelihood', d['reference, ML']), (BOTH, None), ('Extended Kalman filter, 1 step', d['record_ekf']), ('Extended Kalman filter, 20 steps', d['record_ekf_20']), ('Ensemble filter', d['ensemble']), ('Reduced method', d['reduced'])], 1)
both = {m: dict(forecast=w[m]['forecast'], filter=w[m]['filter'], smoother=u[m]['smoother']) for m in w if isinstance(w[m], dict) and 'filter' in w[m]}        # forecast and filter: estimated again every day; smoother: estimated once from the whole series
write('daily', [r'\multicolumn{10}{l}{\emph{Parameters known}}\\', *known(k, bd, 1), r'\addlinespace[2pt]', r'\multicolumn{10}{l}{\emph{Parameters estimated: every day from the data up to that day (P and F, days 15 to 90), once from the whole series (S)}}\\', *free(both, 1)])
write('constants', [row(n, *[f'{100*c[i]:.1f}' for c in (w['constants']['30'][m], u['constants'][m]['median']) for i in range(5)]) for n, m in (('Reference method, least squares', 'LS'), ('Reference method, likelihood', 'ML'), ('Reduced method', 'reduced'))])
# 4: parts
a = J('ablation'); N = ('full method', 'without the size of dR and dD', 'without the within-step variance', 'without the explicit backward pass', 'Euler step in place of the exact flow', 'readings only (reference filter)')
L = ('Reduced method, all parts', r'Weights \eqref{eq:weight} not used', 'Motion inside a step ignored', 'Backward pass without the inverse step', 'Euler step in place of the exact step', 'Reference method')
def cell(v, p): return f'{v["rmse"]:.{p}f}', f'{v["cover"]:.0f}'
write('parts', [row(l, *[x for q, p in (('set1', 3), ('set2', 3), ('daily', 1)) for w in ('filter', 'smoother') for x in cell(a[q][n][w], p)]) for l, n in zip(L, N)])
# 5: departures
e = {}; [e.update(J(f'departures{i}')) for i in range(3)]
T = (('exact model', 'None'), ('transmission noise 0.02', r'Random transmission, $\tau=0.02$'), ('transmission noise 0.04', r'Random transmission, $\tau=0.04$'), ('transmission noise 0.08', r'Random transmission, $\tau=0.08$'), ('rate changes by 40 percent in waves', r'Transmission rate moves by $\pm40\%$ in waves'), ('rate falls by half on day 30', 'Transmission rate halved on day 30'), ('recorded counts rounded', 'Records rounded to whole numbers'),
     ('recording error, sd 5', 'Error in recorded recoveries, standard deviation 5'), ('recording error, sd 20', 'Error in recorded recoveries, standard deviation 20'), ('10 percent of recoveries missed', r'10\% of the recoveries not recorded'), ('30 percent of recoveries missed', r'30\% of the recoveries not recorded'), ('population taken 50 percent too large', r'$N$ set to 1.5 times its true value'), ('population taken twice too large', r'$N$ set to 2 times its true value'), ('half of the weekend counts late', 'Half of the weekend removals recorded on Monday'), ('half of the weekend counts late, weekend totals interpolated', 'The same, weekend totals interpolated'))
write('departures', [row(l, *[x for m in ('reduced', 'reduced, no sizes', 'reference') for x in (f'{e[n][m]["smoother"]["rmse"]:.1f}', f'{e[n][m]["smoother"]["cover"]:.0f}')]) for n, l in T])
# 6: six countries, and geometric means over the 20 test countries: rms relative error with the median in parentheses; reconstruction between weekly counts
C6 = ('Iran', 'Russia', 'Italy', 'US', 'Germany', 'Brazil'); q = J('real_six'); r6 = J('six_records')['all']; H = lambda t: r'\multicolumn{8}{l}{\emph{'+t+r'}}\\'; o6 = J('other_countries'); g6, w6 = o6['summary']['test']['geometric mean'], o6['weekly']['geometric mean']
G = (('reference, LS, 14 days', 'Reference, least squares, 14 days'), ('reference, LS, all days', 'Reference, least squares, all days'), ('reference, ML, 14 days', 'Reference, likelihood, 14 days'), ('last week', 'Rule 1 (growth of the last 7 days)'), ('last week, damped', 'Rule 2 (the same, damped)'), ('growth, damped', 'Rule 3 (growth with a damped trend)'), ('reduced', 'Reduced method'))
def pairs(rows):
    """rows: (label, [(rms, median) for every column]); the smallest rounded value of each kind in a column is bold."""
    lo = [[min(round(v[j][i], 1) for _, v in rows) for i in (0, 1)] for j in range(7)]; f = lambda x, m: (r'\textbf{%.1f}' if round(x, 1) == m else '%.1f') % x; return [row(r'\quad '+l, *[f(v[j][0], lo[j][0])+' ('+f(v[j][1], lo[j][1])+')' for j in range(7)]) for l, v in rows]
R = []
for v, t in zip('IRD', ('Active cases, seven days ahead', 'Total recoveries, seven days ahead', 'Total deaths, seven days ahead')): R += [H(t)]+pairs([(l, [(q[c][n][v][1], q[c]['median'][n][v][1]) for c in C6]+[(g6[n][v+'7']['rms'], g6[n][v+'7']['median'])]) for n, l in G if v == 'I' or 'all days' not in n])+[r'\addlinespace[2pt]']
R += [H('Active cases between weekly counts')]+pairs([(l, [(r6[c]['7'][n]['rms'], r6[c]['7'][n]['median']) for c in C6]+[(w6[n]['rms'], w6[n]['median'])]) for n, l in (('plain', 'Interpolated active cases'), ('record', 'Interpolated total minus records'), ('reduced', 'Reduced smoother'))])
write('six', R)
# 9: the 20 test countries one by one, active cases seven days ahead: smallest error of the six versions of the reference method, rules 1 to 3, reduced method, coverage; two blocks side by side; bold: true minimum
o = o6['summary']['test']['countries']; B9 = []
for c, v in o.items():
    z = [min(v[m]['I7']['rms'] for m in v if m.startswith('reference'))]+[v[m]['I7']['rms'] for m in ('last week', 'last week, damped', 'growth, damped', 'reduced')]; B9.append([c]+[(r'\textbf{%.1f}' if u == min(z) else '%.1f') % u for u in z]+[f"{v['cover']['I7']:.0f}"])
write('others', [row(*B9[i], *B9[i+10]) for i in range(10)])
q = J('real_italy')['Italy']
x = J('exact')
for z, t in (('', 'exact_line'), ('_drawn', 'exact_line2')): g = [100*(x[n+z]['smoother']['ratio']-1) for n in (*SETN, 'daily')]; write(t, [f'{g[0]:.1f} percent in set 1, by {g[1]:.1f} and {g[2]:.1f} percent in set 2 with $\\rho^2=1$ and $\\rho^2=0.1$, and by {g[3]:.1f} percent in the daily example'])
L2 = lambda v: [[round(v[l][q], 3) for q in ('ratio', 'lo', 'hi')] for l in ('filter', 'smoother')]+[round(v['sd_ratio'], 3), np.round(v['sd_range'], 2).tolist() if 'sd_range' in v else '']
print('\nexact'); [print('  ', n, L2(v), v['paths'], v['particles']) for n, v in x.items()]
print('unfinished parts', {q_: {n: v['unfinished'] for n, v in a_.items() if isinstance(v, dict) and v['unfinished']} for q_, a_ in J('ablation').items()})
print('largest Monte Carlo standard error, percent of the rmse', max((round(100*v[l]['se']/v[l]['rmse'], 1), n, m, l) for n, d_ in (*((q_, s[q_]['data']) for q_ in SETN), ('known', k), ('whole', u), ('online', w)) for m, v in d_.items() if isinstance(v, dict) for l in LAWS if l in v and isinstance(v[l], dict) and 'se' in v[l]))
print('ten days', {n: np.round(v, 2).tolist() for n, v in q['ten_days'].items()}); print('time', {z: round(v, 4) for z, v in tm.items()}, 'passes', u['passes'], 'cover italy', q['cover'], q['origins'])
