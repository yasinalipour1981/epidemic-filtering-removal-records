"""Section 7.5: real counts.  Rolling forecasts of I, R, D; every method sees the same days.
usage: exp_real.py italy          51 days of Italian counts (Italian Civil Protection Department, CC BY 4.0)
       exp_real.py six            six countries, 22 January 2020 to 23 February 2021; needs the three JHU csv files in the data folder
       exp_real.py bars           the ten days of Figure 8 of the reference paper (Iran, 1 to 10 April 2020), fitted to the data up to 31 March
The rules of the comparison were fixed before the first run on the six countries, and the later corrections of the program are listed there: notes/six_countries_plan.md"""
import csv, sys
from lab import *
from local import *
DATA = os.environ.get('SIRD_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))
POP = {'Iran': 84.0e6, 'Russia': 144.1e6, 'Italy': 59.4e6, 'US': 331.5e6, 'Germany': 83.2e6, 'Brazil': 212.6e6}       # rounded values for 2020; the World Bank table of December 2026 has 87.7, 145.2, 59.4, 331.6, 83.2, and 208.7 million
PHI = .9; WIN = 84; REFWIN = (14, 28, 10**6); DRAWS = 20000; EVALS = 80        # damping per day, days used, windows of the reference method, simulated paths, evaluations per search
def italy():
    f = os.path.join(DATA, 'italy_mar_apr_2020.csv'); r = [q for q in csv.reader(open(f)) if q and q[0][:2] == '20']; return {'Italy': ([q[0] for q in r], *np.array([[float(v) for v in q[1:4]] for q in r]).T)}
def six():
    import pandas as pd
    t = {}
    for k in ('confirmed', 'recovered', 'deaths'):
        d = pd.read_csv(os.path.join(DATA, f'time_series_covid19_{k}_global.csv')).drop(columns=['Province/State', 'Lat', 'Long']).groupby('Country/Region').sum(); d.columns = pd.to_datetime(d.columns, format='%m/%d/%y'); t[k] = d.loc[list(POP), '2020-01-22':'2021-02-23']
    out = {}
    for c in POP:
        C, R, D = (t[k].loc[c].to_numpy(float) for k in ('confirmed', 'recovered', 'deaths')); I = C-R-D; s = int(np.argmax(I >= 100)); lost = np.where((R[1:] == 0) & (R[:-1] > 0))[0]; e = int(lost[0])+1 if len(lost) else len(I)       # the recovered total of the US is not reported after 13 December 2020
        out[c] = ([str(v.date()) for v in t['confirmed'].columns[s:e]], I[s:e], R[s:e], D[s:e])
    return out
def reference_paths(y, r, d, N, H):
    """Forecasts of the reference paper's model without noise: constants by its two estimators from the last w days, one step per day as in the fit."""
    f = {}
    for w in REFWIN:
        s = slice(max(0, len(y)-w-1), None); yy, rr, dd = y[s], r[s], d[s]; S = N-rr-dd-yy; add = np.array([[0.], [rr[-1]], [dd[-1]]])
        a, g, b = reference_ls(yy, rr, dd, S[0], 1.); f['reference, LS', w] = sird_ahead(yy[-1], S[-1], a, g, b, H)+add
        a, g, b, _, _ = reference_ml(yy, rr, dd, S[0], 1.); f['reference, ML', w] = sird_ahead(yy[-1], S[-1], a, g, b, H)+add
    return f
def growth_rule(y, r, d, H, w=3, back=7):
    """No model: mean growth rate of I over the last w days, its mean daily change over `back` days continued with the damping of the reduced method;
    R and D grow with the mean of the last `back` ratios of their increments to I."""
    g = np.diff(np.log(np.maximum(y, 1))); now = g[-w:].mean(); old = g[-w-back:-back].mean() if len(g) >= w+back else g[:w].mean(); f = y[-1]*np.exp(np.cumsum(now+(now-old)/back*np.cumsum(PHI**np.arange(1, H+1)))); p = np.cumsum(np.concatenate([[y[-1]], f[:-1]]))
    return np.array([f]+[z[-1]+np.mean(np.diff(z)[-back:]/y[-1-back:-1])*p for z in (r, d)])
def last_week(y, r, d, H, psi=1.):
    """No model: mean growth rate of I over the last seven days, multiplied by psi a day.  Without damping, the mean daily increments of R and D of these days are continued,
    otherwise they are in proportion to I of the day before with the ratio of these days."""
    k = min(7, len(y)-1); h = np.arange(1, H+1); f = y[-1]*(y[-1]/y[-1-k])**(np.cumsum(psi**h)/k)
    if psi == 1: return np.array([f]+[z[-1]+(z[-1]-z[-1-k])/k*h for z in (r, d)])
    p = np.cumsum(np.concatenate([[y[-1]], f[:-1]])); return np.array([f]+[z[-1]+(z[-1]-z[-1-k])/y[-1-k:-1].sum()*p for z in (r, d)])
def rolling(I, R, D, N, H, first=14):
    n = len(I); T = list(range(first, n-H)); names = [(m, w) for w in REFWIN for m in ('reference, LS', 'reference, ML')]+['last week', 'last week, damped', 'growth, damped', 'reduced', 'reduced, trend', 'reduced, no trend']; F = np.full((len(names), len(T), 3, H), np.nan); B = np.full((len(T), 2, 3, H), np.nan); C = np.full((len(T), 7), np.nan); X = np.array([I, R, D])
    def go(i):
        t = T[i]; y, r, d = I[:t+1], R[:t+1], D[:t+1]; f = reference_paths(y, r, d, N, H); f['last week'], f['last week, damped'] = last_week(y, r, d, H), last_week(y, r, d, H, PHI)
        f['growth, damped'] = growth_rule(y, r, d, H); s = slice(max(0, t-WIN), t+1)
        o, old, q, ra, rg = forecast(I[s].copy(), R[s].copy(), D[s].copy(), N, H, DRAWS, 1+t, *G9, *G5, EVALS, PHI, np.array([PHI, 0.])); f['reduced'], f['reduced, trend'], f['reduced, no trend'] = o[:, 0], old[0, :, 0], old[1, :, 0]; B[i, 0], B[i, 1] = o[:, 1], o[:, 2]; C[i] = [*np.exp(q), ra[0], rg[0], ra[2], rg[2]]
        for j, nm in enumerate(names): F[j, i] = f[nm]
    pmap(go, len(T)); Y = np.array([X[:, t+1:t+1+H] for t in T]); return names, np.array(T), F, B, Y, C
def summary(names, T, F, B, Y, days):
    e = (F-Y)/np.maximum(Y, 1); r = {}
    for j, nm in enumerate(names): r[nm if isinstance(nm, str) else f'{nm[0]}, {"all" if nm[1] > 1000 else nm[1]} days'] = {v: [100*float(np.sqrt(np.mean(e[j, :, q, h-1]**2))) for h in days] for q, v in enumerate('IRD')}
    r['median'] = {nm if isinstance(nm, str) else f'{nm[0]}, {"all" if nm[1] > 1000 else nm[1]} days': {v: [100*float(np.median(np.abs(e[j, :, q, h-1]))) for h in days] for q, v in enumerate('IRD')} for j, nm in enumerate(names)}
    r['cover'] = {v: [100*float(np.mean((Y[:, q, h-1] >= B[:, 0, q, h-1]) & (Y[:, q, h-1] <= B[:, 1, q, h-1]))) for h in days] for q, v in enumerate('IRD')}; r['origins'] = len(T); return r
def ten_days(I, R, D, N):
    """Last ten days, each series divided by its largest value as in Figure 8 of the reference paper, mean square errors times 1e4."""
    n = len(I); t = n-11; X = np.array([I, R, D])[:, t+1:]; z = X.max(1); f = reference_paths(I[:t+1], R[:t+1], D[:t+1], N, 10); f['growth, damped'] = growth_rule(I[:t+1], R[:t+1], D[:t+1], 10); s = slice(max(0, t-WIN), t+1); f['reduced'] = forecast(I[s].copy(), R[s].copy(), D[s].copy(), N, 10, DRAWS, 5, *G9, *G5, EVALS)[0][:, 0]
    return {k if isinstance(k, str) else f'{k[0]}, {"all" if k[1] > 1000 else k[1]} days': (1e4*np.mean(((v-X)/z[:, None])**2, 1)).tolist() for k, v in f.items()}
def bars():
    """Figure 8 of the reference paper: total confirmed cases, daily recoveries, and daily deaths of Iran from 1 to 10 April 2020, each divided by its largest value; mean square errors."""
    dates, I, R, D = six()['Iran']; N = POP['Iran']; t = dates.index('2020-03-31'); w = slice(t+1, t+11); X = np.array([(I+R+D)[w], np.diff(R[t:t+11]), np.diff(D[t:t+11])]); z = X.max(1); y, r, d = I[:t+1], R[:t+1], D[:t+1]
    f = reference_paths(y, r, d, N, 10); f['last week'], f['last week, damped'] = last_week(y, r, d, 10), last_week(y, r, d, 10, PHI); f['growth, damped'] = growth_rule(y, r, d, 10); s = slice(max(0, t-WIN), t+1); o, old = forecast(I[s].copy(), R[s].copy(), D[s].copy(), N, 10, 10*DRAWS, 1+t, *G9, *G5, EVALS, PHI, np.array([PHI]))[:2]; f['reduced'], f['reduced, trend'] = o[:, 0], old[0, :, 0]
    out = {}
    for m, v in f.items(): p = np.array([v.sum(0), np.diff(v[1], prepend=r[-1]), np.diff(v[2], prepend=d[-1])]); out[m if isinstance(m, str) else f'{m[0]}, {"all" if m[1] > 1000 else m[1]} days'] = dict(mse=np.mean(((p-X)/z[:, None])**2, 1).tolist(), path=(p/z[:, None]).tolist())
    return dict(data=(X/z[:, None]).tolist(), printed={'stochastic': [1.1749, .2242, 1.3350], 'deterministic': [3.7377, .2884, 1.3422]}, methods=out)
def country(c, d, H, days):
    dates, I, R, D = d; N = POP[c]; r = rolling(I, R, D, N, H); np.savez_compressed(os.path.join(RES, f'real_{WHAT}_{c}.npz'), names=np.array([str(k) for k in r[0]]), T=r[1], F=r[2], B=r[3], Y=r[4], C=r[5], X=np.array([I, R, D]), dates=np.array(dates)); q = summary(*r[:5], days); q['ten_days'] = ten_days(I, R, D, N); S0 = N-R[0]-D[0]-I[0]
    q['constants'] = {'LS': list(map(float, reference_ls(I, R, D, S0, 1.))), 'ML': list(map(float, reference_ml(I, R, D, S0, 1.)))}; return q
if __name__ == '__main__' and sys.argv[1] == 'bars':
    r = Store('real_bars').run('iran', bars); print('data', np.round(r['data'], 3)); print('printed', r['printed'])
    for k, v in r['methods'].items(): print(f'{k:28s}', np.round(v['mse'], 5))
elif __name__ == '__main__':
    WHAT = sys.argv[1]; st = Store('real_'+WHAT); H, days = (7, (1, 3, 7)) if WHAT == 'italy' else (14, (1, 7, 14))
    for c, d in (italy() if WHAT == 'italy' else six()).items():
        r = st.run(c, lambda: country(c, d, H, days)); print(c, 'days', len(d[0]), 'origins', r['origins'])
        for k, v in r.items():
            if isinstance(v, dict) and 'I' in v: print(f'  {k:26s}', '  '.join(q+' '+' '.join(f'{x:6.2f}' for x in v[q]) for q in 'IRD'))
        for k, v in r['ten_days'].items(): print(f'  ten days {k:26s}', np.round(v, 3))
        print('  constants', {k: [float(f'{x:.4g}') for x in v] for k, v in r['constants'].items()})
