"""Section 7.5, other countries.  The forecast step of the reduced method was chosen on 30 countries (`development`) and then tested once on 20 further countries (`test`) and on the six countries of the paper.
Everything that was tried and fixed is listed in notes/six_countries_plan.md.
usage: exp_other.py development|test [i/n]     rolling forecasts of all methods, part i of n
       exp_other.py summary                    geometric means of the errors, comparisons country by country, coverage
       exp_other.py damped_reference           least squares version of the reference method (14 days) with the same return of the growth rate to zero, all countries
       exp_other.py weekly                     active cases between weekly counts (as `exp_six.py records`), 20 test countries
       exp_other.py first_stage                the 15 combinations of the first version with simple rules on the 30 countries"""
import sys
from lab import *
import exp_real
from exp_real import rolling
from local import balanced
H = 14
GROUP = dict(development={'India': 1402617695, 'Turkey': 83384680, 'Colombia': 50629997, 'Argentina': 45191965, 'Mexico': 126799054, 'Poland': 37515748, 'South Africa': 60562381, 'Ukraine': 44680014, 'Indonesia': 274814866, 'Czechia': 10697858,
                          'Canada': 38028638, 'Chile': 19370624, 'Portugal': 10373508, 'Romania': 19265250, 'Israel': 9215100, 'Iraq': 42116605, 'Pakistan': 235001746, 'Philippines': 112081264, 'Bangladesh': 166298024, 'Morocco': 36584208,
                          'Austria': 8916864, 'Japan': 126261000, 'Hungary': 9670419, 'Saudi Arabia': 31552510, 'United Arab Emirates': 9401038, 'Jordan': 10865228, 'Lebanon': 5702398, 'Panama': 4293261, 'Malaysia': 33889558, 'Belarus': 9379952},
             test={'Ecuador': 17546065, 'Nepal': 28966574, 'Georgia': 3777921, 'Kazakhstan': 19482117, 'Bolivia': 11816299, 'Bulgaria': 6550696, 'Croatia': 3914206, 'Dominican Republic': 11008300, 'Azerbaijan': 10093121, 'Denmark': 5831404,
                   'Costa Rica': 5034320, 'Kuwait': 4400267, 'Egypt': 109315124, 'Moldova': 2635130, 'West Bank and Gaza': 4803269, 'Guatemala': 17357325, 'Armenia': 2961500, 'Qatar': 2833679, 'Paraguay': 6603739, 'Nigeria': 213996181})        # World Bank, 2020
SHORT = {"('reference, LS', 14)": 'reference, LS, 14 days', "('reference, ML', 14)": 'reference, ML, 14 days', "('reference, LS', 28)": 'reference, LS, 28 days', "('reference, ML', 28)": 'reference, ML, 28 days', "('reference, LS', 1000000)": 'reference, LS, all days', "('reference, ML', 1000000)": 'reference, ML, all days'}
FOLDER = os.path.join(RES, 'other'); path = lambda c: os.path.join(FOLDER, c.replace(' ', '_')+'.npz')
def conditions():
    """The rule by which the countries were chosen; it uses the reported series only."""
    import pandas as pd
    t = {}
    for k in ('confirmed', 'recovered', 'deaths'): d = pd.read_csv(os.path.join(exp_real.DATA, f'time_series_covid19_{k}_global.csv')).drop(columns=['Province/State', 'Lat', 'Long']).groupby('Country/Region').sum(); d.columns = pd.to_datetime(d.columns, format='%m/%d/%y'); t[k] = d.loc[:, '2020-01-22':'2021-02-23']
    ok = []
    for c in t['confirmed'].iloc[:, -1].sort_values(ascending=False).index:
        C, R, D = (t[k].loc[c].to_numpy(float) for k in ('confirmed', 'recovered', 'deaths')); I = C-R-D; s = int(np.argmax(I >= 100)); stop = m = 0
        for v in np.diff(R[s:]): stop = stop+1 if v == 0 else 0; m = max(m, stop)
        if c not in exp_real.POP and (R[-1]+D[-1])/C[-1] >= .5 and not ((R[1:] == 0) & (R[:-1] > 0)).any() and I[s:].min() > 0 and m <= 14: ok.append(c)
        if len(ok) == 50: return ok
def forecasts(group, part, parts):
    pop, exp_real.POP = exp_real.POP, GROUP[group]; d = exp_real.six(); exp_real.POP = pop; os.makedirs(FOLDER, exist_ok=True)
    for c in list(GROUP[group])[part::parts]:
        if os.path.exists(path(c)): continue
        dates, I, R, D = d[c]; t = time.time(); names, T, F, B, Y, C = rolling(I, R, D, GROUP[group][c], H); np.savez_compressed(path(c), names=np.array([str(k) for k in names]), T=T, F=F.astype(np.float32), B=B.astype(np.float32), Y=Y, dates=np.array(dates)); print(c, dates[0], len(T), round(time.time()-t, 1), 's', flush=True)
rms = lambda v: float(np.sqrt(np.mean(np.asarray(v)**2))); mean = lambda v: float(np.exp(np.mean(np.log(np.maximum(v, 1e-3)))))
def numbers(z):
    """Errors of all methods in one country (percent), and coverage of the reduced method."""
    Y = z['Y'].astype(float); r = {}
    for k, F in zip(z['names'], z['F'].astype(float)): e = (F-Y)/np.maximum(Y, 1); r[SHORT.get(k, k)] = {f'{v}{h}': dict(rms=100*rms(e[:, q, h-1]), median=100*float(np.median(np.abs(e[:, q, h-1]))), first=100*rms(e[:60, q, h-1]), later=100*rms(e[60:, q, h-1])) for q, v in enumerate('IRD') for h in (1, 7, 14)}
    B = z['B'].astype(float); r['cover'] = {f'{v}{h}': 100*float(np.mean((Y[:, q, h-1] >= B[:, 0, q, h-1]) & (Y[:, q, h-1] <= B[:, 1, q, h-1]))) for q, v in enumerate('IRD') for h in (1, 7, 14)}; return r
def summary():
    out = {}
    for g in GROUP:
        if not all(os.path.exists(path(c)) for c in GROUP[g]): continue
        r = {c: numbers(np.load(path(c))) for c in GROUP[g]}; M = [m for m in r[next(iter(r))] if m != 'cover']; o = out[g] = {'countries': r}
        o['geometric mean'] = {m: {v: {q: mean([r[c][m][v][q] for c in r]) for q in ('rms', 'median', 'first', 'later')} for v in r[next(iter(r))][m]} for m in M}
        o['countries in which the reduced method is better'] = {m: {v: {q: sum(r[c]['reduced'][v][q] < r[c][m][v][q] for c in r) for q in ('rms', 'median')} for v in r[next(iter(r))][m]} for m in M if m != 'reduced'}
        o['cover'] = {v: [float(f([r[c]['cover'][v] for c in r])) for f in (np.mean, np.min, np.max)] for v in r[next(iter(r))]['cover']}
    return out
def damped_reference():
    """Active cases: errors (percent) when the growth rate from the least squares estimates of the last 14 days returns to zero as in the reduced method; geometric means over each group of countries."""
    pop, out = exp_real.POP, {}
    for g, P in dict(six=pop, **GROUP).items():
        exp_real.POP = P; d = exp_real.six(); exp_real.POP = pop; r = {}; none = [np.empty((0, H))]*3
        for c in P:
            _, I, R, D = d[c]; T = np.arange(14, len(I)-H); E = np.empty((len(T), H))
            for i, t in enumerate(T):
                w = slice(t-14, t+1); y, u, m = I[w], R[w], D[w]; S = P[c]-u-m-y; a, b, e = reference_ls(y, u, m, S[0], 1.); q = np.empty((3, H)); balanced(np.array([np.log(y[-1]), 0.]), np.zeros(3), e, S[-1], P[c], np.zeros(3), np.array([a, 0., 0., 0.]), np.array([b, 0., 0., 0.]), exp_real.PHI, H, 0, 1, *none, q); E[i] = q[0]/I[t+1:t+1+H]-1
            r[c] = {str(h): dict(rms=100*rms(E[:, h-1]), median=100*float(np.median(np.abs(E[:, h-1])))) for h in (1, 7, 14)}
        out[g] = {'countries': r, 'geometric mean': {h: {k: mean([r[c][h][k] for c in r]) for k in ('rms', 'median')} for h in ('1', '7', '14')}}
    return out
def weekly():
    """Active cases between weekly counts in the 20 test countries: the program of the six countries (`records` in exp_six.py)."""
    import exp_six
    old = exp_real.POP; exp_real.POP = exp_six.POP = GROUP['test']; r = {c: v['7'] for c, v in exp_six.records((7,)).items()}; exp_real.POP = exp_six.POP = old
    return {'countries': r, 'geometric mean': {m: {k: mean([v[m][k] for v in r.values()]) for k in ('rms', 'median', 'later')} for m in ('plain', 'record', 'reduced')}, 'smaller than plain': {m: {k: sum(v[m][k] < v['plain'][k] for v in r.values()) for k in ('rms', 'median', 'later')} for m in ('record', 'reduced')}}
def combine(F, Y, weights):
    """F: forecasts (part, starting day, series, horizon), Y: reported numbers.  A forecast of horizon h counts for the weights as soon as its target day is over."""
    m, n = F.shape[:2]; e = ((F-Y)/np.maximum(Y, 1))**2; W = np.full(F.shape, 1/m); total = np.concatenate([np.zeros((m, 1, 3, H)), np.cumsum(e, 1)], 1)
    for h in range(1, H+1) if weights != 'equal' else ():
        i = np.arange(h, n); b = i-h+1; a = np.maximum(0, b-28) if weights == 'last 28' else 0*b; c = total[..., h-1]; s = c[:, b]-c[:, a]; w = 1/(7*(s/(b-a)[None, :, None]).mean(0)+s+1e-12); W[..., h-1][:, i] = w/w.sum(0)
    P = np.sum(W*F, 0); P[:, 0] = np.exp(np.sum(W[:, :, 0]*np.log(np.maximum(F[:, :, 0], 1e-3)), 0)); return P
def first_stage():
    PART = {'A': 'reduced, trend', 'B': 'reduced, no trend', 'W': 'last week', 'G': 'growth, damped'}; L = {}
    for c in GROUP['development']:
        z = np.load(path(c)); n = list(z['names']); Y = z['Y'].astype(float); F = {k: z['F'][n.index(v)].astype(float) for k, v in PART.items()}; f = lambda P: np.log(rms((P[:, 0, 6]-Y[:, 0, 6])/np.maximum(Y[:, 0, 6], 1)))
        for k in F: L.setdefault(k, []).append(f(F[k]))
        for s in ('AB', 'AW', 'AG', 'ABW', 'ABWG'):
            for w in ('equal', 'last 28', 'all'): L.setdefault(f'{s}, {w}', []).append(f(combine(np.array([F[k] for k in s]), Y, w)))
    return {'geometric mean of the errors, percent': {k: 100*float(np.exp(np.mean(v))) for k, v in sorted(L.items(), key=lambda q: np.mean(q[1]))}}
if __name__ == '__main__':
    k = sys.argv[1]
    if k in GROUP: i, n = map(int, sys.argv[2].split('/')) if len(sys.argv) > 2 else (0, 1); forecasts(k, i, n)
    elif k == 'conditions': assert conditions() == [c for g in GROUP.values() for c in g]; print('the 50 countries meet the conditions, in this order')
    else:
        r = Store('other_countries').run(k, dict(summary=summary, damped_reference=damped_reference, weekly=weekly, first_stage=first_stage)[k], force=True)
        if k == 'damped_reference': [print(g, r[g]['geometric mean'], {c: round(v['7']['rms'], 1) for c, v in r[g]['countries'].items()}) for g in r if g != 'seconds']
        if k == 'weekly': print(r['geometric mean'], r['smaller than plain']); [print(f'{c:20s}', {m: (round(v[m]['rms'], 1), round(v[m]['median'], 1), round(v[m]['later'], 1)) for m in v}) for c, v in r['countries'].items()]
        if k == 'first_stage': [print(f'{a:16s}{b:8.2f}') for a, b in r['geometric mean of the errors, percent'].items()]
        for g in GROUP if k == 'summary' else ():
            if g not in r: continue
            print(g, len(GROUP[g]), 'countries; geometric means: rms, median at 7 and 14 days; in how many countries the reduced method is better (rms, median)')
            for v in 'IRD':
                for m, q in r[g]['geometric mean'].items():
                    b = r[g]['countries in which the reduced method is better'].get(m, {}); print(f'  {v} {m:26s}', '  '.join(f"{q[f'{v}{h}'][a]:8.2f}" for h in (7, 14) for a in ('rms', 'median')), '  ', '  '.join(f"{b[f'{v}{h}'][a]:2d}" for h in (7, 14) for a in ('rms', 'median')) if b else '')
            print('  coverage (mean, min, max)', {v: np.round(x, 1).tolist() for v, x in r[g]['cover'].items()})
