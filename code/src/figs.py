"""Figures of the paper (vector PDF).  Blue: reduced filter, orange: reference filter, green: isotonic regression, plum: least squares fit of the end value, grey: truth, measurements, bounds."""
import sys
from lab import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'paper', 'figures'); os.makedirs(OUT, exist_ok=True)
B, O, G, P, INK, MUTE = '#257de0', '#f47230', '#00b894', '#c2307a', '#191919', '#666666'
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': .6, 'axes.edgecolor': MUTE,
    'xtick.color': MUTE, 'ytick.color': MUTE, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .5, 'axes.axisbelow': True, 'pdf.fonttype': 42, 'legend.frameon': False, 'lines.linewidth': 1.5})
def save(f, name): f.savefig(os.path.join(OUT, name+'.pdf'), bbox_inches='tight', pad_inches=.02); f.savefig(os.path.join(RES, name+'.png'), dpi=110, bbox_inches='tight'); plt.close(f); print(name)

def fig_idea():
    """The groups with their flows, and one path: c is recorded, S is smooth, I = c - S carries the noise."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    V, C = '#6a4ce2', '#ec4647'; f, ax = plt.subplots(1, 2, figsize=(6.9, 2.4), gridspec_kw=dict(width_ratios=(1.25, 1))); a = ax[0]; a.set_axis_off(); a.set_xlim(0, 10); a.set_ylim(0, 5.4)
    def box(x, y, t, c): a.add_patch(FancyBboxPatch((x-.42, y-.42), .84, .84, boxstyle='round,pad=0.02,rounding_size=.14', fc='white', ec=c, lw=1.3, zorder=3)); a.text(x, y, t, ha='center', va='center', fontsize=11, color=INK, zorder=4)
    def arrow(p, q, noisy): a.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=9, lw=1.3, color=INK if noisy else MUTE, shrinkA=0, shrinkB=0, zorder=2))
    a.add_patch(FancyBboxPatch((.25, 1.2), 4.55, 3.0, boxstyle='round,pad=0.02,rounding_size=.2', fc='#f6f6f6', ec=MUTE, lw=.9, ls='--')); a.add_patch(FancyBboxPatch((8.2, .35), 1.55, 4.7, boxstyle='round,pad=0.02,rounding_size=.2', fc='#f6f6f6', ec=MUTE, lw=.9))
    box(1.05, 2.7, '$S$', V); box(4.0, 2.7, '$I$', C); box(8.97, 4.1, '$R$', INK); box(8.97, 1.3, '$D$', INK)
    arrow((1.5, 2.7), (3.55, 2.7), False); arrow((4.45, 2.95), (8.5, 4.05), True); arrow((4.45, 2.45), (8.5, 1.35), True)
    a.text(2.52, 2.95, r'$\beta SI\,\mathrm{d}t$', ha='center', fontsize=8.5); a.text(2.52, 2.25, 'no noise', ha='center', fontsize=8, color=MUTE); a.text(6.1, 4.0, r'$\alpha I\,\mathrm{d}t+\sigma_1I\,\mathrm{d}B_1$', ha='center', fontsize=8.5); a.text(6.1, 1.1, r'$\gamma I\,\mathrm{d}t+\sigma_2I\,\mathrm{d}B_2$', ha='center', fontsize=8.5)
    a.text(2.52, 4.35, 'hidden, with a known sum $c$', ha='center', fontsize=8, color=INK); a.text(8.97, 5.17, 'recorded', ha='center', fontsize=8, color=INK); a.set_title('(a) Flows between the groups', loc='left')
    p = SETS['daily']; X = data(p, 201, 9000); i = 5; I, S, R, D, y = [x[i]/1e3 for x in X]; t = np.arange(len(I)); a = ax[1]; c = (p['S0']+p['I0'])/1e3-R-D
    a.plot(t, c, color=INK, lw=1.4); a.plot(t, S, color=V, lw=1.4); a.plot(t, I, color=C, lw=1.4); a.set_xlim(0, 90); a.set_ylim(0, 10.6); a.set_xlabel('day'); a.set_title('(b) One path (thousands of people)', loc='left')
    j = 33; a.text(j+3, c[j]+.35, '$c=N-R-D$, recorded', fontsize=8); a.text(19, 5.6, '$S$, smooth', fontsize=8, ha='right'); a.text(21, .55, '$I=c-S$, noisy', fontsize=8); f.tight_layout(w_pad=1.0); save(f, 'fig_idea')

def fig_sets(name='set2'):
    """One path of set 2: one-step forecast, filter, smoother with 95 percent intervals, as in Figure 1 of the reference paper."""
    p = SETS[name]; N = p['S0']+p['I0']; M = 401; X = data(p, M, 1000); m0, M0, P0 = prior(p, M); out = filters(p, X, m0, M0, P0, ('reference', 'reduced')); I = X[0]
    e = np.sqrt(np.mean((np.exp(out['reduced'][:, 4])-I)**2, 1)); i = int(np.argsort(e)[M//2]); t = np.arange(1, p['n']+1)      # the path with the median error
    f, ax = plt.subplots(1, 3, figsize=(6.9, 2.25), sharey=True)
    for a, law, ttl in zip(ax, ('forecast', 'filter', 'smoother'), ('(a) One-step forecast', '(b) Filter', '(c) Smoother')):
        for nm, col, z in (('reference', O, 1), ('reduced', B, 2)):
            c, lo, hi = ahead(nm, out[nm], N-X[2]-X[3], p['b'], p['a']+p['g'], p['s1']**2+p['s2']**2, p['dt']) if law == 'forecast' else [q[:, 1:] for q in bands(out[nm], nm == 'reduced')[law]]; a.fill_between(t, lo[i], hi[i], color=col, alpha=.18, lw=0, zorder=z); a.plot(t, c[i], color=col, lw=1.4, ls='--' if nm == 'reference' else '-', zorder=z+2)
        a.plot(t, I[i, 1:], 'o', ms=2.4, color=INK, mec='none', zorder=6); a.set_title(ttl, loc='left'); a.set_xlabel('step $k$'); a.set_xlim(0, p['n']+1)
    ax[0].set_ylabel('infected people $I_k$')
    f.legend(handles=[Line2D([], [], marker='o', ls='', ms=3, color=INK, label='true value'), Line2D([], [], color=O, ls='--', label='reference method'), Line2D([], [], color=B, label='reduced method'), Patch(color=MUTE, alpha=.25, lw=0, label='95% intervals (same colors)')], ncol=4, loc='upper center', bbox_to_anchor=(.5, 1.073))
    f.tight_layout(w_pad=.8); save(f, 'fig_set2')

def fig_orders():
    """Error against the time step for both examples, with the bound of Theorem 2."""
    d = {k: v for q in ('set2', 'daily') for k, v in json.load(open(os.path.join(RES, f'orders_{q}.json'))).items()}; f, ax = plt.subplots(1, 2, figsize=(6.9, 2.7)); H = []
    for a, (name, T, ttl) in zip(ax, (('set2', 1., '(a) Set 2, $t=0.4$'), ('daily', 150., '(b) Daily example, day 60'))):
        ns = sorted(int(k.split('_')[1]) for k in d if k.startswith(name)); x = T/np.array(ns); g = lambda q: np.array([q(d[f'{name}_{n}']) for n in ns])
        L = (('bound for measurements only, filter', lambda r: r['bound_filter'], INK, ':', None), ('bound for measurements only, smoother', lambda r: r['bound_smoother'], MUTE, ':', None), ('reference filter', lambda r: r['reference_filter']['rmse'], O, '-', 'o'), ('reference smoother', lambda r: r['reference_smoother']['rmse'], O, '--', 's'),
             ('isotonic regression', lambda r: r['monotone']['rmse'], G, '-', '^'), ('least squares fit of the end value', lambda r: r['terminal']['rmse'], P, '-', 'D'), ('reduced filter', lambda r: r['reduced_filter']['rmse'], B, '-', 'o'), ('reduced smoother', lambda r: r['reduced_smoother']['rmse'], B, '--', 's'))
        H = [a.loglog(x, g(q), color=c, ls=s, marker=m, ms=3.6, mec='white', mew=.4, lw=1.4, label=l)[0] for l, q, c, s, m in L]
        a.set_title(ttl, loc='left'); a.set_xlabel(r'time step $\Delta$'); a.grid(True, which='major')
        if name == 'set2': v = (.03, .05, .1, .2, .5); a.set_yticks(v, [f'{q:g}' for q in v]); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for q, s, lab in ((lambda r: r['reference_filter']['rmse'], .25, '1/4'), (lambda r: r['reduced_filter']['rmse'], .5, '1/2')) + (((lambda r: r['reduced_smoother']['rmse'], 1., '1'),) if name == 'daily' else ()):
            v = g(q); x0, x1 = x[-1]*1.0, x[-1]*3.2; y0 = v[-1]*(1.22 if s < .5 else .62); a.plot([x0, x1, x1, x0], [y0, y0, y0*(x1/x0)**s, y0] if s >= .5 else [y0, y0*(x1/x0)**s, y0*(x1/x0)**s, y0][:4], color=MUTE, lw=.0)
    ax[0].set_ylabel('root mean square error of $I$'); f.legend(handles=H, ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.163)); f.tight_layout(w_pad=1.2); save(f, 'fig_orders')

def fig_daily():
    """One daily epidemic, all parameters estimated from the whole series."""
    p = SETS['daily']; N = p['S0']+p['I0']; M = 201; X = data(p, M, 9000); I, S, R, D, y = X; m0, M0, P0 = prior(p, M); n1 = p['n']+1; o = np.zeros((M, 10, n1)); r = np.zeros((M, 6, n1))
    def go(i):
        th, lb = start_values(y[i], R[i], D[i], N, 1.); th[5:] = 0; em(y[i], R[i], D[i], N, 1., th, 1e-6, m0[i], CV, lb, .7, *G9, *G5, o[i]); spread(y[i], R[i], D[i], N, 1., th, 1e-6, m0[i], CV, lb, .7, *G9, *G5, o[i])
        Y = y[i].copy(); Y[0] = M0[i]; a, g, b = reference_ls(Y, R[i], D[i], p['S0'], 1.); q = reference_ml(Y, R[i], D[i], p['S0'], 1., 2*p['rho']); A = np.concatenate([[0.], np.cumsum(np.maximum(Y[:-1], 0))]); reference_filter(y[i], p['S0']*np.exp(-b*A), np.full(n1-1, b), a, g, (q[3]+q[4])**2, p['rho'], 1., M0[i], P0[i], r[i])
    pmap(go, M); e = np.sqrt(np.mean((np.exp(o[:, 4])-I)**2, 1)); i = int(np.argsort(e)[M//2]); t = np.arange(1, n1); f, ax = plt.subplots(1, 2, figsize=(6.9, 2.35)); a = ax[0]
    a.plot(t, y[i, 1:], 'o', ms=2.6, color=MUTE, mec='none', alpha=.7); a.plot(t, I[i, 1:], color=INK, lw=2.2)
    a.fill_between(t, r[i, 4, 1:]-1.96*np.sqrt(r[i, 5, 1:]), r[i, 4, 1:]+1.96*np.sqrt(r[i, 5, 1:]), color=O, alpha=.25, lw=0); a.plot(t, r[i, 4, 1:], color=O, lw=1.1, ls='--'); z = 1.96*np.sqrt(o[i, 5, 1:]); a.fill_between(t, np.exp(o[i, 4, 1:]-z), np.exp(o[i, 4, 1:]+z), color=B, alpha=.3, lw=0); a.plot(t, np.exp(o[i, 4, 1:]), color=B, lw=1.0); a.set_title('(a) Infected people', loc='left'); a.set_xlabel('day'); a.set_xlim(0, n1)
    a = ax[1]; h = 1.96*np.sqrt(r[i, 5, 1:]); c = r[i, 4, 1:]-I[i, 1:]; a.fill_between(t, c-h, c+h, color=O, alpha=.2, lw=0); a.plot(t, c, color=O, lw=1.3, ls='--')
    s = 1.96*np.sqrt(o[i, 5, 1:]); m = o[i, 4, 1:]; a.fill_between(t, np.exp(m-s)-I[i, 1:], np.exp(m+s)-I[i, 1:], color=B, alpha=.3, lw=0); a.plot(t, np.exp(m)-I[i, 1:], color=B, lw=1.3); a.axhline(0, color=INK, lw=.7); a.set_title('(b) Smoother minus true value', loc='left'); a.set_xlabel('day'); a.set_xlim(0, n1)
    f.legend(handles=[Line2D([], [], marker='o', ls='', ms=3, color=MUTE, label='measurements'), Line2D([], [], color=INK, label='true path'), Line2D([], [], color=O, ls='--', label='reference method, 95% intervals'), Line2D([], [], color=B, label='reduced method, 95% intervals')], ncol=4, loc='upper center', bbox_to_anchor=(.5, 1.075)); f.tight_layout(w_pad=1.2); save(f, 'fig_daily')
def fig_six():
    """Six countries, as in Figures 2 to 7 of the reference paper: reported active cases and forecasts made seven days earlier."""
    import datetime as dt, matplotlib.dates as md
    f, ax = plt.subplots(2, 3, figsize=(6.9, 3.0))
    for a, c, k in zip(ax.flat, ('Iran', 'Russia', 'Italy', 'US', 'Germany', 'Brazil'), 'abcdef'):
        z = np.load(os.path.join(RES, f'real_six_{c}.npz')); n = list(z['names']); T = z['T']; day = np.array([dt.date.fromisoformat(v) for v in z['dates']]); I = z['X'][0]; h = 7; s = 1e6 if I.max() > 2e6 else 1e3; x = day[T+h]; L = [z['F'][n.index(m), :, 0, h-1]/s for m in ("('reference, LS', 14)", 'reduced')]; top = max(1.25*I.max()/s, 1.03*max(v.max() for v in L))
        a.fill_between(x, z['B'][:, 0, 0, h-1]/s, np.minimum(z['B'][:, 1, 0, h-1]/s, 2*top), color=B, alpha=.18, lw=0); a.plot(x, L[0], color=O, lw=1.1, ls='--'); a.plot(x, L[1], color=B, lw=1.1); a.plot(day, I/s, color=INK, lw=.9)
        a.set_ylim(0, top); a.set_xlim(dt.date(2020, 3, 1), dt.date(2021, 2, 28)); a.xaxis.set_major_locator(md.MonthLocator(bymonth=(4, 7, 10, 1))); a.xaxis.set_major_formatter(md.DateFormatter('%b')); a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4)); a.set_title(f'({k}) '+('United States' if c == 'US' else c)+(' (millions)' if s == 1e6 else ' (thousands)'), loc='left')
    f.legend(handles=[Line2D([], [], color=INK, lw=.9, label='reported active cases'), Line2D([], [], color=O, ls='--', lw=1.1, label='reference method'), Line2D([], [], color=B, lw=1.1, label='reduced method'), Patch(color=B, alpha=.18, lw=0, label='reduced method, 95% intervals')], ncol=4, loc='upper center', bbox_to_anchor=(.5, 1.045))
    f.tight_layout(w_pad=.8, h_pad=.6, rect=(0, 0, 1, .985)); save(f, 'fig_six')
if __name__ == '__main__':
    for k in sys.argv[1:] or ('idea', 'sets', 'orders', 'daily', 'six'): globals()['fig_'+k]()
