"""Recover the settings behind Table 1 of the reference paper from its printed interval widths.
Widths are 2*c*sqrt(p). The update gives 1/p_f - 1/p_p = 1/R, the smoother gives the gain l_k,
and then w_k = l_k p_p(k+1)/p_f(k) and q_k = p_p(k+1) - w_k^2 p_f(k) = (s1+s2)^2 m dt."""
import numpy as np
T = {1: dict(p=[5.208,6.665,9.185,6.429,3.901,3.601,3.277,3.128,2.925,2.715], f=[3.172,3.429,3.667,3.396,2.792,2.676,2.535,2.464,2.361,2.246], s=[2.759,3.121,2.804,1.366,1.565,1.325,1.238,1.091,1.103,1.266], ss=2.0, R=1.0),
     2: dict(p=[4.781,4.188,3.781,3.491,3.261,3.101,2.886,2.819,2.780,3.032], f=[3.067,2.892,2.747,2.630,2.527,2.451,2.340,2.304,2.283,2.416], s=[1.847,1.595,1.416,1.292,1.240,1.218,1.355,1.467,1.617,1.713], ss=1.4, R=0.1)}
np.set_printoptions(precision=3, suppress=True, linewidth=150)
for k, t in T.items():
    print(f"data set {k}: printed R = {t['R']}")
    for c in (1.96, 2.0):
        pp, pf, ps = [(np.array(t[n])/(2*c))**2 for n in "pfs"]
        R = 1/(1/pf - 1/pp); print(f"  multiplier {c}: implied R = {R.mean():.4f} +- {R.std():.4f}  (range {R.min():.4f} to {R.max():.4f})")
    l = np.sqrt((pf[:-1]-ps[:-1])/(pp[1:]-ps[1:])); w = l*pp[1:]/pf[:-1]; q = pp[1:]-w**2*pf[:-1]
    print("  implied w_k   ", w); print("  implied m*dt  ", q/t['ss']**2)
