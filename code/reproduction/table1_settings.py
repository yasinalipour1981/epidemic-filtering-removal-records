"""Which settings can produce Table 1 of the reference paper?  The printed widths have three decimals.
We draw the lost digits at random, invert the filter and smoother recursions, and read off S, I, and m."""
import numpy as np
rng = np.random.default_rng(0)
T = {1: dict(p=[5.208,6.665,9.185,6.429,3.901,3.601,3.277,3.128,2.925,2.715], f=[3.172,3.429,3.667,3.396,2.792,2.676,2.535,2.464,2.361,2.246], s=[2.759,3.121,2.804,1.366,1.565,1.325,1.238,1.091,1.103,1.266], a=.34, b=.9, g=.02, s1=1., s2=1.),
     2: dict(p=[4.781,4.188,3.781,3.491,3.261,3.101,2.886,2.819,2.780,3.032], f=[3.067,2.892,2.747,2.630,2.527,2.451,2.340,2.304,2.283,2.416], s=[1.847,1.595,1.416,1.292,1.240,1.218,1.355,1.467,1.617,1.713], a=1.04, b=1.2, g=2., s1=.4, s2=1.)}
np.set_printoptions(precision=2, suppress=True, linewidth=170)
M = 20000
for k, t in T.items():
    pp, pf, ps = [((np.array(t[n]) + rng.uniform(-5e-4, 5e-4, (M, 10)))/4)**2 for n in "pfs"]
    w = pp[:,1:]/pf[:,:-1]*np.sqrt((pf[:,:-1]-ps[:,:-1])/(pp[:,1:]-ps[:,1:])); q = pp[:,1:]-w**2*pf[:,:-1]
    print(f"--- data set {k}")
    for dt in (.01, .02, .04, .1):
        S = ((w-1)/dt + t['a'] + t['g'])/t['b']; I = -np.diff(S, axis=1)/(t['b']*S[:,:-1]*dt)
        qs = lambda x: np.nanpercentile(x, [5, 50, 95], axis=0)
        print(f"dt={dt}: S median", np.nanmedian(S, 0), " first S 5-95%:", qs(S)[[0,2],0])
        if dt == .02:
            print("   I from the fall of S, 5%, 50%, 95%:\n", qs(I))
            print("   m if q=(s1+s2)^2 m dt      ", np.nanmedian(q, 0)/((t['s1']+t['s2'])**2*dt))
            print("   m if q=(s1+s2)^2 m^2 dt    ", np.sqrt(np.maximum(np.nanmedian(q, 0), 0)/((t['s1']+t['s2'])**2*dt)))
            print("   m if q=(s1^2+s2^2) m^2 dt  ", np.sqrt(np.maximum(np.nanmedian(q, 0), 0)/((t['s1']**2+t['s2']**2)*dt)))
