"""Measure the DURATION of every transit: fit the planet's template with a time shift and a stretch factor.

Output: data/transit_durations.csv  (stretch = this transit's duration divided by the planet's average)

Usage:  python measure_durations.py
"""
import sys, warnings, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import curve_fit
import measure_transits as mt
P = str(__import__("pathlib").Path(__file__).parent / "data") + "/"

def fit_stretch(w, grid, value, dt0):
    x, f, s = w["x"], w["f"], w["s"]
    def model(xx, dt, k, a, b, d):                       # k = duration stretch, d = depth scale
        return (a + b * xx) * (1 + d * (np.interp((xx - dt) / k, grid, value, left=1.0, right=1.0) - 1))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, cov = curve_fit(model, x, f, p0=[dt0, 1.0, 1.0, 0.0, 1.0], sigma=s, absolute_sigma=False, maxfev=4000)
    except Exception:
        return None
    r = (f - model(x, *p)) / s
    return p[0], p[1], np.sqrt(cov[1, 1]), p[4], np.sqrt(cov[4, 4]), np.sum(r ** 2) / max(len(x) - 5, 1)

def planet(row):
    name, tic, period = row["pl_name"], int(row["tic"]), float(row["pl_orbper"])
    dur = float(row["pl_trandur"]) / 24 if np.isfinite(row["pl_trandur"]) else 3.0 / 24
    t0 = mt.to_bjd_tdb(float(row["pl_tranmid"]), row["pl_tranmid_systemref"])
    W, meta = [], []
    for path in sorted(mt.FITS_DIR.glob(f"*-{tic:016d}-*s_lc.fits")):
        L = mt.load_sector(path)
        if L is None: continue
        sector, t, y, e = L
        found = mt.box_search(t, y, t0, period, dur)
        if found is None or found[2] < 6: continue
        off = found[0]
        n = np.arange(np.ceil((t.min() - t0 - off) / period), np.floor((t.max() - t0 - off) / period) + 1)
        for w in mt.cut_windows(t, y, e, [(int(k), t0 + k * period + off) for k in n], dur):
            if w["coverage"] >= 0.9: W.append(w); meta.append(sector)
    if len(W) < 6: return []
    sh = np.zeros(len(W))
    for _ in range(3):
        grid, value = mt.build_template(W, sh, dur)
        if len(grid) < 10 or value.min() > 0.999: return []
        fits = [mt.fit_shift(w, grid, value) for w in W]
        sh = np.array([f[0] if f else 0.0 for f in fits])
    # effective template duration (width at half depth), hours
    half = 1 - (1 - value.min()) / 2; inside = grid[value < half]; width_h = (inside.max() - inside.min()) * 24 if len(inside) else np.nan
    out = []
    for w, sec, s0 in zip(W, meta, sh):
        r = fit_stretch(w, grid, value, s0)
        if r is None or not np.isfinite(r[2]) or r[2] <= 0 or r[2] > 0.2: continue
        out.append(dict(pl_name=name, sector=sec, t=w["tc"] + r[0], stretch=r[1], stretch_err=r[2], depth_scale=r[3], depth_err=r[4], chi2=r[5], width_h=width_h))
    return out

if __name__ == "__main__":
    pl = pd.read_csv(P + "planets.csv")
    with Pool(6) as pool: res = pool.map(planet, [r for _, r in pl.iterrows()], chunksize=4)
    D = pd.DataFrame([r for rs in res for r in rs]); D.to_csv(P + "transit_durations.csv", index=False)
    print(len(D), "transits", D.pl_name.nunique(), "planets; median stretch err %.3f" % D.stretch_err.median(), "= %.1f min on median width %.2f h" % (D.stretch_err.median() * D.width_h.median() * 60, D.width_h.median()))
