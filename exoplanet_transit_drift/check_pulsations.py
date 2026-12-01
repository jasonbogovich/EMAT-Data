"""Robustness check for the transit-duration trends: does the trend survive removing the star's
periodic brightness signals (pulsations, spots, the planet's own phase curve) and changing the baseline?

Prints the duration trend for WASP-167 b under six treatments, and for three comparison planets.

Usage:  python check_pulsations.py
"""
import sys, numpy as np, pandas as pd
import measure_transits as mt, measure_durations as md
from score_durations import weighted_line, weighted_mean
from astropy.timeseries import LombScargle
D = str(__import__("pathlib").Path(__file__).parent / "data") + "/"
pl = pd.read_csv(D + "planets.csv").set_index("pl_name"); times = pd.read_csv(D + "transit_times.csv")

def sinus_matrix(t, freqs):
    cols = [np.ones_like(t)]
    for f in freqs: cols += [np.sin(2*np.pi*f*t), np.cos(2*np.pi*f*t)]
    return np.vstack(cols).T

def prewhiten(t, y, oot, nmax, fmax=12.0, snr_min=4.0, verbose=False):
    """Iteratively find and fit sinusoids on out-of-transit data; return model at all times and the list found."""
    tt = t - t.mean(); freqs = []; found = []
    grid = np.arange(0.06, fmax, 0.002)
    for k in range(nmax):
        A = sinus_matrix(tt[oot], freqs); coef = np.linalg.lstsq(A, y[oot], rcond=None)[0]; r = y[oot] - A @ coef
        p = LombScargle(tt[oot], r).power(grid, normalization="psd"); amp = np.sqrt(4*p/oot.sum())
        i = int(np.argmax(amp)); noise = np.median(amp)
        if amp[i] / noise < snr_min: break
        freqs.append(grid[i]); found.append((round(grid[i], 3), round(1e6*amp[i]), round(amp[i]/noise, 1)))
    A = sinus_matrix(tt[oot], freqs); coef = np.linalg.lstsq(A, y[oot], rcond=None)[0]
    model = sinus_matrix(tt, freqs) @ coef
    return model - coef[0], found

def cut(t, y, e, centres, dur, deg):
    half = max(1.5*dur, dur/2 + 1.5/24); out = []
    for n, tc in centres:
        m = np.abs(t - tc) < half
        if m.sum() < 30: continue
        x, f, s = t[m]-tc, y[m], e[m]; oot = np.abs(x) > 0.6*dur
        if (oot & (x < 0)).sum() < 8 or (oot & (x > 0)).sum() < 8: continue
        cov = (np.abs(x) < 0.5*dur).sum() / (dur/mt.BIN)
        if cov < 0.9: continue
        base = np.polyval(np.polyfit(x[oot], f[oot], deg), x)
        out.append({"n": n, "tc": tc, "x": x, "f": f/base, "s": s/base, "coverage": min(cov, 1.0)})
    return out

def run(name, nsin=0, deg=1, only=None, verbose=False):
    row = pl.loc[name]; tic = int(row.tic); P = float(row.pl_orbper); dur = float(row.pl_trandur)/24
    t0 = mt.to_bjd_tdb(float(row.pl_tranmid), row.pl_tranmid_systemref)
    W, meta = [], []
    for path in sorted(mt.FITS_DIR.glob(f"*-{tic:016d}-*s_lc.fits")):
        sector, t, y, e = mt.load_sector(path)
        found = mt.box_search(t, y, t0, P, dur)
        if found is None or found[2] < 6: continue
        off = found[0]
        ns = np.arange(np.ceil((t.min()-t0-off)/P), np.floor((t.max()-t0-off)/P)+1); cen = t0 + ns*P + off
        if nsin or only:
            oot = np.min(np.abs(t[:, None] - cen[None, :]), axis=1) > 0.65*dur
            if only:      # remove only the listed fixed frequencies
                tt = t - t.mean(); A = sinus_matrix(tt[oot], only); c = np.linalg.lstsq(A, y[oot], rcond=None)[0]; model = sinus_matrix(tt, only) @ c - c[0]; fnd = [("fixed", [round(1e6*np.hypot(c[1+2*i], c[2+2*i])) for i in range(len(only))])]
            else: model, fnd = prewhiten(t, y, oot, nsin)
            if verbose: print("  sector", sector, fnd)
            y = y - model
        for w in cut(t, y, e, [(int(k), c) for k, c in zip(ns, cen)], dur, deg): W.append(w); meta.append(sector)
    sh = np.zeros(len(W))
    for _ in range(3):
        grid, value = mt.build_template(W, sh, dur); fits = [mt.fit_shift(w, grid, value) for w in W]; sh = np.array([f[0] if f else 0.0 for f in fits])
    rows = []
    for w, sec, s0 in zip(W, meta, sh):
        r = md.fit_stretch(w, grid, value, s0)
        if r is None or not np.isfinite(r[2]) or r[2] <= 0 or r[2] > 0.08 or r[5] > 3 or not 0.7 < r[1] < 1.3: continue
        rows.append((sec, w["tc"], r[1], r[2]))
    d = pd.DataFrame(rows, columns=["sector", "t", "k", "e"]); S = []
    for sec, h in d.groupby("sector"):
        sp = 1.4826*np.median(np.abs(h.k-h.k.median())); h = h[np.abs(h.k-h.k.median()) < max(5*sp, 0.03)]
        if len(h) < 3: continue
        m, er = weighted_mean(h.k.to_numpy(), h.e.to_numpy()); S.append((sec, 2000+(h.t.mean()-2451544.5)/365.25, m, er, len(h), h.k.std()))
    S = pd.DataFrame(S, columns=["sector", "year", "k", "err", "n", "sd"])
    sl, se, chi = weighted_line((S.year-S.year.mean()).to_numpy(), S.k.to_numpy(), S.err.to_numpy())
    return 100*sl, 100*se, chi, S

if __name__ == "__main__":
    forb = 1/float(pl.loc["WASP-167 b"].pl_orbper)
    print("WASP-167 b orbital frequency %.4f per day; twice = %.4f" % (forb, 2*forb))
    for label, kw in [("original (linear baseline)", {}), ("quadratic baseline", dict(deg=2)),
                      ("remove only f_orb and 2 f_orb", dict(only=[forb, 2*forb])),
                      ("remove up to 5 strongest signals", dict(nsin=5, verbose=True)),
                      ("remove up to 10 strongest signals", dict(nsin=10)),
                      ("remove up to 10 + quadratic baseline", dict(nsin=10, deg=2))]:
        sl, se, chi, S = run("WASP-167 b", **kw)
        print(f"{label:40s} {sl:+.3f} ± {se:.3f} %/yr  ({sl/se:.1f} sigma)  chi2 {chi:.2f}   per-sector %: " + " ".join(f"{100*(k-1):+.2f}" for k in S.k) + "  scatter " + " ".join(f"{100*s:.1f}" for s in S.sd))
    for name in ["KELT-20 b", "KELT-9 b", "TOI-1518 b"]:
        for label, kw in [("original", {}), ("remove up to 10 + quadratic", dict(nsin=10, deg=2))]:
            sl, se, chi, S = run(name, **kw); print(f"{name:11s} {label:30s} {sl:+.3f} ± {se:.3f} %/yr ({sl/se:.1f} sigma)")
