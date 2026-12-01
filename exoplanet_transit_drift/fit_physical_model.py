"""Physical transit model for WASP-167 b: a limb-darkened star and a circular orbit, with the
planet's path across the star (impact parameter b) free in each TESS sector.

Output: data/wasp167_model.json  (b per sector with bootstrap uncertainties, and its trend)

Usage:  python fit_physical_model.py      (takes a few minutes)
"""
import sys, json, numpy as np, pandas as pd
import measure_transits as mt
import check_pulsations as cp
from scipy.optimize import least_squares
NAME = "WASP-167 b"; row = cp.pl.loc[NAME]; PER = float(row.pl_orbper)

def flux_table(k, u1, u2, nz=400):
    """Relative flux vs centre separation z (in stellar radii) for a planet of radius k, quadratic limb darkening.
    Numerical integration of the star's brightness over the planet's disc."""
    z = np.linspace(0, 1 + k + 0.02, nz)
    r = (np.arange(24) + 0.5) / 24 * k; th = (np.arange(48) + 0.5) / 48 * 2 * np.pi
    R, TH = np.meshgrid(r, th, indexing="ij"); w = (R * (k / 24) * (2 * np.pi / 48)).ravel()
    X = (R * np.cos(TH)).ravel(); Y = (R * np.sin(TH)).ravel()
    d2 = (z[:, None] + X[None, :]) ** 2 + Y[None, :] ** 2
    mu = np.sqrt(np.clip(1 - d2, 0, None)); I = np.where(d2 < 1, 1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2, 0.0)
    total = np.pi * (1 - u1 / 3 - u2 / 6)
    return z, 1 - (I * w[None, :]).sum(axis=1) / total

def model(x, k, aR, b, tab):
    phi = 2 * np.pi * x / PER
    z = np.sqrt((aR * np.sin(phi)) ** 2 + (b * np.cos(phi)) ** 2)
    return np.interp(z, tab[0], tab[1], right=1.0)

def load():
    """Cleaned windows (10 strongest periodic signals removed, quadratic baseline), centred on measured mid-times."""
    tic = int(row.tic); dur = float(row.pl_trandur) / 24; t0 = mt.to_bjd_tdb(float(row.pl_tranmid), row.pl_tranmid_systemref)
    out = []
    for path in sorted(mt.FITS_DIR.glob(f"*-{tic:016d}-*s_lc.fits")):
        sector, t, y, e = mt.load_sector(path); off = mt.box_search(t, y, t0, PER, dur)[0]
        ns = np.arange(np.ceil((t.min() - t0 - off) / PER), np.floor((t.max() - t0 - off) / PER) + 1); cen = t0 + ns * PER + off
        oot = np.min(np.abs(t[:, None] - cen[None, :]), axis=1) > 0.65 * dur
        y = y - cp.prewhiten(t, y, oot, 10)[0]
        W = cp.cut(t, y, e, [(int(a), c) for a, c in zip(ns, cen)], dur, 2)
        sh = np.zeros(len(W))
        for _ in range(3):
            g, v = mt.build_template(W, sh, dur); sh = np.array([mt.fit_shift(w, g, v)[0] for w in W])
        for w, s in zip(W, sh): out.append(dict(sector=sector, year=2000 + (w["tc"] - 2451544.5) / 365.25, x=w["x"] - s, f=w["f"], s=w["s"]))
    return out

def fit(W, free_k=False, single_b=False, u=None, start=None):
    secs = sorted({w["sector"] for w in W}); ns = len(secs)
    X = [np.concatenate([w["x"] for w in W if w["sector"] == s]) for s in secs]
    F = [np.concatenate([w["f"] for w in W if w["sector"] == s]) for s in secs]
    S = [np.concatenate([w["s"] for w in W if w["sector"] == s]) for s in secs]
    def unpack(p):
        aR, u1, u2 = p[0], p[1], p[2]
        if u is not None: u1, u2 = u
        i = 3; ks = p[i:i + (ns if free_k else 1)]; i += len(ks); bs = p[i:i + (1 if single_b else ns)]
        return aR, u1, u2, (ks if free_k else np.repeat(ks, ns)), (np.repeat(bs, ns) if single_b else bs)
    def resid(p):
        aR, u1, u2, ks, bs = unpack(p); r = []; tab = None
        for j in range(ns):
            if tab is None or free_k: tab = flux_table(ks[j], u1, u2)
            r.append((F[j] - model(X[j], ks[j], aR, bs[j], tab)) / S[j])
        return np.concatenate(r)
    p0 = [4.13, 0.3, 0.2] + [0.0895] * (ns if free_k else 1) + [0.76] * (1 if single_b else ns) if start is None else start
    lo = [2.5, 0.0, -0.3] + [0.05] * (ns if free_k else 1) + [0.3] * (1 if single_b else ns); hi = [7, 1.0, 0.8] + [0.15] * (ns if free_k else 1) + [1.0] * (1 if single_b else ns)
    r = least_squares(resid, p0, bounds=(lo, hi), x_scale=[0.1, 0.1, 0.1] + [0.002] * (ns if free_k else 1) + [0.01] * (1 if single_b else ns))
    return r, unpack(r.x), secs, np.sum(r.fun ** 2), len(r.fun)

def slope(years, b, be=None):
    x = years - years.mean(); w = np.ones_like(b) if be is None else 1 / be ** 2
    A = np.vstack([np.ones_like(x), x]).T; cov = np.linalg.inv(A.T @ (A * w[:, None])); return (cov @ (A.T @ (w * b)))[1]

if __name__ == "__main__":
    W = load(); secs = sorted({w["sector"] for w in W}); years = np.array([np.mean([w["year"] for w in W if w["sector"] == s]) for s in secs])
    print(len(W), "transits; sectors", secs, np.round(years, 2))
    res = {}
    for label, kw in [("A: b free per sector, shared k, free limb darkening", {}),
                      ("B: single b (no change)", dict(single_b=True)),
                      ("C: b and k free per sector", dict(free_k=True)),
                      ("D: b free, limb darkening fixed (0.30, 0.25)", dict(u=(0.30, 0.25)))]:
        r, (aR, u1, u2, ks, bs), _, chi, n = fit(W, **kw)
        res[label] = (r.x, chi, n)
        print(f"\n{label}\n  chi2 {chi:.1f} for {n} points, {len(r.x)} params; aR {aR:.3f}  u {u1:.2f},{u2:.2f}  k {np.round(ks,4)}  b {np.round(bs,4)}")
        if len(set(np.round(bs, 6))) > 1: print("  db/dt (unweighted) %.4f per yr" % slope(years, np.array(bs)))
    chiA, chiB, n = res[list(res)[0]][1], res[list(res)[1]][1], res[list(res)[0]][2]
    print("\nDelta chi2 (single b -> per-sector b): %.1f for 4 extra parameters; scaled by reduced chi2 %.2f -> %.1f" % (chiB - chiA, chiA / n, (chiB - chiA) / (chiA / n)))
    # bootstrap over transits (within sector) for model A
    rng = np.random.default_rng(1); start = list(res[list(res)[0]][0]); B = []; SL = []
    by = {s: [w for w in W if w["sector"] == s] for s in secs}
    for it in range(120):
        Wb = [by[s][i] for s in secs for i in rng.integers(0, len(by[s]), len(by[s]))]
        r, (aR, u1, u2, ks, bs), _, _, _ = fit(Wb, start=start); B.append(bs); SL.append(slope(years, np.array(bs)))
    B = np.array(B); SL = np.array(SL)
    print("bootstrap b per sector: mean", np.round(B.mean(0), 4), "sd", np.round(B.std(0), 4))
    print("bootstrap db/dt: %.4f ± %.4f per yr (%.1f sigma); fraction of resamples with db/dt<0: %.3f" % (SL.mean(), SL.std(), abs(SL.mean()) / SL.std(), (SL < 0).mean()))
    json.dump(dict(sectors=[int(s) for s in secs], years=years.tolist(), b=B.mean(0).tolist(), b_err=B.std(0).tolist(), dbdt=float(SL.mean()), dbdt_err=float(SL.std()), params=[float(v) for v in start]), open(str(__import__("pathlib").Path(__file__).parent / "data" / "wasp167_model.json"), "w"))
