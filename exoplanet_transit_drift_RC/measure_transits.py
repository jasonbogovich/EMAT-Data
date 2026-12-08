"""Measure the mid-time of every transit in the downloaded TESS light curves.

Output: data/transit_times.csv   (one row per observed transit)

Method, for each planet:
  1. Load every sector's light curve and keep the good measurements.
  2. Find where the transits really are in each sector with a box search (the published
     prediction can be hours off, so we do not assume it is right).
  3. Cut out a window around each transit and build the planet's own average transit
     shape (a "template") by stacking all of its transits and making the stack symmetric.
  4. Slide the template over each individual transit to find the time shift that fits
     best.  That gives the transit's mid-time and its uncertainty.
  5. Repeat 3-4 once with the improved times.

Usage:  python measure_transits.py                 (all planets, in parallel)
        python measure_transits.py "WASP-12 b"     (named planets only)
"""
import sys, pathlib, warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

HERE = pathlib.Path(__file__).parent
FITS_DIR = HERE / "data" / "_fits"
OUT = HERE / "data" / "transit_times.csv"
BTJD0 = 2457000.0
MIN = 1 / 1440.0                 # one minute, in days
BIN = 2 * MIN                    # TESS cadence


def to_bjd_tdb(t, system):
    """Approximate conversion of a published transit time to BJD_TDB.

    UTC-based times lag TDB by 32.184 s plus the leap seconds in force at that date.
    The few-second difference between heliocentric (HJD) and barycentric (BJD) is ignored.
    """
    if isinstance(system, str) and "UTC" in system:
        leap_table = [(2457754.5, 37), (2457204.5, 36), (2456109.5, 35), (2454832.5, 34), (2453736.5, 33), (0, 32)]
        leap = next(n for start, n in leap_table if t >= start)
        return t + (32.184 + leap) / 86400.0
    return t


def load_sector(path):
    with fits.open(path) as f:
        d = f[1].data
        t, y, e, q = (np.asarray(d[k], dtype="float64") for k in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "QUALITY"))
        sector = int(f[0].header["SECTOR"])
    ok = (q == 0) & np.isfinite(t) & np.isfinite(y) & np.isfinite(e)
    t, y, e = t[ok], y[ok], e[ok]
    if len(t) < 500:
        return None
    med = np.median(y)
    return sector, t + BTJD0, y / med, e / med


def box_search(t, y, t0, period, dur):
    """Phase offset (days) of the deepest box-shaped dip when the sector is folded on the period."""
    nbins = int(round(period / BIN))
    phase = ((t - t0) / period + 0.5) % 1.0                       # 0.5 = exactly on the prediction
    idx = np.minimum((phase * nbins).astype(int), nbins - 1)
    total = np.bincount(idx, weights=y - 1.0, minlength=nbins)
    count = np.bincount(idx, minlength=nbins).astype(float)
    width = max(3, int(round(dur / BIN)))
    kernel = np.ones(width)
    wrap = lambda a: np.convolve(np.concatenate([a, a[:width - 1]]), kernel, mode="valid")
    s, c = wrap(total), wrap(count)
    mean = np.where(c >= 0.5 * width, s / np.maximum(c, 1), np.nan)   # need at least half the box observed
    if np.all(np.isnan(mean)):
        return None
    k = int(np.nanargmin(mean))
    depth = -mean[k]
    noise = 1.4826 * np.nanmedian(np.abs(mean - np.nanmedian(mean)))
    centre_phase = (k + width / 2.0) / nbins
    offset = (centre_phase - 0.5) * period
    return offset, depth, depth / noise if noise > 0 else np.inf


def cut_windows(t, y, e, centres, dur):
    """Return one dict per transit with the data near it, after dividing out a straight-line baseline."""
    half = max(1.5 * dur, dur / 2 + 1.5 / 24)                     # in-transit plus at least 1.5 h each side
    out = []
    for n, tc in centres:
        m = np.abs(t - tc) < half
        if m.sum() < 30:
            continue
        x, f, s = t[m] - tc, y[m], e[m]
        oot = np.abs(x) > 0.6 * dur
        if (oot & (x < 0)).sum() < 8 or (oot & (x > 0)).sum() < 8:
            continue                                               # need baseline on both sides
        coverage = (np.abs(x) < 0.5 * dur).sum() / (dur / BIN)
        if coverage < 0.6:
            continue
        slope, level = np.polyfit(x[oot], f[oot], 1)
        base = level + slope * x
        out.append({"n": n, "tc": tc, "x": x, "f": f / base, "s": s / base, "coverage": min(coverage, 1.0)})
    return out


def build_template(windows, shifts, dur):
    """Stack all transits (aligned by their current best times), make symmetric, and smooth."""
    x = np.concatenate([w["x"] - d for w, d in zip(windows, shifts)])
    f = np.concatenate([w["f"] for w in windows])
    half = max(1.5 * dur, dur / 2 + 1.5 / 24)
    x, f = np.concatenate([x, -x]), np.concatenate([f, f])        # a transit is symmetric about its middle
    edges = np.arange(-half, half + BIN, BIN)
    idx = np.digitize(x, edges) - 1
    grid, value = [], []
    for k in range(len(edges) - 1):
        sel = f[idx == k]
        if len(sel) >= 3:
            grid.append(0.5 * (edges[k] + edges[k + 1])); value.append(np.median(sel))
    grid, value = np.array(grid), np.array(value)
    if len(grid) > 15:
        value = savgol_filter(value, 7, 2)
    value[np.abs(grid) > 0.75 * dur] = 1.0                         # flat outside the transit
    return grid, value


def fit_shift(w, grid, value):
    """Best time shift (days) of the template for one transit, with its 1-sigma uncertainty."""
    x, f, s = w["x"], w["f"], w["s"]
    model = lambda xx, dt, a, b: (a + b * xx) * np.interp(xx - dt, grid, value, left=1.0, right=1.0)
    trial = np.arange(-60, 61, 1.0) * MIN                          # coarse scan first, to avoid a wrong local minimum
    chi = [np.sum(((f - np.interp(x - d, grid, value, left=1.0, right=1.0)) / s) ** 2) for d in trial]
    start = trial[int(np.argmin(chi))]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, cov = curve_fit(model, x, f, p0=[start, 1.0, 0.0], sigma=s, absolute_sigma=False)
    except Exception:
        return None
    resid = (f - model(x, *p)) / s
    return p[0], float(np.sqrt(cov[0, 0])), float(np.sum(resid ** 2) / max(len(x) - 3, 1))


def measure_planet(row):
    name, tic, period = row["pl_name"], int(row["tic"]), float(row["pl_orbper"])
    dur = float(row["pl_trandur"]) / 24 if np.isfinite(row["pl_trandur"]) else 3.0 / 24
    t0 = to_bjd_tdb(float(row["pl_tranmid"]), row["pl_tranmid_systemref"])
    windows, meta = [], []
    for path in sorted(FITS_DIR.glob(f"*-{tic:016d}-*s_lc.fits")):
        loaded = load_sector(path)
        if loaded is None:
            continue
        sector, t, y, e = loaded
        found = box_search(t, y, t0, period, dur)
        if found is None or found[2] < 6:                          # dip must stand well clear of the noise
            continue
        offset, depth, snr = found
        n_lo, n_hi = np.ceil((t.min() - t0 - offset) / period), np.floor((t.max() - t0 - offset) / period)
        centres = [(int(n), t0 + n * period + offset) for n in np.arange(n_lo, n_hi + 1)]
        for w in cut_windows(t, y, e, centres, dur):
            windows.append(w); meta.append((sector, snr))
    if len(windows) < 2:
        return []
    shifts = np.zeros(len(windows))
    for _ in range(3):                                             # template -> times -> better template
        grid, value = build_template(windows, shifts, dur)
        if len(grid) < 10 or value.min() > 0.999:
            return []
        fits_ = [fit_shift(w, grid, value) for w in windows]
        shifts = np.array([f[0] if f else 0.0 for f in fits_])
    rows = []
    for w, (sector, snr), f in zip(windows, meta, fits_):
        if f is None or not np.isfinite(f[1]) or f[1] <= 0:
            continue
        rows.append({"pl_name": name, "tic": tic, "sector": sector, "epoch": w["n"],
                     "t_mid_bjd_tdb": round(w["tc"] + f[0], 6), "t_mid_err_days": round(f[1], 6),
                     "predicted_bjd_tdb": round(t0 + w["n"] * period, 6),
                     "coverage": round(w["coverage"], 2), "n_points": len(w["x"]),
                     "reduced_chi2": round(f[2], 2), "sector_snr": round(snr, 1),
                     "template_depth_pct": round(100 * (1 - value.min()), 3)})
    return rows


def main(names):
    planets = pd.read_csv(HERE / "data" / "planets.csv")
    if names:
        planets = planets[planets["pl_name"].isin(names)]
    rows = [r for _, r in planets.iterrows()]
    with Pool(6) as pool:
        results = pool.map(measure_planet, rows, chunksize=4)
    table = pd.DataFrame([r for rs in results for r in rs])
    out = OUT if not names else HERE / "data" / "_transit_times_test.csv"
    table.to_csv(out, index=False)
    print(f"{len(table)} transits measured for {table['pl_name'].nunique() if len(table) else 0} of {len(planets)} planets -> {out.name}")


if __name__ == "__main__":
    main(sys.argv[1:])
