"""Score every published prediction against the measured TESS transit times,
and fit a fresh prediction for each planet from the TESS times alone.

Inputs:   data/transit_times.csv            (from measure_transits.py)
          data/published_ephemerides.csv    (from fetch_ephemerides.py)
Outputs:  data/prediction_tests.csv   one row per published prediction per TESS sector:
                                      how far off it was, and how far off it claimed it could be
          data/refit_ephemerides.csv  one row per planet: new reference time and period

Usage:  python score_predictions.py
"""
import pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
LEAP = [(2457754.5, 37), (2457204.5, 36), (2456109.5, 35), (2454832.5, 34), (2453736.5, 33), (0, 32)]


def clock_family(label):
    """Group the archive's time-system labels into: tdb, utc, or unspecified."""
    if not isinstance(label, str):
        return "unspecified"
    if "UTC" in label:
        return "utc"
    if any(k in label for k in ("TDB", "TT", "TBD", "TCB")):
        return "tdb"
    return "unspecified"                      # plain "BJD", "HJD", "JD": the paper did not say


def to_tdb(t, family):
    """UTC-based times lag TDB by 32.184 s plus the leap seconds in force on that date."""
    if family != "utc":
        return t
    return t + (32.184 + next(n for start, n in LEAP if t >= start)) / 86400


def weighted_fit(columns, y, sigma):
    A, w = np.vstack(columns).T, 1 / sigma ** 2
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    beta = cov @ (A.T @ (w * y))
    return beta, cov, (y - A @ beta) / sigma


def sector_mean(omc, err):
    """Weighted mean of the transits in one sector, after dropping obvious outliers."""
    spread = 1.4826 * np.median(np.abs(omc - np.median(omc)))
    keep = np.abs(omc - np.median(omc)) < max(5 * spread, 3)
    omc, err = omc[keep], err[keep]
    if len(omc) < 2:
        return None
    w = 1 / err ** 2
    mean = np.sum(w * omc) / np.sum(w)
    # use whichever is larger: the formal error or the scatter actually seen
    return mean, max(np.sqrt(1 / np.sum(w)), omc.std(ddof=1) / np.sqrt(len(omc))), len(omc)


def main():
    times = pd.read_csv(DATA / "transit_times.csv")
    times["err_min"] = times["t_mid_err_days"] * 1440
    times = times[(times["err_min"] < 5) & (times["reduced_chi2"] < 3)]          # quality cuts

    eph = pd.read_csv(DATA / "published_ephemerides.csv")
    eph["clock"] = eph["pl_tsystemref"].map(clock_family)
    eph["t0"] = [to_tdb(t, c) for t, c in zip(eph["pl_tranmid"], eph["clock"])]
    eph["t0_err"] = eph[["pl_tranmiderr1", "pl_tranmiderr2"]].abs().max(axis=1).fillna(0)
    eph["period_err"] = eph[["pl_orbpererr1", "pl_orbpererr2"]].abs().max(axis=1)
    eph["pub_jd"] = pd.to_datetime(eph["pl_pubdate"], errors="coerce").map(
        lambda d: d.to_julian_date() if pd.notna(d) else np.nan)

    tests, refits = [], []
    for name, g in times.groupby("pl_name"):
        t, s = g["t_mid_bjd_tdb"].to_numpy(), g["t_mid_err_days"].to_numpy()
        sectors = g["sector"].to_numpy()
        published = eph[eph["pl_name"] == name]

        # ---- 1. score each published prediction, sector by sector ----
        for _, e in published.iterrows():
            n = np.round((t - e["t0"]) / e["pl_orbper"])
            omc = (t - (e["t0"] + n * e["pl_orbper"])) * 1440                    # observed minus predicted, minutes
            for sec in np.unique(sectors):
                m = sectors == sec
                result = sector_mean(omc[m], s[m] * 1440)
                if result is None:
                    continue
                orbits = np.median(n[m])
                tests.append({
                    "pl_name": name, "reference": e["reference"], "pl_pubdate": e["pl_pubdate"],
                    "default_flag": e["default_flag"], "clock": e["clock"], "sector": sec,
                    "sector_jd": round(t[m].mean(), 3), "n_transits": result[2],
                    "error_min": round(result[0], 3), "error_unc_min": round(result[1], 3),
                    "claimed_unc_min": round(1440 * np.hypot(e["t0_err"], orbits * e["period_err"]), 3),
                    "years_since_published": round((t[m].mean() - e["pub_jd"]) / 365.25, 2),
                    "orbits_since_reference": int(orbits)})

        # ---- 2. fit a new straight-line prediction from the TESS times alone ----
        period0 = published.sort_values("period_err").iloc[0]["pl_orbper"]       # most precise published period
        n = np.round((t - t[0]) / period0)
        if len(t) < 3 or len(np.unique(n)) < 2:
            continue
        usable = True
        for _ in range(3):                                                       # fit, drop outliers, refit
            x = n - np.round(np.average(n, weights=1 / s ** 2))                  # count orbits from the middle of the data
            beta, cov, resid = weighted_fit([np.ones_like(x), x], t, s)
            spread = max(1.4826 * np.median(np.abs(resid - np.median(resid))), 1)
            keep = np.abs(resid - np.median(resid)) < 5 * spread
            if keep.all():
                break
            t, s, n = t[keep], s[keep], n[keep]
            if len(t) < 3 or len(np.unique(n)) < 2:
                usable = False
                break
        if not usable:
            continue
        x = n - np.round(np.average(n, weights=1 / s ** 2))
        beta, cov, resid = weighted_fit([np.ones_like(x), x], t, s)
        chi2 = np.sum(resid ** 2) / max(len(t) - 2, 1)
        scale = max(chi2, 1)                                                     # widen errors if the fit is poor
        row = {"pl_name": name, "n_transits": len(t), "n_sectors": g["sector"].nunique(),
               "span_years": round((t.max() - t.min()) / 365.25, 2),
               "t0_bjd_tdb": round(beta[0], 6), "t0_err_days": round(np.sqrt(cov[0, 0] * scale), 6),
               "period_days": round(beta[1], 8), "period_err_days": float(f"{np.sqrt(cov[1, 1] * scale):.3g}"),
               "reduced_chi2": round(chi2, 2), "last_tess_jd": round(t.max(), 2),
               "period_change_ms_per_yr": np.nan, "period_change_err": np.nan}
        if row["n_sectors"] >= 3 and row["span_years"] > 3:                      # is a curved line a better fit?
            b2, c2, r2 = weighted_fit([np.ones_like(x), x, 0.5 * x ** 2], t, s)
            s2 = max(np.sum(r2 ** 2) / max(len(t) - 3, 1), 1)
            to_ms_per_yr = 365.25 * 86400 * 1000 / period0
            row["period_change_ms_per_yr"] = round(b2[2] * to_ms_per_yr, 2)
            row["period_change_err"] = round(np.sqrt(c2[2, 2] * s2) * to_ms_per_yr, 2)
        refits.append(row)

    tests, refits = pd.DataFrame(tests), pd.DataFrame(refits)
    tests.to_csv(DATA / "prediction_tests.csv", index=False)
    refits.to_csv(DATA / "refit_ephemerides.csv", index=False)
    print(f"{len(tests)} tests of {tests.groupby(['pl_name', 'reference', 'pl_pubdate']).ngroups} published "
          f"predictions for {tests['pl_name'].nunique()} planets; {len(refits)} new fits")


if __name__ == "__main__":
    main()
