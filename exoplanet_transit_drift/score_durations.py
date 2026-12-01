"""Test each planet for a change in transit duration over the years.

Input:    data/transit_durations.csv   (from measure_durations.py)
Outputs:  data/duration_by_sector.csv  one row per planet per TESS sector: average duration relative to the planet's mean
          data/duration_trends.csv     one row per planet: the trend in duration and how significant it is

A planet is tested only if it has at least 3 sectors (with 3 or more good transits each) spanning 2 years or more.

Usage:  python score_durations.py
"""
import pathlib
import numpy as np
import pandas as pd

DATA = pathlib.Path(__file__).parent / "data"


def weighted_mean(values, errors):
    """Weighted mean; its uncertainty is the larger of the formal error and the scatter actually seen."""
    w = 1 / errors ** 2
    return np.sum(w * values) / np.sum(w), max(np.sqrt(1 / np.sum(w)), values.std(ddof=1) / np.sqrt(len(values)))


def weighted_line(x, y, errors):
    """Straight-line fit; returns slope, its uncertainty (widened if the fit is poor) and reduced chi-square."""
    A, w = np.vstack([np.ones_like(x), x]).T, 1 / errors ** 2
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    beta = cov @ (A.T @ (w * y))
    chi2 = np.sum(((y - A @ beta) / errors) ** 2) / max(len(y) - 2, 1)
    return beta[1], np.sqrt(cov[1, 1] * max(chi2, 1)), chi2


def main():
    d = pd.read_csv(DATA / "transit_durations.csv")
    d = d[(d["chi2"] < 3) & (d["stretch_err"] < 0.08) & d["stretch"].between(0.7, 1.3)]       # quality cuts

    sector_rows, trend_rows = [], []
    for name, g in d.groupby("pl_name"):
        sectors = []
        for sector, h in g.groupby("sector"):
            spread = 1.4826 * np.median(np.abs(h["stretch"] - h["stretch"].median()))
            h = h[np.abs(h["stretch"] - h["stretch"].median()) < max(5 * spread, 0.03)]       # drop outliers
            if len(h) < 3:
                continue
            k, k_err = weighted_mean(h["stretch"].to_numpy(), h["stretch_err"].to_numpy())
            depth, depth_err = weighted_mean(h["depth_scale"].to_numpy(), h["depth_err"].to_numpy())
            sectors.append({"pl_name": name, "sector": sector, "jd": h["t"].mean(), "n_transits": len(h),
                            "duration_ratio": k, "duration_ratio_err": k_err,
                            "depth_ratio": depth, "depth_ratio_err": depth_err})
        s = pd.DataFrame(sectors)
        if len(s) < 3 or s["jd"].max() - s["jd"].min() < 2 * 365:
            continue
        s["year"] = 2000 + (s["jd"] - 2451544.5) / 365.25
        width_min = g["width_h"].iloc[0] * 60                                                 # the planet's average transit length
        s["duration_change_min"] = (s["duration_ratio"] - s["duration_ratio"].mean()) * width_min
        s["duration_change_err_min"] = s["duration_ratio_err"] * width_min
        x = (s["year"] - s["year"].mean()).to_numpy()
        slope, slope_err, chi2 = weighted_line(x, s["duration_ratio"].to_numpy(), s["duration_ratio_err"].to_numpy())
        d_slope, d_err, _ = weighted_line(x, s["depth_ratio"].to_numpy(), s["depth_ratio_err"].to_numpy())
        trend_rows.append({"pl_name": name, "n_sectors": len(s), "span_years": round(s["year"].max() - s["year"].min(), 2),
                           "transit_length_hours": round(width_min / 60, 2),
                           "duration_trend_min_per_yr": round(slope * width_min, 3),
                           "duration_trend_err": round(slope_err * width_min, 3),
                           "sigmas": round(slope / slope_err, 2), "reduced_chi2": round(chi2, 2),
                           "depth_trend_pct_per_yr": round(100 * d_slope, 3), "depth_sigmas": round(d_slope / d_err, 2)})
        sector_rows.append(s)

    by_sector = pd.concat(sector_rows, ignore_index=True).round(5)
    trends = pd.DataFrame(trend_rows).sort_values("sigmas", key=abs, ascending=False)
    by_sector.to_csv(DATA / "duration_by_sector.csv", index=False)
    trends.to_csv(DATA / "duration_trends.csv", index=False)
    print(f"{len(trends)} planets tested; {(trends['sigmas'].abs() > 5).sum()} show a duration change above 5 sigma")
    print(trends.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
