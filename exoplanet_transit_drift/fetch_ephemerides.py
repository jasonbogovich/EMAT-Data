"""Download every published ephemeris (reference transit time + period from ONE paper)
for the planets in data/planets.csv.

Output: data/published_ephemerides.csv   (one row per planet per paper)

The composite table used by fetch_planets.py may take the period and the transit time
from different papers.  The archive's "ps" table keeps each paper's values together,
so each row here is a matched pair that someone actually published as a prediction.

Usage:  python fetch_ephemerides.py
"""
import io, re, html, pathlib, urllib.parse, urllib.request
import pandas as pd

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
HERE = pathlib.Path(__file__).parent
COLUMNS = ("pl_name, default_flag, pl_refname, pl_pubdate, disc_year, "
           "pl_tranmid, pl_tranmiderr1, pl_tranmiderr2, pl_tsystemref, "
           "pl_orbper, pl_orbpererr1, pl_orbpererr2")


def main():
    names = set(pd.read_csv(HERE / "data" / "planets.csv")["pl_name"])
    query = (f"select {COLUMNS} from ps where tran_flag = 1 and pl_tranmid is not null "
             "and pl_orbper is not null and pl_orbpererr1 is not null")
    url = TAP + "?" + urllib.parse.urlencode({"query": query, "format": "csv"})
    with urllib.request.urlopen(url, timeout=300) as r:
        eph = pd.read_csv(io.BytesIO(r.read()))
    eph = eph[eph["pl_name"].isin(names)].copy()
    eph["reference"] = eph["pl_refname"].map(lambda s: html.unescape(re.sub(r"<[^>]+>", "", s)).strip())
    eph = eph.drop(columns="pl_refname").sort_values(["pl_name", "pl_pubdate"])
    eph.to_csv(HERE / "data" / "published_ephemerides.csv", index=False)
    print(f"{len(eph)} published ephemerides for {eph['pl_name'].nunique()} planets")


if __name__ == "__main__":
    main()
