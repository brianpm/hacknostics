"""First-pass, rule-based triage of examples/catalog.csv (fills tier / priority / status / notes).

Tiers:  A = spatial, UXarray-capable (UXarray -> xarray -> numpy)
        B = spatial, regular lat/lon only (xarray -> numpy)
        C = tabular / 1-D (pandas, polars, numpy)
        P = plotting technique only (matplotlib; no multi-library tiers)
        skip = NCL-specific or out of scope
Priority = wave: 1 existing legacy example, 2 core, 3 long tail ('' for skip).
Only rows with an empty `tier` are touched, so hand edits survive a re-run.
Usage: python util/triage_ncl_catalog.py [examples/catalog.csv]
"""
import csv
import re
import sys
from pathlib import Path

# (tier, wave, regex on lower-cased subcategory name); first match wins within a subcategory.
RULES = [
    ("skip", "", r"system interactions|font heights|function codes|viewport|resizing|draw order|vapor|"
                 r"three-dimensional|isosurfaces|weather symbols|logos|publication layout|convert ukmo|"
                 r"grads|equations|animations|^text \(|hue/saturation|rgba"),
    ("A", 2, r"mpas|icon model|geodesic|triangular meshes|homme|native grid|arpege|adaptive grids|"
             r"tripole|ease grids|isccp|cosmo|regridding|grid filling"),
    ("A", 2, r"weighted averages|zonal average|masking|subsetting|climatology|deviations from|"
             r"topographic|local minima|vertical interpolation|transects"),
    ("C", 2, r"xy plots|bar charts|boxplots|histograms|scatter|reading csv|writing csv|ascii|binary|"
             r"station data|ibtracs|pie charts|wind rose|taylor|skew-t|t-s diagrams|meteogram|"
             r"indices|probability distribution|correlations|regression|classification|tables|"
             r"trajectories|spectral analysis|fourier|wavelets|filters|interpolators|standardized "
             r"precipitation|paleo|two point|time coordinates|time labels|principal oscillation|"
             r"madden|wheeler"),
    ("P", 3, r"label bars|legends|tick marks|titles|axes|annotations|polygons|color maps|color fill|"
             r"contour (effects|labels|levels|raster)|vector effects|overlay|panel|wind barbs|"
             r"map only|map outlines|coastlines|lat/lon grid|map tickmarks|map projections|"
             r"unique visualizations|setting contour levels|phased|contours overlaid"),
]
CORE_P = r"panel|overlay|map only|contour|vector|streamline"  # plot techniques worth wave 2
DEFAULT_SPATIAL = r"model|cru|era|ncep|narr|goes|gpcp|noaa|data|vectors|streamlines|height|latitude|" \
                  r"longitude|time vs|hovm|cylindrical|projection|satellite|polar|contours|eofs|" \
                  r"divergent|vorticity|omega|isentropic|equivalent|ssmi|calipso|cloudsat|roms|" \
                  r"nlom|ncom|navo|godas|coads|daymet|arm|pips|nic|tigge|toulouse|coamps|nogaps|" \
                  r"lsm|cism|rcm|climate|regional"
RANK = {"A": 0, "C": 1, "B": 2, "P": 3, "skip": 4}


def classify(sub):
    s = sub.lower()
    for tier, wave, rx in RULES:
        if re.search(rx, s):
            if tier == "P" and re.search(CORE_P, s):
                wave = 2
            return tier, wave, rx
    if re.search(DEFAULT_SPATIAL, s):
        return "B", 3, "default-spatial"
    return "P", 3, "default-plot"


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/catalog.csv")
    legacy = {p.stem for p in Path("examples/ncl_to_python").glob("*.py")}
    with path.open(newline="") as f:
        rd = csv.DictReader(f)
        cols, rows = rd.fieldnames, list(rd)
    for r in rows:
        if r["tier"]:
            continue
        best = min((classify(s) for s in r["subcategories"].split("; ")), key=lambda c: RANK[c[0]])
        r["tier"], wave = best[0], best[1]
        r["priority"] = "" if r["tier"] == "skip" else wave
        r["notes"] = "auto-triage (rule-based, review)"
        if r["name"] in legacy:  # legacy script already exists: migrate first
            r["priority"], r["status"] = 1, "legacy"
            r["notes"] += f"; legacy: examples/ncl_to_python/{r['name']}.py"
        elif r["tier"] == "skip":
            r["status"] = "skipped"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(Counter((r["tier"], r["priority"]) for r in rows))


if __name__ == "__main__":
    main()
