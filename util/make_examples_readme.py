"""Regenerate examples/README.md from examples/catalog.csv. Usage: python util/make_examples_readme.py"""
import csv
from collections import Counter

rows = list(csv.DictReader(open("examples/catalog.csv", newline="")))
n = Counter(r["status"] for r in rows)
tiers = Counter(r["tier"] for r in rows)
lines = [
    "# NCL → Python examples",
    "",
    "Python versions of the [NCL Applications](https://www.ncl.ucar.edu/Applications/) gallery. Each example shows the",
    "same computation with several libraries (UXarray → xarray → numpy for spatial data; pandas and polars for tabular",
    "data) and two plots: one that looks like NCL's, and a better one. Plotly appears for simple plots.",
    "",
    "## Setup",
    "```",
    "mamba env create -f environment.yml && mamba activate hacknostics",
    "```",
    "Example data is downloaded on first use (`hackn.data`) and cached. Each example is a jupytext pair (`.py` percent",
    "script + `.ipynb`) in `examples/ncl_examples/<category>/<name>/`. Run one from its folder with `python <name>.py`.",
    "To use data already on disk, set `HACKN_DATA` to its folder; `python util/find_missing_data.py DIR` looks for the files",
    "that deferred examples need. Design rules, lessons learned and next steps are in [NOTES.md](NOTES.md).",
    "",
    f"## Progress  ({n['done']} done, {n['deferred']} deferred, {n['todo']} to do, {n['skipped']} skipped of {len(rows)})",
    "Tiers: A spatial/UXarray-capable, B regular lat/lon only, C tabular/1-D, P plotting technique only.",
    "The full triaged list is [catalog.csv](catalog.csv); `util/` has the scripts that build and update it.",
    "",
    "| Example | Tier | Notes |", "|---|---|---|",
]
for r in sorted(rows, key=lambda r: r["name"]):
    if r["status"] in ("done", "deferred"):
        icon = "✅" if r["status"] == "done" else "⏸"
        lines.append(f"| {icon} [{r['name']}]({r['page_url']}) | {r['tier']} | {r['notes']} |")
lines += ["", "Older, unorganized examples are described in [README_legacy.md](README_legacy.md).", ""]
open("examples/README.md", "w").write("\n".join(lines))
