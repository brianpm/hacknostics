"""Build examples/catalog.csv from the NCL Applications gallery.

Usage: python util/scrape_ncl_catalog.py [--cache DIR] [--out examples/catalog.csv]

Fetches the 10 category list pages and every subcategory page they link to
(1 s between requests; robots.txt for ncl.ucar.edu allows /Applications/),
caches the HTML, and writes one row per example script (*.ncl).
Re-running with the cache present makes no network requests.
"""
import argparse
import csv
import html
import re
import time
import urllib.request
from pathlib import Path

BASE = "https://www.ncl.ucar.edu/Applications/"
LISTS = {  # list page -> category label
    "io": "File I/O", "data": "Datasets", "maps": "Maps", "models": "Models",
    "dataP": "Data Analysis", "ptypes": "Plot Types", "tech": "Plot Techniques",
    "special": "Special Plots", "grids": "Non-uniform Grids", "misc": "Miscellaneous",
}
ENTRY = re.compile(r'<a href="Scripts/([\w.\-]+\.ncl)">[^<]*</a>\s*:?(.*?)(?=<div class=ex>|</div>|\Z)', re.S)


def get(name, cache, delay=1.0):
    path = cache / name.replace("/", "_")
    if not path.exists():
        req = urllib.request.Request(BASE + name, headers={"User-Agent": "ncl-catalog-scrape"})
        try:
            path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        except Exception as e:  # 404s exist on the NCL site; skip them
            print(f"skip {name}: {e}")
            return ""
        time.sleep(delay)
    return path.read_text(errors="replace")


def text(s):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", s)).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("ncl_cache"))
    ap.add_argument("--out", type=Path, default=Path("examples/catalog.csv"))
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)

    sub_cat = {}  # subpage -> list-page categories (a subpage can be in several)
    for key, label in LISTS.items():
        page = get(f"list_{key}.shtml", a.cache)
        body = page.split("<h1>", 1)[-1].split("footer", 1)[0]
        for sp in sorted(set(re.findall(r'href="([\w.\-]+\.shtml)"', body))):
            sub_cat.setdefault(sp, []).append(label)

    rows = {}  # script name -> row (dedupe across pages)
    for sp, cats in sorted(sub_cat.items()):
        page = get(sp, a.cache)
        if "<h1>" not in page:
            continue
        content = page.split("<h1>", 1)[1]
        sub_title = text(content.split("</h1>", 1)[0]).removeprefix("NCL Graphics:").strip()
        for name, desc in ENTRY.findall(content):
            r = rows.setdefault(name, {
                "name": name.removesuffix(".ncl"), "categories": set(), "subcategories": set(),
                "ncl_script_url": f"{BASE}Scripts/{name}", "page_url": BASE + sp,
                "description": text(desc)[:300],
            })
            r["categories"].update(cats)
            r["subcategories"].add(sub_title)

    cols = ["name", "categories", "subcategories", "description", "ncl_script_url", "page_url",
            "tier", "priority", "status", "notes"]  # last four are filled in by hand
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: r["name"]):
            r["categories"] = "; ".join(sorted(r["categories"]))
            r["subcategories"] = "; ".join(sorted(r["subcategories"]))
            w.writerow({**r, "tier": "", "priority": "", "status": "todo", "notes": ""})
    print(f"{len(rows)} examples from {len(sub_cat)} subcategory pages -> {a.out}")


if __name__ == "__main__":
    main()
