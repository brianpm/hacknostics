"""Build the static GitHub Pages site for the NCL → Python examples.

    python util/build_site.py [--out _site]

Reads `examples/catalog.csv` and every finished example under `examples/ncl_examples/<category>/<name>/`
(the jupytext `.py` file and its `figures/`). Nothing is executed: the notebooks are stored without outputs, so
the figures each code cell saves are placed after that cell. Needs only `markdown`, `pygments` and `pillow`.
"""
import argparse
import csv
import html
import json
import re
import shutil
from pathlib import Path

import markdown
from PIL import Image
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples" / "ncl_examples"
ASSETS = ROOT / "site" / "assets"
REPO = "https://github.com/brianpm/hacknostics"
BLOB = f"{REPO}/blob/main"
THUMB_W = 560

TIERS = {"A": "Unstructured-capable", "B": "Lat/lon grid", "C": "Tabular / 1-D", "P": "Plotting technique"}
# import name → label shown on the site; only libraries worth filtering on
LIBS = {"uxarray": "UXarray", "xarray": "xarray", "numpy": "NumPy", "pandas": "pandas", "polars": "Polars",
        "plotly": "Plotly", "cartopy": "Cartopy", "scipy": "SciPy", "metpy": "MetPy", "xesmf": "xESMF",
        "geocat": "GeoCAT", "statsmodels": "statsmodels", "shapely": "Shapely", "geopandas": "GeoPandas",
        "pyproj": "pyproj", "seaborn": "seaborn", "sklearn": "scikit-learn", "windrose": "windrose",
        "healpy": "healpy", "easygems": "easygems", "matplotlib": "Matplotlib"}
LIB_ORDER = list(LIBS.values())


def pretty(folder):
    return folder.replace("_", " ").capitalize().replace("Xy", "XY")


# ---------------------------------------------------------------- parsing a jupytext percent script
def cells(py):
    """[(kind, text)] from a percent-format script; kind is 'md' or 'code'. The YAML header is dropped."""
    lines = py.read_text().splitlines()
    if lines and lines[0] == "# ---":
        end = lines.index("# ---", 1)
        lines = lines[end + 1:]
    out, kind, buf = [], None, []
    for ln in lines:
        m = re.match(r"# %%(.*)$", ln)
        if m:
            if kind:
                out.append((kind, buf))
            kind, buf = ("md" if "[markdown]" in m.group(1) else "code"), []
            continue
        if kind is None:
            continue
        buf.append(ln)
    if kind:
        out.append((kind, buf))
    res = []
    for kind, buf in out:
        if kind == "md":
            text = "\n".join(re.sub(r"^# ?", "", ln) for ln in buf)
        else:
            text = "\n".join(buf)
        text = text.strip("\n")
        if text.strip():
            res.append((kind, text))
    return res


LIT = re.compile(r"""[fr]?["']([^"'\n]+?\.(?:png|html))["']""")


def figure_patterns(code):
    """Regexes for the figure file names a code cell writes (f-string fields become wildcards)."""
    pats = []
    for lit in LIT.findall(code):
        name = lit.split("/")[-1]
        rx = re.escape(name)
        rx = re.sub(r"\\\{[^}]*\\\}", "[^/]*", rx)
        pats.append(re.compile(rx + "$"))
    return pats


def rewrite_links(md_html, src_dir, names):
    """Links to sibling examples go to their site page; other relative links go to GitHub."""
    def fix(m):
        url = m.group(1)
        if re.match(r"[a-z]+:|#|mailto:", url):
            return m.group(0)
        stem = Path(url.split("#")[0]).stem
        if url.endswith((".ipynb", ".py")) and stem in names:
            return f'href="{stem}.html"'
        target = (src_dir / url).resolve()
        try:
            rel = target.relative_to(ROOT)
        except ValueError:
            return m.group(0)
        return f'href="{BLOB}/{rel.as_posix()}"'
    return re.sub(r'href="([^"]+)"', fix, md_html)


def libs_of(code):
    found = set()
    for m in re.finditer(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", code, re.M):
        if m.group(1) in LIBS:
            found.add(LIBS[m.group(1)])
    if re.search(r"\b(?:area_mean_tiers|to_ux|mpas_to_ux)\(", code):   # hackn helpers built on UXarray
        found.add("UXarray")
    return sorted(found, key=LIB_ORDER.index)


# ---------------------------------------------------------------- page pieces
MD = markdown.Markdown(extensions=["fenced_code", "tables", "sane_lists", "toc"],
                       extension_configs={"toc": {"permalink": False}})
FMT = HtmlFormatter(nowrap=True)


def md(text):
    """Markdown → HTML. Jupyter starts a list right after a paragraph line; Python-Markdown needs a blank line first."""
    lines, prev = [], ""
    for ln in text.splitlines():
        if re.match(r"\s*(?:[-*+]|\d+\.) ", ln) and prev.strip() and not re.match(r"\s*(?:[-*+]|\d+\.) |\s", prev):
            lines.append("")
        lines.append(ln)
        prev = ln
    MD.reset()
    return MD.convert("\n".join(lines))


def figure_html(fname, rel):
    cap = html.escape(fname)
    if fname.endswith(".html"):
        return (f'<figure class="fig fig-plotly"><iframe src="{rel}" loading="lazy" title="{cap}"></iframe>'
                f'<figcaption>{cap} · interactive</figcaption></figure>')
    return (f'<figure class="fig"><a href="{rel}" class="zoom"><img src="{rel}" alt="{cap}" loading="lazy"></a>'
            f'<figcaption>{cap}</figcaption></figure>')


def code_html(code):
    return f'<div class="code"><pre><code>{highlight(code, PythonLexer(), FMT)}</code></pre></div>'


def page(title, body, depth=0, desc=""):
    up = "../" * depth
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(desc)}">
<link rel="stylesheet" href="{up}assets/style.css">
</head>
<body>
<header class="topbar"><div class="wrap topbar-in">
  <a class="brand" href="{up}index.html">hacknostics <span>NCL → Python</span></a>
  <nav><a href="{up}index.html">Examples</a><a href="{REPO}">GitHub</a></nav>
</div></header>
{body}
<footer class="foot"><div class="wrap">
  Python translations of the <a href="https://www.ncl.ucar.edu/Applications/">NCL Applications</a> gallery.
  Source on <a href="{REPO}">GitHub</a>. Older pages: <a href="{up}bootstrapping_like_ncl.html">bootstrapping like NCL</a>.
</div></footer>
<script src="{up}assets/app.js"></script>
</body>
</html>
"""


# ---------------------------------------------------------------- build
def find_examples():
    rows = {r["name"]: r for r in csv.DictReader(open(ROOT / "examples" / "catalog.csv"))}
    found = []
    for py in sorted(EX.glob("*/*/*.py")):
        name = py.stem
        if py.parent.name != name or rows.get(name, {}).get("status") != "done":
            continue
        found.append((name, py, rows[name]))
    return found


def thumb(src, dst):
    im = Image.open(src).convert("RGB")
    if im.width > THUMB_W:
        im = im.resize((THUMB_W, round(im.height * THUMB_W / im.width)), Image.LANCZOS)
    im.save(dst, "WEBP", quality=82, method=6)


def build_example(name, py, row, names, out):
    cat = py.parent.parent.name
    figdir = py.parent / "figures"
    figs = sorted(p.name for p in figdir.glob("*") if p.suffix in (".png", ".html")) if figdir.exists() else []
    dst = out / "ex" / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in figs:
        shutil.copy2(figdir / f, dst / f)

    cs = cells(py)
    title, sub = name, ""
    if cs and cs[0][0] == "md":
        first = cs[0][1].splitlines()
        if first and first[0].startswith("# "):
            title = first[0][2:].strip()
            cs[0] = ("md", "\n".join(first[1:]))
            sub = title.split(":", 1)[1].strip() if ":" in title else ""
            sub = sub[:1].upper() + sub[1:]

    all_code = "\n".join(t for k, t in cs if k == "code")
    libs = libs_of(all_code)

    # place each figure after the first code cell that names it
    placed, after = set(), {}
    for i, (k, t) in enumerate(cs):
        if k != "code":
            continue
        for rx in figure_patterns(t):
            for f in figs:
                if f not in placed and rx.search(f):
                    placed.add(f)
                    after.setdefault(i, []).append(f)
    left = [f for f in figs if f not in placed]

    parts, toc = [], []
    for i, (k, t) in enumerate(cs):
        if k == "md":
            h = rewrite_links(md(t), py.parent, names)
            for m in re.finditer(r'<h2 id="([^"]+)">(.*?)</h2>', h):
                toc.append((m.group(1), re.sub("<[^>]+>", "", m.group(2))))
            parts.append(f'<div class="prose">{h}</div>')
        else:
            parts.append(code_html(t))
        for f in after.get(i, []):
            parts.append(figure_html(f, f"{name}/{f}"))
    if left:
        parts.append('<div class="prose"><h2 id="more-figures">More figures</h2></div>')
        toc.append(("more-figures", "More figures"))
        parts += [figure_html(f, f"{name}/{f}") for f in left]

    ncl = next((f for f in figs if f == f"{name}_ncl.png"), next((f for f in figs if "_ncl" in f and f.endswith(".png")), None))
    better = next((f for f in figs if f == f"{name}_better.png"), next((f for f in figs if "_better" in f and f.endswith(".png")), None))
    pngs = [f for f in figs if f.endswith(".png")]
    card = better or ncl or (pngs[0] if pngs else None)
    hover = ncl if (better and ncl) else None
    for f in {card, hover} - {None}:
        thumb(figdir / f, out / "thumbs" / f"{Path(f).stem}.webp")

    compare = ""
    if ncl and better:
        compare = f"""<section class="compare">
  <figure><div class="label">NCL look</div><a href="{name}/{ncl}" class="zoom"><img src="{name}/{ncl}" alt="NCL-style plot"></a></figure>
  <figure><div class="label better">Improved</div><a href="{name}/{better}" class="zoom"><img src="{name}/{better}" alt="Improved plot"></a></figure>
</section>"""

    rel_py = py.relative_to(ROOT).as_posix()
    nb = py.with_suffix(".ipynb")
    links = [f'<a class="btn" href="{BLOB}/{rel_py}">Source (.py)</a>']
    if nb.exists():
        links.append(f'<a class="btn" href="{BLOB}/{nb.relative_to(ROOT).as_posix()}">Notebook</a>')
    if row.get("ncl_script_url"):
        links.append(f'<a class="btn" href="{html.escape(row["ncl_script_url"])}">Original NCL script</a>')
    if row.get("page_url"):
        links.append(f'<a class="btn" href="{html.escape(row["page_url"])}">NCL gallery page</a>')

    chips = "".join(f'<a class="chip lib" href="../index.html#lib={html.escape(l)}">{html.escape(l)}</a>' for l in libs if l != "Matplotlib")
    toc_html = "".join(f'<li><a href="#{a}">{html.escape(b)}</a></li>' for a, b in toc)
    meta = dict(name=name, title=sub or title, cat=cat, catLabel=pretty(cat), tier=row.get("tier", ""),
                libs=libs, thumb=f"thumbs/{Path(card).stem}.webp" if card else "",
                hover=f"thumbs/{Path(hover).stem}.webp" if hover else "",
                desc=(row.get("notes") or "")[:200], ncl=row.get("categories", ""))
    return meta, dict(title=title, cat=cat, compare=compare, parts=parts, links=links, chips=chips, toc=toc_html,
                      desc=row.get("description", ""))


def write_example(meta, d, prev, nxt, out):
    nav = '<nav class="pn">'
    nav += f'<a href="{prev["name"]}.html"><span>Previous in {html.escape(meta["catLabel"])}</span>{html.escape(prev["name"])}</a>' if prev else "<span></span>"
    nav += f'<a class="next" href="{nxt["name"]}.html"><span>Next in {html.escape(meta["catLabel"])}</span>{html.escape(nxt["name"])}</a>' if nxt else "<span></span>"
    nav += "</nav>"
    tier = TIERS.get(meta["tier"], "")
    body = f"""<main class="wrap ex">
  <div class="crumbs"><a href="../index.html">Examples</a> › <a href="../index.html#cat={meta['cat']}">{html.escape(meta['catLabel'])}</a></div>
  <h1><span class="exname">{html.escape(meta['name'])}</span>{html.escape(meta['title'])}</h1>
  <div class="metarow">{d['chips']}{f'<span class="chip tier">{tier}</span>' if tier else ''}</div>
  <div class="links">{''.join(d['links'])}</div>
  {d['compare']}
  <div class="layout">
    <aside class="toc"><div class="toc-in"><div class="toc-h">On this page</div><ul>{d['toc']}</ul></div></aside>
    <article class="nb">{''.join(d['parts'])}</article>
  </div>
  {nav}
</main>
<div class="lightbox" hidden><img alt=""></div>"""
    (out / "ex" / f"{meta['name']}.html").write_text(page(f"{d['title']} · hacknostics", body, depth=1, desc=d["desc"][:300]))


def write_index(metas, out):
    cats = {}
    for m in metas:
        cats[m["cat"]] = cats.get(m["cat"], 0) + 1
    libs = {}
    for m in metas:
        for l in m["libs"]:
            libs[l] = libs.get(l, 0) + 1
    cat_btns = "".join(f'<button data-cat="{c}">{html.escape(pretty(c))}<span>{n}</span></button>' for c, n in sorted(cats.items()))
    lib_btns = "".join(f'<button data-lib="{html.escape(l)}">{html.escape(l)}<span>{libs[l]}</span></button>'
                       for l in LIB_ORDER if l in libs and l != "Matplotlib")
    body = f"""<main class="wrap">
  <section class="hero">
    <h1>NCL examples, in Python.</h1>
    <p>{len(metas)} examples from the <a href="https://www.ncl.ucar.edu/Applications/">NCL Applications gallery</a>, each translated
    with several libraries — UXarray, xarray and NumPy for gridded data; pandas and Polars for tables — with a plot that looks
    like NCL's and one that improves on it.</p>
  </section>
  <section class="filters">
    <input id="q" type="search" placeholder="Search examples — try “panel”, “vector”, “zonal mean”" autocomplete="off">
    <div class="group"><div class="gh">Type</div><div class="seg" id="cats"><button data-cat="" class="on">All<span>{len(metas)}</span></button>{cat_btns}</div></div>
    <div class="group"><div class="gh">Uses</div><div class="seg" id="libs">{lib_btns}</div></div>
    <div class="count" id="count"></div>
  </section>
  <section class="grid" id="grid"></section>
</main>
<script>window.EXAMPLES = {json.dumps(metas, ensure_ascii=False)};</script>"""
    (out / "index.html").write_text(page("hacknostics · NCL examples in Python", body,
                                         desc="Python translations of the NCL Applications gallery"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "_site"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "thumbs").mkdir(parents=True)
    shutil.copytree(ASSETS, out / "assets")
    (out / "assets" / "pygments.css").write_text(HtmlFormatter(style="friendly").get_style_defs(".code"))
    for f in (ROOT / "docs").glob("*.html"):          # older hand-made pages keep their URLs
        if f.name != "index.html":
            shutil.copy2(f, out / f.name)
    (out / ".nojekyll").touch()

    exs = find_examples()
    names = {n for n, _, _ in exs}
    built = [build_example(n, py, row, names, out) for n, py, row in exs]
    metas = [m for m, _ in built]
    by_cat = {}
    for m in metas:
        by_cat.setdefault(m["cat"], []).append(m)
    for m, d in built:
        lst = by_cat[m["cat"]]
        i = lst.index(m)
        write_example(m, d, lst[i - 1] if i else None, lst[i + 1] if i + 1 < len(lst) else None, out)
    write_index(metas, out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    nfiles = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"built {len(metas)} examples into {out}: {nfiles} files, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
