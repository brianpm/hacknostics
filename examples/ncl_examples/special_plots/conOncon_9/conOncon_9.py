# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # conOncon_9: three nested model domains on one map
#
# Python version of NCL's [`conOncon_9.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conOncon_9.ncl)
# (gallery page: [Contours over contours](https://www.ncl.ucar.edu/Applications/conOncon.shtml)).
#
# **Concepts illustrated**
# - Overlaying three sets of contours on a map, each from a grid with a different resolution
# - Contours on a map using two-dimensional lat/lon arrays (`lat2d`, `lon2d`); a colour map from RGB triplets
# - A Lambert conformal map zoomed with `mpLimitMode = "Corners"`, with tick marks
# - Drawing the boxes of the nested domains with `gsn_polyline_ndc` after `datatondc`
#
# Terrain height of three nested MM5 domains (`mm5_d1.nc`, `mm5_d2.nc`, `mm5_d3.nc`) over Europe, the Middle East and the Caucasus.
# The grids are curvilinear (2-D latitude and longitude). Tiers: xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.data import open_dataset

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

doms = [open_dataset(f"mm5_d{k}.nc", decode_times=False) for k in (1, 2, 3)]
ter = [d["TERRAIN"].isel(time=0) for d in doms]

# %% [markdown]
# ## Tiers
# The nests exist to resolve the terrain better. What is each domain's grid spacing (great-circle distance between neighbouring points), and how
# high is the highest grid point of domain 3's area in each of the three grids?

# %%
R = 6371.0
def spacing_np(lat, lon):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    d = np.sin((la[:, 1:] - la[:, :-1]) / 2) ** 2 + np.cos(la[:, 1:]) * np.cos(la[:, :-1]) * np.sin((lo[:, 1:] - lo[:, :-1]) / 2) ** 2
    return float(np.median(2 * R * np.arcsin(np.sqrt(d))))
def spacing_xr(d):
    la, lo = np.deg2rad(d.lat), np.deg2rad(d.lon)
    a, b = la.isel(y_cross=slice(1, None)), la.isel(y_cross=slice(None, -1))
    c, e = lo.isel(y_cross=slice(1, None)), lo.isel(y_cross=slice(None, -1))
    h = np.sin((a - b.values) / 2) ** 2 + np.cos(a) * np.cos(b.values) * np.sin((c - e.values) / 2) ** 2
    return float((2 * R * np.arcsin(np.sqrt(h))).median())
d3 = doms[2]
box = dict(lat=(float(d3.lat.min()), float(d3.lat.max())), lon=(float(d3.lon.min()), float(d3.lon.max())))
for k, (d, t) in enumerate(zip(doms, ter), 1):
    dx_np, dx_xr = spacing_np(d.lat.values, d.lon.values), spacing_xr(d)
    np.testing.assert_allclose(dx_np, dx_xr, rtol=1e-9)
    inbox_xr = (d.lat >= box["lat"][0]) & (d.lat <= box["lat"][1]) & (d.lon >= box["lon"][0]) & (d.lon <= box["lon"][1])
    hmax_xr = float(t.where(inbox_xr).max())
    m = (d.lat.values >= box["lat"][0]) & (d.lat.values <= box["lat"][1]) & (d.lon.values >= box["lon"][0]) & (d.lon.values <= box["lon"][1])
    hmax_np = float(t.values[m].max())
    assert hmax_xr == hmax_np
    print(f"domain {k}: {t.shape[0]} x {t.shape[1]} points, spacing about {dx_np:.0f} km; highest point in domain 3's area {hmax_np:.0f} m")

# %% [markdown]
# ## Plot 1: NCL look
# The 27 RGB colours and 17 explicit levels from the script, on a Lambert conformal map (standard parallels 30° and 60°, central meridian 26°E)
# zoomed to the corners of domain 1. Domains 2 and 3 are drawn on top, then outlined.

# %%
rgb = np.array([[181, 255, 181], [140, 230, 132], [99, 206, 99], [74, 181, 66], [41, 148, 41], [25, 123, 16], [0, 99, 0], [66, 82, 0],
                [90, 99, 0], [107, 107, 0], [132, 132, 0], [148, 148, 0], [165, 165, 0], [189, 189, 0], [214, 214, 0], [230, 230, 0],
                [255, 255, 0], [255, 255, 123], [239, 230, 99], [222, 206, 82], [197, 173, 66], [181, 148, 49], [165, 115, 33],
                [148, 90, 16], [132, 66, 8], [99, 58, 0], [74, 41, 0]]) / 255.0
levels = [0, 10, 25, 50, 75, 125, 200, 350, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 3000]
cols = rgb[: len(levels) + 1]                        # cnSpanFillPalette = False: colours used in order, not spread over the table
cmap = mpl.colors.ListedColormap(cols[1:-1], over=cols[-1], under=cols[0])
norm = mpl.colors.BoundaryNorm(levels, cmap.N)
proj = ccrs.LambertConformal(central_longitude=26, standard_parallels=(30, 60))
d1 = doms[0]
ny, nx = ter[0].shape
corners = [(float(d1.lon[0, nx - 1]), float(d1.lat[0, nx - 1])), (float(d1.lon[ny - 1, 0]), float(d1.lat[ny - 1, 0]))]
def outline(d):
    lo, la = d.lon.values, d.lat.values
    return np.concatenate([lo[0, :], lo[:, -1], lo[-1, ::-1], lo[::-1, 0]]), np.concatenate([la[0, :], la[:, -1], la[-1, ::-1], la[::-1, 0]])
with plt.rc_context({"font.family": "sans-serif"}):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection=proj)
    (x0, y0), (x1, y1) = (proj.transform_point(*c, PC) for c in corners)
    ax.set_extent([min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)], crs=proj)
    for d, t in zip(doms, ter):
        cf = ax.contourf(d.lon.values, d.lat.values, t.values, levels=levels, cmap=cmap, norm=norm, extend="both", transform=PC)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.6, zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.4, zorder=3)
    for d in doms[1:]:
        ax.plot(*outline(d), color="black", lw=1.5, transform=PC, zorder=4)
    gl = ax.gridlines(draw_labels=True, x_inline=False, y_inline=False, lw=0)
    gl.top_labels = gl.right_labels = False
    fig.colorbar(cf, ax=ax, orientation="vertical", shrink=0.8, drawedges=True, ticks=levels)
    fig.savefig(FIG / "conOncon_9_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Label the nests and their resolution.** The boxes are the point of the figure; each is named with its grid spacing from the tiers.
# - **A terrain colour map with sea level marked.** The 27 greens and browns are close to a standard terrain scale, but the levels jump from
#   steps of 15 m to steps of 750 m, which a uniform-looking colour bar hides; `spacing="proportional"` shows the real scale.
# - Water in blue, taken from the model's own terrain (below 1 m), so the blue matches each grid's coastline; this also colours land below sea
#   level, such as the Caspian depression.

# %%
fig = plt.figure(figsize=(10, 7.5), layout="constrained")
ax = fig.add_subplot(projection=proj)
ax.set_extent([min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)], crs=proj)
tcmap = plt.get_cmap("terrain")
tcmap = mpl.colors.ListedColormap(tcmap(np.linspace(0.25, 1.0, 256)))
tcmap.set_under("#cfe3f3")                                    # water (and land below 1 m): the "under" colour
lv = [1, 100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000]
tnorm = mpl.colors.BoundaryNorm(lv, tcmap.N, extend="both")
for d, t in zip(doms, ter):
    cf = ax.contourf(d.lon.values, d.lat.values, t.values, levels=lv, cmap=tcmap, norm=tnorm, extend="both", transform=PC)
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.4, color="0.35", zorder=3)
for k, d in enumerate(doms, 1):
    lo, la = outline(d)
    ax.plot(lo, la, color="black", lw=1.6 if k > 1 else 0, transform=PC, zorder=4)
    if k > 1:
        dx = spacing_np(d.lat.values, d.lon.values)
        ax.text(float(d.lon.values[-1, 0]), float(d.lat.values[-1, 0]), f" d{k}: {dx:.0f} km", transform=PC, fontweight="bold",
                va="bottom", zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
ax.set_title(f"MM5 terrain in three nested domains (d1: {spacing_np(d1.lat.values, d1.lon.values):.0f} km, whole map)", loc="left",
             fontweight="bold")
fig.colorbar(cf, ax=ax, shrink=0.8, spacing="proportional", label="Terrain height (m)")
fig.savefig(FIG / "conOncon_9_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `lat2d`/`lon2d` attributes → pass the 2-D `lon`, `lat` arrays to `contourf` with `transform=PlateCarree()`; cartopy projects each point.
# - `mpLimitMode = "Corners"` → project the two corner points and `set_extent(..., crs=proj)`.
# - `datatondc` + `gsn_polyline_ndc` (lines drawn in page coordinates so they are not clipped) → `ax.plot` of the domain edge in lon/lat.
# - `cnSpanFillPalette = False` → the first colours of the table in order, not spread across it.
