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
# # overlay_11: vectors over a temperature field shown only inside China
#
# Python version of NCL's [`overlay_11.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_11.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying vectors and filled contours on a map
# - Masking out particular areas: filled contours appear only over China and Taiwan (`mpMaskAreaSpecifiers`), with water and other land filled on top
# - Subsetting a colour map (`cmap(25:120,:)`); a text label with a background (`gsn_add_text`)
#
# 500 hPa temperature and wind from `uvt.nc` (T42 Gaussian grid), over East Asia. The China and Taiwan outlines come from Natural Earth's
# admin-0 countries (NCL's "China:states" area is the same outline). Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.data import open_dataset
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
import cartopy.io.shapereader as shpreader
import shapely
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

ds = open_dataset("uvt.nc")
pick = lambda name: ds[name].isel(time=0).sel(lev=500)
t, u, v = pick("T"), pick("U"), pick("V")
EXT = [100, 145, 15, 55]
recs = shpreader.Reader(shpreader.natural_earth("50m", "cultural", "admin_0_countries")).records()
china = shapely.union_all([r.geometry for r in recs if r.attributes["ADM0_A3"] in ("CHN", "TWN")])

# %% [markdown]
# ## Tiers
# The 500 hPa temperature averaged over the grid cells whose centres are in China or Taiwan (a T42 cell is about 2.8°, so the edge is coarse).

# %%
lon2, lat2 = np.meshgrid(t.lon.values, t.lat.values)
inside = shapely.contains_xy(china, lon2, lat2)
t_cn = t.where(inside)
ux_, xr_, np_ = area_mean_tiers(t_cn)
np.testing.assert_allclose(xr_, np_, rtol=1e-9)
np.testing.assert_allclose(ux_, xr_, rtol=1e-3)
print(f"{int(inside.sum())} cells; mean T over China: UXarray {ux_:.2f}, xarray {xr_:.2f}, numpy {np_:.2f} K")

# %% [markdown]
# ## Plot 1: NCL look
# NCL fills water (deep sky blue) and land (white) *after* the contours, except over the mask areas, so the contours show through only in China.
# Here the filled contours are clipped to the China/Taiwan outline instead, which draws the same picture.

# %%
def geom_path(g):
    """A matplotlib Path (lon/lat coordinates) of a shapely (multi)polygon."""
    verts, codes = [], []
    for poly in getattr(g, "geoms", [g]):
        for ring in (poly.exterior, *poly.interiors):
            xy = np.asarray(ring.coords)
            verts.append(xy)
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY]
    return MPath(np.concatenate(verts), codes)

pal = np.asarray(cmaps.BkBlAqGrYeOrReViWh200.colors)[25:121]
lev = np.arange(244, 268, 2)
cols = ncl_palette(pal, len(lev) + 1)
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection=PC))
    ax.set_extent(EXT, PC)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#00b2ee", zorder=0)
    cf = ax.contourf(t.lon, t.lat, t, levels=lev, colors=cols, extend="both", transform=PC, zorder=1)
    clip = china.intersection(shapely.box(EXT[0], EXT[2], EXT[1], EXT[3]))     # stay inside the map frame too
    cf.set_clip_path(PathPatch(geom_path(clip), transform=ax.transData))
    ax.add_geometries([china], PC, facecolor="none", edgecolor="black", lw=2, zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=1.5, zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=1.5, zorder=3)
    q = ax.quiver(u.lon.values, u.lat.values, u.values, v.values, transform=PC, scale=30 / 0.03, scale_units="width", width=0.004,
                  headwidth=4, zorder=4)
    ax.quiverkey(q, 0.93, 0.95, 30, "30", labelpos="N", coordinates="axes", color="purple", labelcolor="purple")
    ax.text(105, 52.7, "500hPa", color="purple", fontsize=14, fontweight="bold", ha="center", va="center", transform=PC,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8), zorder=5)
    ncl_map_ticks(ax, lon_step=10, lat_step=10)
    ncl_titles(ax, left="Temp", right="Wind")
    cb = fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.4, pad=0.08, aspect=12, drawedges=True)
    cb.ax.tick_params(labelsize=7, labelrotation=45)
    fig.savefig(FIG / "overlay_11_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The whole temperature field, with China outlined.** The atmosphere does not stop at the border: masking hides the gradient that
#   explains the winds (strongest around 30–40°N, where the temperature gradient is tightest). A bold outline keeps the focus on China.
# - **Every other vector**, and a legible reference arrow; NCL's vectors at every T42 point overlap in the north.
# - A sequential colour map in °C, with a colour bar that is readable without rotating the labels.

# %%
tc = t - 273.15
fig, ax = plt.subplots(figsize=(7.5, 7), subplot_kw=dict(projection=PC), layout="constrained")
ax.set_extent(EXT, PC)
cf = ax.contourf(tc.lon, tc.lat, tc, levels=np.arange(-40, -1, 2), cmap="plasma", extend="both", transform=PC)
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.6, color="0.25")
ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.4, color="0.4")
ax.add_geometries([china], PC, facecolor="none", edgecolor="black", lw=1.8)
sub = dict(lat=slice(None, None, 2), lon=slice(None, None, 2))
q = ax.quiver(u.isel(**sub).lon.values, u.isel(**sub).lat.values, u.isel(**sub).values, v.isel(**sub).values, transform=PC,
              scale=500, width=0.004, color="white", edgecolor="black", linewidth=0.5)
ax.quiverkey(q, 0.80, 0.96, 30, "30 m/s", labelpos="E", coordinates="axes", labelcolor="white")
gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.5", alpha=0.5)
gl.top_labels = gl.right_labels = False
fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.8, pad=0.03, label="500 hPa temperature (°C)")
ax.set_title("500 hPa temperature and wind, China outlined", loc="left", fontweight="bold")
fig.savefig(FIG / "overlay_11_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `mpMaskAreaSpecifiers` + `mpFillDrawOrder = "PostDraw"` (fill everything except the mask areas on top of the contours) → clip the
#   `contourf` to the outline with `set_clip_path`. NCL's map database is replaced by Natural Earth (`cartopy.io.shapereader`).
# - `cmap(25:120,:)` → slicing the `cmaps` colour array; `gsn_add_text` with a background → `ax.text(..., bbox=...)`.
# - The `vcRefAnnoString1 = "30"` reference annotation → `quiverkey`.
