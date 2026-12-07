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
# # veceff_4: thinning vectors: minimum distance and striding
#
# Python version of NCL's [`veceff_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/veceff_4.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Filled arrows coloured by magnitude with a subset of the `temp1` colour table
# - Thinning vectors with a minimum on-screen distance (`vcMinDistanceF`) or by striding the data (`u(::2,::2)`)
#
# The script lets NCL choose the magnitude levels; here 13 bins of width 3 from 0 to 39 plus an open top bin are used, which is my choice.
#
# `941110_UV.cdf` has global u and v on a 5 degree grid (73 x 73). Tiers: UXarray → xarray → numpy, on the area-weighted mean wind speed.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import match_height, to_ux
from hackn.ncl_style import ncl_map_ticks, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
import matplotlib.colors as mcolors
from scipy.spatial import cKDTree

from hackn.vectors import fill_arrows

ds = open_dataset("941110_UV.cdf", decode_times=False)
u, v = ds["u"], ds["v"]
print(dict(u.sizes), f"u {float(u.min()):.1f} to {float(u.max()):.1f}, v {float(v.min()):.1f} to {float(v.max()):.1f}; missing: {int(u.isnull().sum())}")

# %% [markdown]
# ## Tiers
# The area-weighted mean wind speed. The 73 x 73 grid has points on the poles and at the date line (lon -180 and 180 are both present), so the UXarray grid built with
# `Grid.from_structured` treats each point as a cell centre and overlaps at the edges; the weights differ from cos(latitude) by a few percent, so the agreement is only that close.

# %%
w = np.cos(np.deg2rad(u.lat.astype("float64")))
spd = np.hypot(u, v)
mean_xr = float(spd.weighted(w).mean())
mean_np = float((spd.values.mean(axis=1) * w.values).sum() / w.values.sum())
uspd = np.sqrt(to_ux(u) ** 2 + to_ux(v) ** 2)
mean_ux = float(uspd.weighted_mean())
np.testing.assert_allclose(mean_xr, mean_np, rtol=1e-6)
assert abs(mean_ux - mean_xr) < 0.1 * mean_xr
print(f"area-weighted mean speed: UXarray {mean_ux:.2f}, xarray {mean_xr:.2f}, numpy {mean_np:.2f}")

# %% [markdown]
# ## Plot 1: NCL look (`vcMinDistanceF` 0.003, 0.01, and stride 2)
# NCL's `vcMinDistanceF` is a distance in NDC (a fraction of the whole frame). `thin()` keeps a vector only if no kept vector lies within `d` of it, working in figure-width units on the
# figure that is drawn (greedy, row by row from the south-west, which is my choice of order, not necessarily NCL's). The arrow shape uses `fill_arrows`; the colours are the 14 rows 28, 30, ..., 60 of `temp1`, as in the script.

# %%
temp1 = np.asarray(cmaps.temp1.colors)
cmap = mcolors.ListedColormap(temp1[[28, 30, 32, 34, 36, 38, 40, 42, 45, 48, 51, 54, 57, 60]])
norm = mcolors.BoundaryNorm(np.arange(0, 40, 3), cmap.N, extend="max")
FIGW = 14.0                                           # inches; distances below are in fractions of this
AX_W, AX_H = 4.1, 2.05                                 # approximate axes size of one panel (inches): equal aspect, 360 x 180 degrees

def thin(lon, lat, d):
    """Indices of the points kept when no two kept points are closer than `d` (fraction of figure width)."""
    X, Y = np.meshgrid(lon, lat)
    px = np.column_stack([((X - lon.min()) / np.ptp(lon) * AX_W / FIGW).ravel(), ((Y - lat.min()) / np.ptp(lat) * AX_H / FIGW).ravel()])
    tree = cKDTree(px)
    keep = np.ones(len(px), bool)
    for i in range(len(px)):
        if keep[i]:
            for j in tree.query_ball_point(px[i], d):
                if j > i:
                    keep[j] = False
    return keep.reshape(X.shape)

lon, lat = u.lon.values, u.lat.values
LX, LY = np.meshgrid(lon, lat)
cases = [("vcMinDistanceF = 0.003", thin(lon, lat, 0.003)), ("vcMinDistanceF = 0.01", thin(lon, lat, 0.01))]
stride = np.zeros(u.shape, bool); stride[::2, ::2] = True
cases.append(("Striding the data by ::2", stride))
print({t: int(k.sum()) for t, k in cases}, "of", u.size)

def draw(ax, keep, **kw):
    return fill_arrows(ax, LX[keep], LY[keep], u.values[keep], v.values[keep], ref_mag=20.0, ref_len=0.04 * 360, min_frac=0.25,
                       array=spd.values[keep], cmap=cmap, norm=norm, edgecolor="black", lw=0.3, **kw)

with ncl_style():
    fig, axs = plt.subplots(1, 3, figsize=(FIGW, 3.6), layout="constrained", sharey=True)
    for ax, (title, keep) in zip(axs, cases):
        pc = draw(ax, keep)
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_aspect("equal")   # arrows are drawn in data units, so the aspect must be equal for the angles to be right
        ncl_titles(ax, main=title)
    fig.colorbar(pc, ax=axs, shrink=0.8, pad=0.01, extend="max")
    fig.savefig(FIG / "veceff_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Show the speed as shading and use thin, even arrows for direction.** Colouring each little arrow by a 14-step table makes the wind speed hard to read; a continuous speed field with arrows on a regular stride shows the jets and the direction together.
# - **Stride, not minimum distance, on a regular grid.** On a regular grid every thinning rule keeps a regular pattern anyway (the two distance rules above are nearly the same picture); a stride says what it does.
# - On a map: these are global winds, and the arrows are on the real lat/lon positions.

# %%
import cartopy.crs as ccrs
import cartopy.feature as cfeature
fig, ax = plt.subplots(figsize=(10, 5.2), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
pm = ax.pcolormesh(lon, lat, spd.values, cmap="Blues", vmin=0, transform=ccrs.PlateCarree(), shading="auto")
ax.quiver(lon[::3], lat[::3], (u / spd).values[::3, ::3], (v / spd).values[::3, ::3], transform=ccrs.PlateCarree(), scale=45, width=0.0018, color="0.15", regrid_shape=(30, 15))
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.45")
ax.spines["geo"].set_visible(False)
ax.set_title("Wind speed (shading) and direction (arrows)", loc="left", fontweight="bold")
fig.colorbar(pm, ax=ax, orientation="horizontal", shrink=0.6, pad=0.03, label="Speed (m/s, assumed)")
fig.savefig(FIG / "veceff_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `uv->u` and `uv->v` are plain attribute reads in NCL; here `ds["u"]` and `ds["v"]`.
# - The file does not state units for the winds; the better plot says "assumed m/s".
# - `vcMinDistanceF` is implemented by `thin()` above; NCL's own algorithm and its NDC geometry (which depends on the viewport) were not reproduced, so the counts of arrows kept differ from NCL's.
# - Temperature table indices 28 to 60: `read_colormap_file("temp1")` rows are zero-based like the NumPy array, so `cmap((/28,...,60/),:)` is `temp1[[28, ..., 60]]`.
