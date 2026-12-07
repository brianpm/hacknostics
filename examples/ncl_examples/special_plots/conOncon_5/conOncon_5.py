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
# # conOncon_5: spaghetti plot of the 5500 m height contour
#
# Python version of NCL's [`conOncon_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conOncon_5.ncl)
# (gallery page: [Contouring on contours](https://www.ncl.ucar.edu/Applications/conOncon.shtml)).
#
# **Concepts illustrated**
# - Overlaying many single-level contour plots on a polar stereographic map (a "spaghetti" plot)
# - Contouring one explicit level (5500 gpm) from many time steps, each with its own colour
#
# 500 hPa geopotential height, `HGT500_MON_1958-1997.nc` (480 monthly maps, 2.5 degree grid). The script draws the 5500 gpm contour of the first map (January 1958, thick) and of 19 Februaries (`x(12*i+1)`, i = 0..18, thin, one named colour each). Tiers: UXarray → xarray → numpy, on the Northern-Hemisphere (20 to 90°N) area-weighted mean height of those maps.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.contour import lines, nice_levels
from hackn.data import open_dataset
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
ds = open_dataset("HGT500_MON_1958-1997.nc", decode_times=False)
x = ds["HGT"]
ym = ds["yrmon"].values.astype(int)
idx = [12 * i + 1 for i in range(19)]
print(dict(x.sizes), "first map", ym[0], "| the 19 maps:", ym[idx][:3], "...", ym[idx][-1])
assert all(ym[i] % 100 == 2 for i in idx)                 # every one is a February

# %% [markdown]
# ## Tiers
# The area-weighted mean height north of 20°N for the 20 maps that are drawn (January 1958 and the 19 Februaries). The file is a regular 2.5 degree grid with points on both poles, so UXarray's cells
# at the poles are only half-cells; the means therefore agree with cos(latitude) to a few metres, not exactly.

# %%
maps = [0] + idx
nh = lambda a: a.sel(lat=slice(20, 90))
res = np.array([area_mean_tiers(nh(x.isel(time=i))) for i in maps])
np.testing.assert_allclose(res[:, 1], res[:, 2], rtol=1e-9)
assert np.abs(res[:, 0] - res[:, 1]).max() < 3.0
print(f"NH (20-90N) mean Z500 of the 20 maps: {res[:, 1].min():.1f} to {res[:, 1].max():.1f} gpm; max UXarray - xarray = {np.abs(res[:, 0] - res[:, 1]).max():.2f}")

# %% [markdown]
# ## Plot 1: NCL look
# The base plot is January 1958 drawn thick in the default colour; the 19 February contours are thin, in the script's list of named colours (NCL names such as `hotpink` or `mediumorchid4` are
# approximated by their closest matplotlib/CSS names). The polar map shows 0 to 90°N.

# %%
import matplotlib.path as mpath
from cartopy.util import add_cyclic_point
def circle(ax):
    t = np.linspace(0, 2 * np.pi, 200)
    ax.set_boundary(mpath.Path(np.column_stack([np.cos(t), np.sin(t)]) * 0.5 + 0.5), transform=ax.transAxes)
colors = ["red", "green", "blue", "yellow", "cyan", "hotpink", "darkred", "skyblue", "navy", "lightyellow", "mediumorchid", "orange",
          "slateblue", "palegreen", "magenta", "springgreen", "pink", "forestgreen", "violet"]
def cyc(a):
    vals, lon = add_cyclic_point(a.values, coord=a.lon.values)
    return lon, a.lat.values, vals
with ncl_style():
    fig = plt.figure(figsize=(7.5, 7.5))
    ax = fig.add_subplot(projection=ccrs.NorthPolarStereo())
    ax.set_extent([-180, 180, 0, 90], PC); circle(ax)
    lon, lat, z0 = cyc(x.isel(time=0))
    ax.contour(lon, lat, z0, levels=[5500], colors="black", linewidths=3, transform=PC)
    for c, i in zip(colors, idx):
        _, _, z = cyc(x.isel(time=i))
        ax.contour(lon, lat, z, levels=[5500], colors=[c], linewidths=1, transform=PC)
    ax.add_feature(cfeature.COASTLINE, lw=0.5)
    ax.gridlines(lw=0.3, color="0.5")
    ncl_titles(ax, main="Spaghetti Plot")
    fig.savefig(FIG / "conOncon_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Colour the lines by year** with one sequential colour map and a colour bar, instead of 19 unrelated named colours, several of them (`yellow`, `lightyellow`, `pink`) nearly invisible on white. Trends or a few unusual years then show as a pattern in colour.
# - **Add the climatological February contour** (the mean of all 40 Februaries), thick and black: the spaghetti is now read against a reference, which the original lacks (its thick line is January 1958, an unexplained single case).
# - The map is cut off at 20°N where the contour never goes, so the area of interest fills the plot.

# %%
feb = x.isel(time=slice(1, None, 12))
clim = feb.mean("time")
years = ym[idx] // 100
norm = mcolors.Normalize(years.min(), years.max())
fig = plt.figure(figsize=(7.5, 7.5), layout="constrained")
ax = fig.add_subplot(projection=ccrs.NorthPolarStereo())
ax.set_extent([-180, 180, 20, 90], PC); circle(ax)
for yr, i in zip(years, idx):
    _, _, z = cyc(x.isel(time=i))
    ax.contour(lon, lat, z, levels=[5500], colors=[plt.cm.viridis(norm(yr))], linewidths=1.0, transform=PC)
_, _, zc = cyc(clim)
ax.contour(lon, lat, zc, levels=[5500], colors="black", linewidths=2.8, transform=PC)
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.5")
ax.gridlines(lw=0.3, color="0.6", ylocs=[30, 45, 60, 75])
sm = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
fig.colorbar(sm, ax=ax, orientation="horizontal", shrink=0.7, pad=0.04, label="Year (February)")
ax.set_title("5500 gpm contour of 500 hPa height, February 1958-1976\n(black: mean of all 40 Februaries)", loc="left", fontweight="bold", fontsize=10)
fig.savefig(FIG / "conOncon_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `overlay` in a loop with `plots(i)` handles → one `ax.contour` call per map; no handle bookkeeping.
# - `x(12*i+1,:,:)` is February of year 1958+i because the file starts in January 1958; the notebook asserts this from `yrmon`. So the 19 maps are February 1958 to 1976, not the whole 40 years of the file.
# - `res@cnLevels = 5500` (a single level) → `levels=[5500]`.
# - NCL named colours (`hotpink`, `mediumorchid4`, ...) are mapped to near CSS names; the numbered shades (`red4`, `slateblue3`, `navyblue`) are approximate.
