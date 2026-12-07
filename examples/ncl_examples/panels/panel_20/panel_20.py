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
# # panel_20: four plots of different sizes placed by hand
#
# Python version of NCL's [`panel_20.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_20.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Drawing four different-sized plots on the same page using viewport resources
# - Maximizing plots after they have been created
#
# Two XY plots of U along 82E for times 0 and 1 above two maps of U at 300 hPa. Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

ds = open_dataset("uv300.nc", decode_times=False)
u = ds["U"]

# %% [markdown]
# ## Tiers
# The XY plots show U along the 82E meridian (`u(t,:,{82})`). A quick summary of that curve is its area-weighted mean over latitude
# (cos(lat) weights); UXarray gets there by sampling the face-centred values of the grid's column nearest 82E.

# %%
lon82 = u.sel(lon=82, method="nearest")
col = int(np.abs(u.lon.values - 82).argmin())
w = np.cos(np.deg2rad(u.lat.astype("float64")))
m_xr = lon82.weighted(w).mean("lat").values
wn = np.cos(np.deg2rad(u.lat.values.astype("float64")))
m_np = (u.values[:, :, col] * wn).sum(axis=1) / wn.sum()
uu = to_ux(u)                                                # dims (time, n_face)
nlon = u.sizes["lon"]
m_ux = np.array([float((uu.isel(time=t).values.reshape(-1, nlon)[:, col] * wn).sum() / wn.sum()) for t in range(u.sizes["time"])])
np.testing.assert_allclose(m_xr, m_np, rtol=1e-5)
np.testing.assert_allclose(m_ux, m_np, rtol=1e-5)
print("mean U along", float(lon82.lon), "E, by time:", np.round(m_np, 3))

# %% [markdown]
# ## Plot 1: NCL look
# NCL places plots with `vpXF`, `vpYF`, `vpWidthF`, `vpHeightF` in page fractions; `fig.add_axes` takes the same idea (left, bottom, width, height),
# so the positions below are NCL's with y converted from top to bottom.

# %%
levels = np.arange(-10, 40, 5)
cols = ncl_palette(np.asarray(cmaps.StepSeq25.colors), len(levels) + 1)
with ncl_style():
    fig = plt.figure(figsize=(8, 8))
    # XY plots: vpXF/vpYF are the top-left corner, so bottom = YF - height
    xy = []
    for t, x0 in ((0, 0.08), (1, 0.53)):
        ax = fig.add_axes([x0, 0.94 - 0.40, 0.40, 0.40])
        ax.plot(u.lat, u.isel(time=t).sel(lon=82, method="nearest"), color="black", lw=1)
        ax.set_ylim(-20, 50)
        ax.set_title(f"Time = {t}")
        ax.tick_params(labelleft=False, labelright=(t == 1), right=True)
        xy.append(ax)
    for t, x0 in ((0, 0.06), (1, 0.53)):
        ax = fig.add_axes([x0, 0.45 - 0.22, 0.42, 0.22], projection=PC)
        cf = ax.contourf(*cyclic(u.isel(time=t)), levels=levels, colors=cols, extend="both", transform=PC)
        geo(ax, land="none")
        ncl_titles(ax, center="300 mb", right=f"Time = {t}")
        if t == 1:
            ax.tick_params(left=False, labelleft=False)
        else:
            ax.tick_params(right=False)
    fig.savefig(FIG / "panel_20_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **`GridSpec` instead of hand-placed rectangles.** Rows of different heights are `height_ratios`; nothing to convert or keep consistent by hand.
# - **Shared axes.** The XY plots share the y axis (one set of labels), and the maps share one labelbar.

# %%
fig = plt.figure(figsize=(9, 8), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
axs_xy = [fig.add_subplot(gs[0, 0]), None]
axs_xy[1] = fig.add_subplot(gs[0, 1], sharey=axs_xy[0])
for t, ax in enumerate(axs_xy):
    ax.plot(u.lat, u.isel(time=t).sel(lon=82, method="nearest"), color="C0", lw=1.5)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_title(f"Time = {t}", loc="left")
    ax.set_xlabel("Latitude")
axs_xy[0].set_ylabel(f"U ({u.attrs['units']}) at 82E")
axs_xy[1].tick_params(labelleft=False)
norm = mcolors.TwoSlopeNorm(0, -35, 35)
maps = [fig.add_subplot(gs[1, k], projection=ccrs.Robinson()) for k in range(2)]
for t, ax in enumerate(maps):
    pm = ax.pcolormesh(*cyclic(u.isel(time=t)), cmap="RdBu_r", norm=norm, transform=PC)
    ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.3")
    ax.plot([82, 82], [-90, 90], transform=PC, color="k", lw=0.8, ls="--")
    ax.set_title(f"300 hPa U, time = {t}", loc="left")
    ax.spines["geo"].set_visible(False)
fig.colorbar(pm, ax=maps, orientation="horizontal", shrink=0.6, label=u.attrs["units"], extend="both")
fig.savefig(FIG / "panel_20_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `vpXF/vpYF/vpWidthF/vpHeightF` → `fig.add_axes([left, bottom, w, h])` (y measured from the bottom, not the top) or, better, `GridSpec`.
# - `maximize_output` has no counterpart; `layout="constrained"` or `bbox_inches="tight"` fills the page.
# - The dashed line in the better plot marks where the XY plots were taken.
