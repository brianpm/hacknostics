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
# # panel_15_old: the older way to make two sets of paneled maps with different labelbars
#
# Python version of NCL's [`panel_15_old.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_15_old.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Calling `gsn_panel` twice and dividing the page between the calls with `gsnPanelBottom`, `gsnPanelTop` (the way it was done before `panel_two_sets` existed; see `panel_15`)
# - A common vertical labelbar for each call; land filled white
#
# Ocean potential temperature at levels 0, 1 (levels 0 to 28 by 2) and 6 (0 to 20 by 2) from `h_avg_Y0191_D000.00.nc`. The result is the same as `panel_15`'s; what differs is how the page is divided. Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import cyclic
from hackn.ncl_funcs import area_mean_tiers, generate_2d_array
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

ds = open_dataset("h_avg_Y0191_D000.00.nc", decode_times=False)
T = ds["T"].isel(time=0).sel(lon_t=slice(0, 360))       # NCL has the cyclic point in the file; drop the overlap, add it back for plotting
GUI = np.asarray(cmaps.gui_default.colors)

# %% [markdown]
# ## Tiers
# Area-weighted mean potential temperature at levels 0, 1 and 6. The latitude rows of this ocean grid are not evenly spaced, so the xarray and numpy weights include the row height (`uneven_lat=True`); UXarray takes the cell areas from the grid.

# %%
for k in (0, 1, 6):
    m = area_mean_tiers(T.isel(z_t=k), lat="lat_t", lon="lon_t", uneven_lat=True)
    np.testing.assert_allclose(m[1], m[2], rtol=1e-9)
    assert abs(m[0] - m[1]) < 1e-3 * abs(m[1])
    print(f"level {k}: UXarray {m[0]:.3f}  xarray {m[1]:.3f}  numpy {m[2]:.3f}")

# %% [markdown]
# ## Plot 1: NCL look
# Two `gsn_panel` calls: the first places levels 0 and 1 (2 x 1) between 0.4 and the top of the page with a vertical labelbar (0 to 28 by 2); the second places level 6 (1 x 1) between 0.1 and 0.4 with its own bar (0 to 20 by 2).
# Here the page is divided by figure coordinates directly.

# %%
def ocean_map(ax, a, lev, cols):
    lon, lat, v = cyclic(a)
    cf = ax.contourf(lon, lat, v, levels=lev, colors=cols, extend="both", transform=PC)
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="white", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.5, zorder=3)
    ncl_map_ticks(ax)
    return cf


def panel(fig, bottom, top, fields, lev, centers):
    """Plots stacked between figure heights `bottom` and `top`, with one vertical labelbar on the right."""
    n = len(fields)
    gs = fig.add_gridspec(n, 1, left=0.1, right=0.82, bottom=bottom + 0.05, top=top - 0.04, hspace=0.35)
    cols = ncl_palette(GUI, len(lev) + 1)
    axs = [fig.add_subplot(gs[i], projection=PC) for i in range(n)]
    for ax, f, c in zip(axs, fields, centers):
        cf = ocean_map(ax, f, lev, cols)
        ncl_titles(ax, center=c)
    p0, p1 = axs[-1].get_position(), axs[0].get_position()
    cax = fig.add_axes([0.86, p0.y0, 0.025, p1.y1 - p0.y0])
    fig.colorbar(cf, cax=cax, ticks=lev, format="%g", drawedges=True).ax.tick_params(labelsize=7)


lev1, lev2 = np.arange(0, 28.1, 2.0), np.arange(0, 20.1, 2.0)
with ncl_style():
    fig = plt.figure(figsize=(7.5, 10.5))
    panel(fig, 0.4, 1.0, [T.isel(z_t=0), T.isel(z_t=1)], lev1, ["level 0", "level 1"])
    panel(fig, 0.1, 0.4, [T.isel(z_t=6)], lev2, ["level 6"])
    fig.savefig(FIG / "panel_15_old_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One scale for all three maps,** so that colour means the same temperature in every map (NCL's level 6 bar tops out at 20, not 28); one colorbar.
# - **Constrained layout** instead of dividing the page by hand (`gsnPanelBottom`, `gsnPanelTop`), with the depth in each title, a Robinson projection, and `viridis`.

# %%
fig, axs = plt.subplots(3, 1, figsize=(7.5, 10), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
for ax, k in zip(axs, (0, 1, 6)):
    lon, lat, v = cyclic(T.isel(z_t=k))
    cf = ax.contourf(lon, lat, v, levels=lev1, cmap="viridis", extend="both", transform=PC)
    ax.add_feature(cfeature.LAND, facecolor="0.85", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.4, zorder=3)
    ax.spines["geo"].set_visible(False)
    ax.set_title(f"Potential temperature, level {k} ({float(ds.z_t[k]) / 100:.0f} m)", loc="left", fontsize=10)
fig.colorbar(cf, ax=axs, shrink=0.6, label="degC", ticks=lev1[::2])
fig.savefig(FIG / "panel_15_old_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPanelBottom = 0.4` / `gsnPanelTop = 0.4`, `gsnPanelBottom = 0.1` → the two figure-fraction ranges passed to `panel()`; `gsnPanelLabelBar` with `lbOrientation = "vertical"` → a narrow colorbar axes spanning the stacked plots.
# - See `panel_15` for the same figure made with two subfigures (NCL's later `panel_two_sets`).
