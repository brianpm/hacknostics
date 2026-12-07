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
# # zonal_7: attaching a custom zonal-mean panel
#
# Python version of NCL's [`zonal_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/zonal_7.ncl)
# (gallery page: [Zonal Averages](https://www.ncl.ucar.edu/Applications/zonal.shtml)).
#
# **Concepts illustrated**
# - `gsn_csm_attach_zonal_means`: a separate call that attaches the zonal-mean panel, so its axis (range, tick positions, label colour, width) is set independently
#
# Same data as `zonal_3`. Here the x ticks of the side panel are explicit (240, 273.15, 315) in blue. Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux

from hackn.data import open_dataset
from hackn.maps import map_with_zonal, match_height, ux_cells
from hackn.ncl_style import lat_formatter, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("83.nc", decode_times=False)
ts = ds["TS"].isel(time=0)
lat = ds["lat"].values
grid = ux.Grid.from_structured(lon=ds["lon"].values, lat=lat)
def to_ux(a):
    return ux.UxDataArray(a.stack(n_face=("lat", "lon")).transpose(..., "n_face").values if "lat" in a.dims else a.values,
                          dims=[d for d in a.dims if d not in ("lat", "lon")] + ["n_face"], uxgrid=grid, name=a.name, attrs=a.attrs)
uts = to_ux(ts)

# %% [markdown]
# ## Tiers
# NCL's `dim_avg` over the rightmost dimension (longitude). UXarray's `zonal_mean(lat=...)` integrates the cells that cross each latitude circle:
# on an MPAS or HEALPix mesh that is the only way to get a zonal mean, on this regular grid it agrees with the plain longitude mean.

# %%
zave_ux = uts.zonal_mean(lat=lat).rename(latitudes="lat")      # UXarray
zave_xr = ts.mean("lon")                                       # xarray
zave_np = ts.values.mean(axis=-1)                              # numpy
np.testing.assert_allclose(zave_ux.values, zave_xr.values, atol=1e-3)
np.testing.assert_allclose(zave_xr.values, zave_np, rtol=1e-5)
print("zonal means agree; range", float(zave_np.min()), "to", float(zave_np.max()), ts.attrs.get("units"))

# %% [markdown]
# ## Plot 1: NCL look

# %%
levels = np.arange(np.floor(float(ts.min()) / 5) * 5, float(ts.max()) + 5, 5)
palette = np.asarray(cmaps.BlAqGrYeOrRe.colors)
with ncl_style():
    fig, ax, zax = map_with_zonal(ts, levels, palette, "Zonal Average", zonal_xlim=(240, 315), zonal_ref=273.15,
                                  zonal_ticks=[240, 273.15, 315], left=ts.attrs["long_name"], right=ts.attrs["units"], label_stride=2)
    zax.set_xticklabels(["240", "273.15", "315"], fontsize=7, color="blue")
    fig.savefig(FIG / "zonal_7_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A zonal panel that is a plot of its own**: labelled, with the same latitude ticks as the map, and the reference value written next to the line instead of crammed onto the axis.

# %%
fig = plt.figure(figsize=(10, 4.4), layout="constrained")
gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.2])
ax = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
zax = fig.add_subplot(gs[1])
pc = ux_cells(ax, uts, "magma", float(ts.min()), float(ts.max()))
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.2")
ax.spines["geo"].set_visible(False)
ax.set_yticks(np.arange(-60, 61, 30), crs=ccrs.PlateCarree())
ax.yaxis.set_major_formatter(lat_formatter())
ax.set_title("Surface temperature", loc="left", fontweight="bold")
zax.plot(zave_np, lat, color="#b2182b", lw=1.6)
zax.axvline(273.15, color="0.6", lw=0.8, ls="--")
zax.text(273.15 + 1, -85, "0 °C", fontsize=8, color="0.4")
zax.set(ylim=(-90, 90), xlim=(240, 315), yticks=np.arange(-60, 61, 30), xlabel="Zonal mean (K)")
zax.yaxis.set_major_formatter(lat_formatter())
zax.yaxis.tick_right()
for s in ("top", "left"):
    zax.spines[s].set_visible(False)
fig.colorbar(pc, ax=ax, orientation="horizontal", shrink=0.6, pad=0.03, label="Surface temperature (K)")
match_height(fig, ax, zax)
fig.savefig(FIG / "zonal_7_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL needs two calls (`gsn_csm_contour_map` with `gsnDraw = False`, then `gsn_csm_attach_zonal_means`) to get independent resources; with matplotlib both panels are just axes, so every setting is already independent.
