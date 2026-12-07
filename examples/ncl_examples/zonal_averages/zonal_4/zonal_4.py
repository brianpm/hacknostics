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
# # zonal_4: the section with a hybrid-level y axis
#
# Python version of NCL's [`zonal_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/zonal_4.ncl)
# (gallery page: [Zonal Averages](https://www.ncl.ucar.edu/Applications/zonal.shtml)).
#
# **Concepts illustrated**
# - Giving the contour plot its own x and y coordinates (`sfXArray`, `sfYArray`), here `eta = (hyam + hybm)*P0/100`
# - Reversed axes; an irregular y axis
#
# Temperature `T(lev, lat, lon)` from `atmos.nc`, averaged over longitude. Tiers: UXarray → xarray → numpy.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux

from hackn.data import open_dataset
from hackn.ncl_style import lat_formatter, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("atmos.nc", decode_times=False)
T = ds["T"].isel(time=0)
lat = ds["lat"].values
eta = (ds["hyam"] + ds["hybm"]) * ds["P0"] / 100      # NCL: eta = (a+b)*p/100
y = eta.values

# %% [markdown]
# ## Tiers
# NCL's `dim_avg_Wrap` averages the rightmost dimension and keeps the coordinates. UXarray applies `zonal_mean` to every level at once
# because the level is just a leading dimension next to `n_face`.

# %%
grid = ux.Grid.from_structured(lon=ds["lon"].values, lat=lat)
uT = ux.UxDataArray(T.stack(n_face=("lat", "lon")).transpose("lev", "n_face").values, dims=["lev", "n_face"], uxgrid=grid, name="T")
z_ux = uT.zonal_mean(lat=lat).transpose("lev", "latitudes")       # UXarray
z_xr = T.mean("lon")                                              # xarray
z_np = T.values.mean(axis=-1)                                     # numpy
np.testing.assert_allclose(z_ux.values, z_xr.values, atol=1e-3)
np.testing.assert_allclose(z_xr.values, z_np, rtol=1e-5)
print("zonal means agree;", z_np.shape, "| T from", z_np.min().round(1), "to", z_np.max().round(1), "K")

# %% [markdown]
# ## Plot 1: NCL look
# The levels are drawn equally spaced and labelled with their `eta` values, which is how this notebook reads NCL's irregular axis (not checked against the gallery image). NCL draws labelled black contour lines (no fill) at "nice" levels.

# %%
levels = np.arange(np.floor(z_np.min() / 10) * 10, z_np.max() + 10, 10)
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 6))
    yy = np.arange(len(y)) if "irregular" in ("index", "irregular") else y
    cs = ax.contour(lat, yy, z_np, levels=levels, colors="black", linewidths=0.8)
    ax.clabel(cs, fmt="%g", fontsize=8)
    if "irregular" == "irregular":
        ax.set_yticks(np.arange(0, len(y), 3), [f"{v:.0f}" for v in y[::3]])
        ax.tick_params(axis="y", which="minor", left=False, right=False)
    if "irregular" == "log":
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%g"))
    ax.invert_yaxis()
    ax.invert_xaxis()
    ax.set_xlabel("latitude" if True else "lat")
    ax.set_ylabel("eta x 1000")
    ncl_titles(ax, left="temperature", right="K")
    fig.savefig(FIG / "zonal_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Filled colour plus a few labelled lines.** Colour shows the structure at a glance; the lines give values.
# - **Pressure (log) on y, south to north on x**, the conventional orientation; NCL's reversed latitude axis makes the reader mirror the plot.
# - The y axis is labelled as pressure: `eta` is a nominal pressure in hPa (surface pressure 1000).

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
cf = ax.contourf(lat, y, z_np, levels=np.arange(levels[0], levels[-1] + 1, 5), cmap="magma")
cs = ax.contour(lat, y, z_np, levels=levels[::2], colors="white", linewidths=0.6)
ax.clabel(cs, fmt="%g", fontsize=8)
ax.set_yscale("log")
ax.set_ylim(y.max(), y.min())
ax.set_yticks([t for t in (1000, 500, 200, 100, 50, 20, 10, 5) if y.min() <= t <= y.max()])
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%g"))
ax.minorticks_off()
ax.xaxis.set_major_formatter(lat_formatter())
ax.set_xticks(np.arange(-90, 91, 30))
ax.set(xlabel="Latitude", ylabel="Pressure (hPa, nominal)")
ax.set_title("Zonal mean temperature", loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, label="K")
fig.savefig(FIG / "zonal_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `sfXArray`/`sfYArray` are just the first two arguments of `contour`; `trXReverse`/`trYReverse` → `invert_xaxis`/`invert_yaxis`.
# - Hybrid levels are not pressures: the real pressure is `hyam*P0 + hybm*PS` and varies by column. `eta` (with `PS = P0`) is a nominal value, used for the axis only; averaging along model levels is not the same as averaging on pressure surfaces.
