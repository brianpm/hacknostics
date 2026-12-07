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
# # title_1: positioning titles
#
# Python version of NCL's [`title_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/title_1.ncl)
# (gallery page: [Titles](https://www.ncl.ucar.edu/Applications/title.shtml)).
#
# **Concepts illustrated**
# - Main and axis titles (`tiMainString`, `tiXAxisString`, `tiYAxisString`), then moving and justifying them
#
# 300 hPa zonal wind from `uv300.nc` along one longitude. Tiers: xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uxarray as ux
import xarray as xr
from cartopy.util import add_cyclic_point

from hackn.data import fetch, open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import lat_formatter, lon_formatter, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

from hackn.contour import lines, nice_levels, pressure_axis, shade

ds = open_dataset("uv300.nc", decode_times=False)
u = ds["U"].isel(time=0, lon=8).load()
lat = u.lat.values

# %% [markdown]
# ## Tiers
# One meridian: a 1-D profile, so xarray and numpy only.

# %%
np.testing.assert_array_equal(u.values, ds["U"].values[0, :, 8])
print(f"U at longitude {float(u.lon):.2f}: {float(u.min()):.1f} to {float(u.max()):.1f} m/s")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax in axs:
        ax.plot(lat, u, color="black")
    axs[0].set(title="This is the main title", xlabel="This is the X Axis title", ylabel="This is the Y Axis title")
    axs[1].set_title("Main title left-justified", loc="left")
    axs[1].set_xlabel("X Axis title right justified", loc="right")
    axs[1].yaxis.set_label_position("right")
    axs[1].set_ylabel("Y Axis title left justified on right side", loc="bottom")
    fig.savefig(FIG / "title_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **One title that states what the plot shows**, left-aligned where reading starts, and axis labels with units.
#   Several competing sub-titles make the reader hunt.

# %%
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.axhline(0, color="0.8", lw=0.8)
ax.plot(lat, u, color="#0072B2", lw=1.8)
ax.set_xlim(-90, 90)
ax.set_xticks(np.arange(-90, 91, 30))
ax.xaxis.set_major_formatter(lat_formatter())
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_ylabel("Zonal wind (m s⁻¹)")
ax.set_title(f"300 hPa zonal wind along {abs(float(u.lon)):.0f}°{'W' if u.lon < 0 else 'E'}", loc="left", fontweight="bold")
fig.savefig(FIG / "title_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `tiMainJust`/`tiMainPosition` → the `loc=` argument of `set_title` / `set_xlabel` / `set_ylabel`.
