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
# # xy_15: turn off borders and tick marks on selected sides
#
# Python version of NCL's [`xy_15.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_15.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Removing the top and right borders and ticks, and drawing ticks inward
#
# Same profile as `xy_1`. Tiers: xarray → numpy.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hackn.data import open_dataset
from hackn.ncl_style import lat_formatter, ncl_style

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("uv300.nc")
lat = ds["lat"].values
y_xr = ds["U"].isel(time=0).sel(lon=82, method="nearest").values
y_np = ds["U"].values[0, :, np.abs(ds["lon"].values - 82).argmin()]
np.testing.assert_array_equal(y_xr, y_np)

# %% [markdown]
# ## Plot 1: NCL look
# `tmXTOn`/`tmYROn = False` → `top=False`/`right=False` on tick params, and `tmXTBorderOn`/`tmYRBorderOn = False` → hide the spines.
# `tmXBMajorOutwardLengthF = 0` makes the bottom ticks point in.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(lat, y_np, color="black")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", which="both", top=False, direction="in")
    ax.tick_params(axis="y", which="both", right=False)
    ax.xaxis.set_major_formatter(lat_formatter())
    fig.savefig(FIG / "xy_15_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# That *is* the "better" style in miniature, so the improved plot goes a step further:
# - **Detach the axes** (`spines.set_position(("outward", 6))`) so the line never touches an axis, and trim the spines to the data range.
# - Light y gridlines in place of minor ticks, and a title in place of nothing.

# %%
fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
ax.plot(lat, y_np, color="#0072B2", lw=1.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_position(("outward", 6))
ax.spines["bottom"].set_bounds(lat.min(), lat.max())
ax.yaxis.grid(True, color="0.9", lw=0.8)
ax.set_axisbelow(True)
ax.xaxis.set_major_formatter(lat_formatter())
ax.set(xlabel="Latitude", ylabel="U (m/s)")
ax.set_title("Zonal wind at 82°E, 300 hPa", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_15_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's `tm*On` and `tm*BorderOn` resources are two things in matplotlib: tick visibility (`tick_params`) and spines (`spines[...].set_visible`).
# - The `ncl_style()` context sets ticks on all four sides, so here they are switched off explicitly.
