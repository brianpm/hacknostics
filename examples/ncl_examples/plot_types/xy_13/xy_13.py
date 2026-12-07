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
# # xy_13: error bars
#
# Python version of NCL's [`xy_13.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_13.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Drawing error bars by hand over an XY plot (`gsn_add_polyline`, `gsn_add_polymarker`)
#
# Meridional wind `V` from `uv300.nc` along latitude at longitude index 30. The error bars are made-up (+1.5 / -1.0), as in NCL.
# Tiers: xarray → numpy.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hackn.data import open_dataset
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("uv300.nc")
v_xr = ds["V"].isel(time=0, lon=30)
v_np = ds["V"].values[0, :, 30]
np.testing.assert_array_equal(v_xr.values, v_np)
t = np.arange(v_np.size)
up, dn = v_np + 1.5, v_np - 1.0
label = f"{v_xr.attrs.get('long_name', 'V')} {v_xr.attrs.get('units', '')}"
print(v_np.size, "points; lon =", float(v_xr["lon"]))

# %% [markdown]
# ## Plot 1: NCL look
# NCL loops over the points to add a marker and a line each. matplotlib does it in one call with `errorbar`
# (asymmetric errors are `yerr=[below, above]`, both positive).

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(t, v_np, color="black", lw=1)
    ax.errorbar(t, v_np, yerr=[v_np - dn, up - v_np], fmt="o", color="black", mfc="none", ms=7, capsize=0, lw=1)
    ax.set_ylabel(label)
    ncl_titles(ax, main="Example of error bars")
    fig.savefig(FIG / "xy_13_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Caps and a light colour** make the error bars read as uncertainty, not as extra data.
# - **Markers small and filled**; the connecting line is faint, since the points are samples along latitude.
# - **x axis in latitude**, not the index. The y label has units. And the error bar is flagged as illustrative, as
#   it is not an estimate of anything.

# %%
lat = ds["lat"].values
fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
ax.errorbar(lat, v_np, yerr=[v_np - dn, up - v_np], fmt="o", ms=3.5, color="#0072B2", ecolor="#9ecae1", elinewidth=1.2, capsize=2)
ax.axhline(0, color="0.7", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="Latitude (degrees north)", ylabel=label)
ax.set_title("V at one longitude, with illustrative error bars", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_13_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - A loop of `gsn_add_polyline` + `gsn_add_polymarker` → `ax.errorbar`. `yerr` is *distance* from the point, not the end points.
# - `gsn_csm_y` plots against the index, as `np.arange` does here.
