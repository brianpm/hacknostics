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
# # xy_12: highlight part of a line
#
# Python version of NCL's [`xy_12.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_12.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Highlighting part of a curve, two ways: draw it as a second line, or add a shaded polygon (`gsn_add_polygon`)
#
# Zonal wind (`uv300.nc`) against latitude at one longitude. Tiers: xarray → numpy (a single line, so no UXarray).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hackn.data import open_dataset
from hackn.ncl_style import lat_formatter, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("uv300.nc")
u = ds["U"].isel(time=0)
lat = ds["lat"].values
label = f"{u.attrs.get('long_name', 'U')} {u.attrs.get('units', '')}"

# %% [markdown]
# ## Tiers
# NCL's `u_split(:,:,6)` is longitude index 6; `u(:,{60})` is the value at longitude 60.
# NCL's index range `5:20` is inclusive at both ends, so `5:21` in Python.

# %%
line6_xr = u.isel(lon=6).values
line60_xr = u.sel(lon=60, method="nearest").values

U = ds["U"].values[0]                       # numpy: (lat, lon)
line6_np = U[:, 6]
line60_np = U[:, np.abs(ds["lon"].values - 60).argmin()]
np.testing.assert_array_equal(line6_xr, line6_np)
np.testing.assert_array_equal(line60_xr, line60_np)

hi = slice(5, 21)                           # NCL 5:20
# %% [markdown]
# ## Plot 1: NCL look
# Frame 1: the same curve drawn twice, the highlighted section thick red. Frame 2: the full curve with a salmon polygon
# ±2 around the section (the polygon is drawn first, so the line stays on top, NCL's `tfPolyDrawOrder = "Predraw"`).

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(lat, line6_np, color="black", lw=1, zorder=1)
    ax.plot(lat[hi], line6_np[hi], color="red", lw=3, zorder=2)
    ax.set(ylabel=label)
    ax.xaxis.set_major_formatter(lat_formatter())
    ncl_titles(ax, main="Highlight Part of a Line")
    fig.savefig(FIG / "xy_12_ncl_a.png")

    k = np.arange(5, 25)                    # NCL: length=20 points starting at index 5
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.fill_between(lat[k], line60_np[k] - 2, line60_np[k] + 2, color="salmon", lw=0, zorder=0)
    ax.plot(lat, line60_np, color="black", lw=1)
    ax.set(ylabel=label)
    ax.xaxis.set_major_formatter(lat_formatter())
    ncl_titles(ax, main="Highlight Part of a Line")
    fig.savefig(FIG / "xy_12_ncl_b.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Grey for context, one strong colour for the part that matters.** The highlighted section is labelled on the
#   plot, so no caption is needed to say what red means.
# - A shaded latitude band marks the same range on the x axis, instead of a separate polygon hugging the curve.

# %%
fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
ax.axvspan(lat[5], lat[20], color="#fee0d2", lw=0)
ax.plot(lat, line60_np, color="0.6", lw=1.2)
ax.plot(lat[hi], line60_np[hi], color="#cb181d", lw=2.2)
ax.text(lat[12], line60_np[hi].max() + 1.5, "highlighted range", ha="center", color="#cb181d", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="Latitude (degrees north)", ylabel=label)
ax.set_title("Zonal wind at 60°E", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_12_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL splits the curve into two series padded with missing values; matplotlib just plots a slice twice.
# - `gsn_add_polygon` → `fill_between` (no need to build a closed `xp`/`yp` outline by hand).
# - NCL index ranges (`5:20`) include the end; Python slices (`5:21`) do not.
