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
# # xy_14: label a line
#
# Python version of NCL's [`xy_14.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_14.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Labelling a curve directly (`xyLabelMode = "Custom"`)
#
# The same latitude profile of U at 82E as `xy_1`. Tiers: xarray → numpy.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hackn.data import open_dataset
from hackn.ncl_style import lat_formatter, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("uv300.nc")
lat = ds["lat"].values
y_xr = ds["U"].isel(time=0).sel(lon=82, method="nearest").values
y_np = ds["U"].values[0, :, np.abs(ds["lon"].values - 82).argmin()]
np.testing.assert_array_equal(y_xr, y_np)

# %% [markdown]
# ## Plot 1: NCL look
# NCL writes the label at the end of the line (red, large). `ax.annotate` with `xytext` offset does the same.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(lat, y_np, color="black")
    ax.annotate("label", (lat[-1], y_np[-1]), xytext=(4, 0), textcoords="offset points", color="red", fontsize=14,
                va="center", annotation_clip=False)
    ax.xaxis.set_major_formatter(lat_formatter())
    ncl_titles(ax, main="Label a Line")
    fig.savefig(FIG / "xy_14_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The label says something.** "label" is NCL's placeholder; here the curve is named by what it is.
# - **Label at the line, not past the frame.** It sits next to the line's maximum, in the line's own colour, and the
#   y axis carries the unit. With one curve a legend is unnecessary; with several, direct labels still beat one.

# %%
i = y_np.argmax()
fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
ax.plot(lat, y_np, color="#0072B2", lw=1.8)
ax.annotate("U at 300 hPa, 82°E", (lat[i], y_np[i]), xytext=(8, 4), textcoords="offset points", color="#0072B2")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="Latitude (degrees north)", ylabel="Zonal wind (m/s)")
fig.savefig(FIG / "xy_14_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `xyLabelMode`/`xyExplicitLabels` → `ax.annotate` (or `ax.text`) at whichever point you choose; NCL always puts the label at the line's end.
# - `ax.plot(..., label="...")` + `ax.legend()` is the matplotlib route when there are several curves.
