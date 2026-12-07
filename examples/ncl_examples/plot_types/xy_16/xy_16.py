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
# # xy_16: profile plot with legend and log axis
#
# Python version of NCL's [`xy_16.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_16.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Plotting several profiles against a reversed vertical axis with a legend, then on a log axis with explicit labels
# - Adding a reference line at zero
#
# `U` from `atmos.nc` at four latitudes, lon 0, time 0. Tiers: xarray → numpy → pandas → polars (the last two hold the
# four profiles as a table).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.data import open_dataset
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("atmos.nc", decode_times=False)
lev = ds["lev"].values
lats = [20, 30, 40, 50]
names = [f"{l}N" for l in lats]

# %% [markdown]
# ## Tiers

# %%
data_xr = np.stack([ds["U"].isel(time=0).sel(lat=l, lon=0, method="nearest").values for l in lats])
li = [np.abs(ds["lat"].values - l).argmin() for l in lats]
data_np = ds["U"].values[0][:, li, 0].T
np.testing.assert_array_equal(data_xr, data_np)

df_pd = pd.DataFrame(data_np.T, columns=names).assign(lev=lev)
df_pl = pl.DataFrame({"lev": lev, **{n: data_np[i] for i, n in enumerate(names)}})
np.testing.assert_array_equal(df_pd[names].to_numpy(), df_pl.select(names).to_numpy())
print("nearest latitudes:", ds["lat"].values[li].round(1))

# %% [markdown]
# ## Plot 1: NCL look
# NCL's legend is a box-less list in the upper right; the second frame uses a log axis with ticks at the listed pressures.

# %%
def ncl_prof(log):
    fig, ax = plt.subplots(figsize=(7, 7))
    for row, n, c in zip(data_np, names, ["black", "red", "blue", "green"]):
        ax.plot(row, lev, color=c, label=n)
    ax.axvline(0, color="black", lw=0.8)
    if log:
        ax.set_yscale("log")
        ticks = [1000, 700, 500, 400, 300, 200, 100, 50, 30, 10, 5, 1]
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.set_ylim(1000, 1)
        ax.minorticks_off()
        ax.xaxis.set_minor_locator(plt.matplotlib.ticker.AutoMinorLocator())
    else:
        ax.invert_yaxis()
    ax.legend(loc="upper right", frameon=False)
    ncl_titles(ax, main="Profile Plot")
    return fig

with ncl_style():
    ncl_prof(False).savefig(FIG / "xy_16_ncl_a.png")
    ncl_prof(True).savefig(FIG / "xy_16_ncl_b.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Direct labels at the line ends** replace the legend: no looking back and forth.
# - **Sequential colours** for an ordered quantity (latitude) instead of black/red/blue/green.
# - Log pressure axis, the zero line in light grey, no frame.

# %%
cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(names)))
fig, ax = plt.subplots(figsize=(5, 5.5), layout="constrained")
ax.axvline(0, color="0.75", lw=0.8)
for row, n, c in zip(data_np, names, cols):
    ax.plot(row, lev, color=c, lw=1.6)
    k = np.nanargmax(row)
    ax.annotate(n, (row[k], lev[k]), xytext=(4, -2), textcoords="offset points", color=c, fontsize=9)
ax.set_yscale("log")
ax.set_ylim(1000, lev.min())
ax.set_yticks([1000, 500, 200, 100, 50, 20, 10, 5], ["1000", "500", "200", "100", "50", "20", "10", "5"])
ax.minorticks_off()
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="U (m/s)", ylabel="Pressure (hPa)")
ax.set_title("Zonal wind at 0°E, by latitude", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_16_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `xyExplicitLegendLabels` + `pmLegend*` → `label=` per line and `ax.legend(loc=...)`.
# - `xyYStyle = "Log"` + `tmYLValues`/`tmYLLabels` → `set_yscale("log")` + `set_yticks(values, labels)`.
# - `gsn_polyline(..., (/0,0/), (/0,1000/))` (a vertical reference line) → `ax.axvline(0)`.
