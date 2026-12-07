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
# # conOncon_6: contour lines on contour lines, with a legend
#
# Python version of NCL's [`conOncon_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conOncon_6.ncl)
# (gallery page: [Contouring on contours](https://www.ncl.ucar.edu/Applications/conOncon.shtml)).
#
# **Concepts illustrated**
# - Overlaying one set of dashed blue contour lines on a set of solid black ones, each with its own levels
# - Changing the dash pattern of a contour line (`cnLineDashPattern = 12`)
# - Adding a legend (`gsn_legend_ndc`) by hand
#
# Temperature at the first level from `contour.cdf` (a 33 x 36 grid over North America, 20 to 60°N, 140 to 52.5°W) at two forecast times, index 0 and 4. NCL draws it on a plain axes of longitude and latitude, not a map. Tiers: UXarray → xarray → numpy, on the area-weighted mean temperature of each time and their difference.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.contour import lines, nice_levels
from hackn.data import open_dataset
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
ds = open_dataset("contour.cdf", decode_times=False)
T1, T5 = ds["T"].isel(frtime=0, level=0), ds["T"].isel(frtime=4, level=0)
print(dict(T1.sizes), f"lat {float(ds.lat.min()):g} to {float(ds.lat.max()):g}, lon {float(ds.lon.min()):g} to {float(ds.lon.max()):g}; T {float(T1.min()):.0f} to {float(T1.max()):.0f} K and {float(T5.min()):.0f} to {float(T5.max()):.0f} K")

# %% [markdown]
# ## Tiers
# Area-weighted mean temperature of the two times, and of their difference (the mean is linear, so the three results must agree on `T5 - T1` too).

# %%
m1, m5, md = (area_mean_tiers(a) for a in (T1, T5, T5 - T1))
for name, m in (("T(0)", m1), ("T(4)", m5), ("T(4) - T(0)", md)):
    np.testing.assert_allclose(m[1], m[2], rtol=1e-9)
    np.testing.assert_allclose(m[0], m[1], rtol=2e-3, atol=2e-2)
    print(f"mean {name}: UXarray {m[0]:.3f}, xarray {m[1]:.3f}, numpy {m[2]:.3f} K")
np.testing.assert_allclose(md[1], m5[1] - m1[1], atol=1e-9)

# %% [markdown]
# ## Plot 1: NCL look
# The first set is black and solid, the second blue and dashed (NCL dash pattern 12, drawn here as a long-dash line; the exact pattern is not reproduced); both are twice as thick as the default. Each has its own automatic levels (`nice_levels`) because
# NCL chooses levels per plot. The legend is built by hand with two line entries, as `gsn_legend_ndc` does.

# %%
from matplotlib.lines import Line2D
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cs1 = ax.contour(T1.lon, T1.lat, T1.values, levels=nice_levels(T1.values), colors="black", linewidths=1.6)
    ax.clabel(cs1, fmt="%g", fontsize=7)
    cs2 = ax.contour(T5.lon, T5.lat, T5.values, levels=nice_levels(T5.values), colors="blue", linewidths=1.6, linestyles=[(0, (6, 3))])
    ax.clabel(cs2, fmt="%g", fontsize=7)
    from hackn.ncl_style import lat_formatter, lon_formatter
    ax.yaxis.set_major_formatter(lat_formatter()); ax.xaxis.set_major_formatter(lon_formatter())
    ax.tick_params(top=True, right=True, direction="out", length=5)
    ncl_titles(ax, main="Contour on Contour w/ Legend")
    ax.legend(handles=[Line2D([], [], color="black", lw=1.6), Line2D([], [], color="blue", lw=1.6, ls=(0, (6, 3)))], labels=["time=0", "time=4"],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    fig.savefig(FIG / "conOncon_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Show the difference.** The question behind two sets of lines for two times is "what changed", and two sets of dense lines make the eye compare line positions by hand. The change `T(4) - T(0)` is shaded with a diverging palette centred on zero, and the two temperature fields are drawn lightly on top.
# - **Colour-blind-safe line colours** (dark blue and orange) in place of black and blue, and the same solid/dashed distinction, with the legend inside the axes.
# - Real map proportions: an equal-aspect longitude/latitude plot would be more faithful still, but the data have only a 36 x 33 grid so the default aspect is kept.

# %%
diff = T5 - T1
lim = np.ceil(float(np.abs(diff).max()) / 2) * 2
fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
cf = ax.contourf(diff.lon, diff.lat, diff.values, levels=np.arange(-lim, lim + 1, 2), cmap="RdBu_r")
c1 = ax.contour(T1.lon, T1.lat, T1.values, levels=nice_levels(T1.values), colors="#08306b", linewidths=1.0)
c2 = ax.contour(T5.lon, T5.lat, T5.values, levels=nice_levels(T5.values), colors="#b35806", linewidths=1.2, linestyles=[(0, (6, 3))])
ax.clabel(c1, fmt="%g", fontsize=7); ax.clabel(c2, fmt="%g", fontsize=7)
ax.yaxis.set_major_formatter(lat_formatter()); ax.xaxis.set_major_formatter(lon_formatter())
ax.legend(handles=[Line2D([], [], color="#08306b", lw=1.2), Line2D([], [], color="#b35806", lw=1.2, ls=(0, (6, 3)))], labels=["T, time=0 (K)", "T, time=4 (K)"], loc="lower left", framealpha=0.9)
fig.colorbar(cf, ax=ax, label="T(4) - T(0) (K)")
ax.set_title("Temperature at the first level, and its change from time 0 to 4", loc="left", fontweight="bold", fontsize=10)
fig.savefig(FIG / "conOncon_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_legend_ndc` with `lgLineColors`, `lgDashIndexes` → `ax.legend` with `Line2D` handles built to match the contour styles.
# - `cnLineDashPattern = 12` → a custom dash tuple `(0, (6, 3))`; NCL's pattern 12 was not looked up.
# - `res@vpYF = 0.85` (moves the plot up to make room for the legend) → the legend is placed below the axes.
# - The temperatures are in K (`degK`); the plot labels are the contour values themselves.
