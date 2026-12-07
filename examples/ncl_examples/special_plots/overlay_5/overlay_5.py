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
# # overlay_5: pattern shading overlaid on filled contours
#
# Python version of NCL's [`overlay_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_5.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying shaded contours on filled contours (`overlay`)
# - Filling only the low and high ranges of the second field with patterns (`gsn_contour_shade`: stipple below -8, lines above 4)
# - Generating dummy data using `generate_2d_array`; flipping it with `data2(::-1,:)`
#
# **The data are synthetic.** NCL's `generate_2d_array` cannot be reproduced; `hackn.ncl_funcs.generate_2d_array` makes a smooth
# field of highs and lows with the same arguments (number of extrema, data range, seed, shape). The pictures look alike in kind, but the
# numbers are not NCL's.
# Two 129 x 129 fields on an index grid, so there is no UXarray tier. Tiers: xarray → numpy.

# %%
import warnings
from pathlib import Path

import cmaps
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.contour import nice_mnmxintvl
from hackn.ncl_funcs import generate_2d_array
from hackn.ncl_style import ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
plt.rcParams["hatch.linewidth"] = 0.6


def ncl_levels(a, n=16):
    """NCL's default contour levels: nice_mnmxintvl(min, max, 16), rounded inwards."""
    lo, hi, sp = nice_mnmxintvl(float(np.min(a)), float(np.max(a)), n, False)
    return np.arange(lo, hi + sp / 2, sp)

d1 = generate_2d_array(10, 12, -20.0, 17.0, 0, (129, 129))
d2 = generate_2d_array(13, 13, -25.0, 15.0, 1, (129, 129))[::-1, :]          # NCL: data2 = data2(::-1,:)
f1 = xr.DataArray(d1, dims=("y", "x"), name="data1")
f2 = xr.DataArray(d2, dims=("y", "x"), name="data2")
LOW, HIGH = -8.0, 4.0

# %% [markdown]
# ## Tiers
# How much of the domain does each pattern cover, and how does the filled field differ underneath? (Mean of field 1 under the stipple,
# under the lines, and elsewhere.)

# %%
low_xr, high_xr = f2 < LOW, f2 > HIGH
res_xr = [float(low_xr.mean()), float(high_xr.mean()), float(f1.where(low_xr).mean()), float(f1.where(high_xr).mean()),
          float(f1.where(~(low_xr | high_xr)).mean())]
low_np, high_np = d2 < LOW, d2 > HIGH
res_np = [low_np.mean(), high_np.mean(), d1[low_np].mean(), d1[high_np].mean(), d1[~(low_np | high_np)].mean()]
np.testing.assert_allclose(res_xr, res_np, rtol=1e-12)
print("stippled (<-8) {:.1%}, lined (>4) {:.1%}; field 1 mean under them {:.2f}, {:.2f}, elsewhere {:.2f}".format(*res_np))

# %% [markdown]
# ## Plot 1: NCL look
# `testcmap` with NCL's default levels for field 1; field 2 has no fill, only its contour lines, plus the two patterns
# (NCL pattern 17 = stipple dots below -8, pattern 2 = vertical lines above 4).

# %%
lev1, lev2 = ncl_levels(d1), ncl_levels(d2)
cols = ncl_palette(np.asarray(cmaps.testcmap.colors), len(lev1) + 1)
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 8.5))
    cf = ax.contourf(d1, levels=lev1, colors=cols, extend="both")
    ax.contour(d2, levels=lev2, colors="black", linewidths=0.6)
    ax.contourf(d2, levels=[d2.min() - 1, LOW], colors="none", hatches=["..."])
    ax.contourf(d2, levels=[HIGH, d2.max() + 1], colors="none", hatches=["||"])
    ax.set_aspect("equal")
    fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.9, pad=0.06, drawedges=True)
    ncl_titles(ax, main="Overlaying shaded contours on filled contours")
    fig.savefig(FIG / "overlay_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A diverging palette centred on zero** for field 1, which has positive and negative values; `testcmap` is a rainbow with no midpoint.
# - **Only the two shaded regions of field 2**, outlined, with a legend that says what each pattern means. NCL also draws all of field 2's
#   contour lines, which compete with the colour boundaries of field 1.
# - Light hatching drawn in dark grey, so the colours underneath stay readable.

# %%
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
fig, ax = plt.subplots(figsize=(6.6, 6.4), layout="constrained")
lev = np.arange(-20, 18, 2.5)
cf = ax.contourf(d1, levels=lev, cmap="RdBu_r", norm=TwoSlopeNorm(0, -20, 20), extend="both")
plt.rcParams["hatch.color"] = "0.15"
ax.contourf(d2, levels=[d2.min() - 1, LOW], colors="none", hatches=["...."])
ax.contourf(d2, levels=[HIGH, d2.max() + 1], colors="none", hatches=["///"])
ax.contour(d2, levels=[LOW, HIGH], colors="0.15", linewidths=0.9)
ax.set_aspect("equal")
ax.set(xticks=[], yticks=[])
ax.legend(handles=[Patch(facecolor="white", edgecolor="0.15", hatch="....", label="field 2 < −8"),
                   Patch(facecolor="white", edgecolor="0.15", hatch="///", label="field 2 > 4")],
          loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False, ncols=2)
fig.colorbar(cf, ax=ax, shrink=0.75, label="field 1", location="right")
ax.set_title("Field 1 (colours) with the extremes of field 2", loc="left", fontweight="bold")
fig.savefig(FIG / "overlay_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_contour_shade(plot, -8, 4, opt)` with `gsnShadeFillType = "pattern"` → two `contourf` calls with `colors="none"` and `hatches`
#   (`hackn.contour.shade` wraps this). NCL pattern indices have no direct matplotlib names: 17 (stipple) ≈ `"..."`, 2 (vertical lines) ≈ `"||"`.
# - `overlay(plot1, plot2)` → drawing both into one axes.
