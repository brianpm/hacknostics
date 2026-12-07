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
# # panel_24: six XY plots whose axis labels differ in width
#
# Python version of NCL's [`panel_24.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_24.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling six plots on a page
# - Selecting a plot on which to base the scale factor for paneled plots (`gsnPanelScalePlotIndex`)
#
# Six series of 50 uniform random numbers on very different scales (0 to 1, -5 to 5, 100000 to 500000, ...). `random_uniform` in NCL cannot be reproduced, so
# numpy's seeded generator is used; the series are different numbers with the same ranges. `gsn_panel` sizes all plots like the first (or a chosen) plot, so
# plots whose tick labels are wider can spill out of their area. Tiers: xarray → numpy (these are 1-D series).
#
# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.ncl_style import ncl_style

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

npts, nplots = 50, 6
ybeg = np.array([0.00001, -5, 100000, 0, 10, 100])
yend = np.array([1.00000, 5, 500000, 20, 50, 200])
rng = np.random.default_rng(24)
y = rng.uniform(ybeg[:, None], yend[:, None], size=(nplots, npts))

# %% [markdown]
# ## Tiers
# Each series should have a mean near the middle of its range. With 50 points the sampling error of a uniform mean is (range / sqrt(12)) / sqrt(50), so the
# test allows four of those.

# %%
da = xr.DataArray(y, dims=("plot", "i"))
np.testing.assert_allclose(da.mean("i").values, y.mean(axis=1))
np.testing.assert_allclose(da.max("i").values, y.max(axis=1))
se = (yend - ybeg) / np.sqrt(12) / np.sqrt(npts)
assert np.all(np.abs(y.mean(axis=1) - (ybeg + yend) / 2) < 4 * se)
print("means", np.round(y.mean(axis=1), 4))

# %% [markdown]
# ## Plot 1: NCL look
# Two frames, as in NCL: all six plots are the same size and are placed on a 3 x 2 grid whose left margin is sized for the labels of one plot. On the left the margin fits the first plot's short labels, so the
# six-digit labels of plot 3 (blue) run off the page; on the right it fits plot 3's labels and everything shrinks to make room. In NCL the second frame uses `gsnPanelScalePlotIndex = 2`.

# %%
def xy_panel(sf, left):
    """Six equal axes on a 3 x 2 grid, with `left` = the margin (figure fraction) reserved for the left column's labels."""
    w = (0.97 - left - 0.12) / 2
    for i in range(nplots):
        r, c = divmod(i, 2)
        ax = sf.add_axes([left + c * (w + 0.12), 0.70 - r * 0.30, w, 0.2])
        col = "blue" if i == 2 else "black"
        ax.plot(y[i], color=col, lw=1)
        ax.tick_params(axis="y", colors=col, labelsize=7)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlim(0, npts - 1)


with ncl_style():
    fig = plt.figure(figsize=(11, 7))
    a, b = fig.subfigures(1, 2)
    xy_panel(a, 0.03)
    a.suptitle("Scale factor based on first plot in list", fontsize=10)
    xy_panel(b, 0.17)
    b.suptitle("Scale factor based on third (largest) plot in list", fontsize=10)
    with plt.rc_context({"savefig.bbox": "standard"}):          # no tight crop, so the clipped labels show
        fig.savefig(FIG / "panel_24_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The layout engine measures the labels.** `layout="constrained"` makes room for every plot's tick labels, so no scale factor has to be chosen.
# - **Scientific notation for the large-valued plot** (`1e5` offset), which keeps its labels short, and a label for each panel saying what range it covers.

# %%
fig, axs = plt.subplots(3, 2, figsize=(8, 7), layout="constrained")
for i, ax in enumerate(axs.ravel()):
    ax.plot(y[i], color="C0" if i != 2 else "C3", lw=1.2)
    ax.set_title(f"({chr(97 + i)})  uniform {ybeg[i]:g} to {yend[i]:g}", loc="left", fontsize=9)
    ax.set_xlim(0, npts - 1)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
fig.suptitle("Constrained layout sizes every plot to fit its own labels", fontweight="bold")
fig.savefig(FIG / "panel_24_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `random_uniform(lo, hi, n)` → `np.random.default_rng(seed).uniform(lo, hi, n)`; different numbers, same ranges.
# - `gsnPanelScalePlotIndex` has no equivalent because matplotlib's layout engines measure each axes' decorations; the left frame above emulates what happens when the margin is too small.
# - `gsn_csm_y` plots against the index 0..49; `ax.plot(y)` does the same.
