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
# # overlay_9: two contour plots with different Y axes, one attached to the other
#
# Python version of NCL's [`overlay_9.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_9.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying two contour plots that are in different data spaces: a filled plot (y from 1000 to 10, reversed) and a line plot (y from 1 to 25)
# - Attaching the second plot as an annotation (`gsn_add_annotation`) after giving it the first one's viewport (`getvalues vpXF …`)
# - Labelling the second Y axis on the right (`tiYAxisSide`, `tmYRLabelsOn`); changing titles with `setvalues`
#
# **The data are synthetic.** NCL's `generate_2d_array` cannot be reproduced; `hackn.ncl_funcs.generate_2d_array` makes a smooth
# field of highs and lows with the same arguments (number of extrema, data range, seed, shape). The pictures look alike in kind, but the
# numbers are not NCL's.
# Field 1 is a 25 x 25 bullseye (as in `overlay_8`) with y from 1000 to 10, a pressure-like axis; field 2 has x 1–25 and y 1–25. Index grid,
# no UXarray tier. Tiers: xarray → numpy → scipy.

# %%
import warnings
from pathlib import Path

import cmaps
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy import stats

from hackn.ncl_funcs import generate_2d_array
from hackn.ncl_style import ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

M = 25
s = np.arange(-(M // 2), M // 2 + 1)
x = np.arange(1, M + 1)
d1 = xr.DataArray(100.0 - np.sqrt(64 * (s[:, None] ** 2 + s[None, :] ** 2)), dims=("y", "x"),
                  coords={"y": np.linspace(1000, 10, M), "x": x}, name="data1")
d2 = xr.DataArray(generate_2d_array(10, 10, -19.0, 16.0, 0, (M, M)), dims=("y", "x"), coords={"y": x, "x": x}, name="data2")

# %% [markdown]
# ## Tiers
# The overlay pairs grid point (i, j) of one field with grid point (i, j) of the other. Is there any relationship between the two at matching
# points? (Pearson correlation. Field 2 is random, so any correlation is chance. The p-value assumes 625 independent points, which two smooth
# fields are not, so it overstates the significance.)

# %%
r_xr = float(xr.corr(d1.drop_vars("y"), d2.drop_vars("y")))       # align on index, not on the unrelated y values
r_np = float(np.corrcoef(d1.values.ravel(), d2.values.ravel())[0, 1])
r_sp, pval = stats.pearsonr(d1.values.ravel(), d2.values.ravel())
np.testing.assert_allclose([r_xr, r_sp], r_np, rtol=1e-10)
print(f"r = {r_np:.3f} (p = {pval:.2f}) over {d1.size} matching points")

# %% [markdown]
# ## Plot 1: NCL look
# The second plot gets its own y axis on the right (`twinx`), with labels and title on that side; its main title is turned off and the
# first plot's title changed.

# %%
lev1 = np.arange(10, 100, 10)
cols = ncl_palette(np.asarray(cmaps.BlueYellowRed.colors), len(lev1) + 1)
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 7.5))
    cf = ax.contourf(d1.x, d1.y, d1, levels=lev1, colors=cols, extend="both")
    ax.set_ylim(1000, 10)                                         # trYReverse
    ax.tick_params(right=False, which="both")
    ax.set_ylabel("Filled contour Y axis string")
    ax2 = ax.twinx()
    cs = ax2.contour(d2.x, d2.y, d2, levels=np.arange(-18, 16, 3), colors="#68228b", linewidths=2)
    ax2.clabel(cs, fmt="%g", fontsize=8)
    ax2.set_ylim(1, 25)
    ax2.set_ylabel("Line contour Y axis string")
    fig.colorbar(cf, ax=[ax, ax2], orientation="horizontal", shrink=0.8, pad=0.08, drawedges=True)
    ncl_titles(ax, main="Overlaying two datasets w/different Y axes")
    fig.savefig(FIG / "overlay_9_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Two panels sharing only the x axis.** A second y axis invites the reader to compare heights between two unrelated scales (here, a
#   "pressure" of 500 sits at the same height as a "y" of 13 only by construction). The tiers find only a weak, chance correlation (r ≈ 0.2),
#   so nothing is lost by separating them, and each panel can be read on its own.
# - The y axis of the first panel is labelled as the decreasing quantity it is, and the bullseye uses a sequential palette.

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, layout="constrained")
cf = axs[0].contourf(d1.x, d1.y, d1, levels=lev1, cmap="magma", extend="both")
axs[0].set_ylim(1000, 10)
axs[0].set(ylabel="y of field 1 (decreasing upward)", xlabel="x")
fig.colorbar(cf, ax=axs[0], label="field 1")
cs = axs[1].contour(d2.x, d2.y, d2, levels=np.arange(-18, 16, 3), cmap="RdBu_r", linewidths=1.4)
axs[1].clabel(cs, fmt="%g", fontsize=8)
axs[1].set(ylabel="y of field 2", xlabel="x")
axs[0].set_title("Field 1 (filled)", loc="left", fontweight="bold")
axs[1].set_title("Field 2 (lines)", loc="left", fontweight="bold")
fig.savefig(FIG / "overlay_9_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Reading the base plot's viewport (`getvalues vpXF/vpYF/vpWidthF/vpHeightF`) and giving it to the second plot, then `gsn_add_annotation`,
#   is NCL's way to put two coordinate systems on one frame; matplotlib's `ax.twinx()` does it in one call.
# - `trYReverse = True` → `set_ylim(1000, 10)`; `tiYAxisSide = "Right"` + `tmYRLabelsOn` come with `twinx`.
# - `setvalues ... "tiMainOn": False` (removing a title after creation) → simply not setting one.
