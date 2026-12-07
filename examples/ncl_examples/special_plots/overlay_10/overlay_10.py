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
# # overlay_10: a pattern-filled field over a colour-filled one, with two labelbars
#
# Python version of NCL's [`overlay_10.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_10.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying pattern-filled contours (`cnMonoFillPattern = False`, `cnMonoFillColor = True`) on colour-filled contours
# - Creating horizontal and vertical labelbars, one per plot, on the same frame
# - Generating dummy data using `generate_2d_array`
#
# **The data are synthetic.** NCL's `generate_2d_array` cannot be reproduced; `hackn.ncl_funcs.generate_2d_array` makes a smooth
# field of highs and lows with the same arguments (number of extrema, data range, seed, shape). The pictures look alike in kind, but the
# numbers are not NCL's.
# The same two fields as `overlay_5` (field 2 not flipped). Index grid, so no UXarray tier. Tiers: xarray → numpy.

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
d2 = generate_2d_array(13, 13, -25.0, 15.0, 1, (129, 129))
lev1, lev2 = ncl_levels(d1), ncl_levels(d2)
# NCL's default fill patterns, one per contour interval; matplotlib hatch strings that look roughly alike
HATCH = ["", "--", "||", "//", "\\\\", "++", "xx", "---", "|||", "///", "\\\\\\", "+++", "xxx", "..", "oo", "OO", "**", "...", ".."]

# %% [markdown]
# ## Tiers
# A pattern per interval means every interval has to be recognised by its texture. How many intervals are there, and what fraction of the
# domain does the most common one cover?

# %%
f2 = xr.DataArray(d2, dims=("y", "x"))
bins = np.concatenate([[-np.inf], lev2, [np.inf]])
c_xr = f2.groupby_bins(f2, bins, right=False).count().values      # [lo, hi), like numpy
c_np = np.histogram(d2, bins=bins)[0]
np.testing.assert_array_equal(np.nan_to_num(c_xr).astype(int), c_np)
print(f"{len(c_np)} intervals for field 2; largest covers {c_np.max() / d2.size:.0%} of the domain")

# %% [markdown]
# ## Plot 1: NCL look

# %%
cols = ncl_palette(np.asarray(cmaps.ncl_default.colors), len(lev1) + 1)
with ncl_style():
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_axes([0.1, 0.22, 0.68, 0.68])
    cf = ax.contourf(d1, levels=lev1, colors=cols, extend="both")
    plt.rcParams["hatch.color"] = "black"
    hf = ax.contourf(d2, levels=lev2, colors="none", hatches=HATCH[: len(lev2) + 1], extend="both")
    ax.set_aspect("equal")
    fig.colorbar(cf, cax=fig.add_axes([0.1, 0.1, 0.68, 0.04]), orientation="horizontal", drawedges=True)
    fig.colorbar(hf, cax=fig.add_axes([0.83, 0.22, 0.04, 0.68]), orientation="vertical", drawedges=True)
    ncl_titles(ax, main="Overlaying shaded contours on filled contours")
    fig.savefig(FIG / "overlay_10_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Lines, not textures, for the second field.** The tiers count 18 intervals: no reader can match 18 hatch patterns to a key.
#   Labelled contour lines carry the same information and leave the colours of field 1 visible.
# - **A diverging palette** for field 1 (it is centred on zero) and a single colour bar.
# - Negative contours of field 2 dashed, the zero contour thicker.

# %%
from matplotlib.colors import TwoSlopeNorm
from hackn.contour import lines
fig, ax = plt.subplots(figsize=(7, 6.2), layout="constrained")
cf = ax.contourf(d1, levels=np.arange(-20, 18, 2.5), cmap="RdBu_r", norm=TwoSlopeNorm(0, -20, 20), extend="both")
lines(ax, np.arange(129), np.arange(129), d2, np.arange(-25, 16, 5), zero_width=1.8, dash_negative=True, color="0.1")
ax.set_aspect("equal")
ax.set(xticks=[], yticks=[])
fig.colorbar(cf, ax=ax, shrink=0.6, label="field 1 (colours)")
ax.set_title("Field 1 (colours) and field 2 (lines, every 5)", loc="left", fontweight="bold")
fig.savefig(FIG / "overlay_10_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `cnMonoFillPattern = False` + `cnMonoFillColor = True` → `contourf(colors="none", hatches=[...])`, one hatch string per interval.
#   NCL's pattern table (`cnFillPatterns`) has no matplotlib equivalent; the list above only approximates its look.
# - Two labelbars: `lbOrientation` per plot → one `fig.colorbar` per mappable, each in its own axes.
