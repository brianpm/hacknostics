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
# # overlay_13: overlaying contour plots that cover different ranges
#
# Python version of NCL's [`overlay_13.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_13.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying filled contour plots whose x and y ranges differ: the base plot's ranges clip the other one
# - Explicitly setting contour levels and a different colour map for each plot
# - Explicitly setting axis ranges (`trXMinF` …) so both fit
#
# **The data are synthetic.** NCL's `generate_2d_array` cannot be reproduced; `hackn.ncl_funcs.generate_2d_array` makes a smooth
# field of highs and lows with the same arguments (number of extrema, data range, seed, shape). The pictures look alike in kind, but the
# numbers are not NCL's.
# Field 1 (0 to 60) covers x 20–70, y 1–25; field 2 (50 to 100) covers x 0–80, y 5–20. NCL draws three frames: 2 on 1, 1 on 2, and 1 on 2
# with axes widened to fit both. Tiers: xarray → numpy.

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

nx = ny = 100
x1, y1 = np.linspace(20, 70, nx), np.linspace(1, 25, ny)
x2, y2 = np.linspace(0, 80, nx), np.linspace(5, 20, ny)
f1 = xr.DataArray(generate_2d_array(10, 12, 0, 60, 0, (ny, nx)), dims=("y", "x"), coords={"y": y1, "x": x1})
f2 = xr.DataArray(generate_2d_array(9, 11, 50, 100, 0, (ny, nx)), dims=("y", "x"), coords={"y": y2, "x": x2})
lev1, lev2 = np.arange(0, 61, 10), np.arange(50, 101, 10)

# %% [markdown]
# ## Tiers
# What share of each field is hidden when the other is the base plot (outside the base plot's x/y range)?

# %%
def hidden_xr(f, base):
    inside = ((f.x >= base.x.min()) & (f.x <= base.x.max()) & (f.y >= base.y.min()) & (f.y <= base.y.max()))
    return 1 - float(inside.mean())
def hidden_np(fx, fy, bx, by):
    X, Y = np.meshgrid(fx, fy)
    return 1 - float(((X >= bx.min()) & (X <= bx.max()) & (Y >= by.min()) & (Y <= by.max())).mean())
h21 = hidden_xr(f2, f1); h12 = hidden_xr(f1, f2)
np.testing.assert_allclose([h21, h12], [hidden_np(x2, y2, x1, y1), hidden_np(x1, y1, x2, y2)], rtol=1e-12)
print(f"field 2 on field 1: {h21:.0%} of field 2 hidden; field 1 on field 2: {h12:.0%} of field 1 hidden")

# %% [markdown]
# ## Plot 1: NCL look
# The three frames as three panels. In each, the base plot sets the axes and the other plot is cut off at them.

# %%
c1 = ncl_palette(np.asarray(cmaps.GreenYellow.colors), len(lev1) + 1)
c2 = ncl_palette(np.asarray(cmaps.BlueRed.colors), len(lev2) + 1)
def draw(ax, base, other, lims=None):
    for f, lev, c, z in ((base, *base_style(base), 1), (other, *base_style(other), 2)):
        ax.contourf(f.x, f.y, f, levels=lev, colors=c, extend="both", zorder=z)
    if lims is None:
        lims = (float(base.x.min()), float(base.x.max()), float(base.y.min()), float(base.y.max()))
    ax.set_xlim(*lims[:2]); ax.set_ylim(*lims[2:])
def base_style(f):
    return (lev1, c1) if f is f1 else (lev2, c2)
with ncl_style():
    fig, axs = plt.subplots(3, 1, figsize=(8, 15))
    draw(axs[0], f1, f2)
    ncl_titles(axs[0], main="BlueRed plot too long in X axis")
    draw(axs[1], f2, f1)
    ncl_titles(axs[1], main="GreenYellow plot too long in Y axis")
    lims = (np.floor(min(x1.min(), x2.min())) - 1, np.ceil(max(x1.max(), x2.max())) + 1,
            np.floor(min(y1.min(), y2.min())) - 1, np.ceil(max(y1.max(), y2.max())) + 1)
    draw(axs[2], f2, f1, lims)
    ncl_titles(axs[2], main="Axes expanded to include space for both plots")
    import matplotlib as mpl
    for ax in axs:
        for lev, c, loc in ((lev1, c1, "bottom"), (lev2, c2, "right")):
            sm = mpl.cm.ScalarMappable(norm=mpl.colors.BoundaryNorm(np.concatenate([[lev[0] - 10], lev, [lev[-1] + 10]]), len(c)),
                                       cmap=mpl.colors.ListedColormap(c))
            fig.colorbar(sm, ax=ax, location=loc, shrink=0.8, drawedges=True, ticks=lev, pad=0.12 if loc == "bottom" else 0.03)
    fig.savefig(FIG / "overlay_13_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Show where each field is defined.** One axes spans both fields; each field's domain is outlined, so the reader can see the
#   overlap instead of guessing what was cut off.
# - **Two fields that overlap in value and space get side-by-side panels** with shared axes: drawn on top of each other, field 2 hides
#   the 62% of field 1's area that lies inside its domain (the tiers count the other 38%). Each keeps its own colour bar, and the outline of the other's domain is drawn in both.
# - Sequential palettes of different hue, because the two fields measure different things.

# %%
from matplotlib.patches import Rectangle
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True, layout="constrained")
for ax, f, lev, cmap, lab in ((axs[0], f1, lev1, "YlGn", "field 1"), (axs[1], f2, lev2, "PuBu", "field 2")):
    cf = ax.contourf(f.x, f.y, f, levels=lev, cmap=cmap)
    fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.8, label=lab)
    for g, ls in ((f1, "-"), (f2, "--")):
        ax.add_patch(Rectangle((float(g.x.min()), float(g.y.min())), float(g.x.max() - g.x.min()), float(g.y.max() - g.y.min()),
                               fill=False, ec="0.2", lw=1, ls=ls))
    ax.set_title(f"{lab} (domain {'solid' if f is f1 else 'dashed'})", loc="left", fontweight="bold")
axs[0].set_xlim(lims[:2]); axs[0].set_ylim(lims[2:])
axs[0].set(xlabel="x", ylabel="y"); axs[1].set(xlabel="x")
fig.savefig(FIG / "overlay_13_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `overlay(base, other)` → plotting both into one axes; the base plot's ranges are the axes limits, set explicitly, because matplotlib would
#   otherwise autoscale to cover both (which is what the third NCL frame does by hand with `trXMinF`, `trXMaxF`, …).
# - `cnFillPalette` per plot → a `colors=` list per `contourf`; the two colour bars are built from `ScalarMappable`s.
