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
# # histo_17: a stacked-looking histogram
#
# Python version of NCL's [`histo_17.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_17.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - Four histograms of increasing size drawn on top of each other, with a hand-built legend
#
# Synthetic samples (NCL uses `rand()`/`random_*`). Tiers: pandas / polars / numpy.

# %%
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

from hackn.ncl_funcs import hist_counts_pd, hist_counts_pl
from hackn.ncl_style import ncl_palette, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(1)          # NCL's rand()/random_* cannot be reproduced; any seed shows the same technique


def counts(x, edges):
    """Bin counts three ways, checked against each other."""
    c = np.histogram(x, edges)[0]
    np.testing.assert_array_equal(hist_counts_pd(x, edges), c)        # pandas
    np.testing.assert_array_equal(hist_counts_pl(x, edges), c)        # polars
    return c


def bars(ax, edges, c, color="0.75", width=1.0, offset=0.0, **kw):
    """NCL gsn_histogram look: one box per bin, equally spaced even if bins are uneven."""
    kw.setdefault("edgecolor", "black")
    ax.bar(np.arange(len(c)) + 0.5 + offset, c, width, color=color, **kw)
    ax.set_xticks(np.arange(len(edges)), [f"{e:g}" for e in edges])
    ax.set_xlim(0, len(c))


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

samples = [rng.uniform(70, 100, 100 * k) for k in (1, 2, 3, 4)]
edges = np.array([70, 80, 90, 100.0])

# %% [markdown]
# ## Tiers
# The data are plain 1-D samples, so the tiers are numpy, pandas and polars. `counts()` asserts that they agree.

# %%
C = np.array([counts(s, edges) for s in samples])     # (sample, bin)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = ncl_palette(cmaps.temp_19lev.colors, 19)
    groups = [[0, 1, 2], [5, 6, 7], [10, 11, 12], [15, 16, 17]]
    for k in (3, 2, 1, 0):                       # largest first, as in the script
        ax.bar(np.arange(3) + 0.5, C[k], 1, color=cm[groups[k]], edgecolor="black")
    bars(ax, edges, C[0] * 0, color="none")
    ax.set_ylim(0, C.max() + 5)
    ax.set_title("Stacked histogram")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cm[groups[i][j]]) for i in range(4) for j in range(3)]
    ax.legend(handles, [f"Bar {j + 1} x{i + 1}" for i in range(4) for j in range(3)], loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.savefig(FIG / "histo_17_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - These bars **overlap**, they do not stack: heights are not additive, which the NCL title suggests. Grouped bars show the comparison honestly, with four colours rather than twelve.

# %%
fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
for k, col in enumerate(plt.cm.Blues([0.35, 0.55, 0.75, 0.95])):
    ax.bar(np.arange(3) + (k - 1.5) * 0.2, C[k], 0.19, color=col, label=f"x{k + 1} (n={len(samples[k])})")
ax.set_xticks(range(3), ["70–80", "80–90", "90–100"])
ax.set_ylabel("Count")
ax.legend(frameon=False)
clean(ax)
fig.savefig(FIG / "histo_17_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` picks "nice" bins itself; here the edges are explicit.
