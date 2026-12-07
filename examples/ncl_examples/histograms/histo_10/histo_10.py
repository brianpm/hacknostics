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
# # histo_10: overlaid outline histograms
#
# Python version of NCL's [`histo_10.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_10.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - Three transparent histograms overlaid (`overlay`)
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

x, y, z = (rng.integers(0, 32768, 1000) // 320 for _ in range(3))
edges = np.arange(0, 111, 10)

# %% [markdown]
# ## Tiers
# The data are plain 1-D samples, so the tiers are numpy, pandas and polars. `counts()` asserts that they agree.

# %%
cx, cy, cz = (counts(a, edges) for a in (x, y, z))

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 5))
    for c, col in zip((cx, cy, cz), ("black", "red", "blue")):
        bars(ax, edges, c, color="none", edgecolor=col)
    ax.set_title("x=black,y=red,z=blue")
    fig.savefig(FIG / "histo_10_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Step outlines without the interior verticals: overlapping boxes hide each other, steps do not. Labels at the lines replace the title key.

# %%
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
for c, col, n in zip((cx, cy, cz), ("#000000", "#D55E00", "#0072B2"), "xyz"):
    ax.stairs(c, edges, color=col, lw=1.6, label=n, baseline=None)
ax.set(xlabel="Value", ylabel="Count", ylim=0)
ax.legend(frameon=False, ncols=3)
clean(ax)
fig.savefig(FIG / "histo_10_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` picks "nice" bins itself; here the edges are explicit.
