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
# # histo_6: comparing two datasets
#
# Python version of NCL's [`histo_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_6.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - Interleaved bars for two samples (`gsnHistogramCompare`)
# - A different colour per bar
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

x = rng.integers(0, 32768, 1000) // 320
y = rng.integers(0, 32768, 1000) // 320
edges = np.arange(0, 111, 10)

# %% [markdown]
# ## Tiers
# The data are plain 1-D samples, so the tiers are numpy, pandas and polars. `counts()` asserts that they agree.

# %%
cx, cy = counts(x, edges), counts(y, edges)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(2, 1, figsize=(8, 9), layout="constrained")
    palettes = [(plt.cm.rainbow(np.linspace(0, 1, 11)), plt.cm.rainbow(np.linspace(0, 1, 11))),
                (["maroon", "firebrick", "yellow", "paleturquoise", "darksalmon", "darkkhaki"], ["orange", "forestgreen", "peru", "navy", "hotpink", "plum"])]
    for ax, (p, q), title in zip(axs, palettes, ["Setting colors with 'temp1' colormap", "Setting colors with named colors"]):
        bars(ax, edges, cx, color=[p[i % len(p)] for i in range(len(cx))], width=0.4, offset=-0.2)
        bars(ax, edges, cy, color=[q[i % len(q)] for i in range(len(cy))], width=0.4, offset=0.2)
        ax.set_title(title)
    fig.savefig(FIG / "histo_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Colour should identify the **dataset**, not the bin (the x position already does that). Two outlines overlaid make shape differences easy to see.

# %%
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.stairs(cx, edges, color="#0072B2", lw=2, label="sample x")
ax.stairs(cy, edges, color="#D55E00", lw=2, label="sample y")
ax.set(xlabel="Value", ylabel="Count", ylim=0)
ax.legend(frameon=False)
clean(ax)
fig.savefig(FIG / "histo_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` picks "nice" bins itself; here the edges are explicit.
