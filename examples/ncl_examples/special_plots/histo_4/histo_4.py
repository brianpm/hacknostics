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
# # histo_4: histogram as percentages
#
# Python version of NCL's [`histo_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_4.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - Changing the left axis to percentages (`gsnHistogramComputePercentages`)
# - Float bin intervals (`gsnHistogramSelectNiceIntervals = False`)
# - Rotating the x labels
#
# NCL's `rand()` sequence is not reproducible outside NCL, so this uses numpy's generator: same distribution (integers 0..102), different numbers.
# Tiers (tabular, 1-D): numpy → pandas → polars. There is no gridded data, so no xarray/UXarray tier.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_funcs import hist_counts_pd, hist_counts_pl
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
x = rng.integers(0, 32767, size=1000) // 320      # NCL: x = rand()/320, rand() is 0..32766 -> x is 0..102

# %% [markdown]
# ## Tiers
# Ten equal-width bins between the data min and max; counts turned into percent of all values.

# %%
c_np, edges = np.histogram(x, bins=10)
p_np = 100 * c_np / c_np.sum()
p_pd = 100 * hist_counts_pd(x, edges) / len(x)
p_pl = 100 * hist_counts_pl(x, edges) / len(x)
np.testing.assert_allclose(p_np, p_pd)
np.testing.assert_allclose(p_np, p_pl)
print(p_np.round(1))

# %% [markdown]
# ## Plot 1: NCL look
# Float bin labels at 315 degrees.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.bar(np.arange(10), p_np, width=1.0, color="tab:blue", edgecolor="black")
    ax.set_xticks(np.arange(10), [f"{a:.1f}:{b:.1f}" for a, b in zip(edges[:-1], edges[1:])], rotation=315, ha="left", rotation_mode="anchor")
    ax.set_xlim(-0.6, 9.6)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_ylabel("Percent")
    fig.savefig(FIG / "histo_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Numeric x axis with bin edges as ticks** (no tilted text).
# - `PercentFormatter` on the y axis, no frame.

# %%
from matplotlib.ticker import PercentFormatter
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
ax.hist(x, bins=edges, weights=np.full(len(x), 100 / len(x)), color="#4C72B0", edgecolor="white")
ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="value")
ax.set_title("Share of values per bin", loc="left", fontweight="bold")
fig.savefig(FIG / "histo_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `weights=` with `1/N` (times 100) is how to get percentages out of `ax.hist` directly.
