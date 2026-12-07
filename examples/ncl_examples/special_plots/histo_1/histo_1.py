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
# # histo_1: histograms with automatic and manual bins
#
# Python version of NCL's [`histo_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_1.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - Drawing a histogram of ten numbers
# - Letting the library pick the bins vs. giving the bin edges (`gsnHistogramBinIntervals`)
#
# Ten typed-in values.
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
y = np.array([3.1, 0.5, 3.8, 3.4, 2.1, 1.5, 2.6, 2.3, 3.6, 1.7])

# %% [markdown]
# ## Tiers
# Counting values per bin. `np.histogram` takes edges and returns counts; pandas does `cut` + `value_counts`, polars `search_sorted` + `group_by` (helpers in `hackn.ncl_funcs`, because the two libraries' edge conventions differ from numpy's).

# %%
edges = np.array([0, 1, 2, 3, 4])
c_np, _ = np.histogram(y, bins=edges)
c_pd = hist_counts_pd(y, edges)
c_pl = hist_counts_pl(y, edges)
print(c_np, c_pd, c_pl)
assert c_np.sum() == len(y)
np.testing.assert_array_equal(c_np, c_pd)
np.testing.assert_array_equal(c_np, c_pl)

# %% [markdown]
# ## Plot 1: NCL look
# NCL picks 'nice' bin intervals by itself for the first frame; here we use 0.5-wide bins as a stand-in (not NCL's exact algorithm). The second frame uses the edges 0,1,2,3,4. NCL labels bins by their interval and draws counts on the y axis.

# %%
def ncl_hist(edges, title, name):
    counts, _ = np.histogram(y, bins=edges)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.bar(np.arange(len(counts)), counts, width=1.0, color="tab:blue", edgecolor="black", align="center")
    ax.set_xticks(np.arange(len(counts)), [f"{a:g}:{b:g}" for a, b in zip(edges[:-1], edges[1:])])
    ax.set_xlim(-0.6, len(counts) - 0.4)
    ax.set_ylim(0, counts.max() + 1)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ncl_titles(ax, main=title)
    fig.savefig(FIG / f"{name}.png")

with ncl_style():
    ncl_hist(np.arange(0, 4.01, 0.5), "Let NCL pick bin intervals", "histo_1_ncl_a")
    ncl_hist(np.array([0, 1, 2, 3, 4]), "Manually set the bin intervals", "histo_1_ncl_b")

# %% [markdown]
# ## Plot 2: a better version
# - **Continuous x axis.** Bars sit at their real positions on a numeric axis, so unequal bins would stay honest.
# - **Show the data itself.** With only 10 values a rug of the points is more informative than the counts alone.
# - Muted single colour, no top/right frame.

# %%
fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
ax.hist(y, bins=np.arange(0, 4.1, 1), color="0.75", edgecolor="white")
ax.plot(y, np.full_like(y, -0.15), "|", color="#0072B2", ms=12, clip_on=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel="value", ylabel="count")
ax.set_title("Ten values, 1-wide bins (ticks mark the values)", loc="left", fontweight="bold")
fig.savefig(FIG / "histo_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` returns bin counts and draws them; in Python these are two steps (`np.histogram`, `ax.bar`) or one (`ax.hist`).
# - Intervals are `[lo, hi)` in numpy except the last (closed). Polars' own `Series.hist` and pandas' default `cut` use `(lo, hi]`, so counts differ for values exactly on an edge; the helpers above reproduce numpy's rule.
