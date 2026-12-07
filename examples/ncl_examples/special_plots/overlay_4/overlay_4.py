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
# # overlay_4: two histograms drawn on top of each other
#
# Python version of NCL's [`overlay_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/overlay_4.ncl)
# (gallery page: [Overlay](https://www.ncl.ucar.edu/Applications/overlay.shtml)).
#
# **Concepts illustrated**
# - Overlaying plots manually by not advancing the frame (`gsnFrame = False`, then `maximize_output`)
# - Comparing two sets of histograms: one filled grey, one outlined in blue (`gsFillColor = -1`)
# - Explicit class intervals (`gsnHistogramClassIntervals`) and full-width bars (`gsnHistogramBarWidthPercent = 100`)
#
# **The data are synthetic.** NCL's `random_uniform` cannot be reproduced, so a seeded numpy generator stands in.
# The figures look alike in kind, but the numbers are not NCL's.
# Two samples of 150 integers. Tiers (tabular, 1-D): numpy → xarray → pandas → polars.

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

from hackn.ncl_style import ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
from hackn.ncl_funcs import hist_counts_pd, hist_counts_pl

rng = np.random.default_rng(4)
# NCL: floattointeger(random_uniform(-6, 5, 150)). floattointeger truncates toward zero, so -0.7 becomes 0:
# the values run from -5 to 4 and 0 collects two units' worth of draws (-1 < u < 1).
x = np.trunc(rng.uniform(-6, 5, 150)).astype(int)
y = np.trunc(rng.uniform(-6, 5, 150)).astype(int)
edges = np.linspace(-6, 6, 13)                          # fspan(-6, 6, 13)

# %% [markdown]
# ## Tiers
# Counts per class interval for each sample. NCL's histogram puts a value equal to an interior edge in the bin above it, like numpy.

# %%
c_np = np.array([np.histogram(s, bins=edges)[0] for s in (x, y)])
da = xr.DataArray(np.stack([x, y]), dims=("sample", "i"), coords={"sample": ["x", "y"]})
c_xr = np.array([da.sel(sample=s).groupby_bins(da.sel(sample=s), edges, right=False).count().fillna(0).values for s in ("x", "y")])
c_pd = np.array([hist_counts_pd(s, edges) for s in (x, y)])
c_pl = np.array([hist_counts_pl(s, edges) for s in (x, y)])
for c in (c_xr, c_pd, c_pl):
    np.testing.assert_array_equal(c, c_np)
assert (c_np.sum(axis=1) == 150).all()
print(pd.DataFrame(c_np, index=["x", "y"], columns=[f"{a:g}" for a in edges[:-1]]))
print("share of each sample in the 0 bin:", c_np[:, 6] / 150)

# %% [markdown]
# ## Plot 1: NCL look
# `gsn_histogram` labels each bar edge with the class-interval value. Both histograms are drawn into the same frame; the second has no fill, only blue edges.

# %%
centers = 0.5 * (edges[:-1] + edges[1:])
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.bar(centers, c_np[0], width=1.0, color="0.70", edgecolor="0.70")
    ax.bar(centers, c_np[1], width=1.0, fill=False, edgecolor="blue", lw=1.2)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, 40)
    ax.set_xticks(edges)
    ax.set_xticklabels([f"{e:g}" for e in edges])
    fig.savefig(FIG / "overlay_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A legend and axis labels.** NCL's figure does not say which histogram is which, or what the bars count.
# - **Step outlines for both samples**, so neither hides the other; a filled bar under an outline makes the outline hard to read where they coincide.
# - **The truncation artefact is labelled.** The tall bar at 0 is not in the data-generating process, it comes from `floattointeger` (truncation toward zero).
#   Rounding with `np.floor` would give a flat histogram; worth knowing before reading meaning into the peak.

# %%
fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
ax.stairs(c_np[0], edges, fill=True, color="#9ecae1", alpha=0.7, label="sample x")
ax.stairs(c_np[0], edges, color="#3182bd", lw=1.5)
ax.stairs(c_np[1], edges, color="#e6550d", lw=2, label="sample y")
ax.annotate("0 collects values from -1 to 1\n(truncation toward zero)", xy=(0.5, c_np[:, 6].max()), xytext=(2.3, 33),
            arrowprops=dict(arrowstyle="->", color="0.3"), fontsize=9, color="0.2")
ax.set(xlim=(-6, 6), ylim=(0, 40), xlabel="Value", ylabel="Count (of 150)", xticks=edges)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Two samples of 150 integers", loc="left", fontweight="bold")
fig.savefig(FIG / "overlay_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - "Overlay by not advancing the frame" (two `gsn_histogram` calls with `gsnFrame = False`) is just two `bar` calls on one axes.
# - `gsFillColor = -1` (transparent) → `fill=False`; `gsnHistogramBarWidthPercent = 100` → `width` equal to the bin width.
# - `floattointeger` truncates toward zero (like `np.trunc`), not toward minus infinity (`np.floor`).
