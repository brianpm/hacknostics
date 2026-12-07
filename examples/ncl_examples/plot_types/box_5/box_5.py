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
# # box_5: box plot from data, with NCL's percentile rule
#
# Python version of NCL's [`box_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/box_5.ncl)
# (gallery page: [Box Plots](https://www.ncl.ucar.edu/Applications/box.shtml)).
#
# **Concepts illustrated**
# - Computing the minimum, 25th percentile, median, 75th percentile and maximum of two samples, then drawing boxes
#
# NCL's script draws two normal samples of 125 values (means 292 and 295). Its random numbers cannot be reproduced,
# so this uses numpy's generator. The statistics use NCL's own recipe: sort, take element `round(0.25*n) - 1` and
# `round(0.75*n) - 1`, and `dim_median`. That is **not** what `np.percentile` does by default; the difference is
# shown below. Tiers: numpy → xarray → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(1)
nor, nor2 = rng.normal(292, 15, 125), rng.normal(295, 14, 125)
labels = ["Control", "Run A"]
names = ["whislo", "q1", "med", "q3", "whishi"]

# %% [markdown]
# ## Tiers
# NCL: `x25 = round(.25*dimt, 3) - 1` (the `3` means "return an integer"; the -1 is NCL's zero index), `x75` likewise, on
# sorted data. For n = 125 that is index 30 and 93 (the 31st and 94th smallest).

# %%
def ncl_stats(a):
    s, n = np.sort(a), len(a)
    i25, i75 = int(np.floor(0.25 * n + 0.5)) - 1, int(np.floor(0.75 * n + 0.5)) - 1
    return [s[0], s[i25], np.median(s), s[i75], s[-1]]

st_np = np.array([ncl_stats(nor), ncl_stats(nor2)])                                  # numpy

da = xr.DataArray(np.stack([nor, nor2]), dims=("run", "i"), coords={"run": labels})  # xarray: sort along i
srt = xr.DataArray(np.sort(da.values, axis=1), dims=da.dims, coords=da.coords)
n = srt.sizes["i"]
i25, i75 = int(np.floor(0.25 * n + 0.5)) - 1, int(np.floor(0.75 * n + 0.5)) - 1
st_xr = np.stack([srt.isel(i=0), srt.isel(i=i25), da.median("i"), srt.isel(i=i75), srt.isel(i=-1)], axis=1)

df_pd = pd.DataFrame({"Control": nor, "Run A": nor2}).sort_values("Control")         # pandas: sort each column
st_pd = np.array([[c.min(), c.iloc[i25], c.median(), c.iloc[i75], c.max()] for c in
                  (pd.Series(np.sort(nor)), pd.Series(np.sort(nor2)))])

st_pl = np.array([[s[0], s[i25], s.median(), s[i75], s[-1]] for s in
                  (pl.Series(nor).sort(), pl.Series(nor2).sort())])                  # polars

for other in (st_xr, st_pd, st_pl):
    np.testing.assert_allclose(other, st_np)
print(pd.DataFrame(st_np, index=labels, columns=names).round(1))

# %% [markdown]
# ### NCL's rule vs `np.percentile`
# With n = 125, NCL's "25th percentile" is the 31st smallest value; `np.percentile(a, 25)` (linear interpolation,
# position `0.25 * (n - 1)` = 31 from zero) is the 32nd. One rank apart, about a tenth of a standard deviation here:
# small, but not zero. `np.percentile(..., method="lower")` is closer to NCL but still not identical for every n.

# %%
print("NCL q1:", st_np[:, 1].round(3), "| np.percentile q1:", np.percentile([nor, nor2], 25, axis=1).round(3))

# %% [markdown]
# ## Plot 1: NCL look
# Y range 230-345, boxes at x = 0 and 1, labels under them.

# %%
stats = [dict(zip(names, row), label=lab) for row, lab in zip(st_np, labels)]
with ncl_style():
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.bxp(stats, positions=[0, 1], widths=0.4, showfliers=False, showcaps=False,
           boxprops=dict(color="black", lw=1.2), whiskerprops=dict(color="black", lw=1.2, ls="--"), medianprops=dict(color="black", lw=1.2))
    ax.set(xlim=(-1, 2), ylim=(230, 345))
    ax.set_xticks([0, 1], labels)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ncl_titles(ax, main="Box Plot")
    fig.savefig(FIG / "box_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Show the data.** With only 125 values per group there is no reason to hide them: a jittered strip next to the box
#   shows the spread, and any outliers, that five numbers cannot.
# - A boxplot with matplotlib's own convention (whiskers at 1.5×IQR, outliers shown) is also more informative than
#   whiskers at the min and max, which make a single wild value stretch the box.

# %%
fig, ax = plt.subplots(figsize=(5, 4.2), layout="constrained")
ax.boxplot([nor, nor2], positions=[1, 2], widths=0.4, tick_labels=labels, showfliers=False, patch_artist=True,
           boxprops=dict(facecolor="none", edgecolor="0.3"), medianprops=dict(color="#D55E00", lw=2),
           whiskerprops=dict(color="0.3"), capprops=dict(color="0.3"))
jit = np.random.default_rng(2)
for i, a in enumerate((nor, nor2), start=1):
    ax.plot(i + 0.28 + jit.uniform(-0.08, 0.08, len(a)), a, ".", color="#0072B2", alpha=0.45, ms=4)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Value")
ax.set_title("Two samples, n = 125 each", loc="left", fontweight="bold")
fig.savefig(FIG / "box_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's `boxplot` wants precomputed statistics, so `ncl_stats` is the whole analysis; `ax.boxplot(data)` computes its own (different) ones.
# - `qsort`, `dim_median`, `round(..., 3)` → `np.sort`, `np.median`, `int(floor(x + 0.5))`. NCL rounds halves up; Python's `round` rounds halves to even.
# - `random_normal(mean, sd, n)` → `rng.normal(mean, sd, n)`.
