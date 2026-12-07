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
# # box_1: box plots from pre-computed statistics
#
# Python version of NCL's [`box_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/box_1.ncl)
# (gallery page: [Box Plots](https://www.ncl.ucar.edu/Applications/box.shtml)).
#
# **Concepts illustrated**
# - Drawing box plots
# - Customizing the labels on the X axis of a box plot
#
# NCL's `boxplot` does not compute anything: you hand it five numbers per box (lower whisker, 25th percentile,
# median, 75th percentile, upper whisker). The data is made up in the script, so we do the same. Tiers
# (tabular): numpy → xarray → pandas → polars. matplotlib's `Axes.bxp` draws boxes from exactly such numbers.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import xarray as xr

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## Data
# Rows are the three boxes, columns the five statistics.

# %%
stat_names = ["whislo", "q1", "med", "q3", "whishi"]      # names `Axes.bxp` expects
labels = ["Control", "-2Xna", "2Xna"]
x = np.array([-3.0, -1.0, 1.0])                            # NCL's x positions of the boxes
yval = np.array([[-3.0, -1.0, 1.5, 4.2, 6.0],
                 [-1.0, 0.0, 1.0, 2.5, 4.0],
                 [-1.5, 0.0, 0.75, 2.0, 6.5]])

# %% [markdown]
# ## Tier 1: numpy
# A list of dicts, one per box, is what `bxp` takes.

# %%
stats_np = [dict(zip(stat_names, row), label=lab) for row, lab in zip(yval, labels)]

# %% [markdown]
# ## Tier 2: xarray
# Labelled dimensions make "which statistic" explicit instead of a column number.

# %%
da = xr.DataArray(yval, dims=("case", "stat"), coords={"case": labels, "stat": stat_names},
                  name="value", attrs={"long_name": "made-up box statistics"})
stats_xr = [{**{s: float(da.sel(case=c, stat=s)) for s in stat_names}, "label": c} for c in labels]

# %% [markdown]
# ## Tier 3: pandas

# %%
df_pd = pd.DataFrame(yval, index=pd.Index(labels, name="case"), columns=stat_names)
stats_pd = [{**row, "label": lab} for lab, row in df_pd.to_dict("index").items()]
df_pd

# %% [markdown]
# ## Tier 4: polars

# %%
df_pl = pl.DataFrame({"case": labels, **{s: yval[:, i] for i, s in enumerate(stat_names)}})
stats_pl = df_pl.rename({"case": "label"}).to_dicts()
df_pl

# %%
assert stats_np == stats_xr == stats_pd == stats_pl
print("all four tiers give the same box statistics")

# %% [markdown]
# ## Plot 1: NCL look
# NCL draws open (unfilled) black boxes with the median as a line across the box and whiskers that end at
# the extreme values. The boxes sit at x = -3, -1, 1 with the labels under them.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.bxp(stats_np, positions=x, widths=1.0, showfliers=False, showcaps=False,
           boxprops=dict(color="black", lw=1.2), whiskerprops=dict(color="black", lw=1.2, ls="--"),
           medianprops=dict(color="black", lw=1.2))
    ax.set_xlim(-5, 3)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.xaxis.set_tick_params(which="major", top=False)
    ncl_titles(ax, main="Default Box Plot")
    ax.set_box_aspect(1)
    fig.savefig(FIG / "box_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Boxes at equal spacing.** NCL's x positions (-3, -1, 1) are an artefact; categories do not need a
#   numerical position, so the boxes are plain 1, 2, 3.
# - **Filled, light boxes with a strong median**, so the central value is the first thing seen.
# - **Caps on the whiskers** make the extremes unambiguous, and the quartile/median meaning is stated in a note.
# - **Minimal frame**: no top/right, ticks only where labelled.
# - **No tick marks on a categorical axis.**

# %%
fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
b = ax.bxp(stats_np, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False,
           boxprops=dict(facecolor="#cfe3f3", edgecolor="#1f4e79"),
           whiskerprops=dict(color="#1f4e79"), capprops=dict(color="#1f4e79"),
           medianprops=dict(color="#c0392b", lw=2.5))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.set_title("Distribution by experiment", loc="left", fontweight="bold")
ax.set_ylabel("Value (made-up data)")
ax.text(1.0, -0.14, "box = 25th–75th percentile, line = median, whiskers = min–max (as supplied)",
        transform=ax.transAxes, ha="right", fontsize=8, color="0.4")
fig.savefig(FIG / "box_1_better.png", dpi=150)

# %% [markdown]
# ## Plotly
# plotly can also draw boxes from given statistics.

# %%
fig_px = go.Figure([go.Box(name=r["label"], q1=[r["q1"]], median=[r["med"]], q3=[r["q3"]],
                           lowerfence=[r["whislo"]], upperfence=[r["whishi"]]) for r in stats_pl])
fig_px.update_layout(title="Distribution by experiment", template="simple_white", showlegend=False,
                     yaxis_title="Value (made-up data)")
fig_px.write_html(FIG / "box_1_plotly.html", include_plotlyjs="cdn")
fig_px

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's `boxplot(wks, x, yval, ...)` ↔ `Axes.bxp(stats, positions=x)`: both take summary statistics, not raw data.
# - To compute the statistics from raw samples instead, use `ax.boxplot(data)` (matplotlib), `df.boxplot()`/
#   `df.groupby(...)` (pandas) or `px.box` (plotly); these use 1.5 x IQR whiskers, not the min/max NCL was given.
# - `tmXBLabels` ↔ `ax.set_xticks(positions, labels)`.
