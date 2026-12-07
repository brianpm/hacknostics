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
# # bar_14: an XY curve over a bar chart
#
# Python version of NCL's [`bar_14.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_14.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Bars on a left axis (mm) with a line on a right axis (°C) in one plot, and a horizontal reference line at 20 °C
#
# Made-up monthly values: `y1` uniform on 0..100, `y2` normal with mean 30 and standard deviation 10 (numpy's generator, not NCL's).
# Tiers: numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(14)
x = np.arange(1, 13)
y1 = rng.uniform(0, 100, 12)
y2 = rng.normal(30, 10, 12)
mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# %% [markdown]
# ## Tiers
# With the two series in a table, "which months are above the 20 °C line and wetter than average?" is one filter.

# %%
sel_np = mon_np = np.array(mon)[(y2 > 20) & (y1 > y1.mean())]
df_pd = pd.DataFrame({"mon": mon, "mm": y1, "degC": y2})
sel_pd = df_pd[(df_pd.degC > 20) & (df_pd.mm > df_pd.mm.mean())]["mon"].to_numpy()
df_pl = pl.DataFrame({"mon": mon, "mm": y1, "degC": y2})
sel_pl = df_pl.filter((pl.col("degC") > 20) & (pl.col("mm") > pl.col("mm").mean()))["mon"].to_numpy()
assert list(sel_np) == list(sel_pd) == list(sel_pl)
print("warm and wet:", list(sel_np))

# %% [markdown]
# ## Plot 1: NCL look
# Yellow bars (width 0.75) on the left axis; a thick navy curve on the right axis with its own y label, rotated 270°.
# Both plots share the x range `1 - 1.1 .. 12 + 1.1`; the left axis starts at 0.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(x, y1, width=0.75, color="yellow", edgecolor="black")
    ax.set(xlim=(1 - 1.1, 12 + 1.1), ylim=(0, None), ylabel="mm")
    ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ax.tick_params(axis="y", right=False)
    ax2 = ax.twinx()
    ax2.plot(x, y2, color="navy", lw=2)
    ax2.axhline(20, color="navy", lw=2)
    ax2.set_ylim(0, None)
    ax2.set_ylabel("°C", rotation=270, labelpad=14)
    ncl_titles(ax, main="XY curve over a bar chart")
    fig.savefig(FIG / "bar_14_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Month names on the x axis** (NCL's example hides them).
# - **Axis labels coloured like their marks**, so which axis belongs to which series needs no key; the reference line is labelled.
# - A muted bar colour so that the line, the more precise mark, stays visible, and no frame.
# - Two y scales still invite misreading; the zero baseline of both axes is kept aligned so the bars do not seem to exceed or lag the line by accident.

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.bar(x, y1, width=0.7, color="#fdd49e")
ax.set_xticks(x, mon)
ax.set_ylabel("Precipitation (mm)", color="#b35806")
ax.tick_params(axis="y", colors="#b35806")
ax.set_ylim(0, 110)
ax2 = ax.twinx()
ax2.plot(x, y2, "-o", color="#08519c", lw=1.8, ms=4)
ax2.axhline(20, color="#08519c", lw=0.8, ls="--")
ax2.text(12.45, 20.5, "20 °C", color="#08519c", fontsize=8, ha="right", va="bottom")
ax2.set_ylim(0, 55)
ax2.set_ylabel("Temperature (°C)", color="#08519c")
ax2.tick_params(axis="y", colors="#08519c")
for a in (ax, ax2):
    a.spines["top"].set_visible(False)
ax.set_title("Monthly rainfall and temperature (made-up)", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_14_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL builds two plots and overlays one on the other with `gsn_add_annotation`; the matplotlib way is `twinx()`.
# - `gsnYRefLine` on the XY plot → `ax2.axhline`.
