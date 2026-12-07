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
# # bar_7: bars with text labels and a labelbar
#
# Python version of NCL's [`bar_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/bar_7.ncl)
# (gallery page: [Bar Charts](https://www.ncl.ucar.edu/Applications/bar.shtml)).
#
# **Concepts illustrated**
# - Individually coloured bars, with a text label on top of each bar (`gsn_text`)
# - Turning off the bottom tick marks and adding a labelbar as a legend
#
# The data are eight numbers typed into the script, so this is a purely tabular example.
# Tiers: numpy → pandas → polars (there is no grid, so no xarray/UXarray tier).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl

from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

labels = ["Lung", "Colon/rectum", "Breast", "Prostate", "Pancreas", "Non-Hodgkin's Lymphoma", "Leukemias", "Ovary"]
y = np.array([154900, 56600, 40000, 30200, 29700, 24400, 21700, 13900])
x = np.arange(1, 9)

# %% [markdown]
# ## Tiers: numpy → pandas → polars
# The question each answers: what share of these deaths is each cancer? (A reason to keep the data as a table.)

# %%
share_np = y / y.sum()
df_pd = pd.DataFrame({"x": x, "label": labels, "deaths": y}).assign(share=lambda d: d.deaths / d.deaths.sum())
df_pl = pl.DataFrame({"x": x, "label": labels, "deaths": y}).with_columns(share=pl.col("deaths") / pl.col("deaths").sum())
np.testing.assert_allclose(df_pd["share"], share_np)
np.testing.assert_allclose(df_pl["share"].to_numpy(), share_np)
df_pl

# %% [markdown]
# ## Plot 1: NCL look
# Two frames: bars with rotated labels on top (no bottom tick marks), then the same with a labelbar legend and a y label.

# %%
colors = ["firebrick", "red", "orange", "green", "navy", "blue", "skyblue", "slateblue"]

def ncl_bars(legend):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.bar(x, y, width=0.75, color=colors)
    ax.set(xlim=(0, 9), ylim=(0, 175000))
    ax.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)
    ncl_titles(ax, main="Estimated Cancer Deaths for 2002")
    if legend:
        ax.set_ylabel("Number of Deaths")
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], labels=labels,
                  loc="upper right", frameon=True, edgecolor="black", fancybox=False, fontsize=8)
    else:
        for xi, yi, lab in zip(x, y, labels):
            ax.text(xi, yi + 1500, lab, rotation=52, ha="left", va="bottom", rotation_mode="anchor", fontsize=9)
    return fig

with ncl_style():
    ncl_bars(False).savefig(FIG / "bar_7_ncl_a.png")
    ncl_bars(True).savefig(FIG / "bar_7_ncl_b.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Horizontal bars, sorted.** Long category names are readable without rotation, and the ranking is visible.
# - **No legend, no colour.** Colour that only repeats the labels is decoration; one colour, with the direct label.
# - **Values written on the bars** replace the y axis, so the axis, ticks and frame can go.

# %%
d = df_pl.sort("deaths")
fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
ax.barh(d["label"], d["deaths"], color="#4C72B0")
for i, v in enumerate(d["deaths"]):
    ax.text(v + 1500, i, f"{v:,}", va="center", fontsize=9)
for s in ("top", "right", "bottom"):
    ax.spines[s].set_visible(False)
ax.xaxis.set_visible(False)
ax.set_title("Estimated cancer deaths in 2002", loc="left", fontweight="bold")
fig.savefig(FIG / "bar_7_better.png", dpi=150)

# %% [markdown]
# ## Plotly

# %%
fig_px = go.Figure(go.Bar(x=d["deaths"], y=d["label"], orientation="h", marker_color="#4C72B0",
                          text=d["deaths"], texttemplate="%{text:,}"))
fig_px.update_layout(title="Estimated cancer deaths in 2002", template="simple_white", xaxis_visible=False)
fig_px.write_html(FIG / "bar_7_plotly.html", include_plotlyjs="cdn")
fig_px

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_text` in a loop → `ax.text` in a loop; `txAngleF=52` and `txJust="CenterLeft"` become `rotation=52` with `rotation_mode="anchor"`.
# - `gsn_labelbar_ndc` → `ax.legend` with colour patches.
