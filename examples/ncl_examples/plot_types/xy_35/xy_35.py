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
# # xy_35: line and marker opacity
#
# Python version of NCL's [`xy_35.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_35.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Translucent lines and markers: one opacity for all curves, or one per curve (`xyLineOpacityF`, `xyLineOpacities`, `xyMarkerOpacityF`, `xyMarkerOpacities`)
# - Panelling six plots (`gsn_panel`)
#
# Three made-up curves of 64 points. Tiers: numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.ncl_style import ncl_style

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
f = np.linspace(0, 1, 64)
tp = 2 * 3.141592654
x, y = np.cos(f * 2 * tp), np.cos(f * 3 * tp)
z = x * y
df_pd = pd.DataFrame({"f": f, "x": x, "y": y, "z": z})
df_pl = pl.DataFrame({"f": f, "x": x, "y": y, "z": z})
np.testing.assert_array_equal(df_pd["z"].to_numpy(), df_pl["z"].to_numpy())

# %% [markdown]
# ## Plot 1: NCL look
# Six panels in 3 rows × 2 columns. matplotlib takes `alpha=` per artist, so one value per curve is a plain list.
# NCL's `gsn_panel` is `plt.subplots`.

# %%
line_c, mark_c = ["red", "green", "blue"], ["green", "blue", "red"]
panels = [
    ("Opaque lines", [1, 1, 1], None, False),
    ("Uniformly translucent", [.4, .4, .4], None, False),
    ("Independently translucent", [.8, .4, .15], None, False),
    ("Uniformly translucent markers", [.4] * 3, [.4] * 3, True),
    ("Independently translucent markers", [.4] * 3, [.8, .4, .15], True),
    ("Opacities still apply in MonoColor modes", [.4] * 3, [.8, .4, .15], True),
]
with ncl_style():
    fig, axs = plt.subplots(3, 2, figsize=(8, 10), layout="constrained")
    for ax, (title, la, ma, marks) in zip(axs.flat, panels):
        mono = title.startswith("Opacities")
        for i, d in enumerate((x, y, z)):
            c = "black" if mono else line_c[i]
            ax.plot(f, d, color=c, lw=4, alpha=la[i])
            if marks:
                ax.plot(f, d, "o", color="black" if mono else mark_c[i], ms=5, alpha=ma[i], mec="none")
        ax.set_title(title, fontsize=10)
    fig.savefig(FIG / "xy_35_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Opacity for overlap, not decoration.** Translucency helps when many curves overlap; for three curves, plain lines with
#   direct labels are clearer. Here the three curves are opaque, thin, in a colour-blind-safe set, and labelled at the right edge.
# - One panel instead of six.

# %%
cols = ["#0072B2", "#D55E00", "#009E73"]
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
for d, c, n in zip((x, y, z), cols, ("x = cos(4πf)", "y = cos(6πf)", "z = x·y")):
    ax.plot(f, d, color=c, lw=1.8)
    ax.annotate(n, (f[-1], d[-1]), xytext=(4, 0), textcoords="offset points", color=c, annotation_clip=False, fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlabel("f")
fig.savefig(FIG / "xy_35_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `xyLineOpacityF` / `xyLineOpacities` → `alpha=` (scalar or one call per curve). `alpha` multiplies with any alpha in an RGBA colour.
# - `gsn_panel(wks, plots, (/3,2/))` → `plt.subplots(3, 2)`; the NCL pattern of building plots first and paneling later is not needed.
