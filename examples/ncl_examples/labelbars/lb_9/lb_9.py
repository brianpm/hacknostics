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
# # lb_9: drawing labelbars on their own
#
# Python version of NCL's [`lb_9.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/lb_9.ncl)
# (gallery page: [Labelbars](https://www.ncl.ucar.edu/Applications/lb.shtml)).
#
# **Concepts illustrated**
# - Labelbars not attached to a plot (`gsn_labelbar_ndc`), with solid colours, patterns and finer pattern spacing
#
# No data: this is a drawing exercise.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uxarray as ux
import xarray as xr
from cartopy.util import add_cyclic_point

from hackn.data import fetch, open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import lat_formatter, lon_formatter, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

from hackn.contour import lines, nice_levels, pressure_axis, shade

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(3, 1, figsize=(9, 5), layout="constrained")
    colors = plt.cm.turbo(np.linspace(0.05, 0.95, 7))
    hatches = ["/", "..", "xx", "\\\\", "--", "||", "++"]
    labels = [f"{v:g}" for v in np.linspace(0, 200, 7)]
    for ax, kind in zip(axs, ["solid", "pattern", "fine"]):
        for k in range(7):
            ax.add_patch(plt.Rectangle((k, 0), 1, 1, fc=colors[k] if kind == "solid" else "white", ec="black" if kind == "solid" else colors[k],
                                       hatch=None if kind == "solid" else hatches[k] * (2 if kind == "fine" else 1)))
            ax.add_patch(plt.Rectangle((k, 0), 1, 1, fill=False, ec="black"))
        ax.set(xlim=(0, 7), ylim=(0, 1), yticks=[], xticks=np.arange(7) + 0.5)
        ax.set_xticklabels(labels)
    fig.savefig(FIG / "lb_9_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - A legend that stands alone should be a real colour bar tied to a normalisation, so its numbers cannot drift from the colours.

# %%
fig, ax = plt.subplots(figsize=(8, 1.2), layout="constrained")
bounds = np.linspace(0, 200, 8)
fig.colorbar(plt.cm.ScalarMappable(norm=mcolors.BoundaryNorm(bounds, 256), cmap="viridis"), cax=ax, orientation="horizontal", ticks=bounds, format="%.0f")
fig.savefig(FIG / "lb_9_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - A free-standing labelbar is `fig.colorbar(ScalarMappable(...), cax=ax)`.
