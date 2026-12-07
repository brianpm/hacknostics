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
# # veceff_3: filled vector arrows and how their shape is controlled
#
# Python version of NCL's [`veceff_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/veceff_3.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Filled arrows (`vcFillArrowsOn`) with a black edge and a green fill
# - Changing the arrow shape: shaft width, head position, head width (`vcFillArrowWidthF`, `vcFillArrowHeadXF`, `vcFillArrowHeadInteriorXF`, `vcFillArrowHeadYF`)
#
# `uvdata0.asc` holds a 37 x 37 field of u and v, read in NCL with `asciiread(file, (/2,37,37/), "float")`. It has no coordinates, so axes are indices and there is
# **no UXarray tier**. NCL's shape fractions are applied by `hackn.vectors.fill_arrows`; the mapping from NCL's fractions to geometry is an approximation from its documentation.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import match_height, to_ux
from hackn.ncl_style import ncl_map_ticks, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
from hackn.data import fetch
from hackn.vectors import fill_arrows

data = np.loadtxt(fetch("uvdata0.asc")).reshape(2, 37, 37)
u = xr.DataArray(data[0], dims=("y", "x"), coords=dict(y=np.arange(37), x=np.arange(37)), name="u")
v = xr.DataArray(data[1], dims=("y", "x"), coords=dict(y=np.arange(37), x=np.arange(37)), name="v")
print(f"u {float(u.min()):.1f} to {float(u.max()):.1f}; v {float(v.min()):.1f} to {float(v.max()):.1f}")

# %% [markdown]
# ## Tiers
# On an index grid the useful quantity is the speed. xarray and numpy give the mean and maximum speed; there is no sphere here, so no UXarray version.

# %%
spd_xr = np.hypot(u, v)
spd_np = np.sqrt(data[0] ** 2 + data[1] ** 2)
np.testing.assert_allclose(spd_xr.values, spd_np)
print(f"mean speed {float(spd_xr.mean()):.2f}, max {float(spd_xr.max()):.2f}")

# %% [markdown]
# ## Plot 1: NCL look (the three variants)
# NCL's resources, with arrow lengths set by `vcRefMagnitudeF = 20` and `vcRefLengthF` (fractions of the plot width, 37 grid steps across here). Variant 1 uses NCL's *default* shape,
# which I assumed (width 0.05, head tip 0.75, head interior 0.5, head half-width 0.15) rather than read from NCL. Variants 2 and 3 set the shape explicitly in the script.

# %%
X, Y = np.meshgrid(u.x.values, u.y.values)
variants = [
    ("Filled arrows", dict(ref_len=0.02 * 36, min_frac=0.2, width=0.05, head_x=0.75, head_interior_x=0.5, head_y=0.15)),
    ("Filled arrows (variation #2)", dict(ref_len=0.02 * 36, min_frac=0.2, width=0.2, head_x=0.8, head_interior_x=0.7, head_y=0.2)),
    ("Filled arrows (variation #3)", dict(ref_len=0.01593447 * 36, min_frac=0.2, width=0.2, head_x=1.5, head_interior_x=1.0, head_y=0.5)),
]
with ncl_style():
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, (title, kw) in zip(axs, variants):
        fill_arrows(ax, X, Y, u.values, v.values, ref_mag=20.0, facecolor="green", edgecolor="black", lw=0.4, **kw)
        ax.set_xlim(-1, 37); ax.set_ylim(-1, 37); ax.set_aspect("equal")
        ncl_titles(ax, main=title)
    fig.savefig(FIG / "veceff_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Colour the arrows by speed** (they are all one green in NCL) and use unit-length arrows where the direction is the point, so a short arrow is not mistaken for a weak wind and a weak wind is not hard to see.
# - **Keep the shapes** of variants 1 and 2 side by side at the same scale to show what the shape resources do: the wider shaft of variant 2 gives heavier arrows with a smaller notch.
# - A single colour bar and labelled axes.

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained", sharex=True, sharey=True)
for ax, (title, kw) in zip(axs, variants[:2]):
    pc = fill_arrows(ax, X, Y, (u / spd_xr).values, (v / spd_xr).values, ref_mag=1.0, array=spd_xr.values, cmap="viridis", edgecolor="0.2", lw=0.3,
                     **{**kw, "ref_len": 0.9, "min_frac": 0.0})
    ax.set_xlim(-1, 37); ax.set_ylim(-1, 37); ax.set_aspect("equal")
    ax.set_title(title.replace("Filled arrows", "Shape"), loc="left", fontweight="bold")
    ax.set_xlabel("x index")
axs[0].set_ylabel("y index")
fig.colorbar(pc, ax=axs, shrink=0.8, label="Speed (arbitrary units)")
fig.savefig(FIG / "veceff_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `asciiread(path, (/2,37,37/), "float")` → `np.loadtxt(...).reshape(2, 37, 37)`; the first plane is u, the second v.
# - NCL's arrow shape resources are fractions defined relative to the reference length and arrow length; `fill_arrows` uses an interpretation of them (stated in its docstring), so the shapes look like NCL's but are not guaranteed identical.
# - `vcFillArrowMinFracWidthF` and `vcFillArrowHeadMinFracXF` (limits on how small shafts and heads become for short arrows) are not applied.
