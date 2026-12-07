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
# # xy_2: XY plots with several curves
#
# Python version of NCL's [`xy_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_2.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Drawing an XY plot with multiple curves
# - Changing the line colour and thickness for multiple curves
# - Drawing curves with both lines and markers, and changing the markers
# - Making all curves solid
#
# Tiers (1-D data): xarray → numpy → pandas → polars. Each builds a "wide" table, one column per longitude.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import xarray as xr

from hackn.data import open_dataset
from hackn.ncl_style import lat_formatter, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## Data and selection
# NCL puts the curves in a 2-D array (`data(0,:)`, `data(1,:)`) because `gsn_csm_xy` plots rows. In Python
# each curve is just a column or a DataArray.
#
# NCL asks for longitudes 82, 0 and -69. This file's longitudes run from -180 to 177, so -69 can be used
# directly. (On a 0-360 file you would ask for 291 instead, since xarray's `method="nearest"` does not wrap.)

# %%
ds = open_dataset("uv300.nc")
u = ds["U"].isel(time=0)
lons = [82, 0, -69]
lats = u["lat"].values

# %% [markdown]
# ## Tier 1: xarray
# Selecting with a list gives a 2-D DataArray with a `lon` dimension. Plotting it with `.plot.line` would
# draw one curve per longitude.

# %%
curves_xr = u.sel(lon=lons, method="nearest")
curves_xr

# %% [markdown]
# ## Tier 2: numpy
# A (lon, lat) array built from the nearest-index of each requested longitude.

# %%
idx = [np.abs(u["lon"].values - l).argmin() for l in lons]
curves_np = u.values[:, idx].T          # shape (3, nlat)

# %% [markdown]
# ## Tier 3: pandas
# One column per longitude, indexed by latitude.

# %%
labels = [f"{abs(l)}{'E' if l >= 0 else 'W'}" for l in lons]
df_pd = pd.DataFrame(curves_np.T, index=pd.Index(lats, name="lat"), columns=labels)
df_pd.head(3)

# %% [markdown]
# ## Tier 4: polars
# polars has no index, so `lat` is an ordinary column.

# %%
df_pl = pl.DataFrame({"lat": lats, **{lab: curves_np[i] for i, lab in enumerate(labels)}})
df_pl.head(3)

# %%
np.testing.assert_array_equal(curves_xr.transpose('lon', 'lat').values, curves_np)
np.testing.assert_array_equal(df_pd.to_numpy().T, curves_np)
np.testing.assert_array_equal(df_pl.drop("lat").to_numpy().T, curves_np)
print("all tiers identical; longitudes used:", u["lon"].values[idx])

# %% [markdown]
# ## Plot 1: NCL look
# Two curves (82°E and 69°W), blue thin and red thick as in the NCL script, then three curves with markers
# ("MarkLines"), all solid.

# %%
def ncl_axes(figsize=(6, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(-90, 90)
    ax.set_xticks(np.arange(-90, 91, 30))
    ax.xaxis.set_major_formatter(lat_formatter())
    ax.set_ylabel(u.attrs["long_name"])
    ax.set_box_aspect(1)
    return fig, ax

with ncl_style():
    fig, ax = ncl_axes()
    for i, color, lw in ((0, "blue", 1.0), (2, "red", 2.0)):
        ax.plot(lats, curves_np[i], color=color, lw=lw)
    ncl_titles(ax, main="Two curve XY plot")
    fig.savefig(FIG / "xy_2_ncl_a.png")

    fig, ax = ncl_axes()
    for i, (color, marker) in enumerate(zip(["blue", "red", "green"], ["o", "x", "s"])):
        ax.plot(lats, curves_np[i], color=color, marker=marker, ms=4, mfc="none", lw=1.0)
    ncl_titles(ax, main="Multiple line XY plot with markers")
    fig.savefig(FIG / "xy_2_ncl_b.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Name the lines where they end** instead of a legend, or no identification at all as in NCL.
# - **Hue plus brightness.** Colours from a colour-blind-safe set, and the same longitude keeps the same colour.
# - **Markers only when they carry information.** The data is on a regular grid, so markers add noise.
# - **Fewer lines of ink**: no top/right frame, thin grey zero line.

# %%
colors = ["#0072B2", "#E69F00", "#009E73"]     # Okabe-Ito
fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
ax.axhline(0, color="0.8", lw=0.8)
for i, lab in enumerate(labels):
    ax.plot(lats, curves_np[i], color=colors[i], lw=2)
    j = int(np.argmax(curves_np[i]))      # label each curve at its maximum
    ax.annotate(lab, (lats[j], curves_np[i][j]), xytext=(0, 5), textcoords="offset points",
                ha="center", color=colors[i], fontweight="bold")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlim(-90, 90)
ax.set_xticks(np.arange(-90, 91, 30))
ax.xaxis.set_major_formatter(lat_formatter())
ax.set_xlabel("Latitude")
ax.set_ylabel(f"{u.attrs['long_name']} ({u.attrs['units']})")
ax.set_title("Zonal wind at 300 hPa at three longitudes", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_2_better.png", dpi=150)

# %% [markdown]
# ## Plotly
# Plotly takes the "long" form naturally; hovering and clicking a legend entry hides a curve.

# %%
fig_px = go.Figure([go.Scatter(x=df_pl["lat"], y=df_pl[lab], mode="lines", name=lab) for lab in labels])
fig_px.update_layout(title="Zonal wind at 300 hPa at three longitudes", template="simple_white",
                     xaxis_title="Latitude (°N)", yaxis_title=f"{u.attrs['long_name']} ({u.attrs['units']})")
fig_px.write_html(FIG / "xy_2_plotly.html", include_plotlyjs="cdn")
fig_px

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL needs a `(ncurves, npts)` array; matplotlib, pandas and polars just take several columns.
# - NCL's `xyLineColors`/`xyLineThicknesses`/`xyMarkers` arrays map to a loop over `color=`, `lw=`, `marker=`.
# - NCL's `{-69}` is a nearest-value lookup; `.sel(lon=-69, method="nearest")` does the same (neither wraps around 0/360).
