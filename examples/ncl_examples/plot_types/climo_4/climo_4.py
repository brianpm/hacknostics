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
# # climo_4: zonally averaged annual cycle (latitude vs. month)
#
# Python version of NCL's [`climo_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/climo_4.ncl)
# (gallery page: [Climatologies](https://www.ncl.ucar.edu/Applications/climo.shtml)).
#
# **Concepts illustrated**
# - Drawing a latitude/time contour plot
# - Calculating a zonally averaged annual cycle
# - Setting contour colours using RGB triplets
# - Explicitly setting tickmarks and labels on the bottom X axis
# - Explicitly setting contour levels
# - Transposing an array
#
# Tiers (spatial data): UXarray → xarray → numpy. Each takes 18 years of monthly precipitation (1979-1996)
# to a (latitude x month) table of long-term monthly means averaged over longitude.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import uxarray as ux
from matplotlib.colors import BoundaryNorm, ListedColormap

from hackn.data import open_dataset
from hackn.ncl_style import lat_formatter, ncl_labelbar, ncl_palette, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## Data
# `xieArkin-T42.nc` is CPC merged precipitation on a T42 Gaussian grid. The file is not CF-compliant: `time`
# holds integers of the form `YYMM` (7901 for January 1979), so it has to be turned into dates before xarray can
# group by month. NCL's `clmMonTLL` avoids this by assuming the first record is a January and that the number of
# months is a multiple of 12; here we parse the dates, which is safer.

# %%
ds = open_dataset("xieArkin-T42.nc", decode_times=False)
yymm = ds["time"].astype(int).values
yy, mm = yymm // 100, yymm % 100
time = pd.to_datetime({"year": np.where(yy < 50, 2000 + yy, 1900 + yy), "month": mm, "day": 15})
P = ds["prc"].assign_coords(time=time)
lat = ds["lat"].values
print(P.time.values[0], "->", P.time.values[-1], "|", P.attrs)

# %% [markdown]
# ## Tier 1: UXarray
# The lat/lon grid is described as an unstructured grid (see `ave_1` for the details: `Grid.from_structured`,
# face order lat-major). Then both steps are UXarray/xarray calls on the unstructured data:
# the monthly climatology (`groupby("time.month").mean()`) and `zonal_mean(lat=...)`, which on an MPAS or
# HEALPix mesh would integrate the cells that intersect each latitude circle.

# %%
grid = ux.Grid.from_structured(lon=ds["lon"].values, lat=lat)
uxP = ux.UxDataArray(P.stack(n_face=("lat", "lon")).transpose("time", "n_face").values,
                     dims=["time", "n_face"], coords={"time": time}, uxgrid=grid, name="prc", attrs=P.attrs)
clim_ux = uxP.groupby("time.month").mean()
zonal_ux = clim_ux.zonal_mean(lat=lat).rename(latitudes="lat").transpose("lat", "month")
zonal_ux

# %% [markdown]
# ## Tier 2: xarray
# NCL: `clmMonTLL` then `dim_avg_n_Wrap(Pclm, 2)` then `transpose`. xarray: `groupby`, `mean("lon")`, `transpose`.

# %%
zonal_xr = P.groupby("time.month").mean().mean("lon").transpose("lat", "month")

# %% [markdown]
# ## Tier 3: numpy
# 216 months = 18 years x 12, so reshape to (year, month, lat, lon) and average over year and longitude.

# %%
zonal_np = P.values.reshape(-1, 12, P.sizes["lat"], P.sizes["lon"]).mean(axis=(0, 3)).T    # (lat, month)

# %%
np.testing.assert_allclose(zonal_xr.values, zonal_np, atol=1e-5)
np.testing.assert_allclose(zonal_ux.values, zonal_xr.values, atol=1e-4)
print("max |UXarray - xarray| =", float(np.abs(zonal_ux.values - zonal_xr.values).max()))

# %% [markdown]
# ## Plot 1: NCL look
# The colour table is given as RGB triplets, ten colours, but there are only nine fill regions (eight explicit
# levels). NCL then picks nine colours evenly spaced from the ten, which drops the fifth; `ncl_palette`
# does the same. The labelbar sits under the plot with the labels on the box boundaries.

# %%
levels = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 7.5]
rgb = np.array([[255, 255, 255], [244, 255, 244], [217, 255, 217], [163, 255, 163], [106, 255, 106],
                [43, 255, 106], [0, 224, 0], [0, 134, 0], [255, 255, 0], [255, 127, 0]]) / 255
colors = ncl_palette(rgb, len(levels) + 1)
cmap = ListedColormap(colors[1:-1]).with_extremes(under=colors[0], over=colors[-1])
norm = BoundaryNorm(levels, cmap.N)
months = np.arange(12)

with ncl_style():
    fig, ax = plt.subplots(figsize=(6, 8))
    cf = ax.contourf(months, lat, zonal_xr.values, levels=levels, cmap=cmap, norm=norm, extend="both")
    ax.set_xticks(months, list("JFMAMJJASOND"))
    ax.set_yticks(np.arange(-60, 61, 30))
    ax.yaxis.set_major_formatter(lat_formatter())
    ax.xaxis.set_tick_params(which="minor", bottom=False, top=False)
    ncl_titles(ax, main="Zonally Averaged Annual Cycle", left=P.attrs["long_name"], right=P.attrs["units"])
    ncl_labelbar(fig, ax, cf, levels)
    fig.savefig(FIG / "climo_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A sequential colormap that matches the data.** Precipitation is a magnitude from zero upward, so a single-hue
#   ramp (light to dark) reads as "more". NCL's ramp goes white, green, yellow, orange, which mixes two ideas
#   and does not convert well to greyscale.
# - **A colorbar at the side**, with units in its label, instead of a unit string tucked in a corner.
# - **Month names that read as months** (Jan, Feb, ... ) instead of single letters; JFMAMJJASOND is ambiguous.
# - **Thin contour lines** at the same levels let you read values off the fill.
# - **No frame ticks on the far sides.** The y axis is latitude with N/S labels as in the original.

# %%
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
cf = ax.contourf(months, lat, zonal_xr.values, levels=levels, cmap="YlGnBu", extend="both")
ax.contour(months, lat, zonal_xr.values, levels=levels, colors="white", linewidths=0.4, alpha=0.7)
ax.set_xticks(months, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_yticks(np.arange(-60, 61, 30))
ax.yaxis.set_major_formatter(lat_formatter())
for s in ("top", "right", "left", "bottom"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.set_title("Zonally averaged annual cycle of precipitation, 1979-1996", loc="left", fontweight="bold")
cb = fig.colorbar(cf, ax=ax, ticks=levels, shrink=0.85, pad=0.02)
cb.set_label(f"{P.attrs['long_name']} ({P.attrs['units']})")
fig.savefig(FIG / "climo_4_better.png", dpi=150)

# %% [markdown]
# ## Plotly
# `Heatmap` and `Contour` both work; the filled `Contour` is the closest to the above.

# %%
fig_px = go.Figure(go.Contour(z=zonal_xr.values, x=["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"],
                              y=lat, colorscale="YlGnBu", contours=dict(start=0.5, end=7.5, size=1),
                              colorbar=dict(title=P.attrs["units"])))
fig_px.update_layout(title="Zonally averaged annual cycle of precipitation", template="simple_white",
                     yaxis_title="Latitude")
fig_px.write_html(FIG / "climo_4_plotly.html", include_plotlyjs="cdn")
fig_px

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `clmMonTLL(P(0:215,:,:))` assumes the first record is a January. With `groupby("time.month")` the dates decide
#   the months, but they have to be real dates first (this file has YYMM integers).
# - Colours: NCL's `cnFillPalette` with more colours than regions drops colours evenly; matplotlib's `ListedColormap`
#   does not, so `ncl_palette` is used. Passing all ten colours to `ListedColormap` would shift every region's colour.
# - `gsn_csm_lat_time` puts latitude on the vertical axis and hides the data's time axis; we do the same by
#   plotting month on x and latitude on y (NCL's `transpose`).
