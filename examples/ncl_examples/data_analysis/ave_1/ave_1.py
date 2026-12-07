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
# # ave_1: global weighted average
#
# Python version of NCL's [`ave_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/ave_1.ncl)
# (gallery page: [Weighted Averages](https://www.ncl.ucar.edu/Applications/ave.shtml)).
#
# **Concepts illustrated** (from the NCL page)
# - Calculating a global weighted average
# - Drawing a time series plot
# - Copying attributes from one variable to another
#
# The same average is computed three ways, in the order UXarray → xarray → numpy, and the results are
# checked against each other. Then the time series is plotted twice: once to look like NCL's output, once
# the way we would draw it today.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import uxarray as ux

from hackn.data import open_dataset
from hackn.ncl_funcs import wgt_areaave
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## Data
#
# 100 monthly means of surface temperature `TS` on a 64 x 128 Gaussian grid, from a CCSM run (the file NCL
# uses; fetched and cached by `hackn.data`). The file's time units (`days since 0000-00-00`) are not valid
# CF, so we open it with `decode_times=False`. NCL plots against time step anyway.
#
# `gw` holds the Gaussian weights, which are what `wgt_areaave` uses in NCL.

# %%
ds = open_dataset("b003_TS_200-299.nc", decode_times=False)
ts, gw = ds["TS"], ds["gw"]
ds

# %% [markdown]
# ## Tier 1: UXarray
#
# UXarray works on unstructured grids, so a lat/lon grid first has to be described as one: every
# lat/lon cell becomes a quadrilateral face. The weights are then the **spherical areas of those faces**
# (`weighted_mean()` with no arguments), not the Gaussian weights. This is the version that carries over
# unchanged to an MPAS or HEALPix mesh.
#
# Two details:
# - `Grid.from_structured(lon=, lat=)` is used because the Dataset route
#   (`UxDataset.from_structured`) insists on regularly spaced latitudes, and a Gaussian grid is not.
# - The face order is `("lat", "lon")` with lon varying fastest, so the data is stacked in that order.

# %%
grid = ux.Grid.from_structured(lon=ds["lon"].values, lat=ds["lat"].values)
uxts = ux.UxDataArray(
    ts.stack(n_face=("lat", "lon")).transpose("time", "n_face").values,
    dims=["time", "n_face"], uxgrid=grid, name="TS", attrs=ts.attrs,
)
globav_ux = uxts.weighted_mean().to_xarray()   # face-area weights
globav_ux.attrs = ts.attrs                     # NCL: copy_VarAtts(ts, globav)

# %% [markdown]
# ## Tier 2: xarray
#
# `DataArray.weighted()` takes the weights along `lat` and averages over `lat` and `lon`. This is the
# direct equivalent of `wgt_areaave(ts, gw, 1.0, 0)`; see `hackn.ncl_funcs.wgt_areaave`. Unlike NCL,
# attributes are kept, so the `copy_VarAtts` step disappears.

# %%
globav_xr = wgt_areaave(ts, gw)
globav_xr.attrs

# %% [markdown]
# ## Tier 3: numpy
#
# Normalize the weights, weight the latitude axis, sum over latitude, and take the plain mean over
# longitude. There is no metadata, and no NaN handling (NCL's option `0` skips missing values; the
# xarray version does so too). This data has no missing values.

# %%
w = gw.values / gw.values.sum()
globav_np = (ts.values * w[None, :, None]).sum(axis=1).mean(axis=1)

# %% [markdown]
# ## Do the tiers agree?
#
# xarray and numpy use the same weights, so they match to float32 round-off. UXarray weights by
# true face area rather than Gaussian weights, so it differs by a few thousandths of a kelvin on a
# ~288 K signal.

# %%
np.testing.assert_allclose(globav_xr.values, globav_np, atol=1e-3)
np.testing.assert_allclose(globav_ux.values, globav_xr.values, atol=1e-2)
print("max |xarray - numpy|  =", float(np.abs(globav_xr.values - globav_np).max()))
print("max |UXarray - xarray| =", float(np.abs(globav_ux.values - globav_xr.values).max()))

# %% [markdown]
# ## Plot 1: NCL look
#
# `ncl_style()` sets NCL's defaults: black line, ticks on all four sides pointing out, minor ticks, and
# titles above the frame.

# %%
x = np.arange(globav_xr.size)
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, globav_xr.values)
    ax.set_xlim(0, x[-1])
    ax.set_xlabel("Time Steps")
    ax.set_ylabel(f"{globav_xr.long_name}  ({globav_xr.units})")
    ncl_titles(ax, main="Global Weighted Average")
    fig.savefig(FIG / "ave_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
#
# What changes, and why:
# - **A real time axis.** The file is monthly (steps are ~30 days apart), so the x axis is in model
#   years rather than "Time Steps".
# - **Two lines, one message.** The thin line is the monthly value, so the seasonal cycle shows. The thick
#   line is a 12-month running mean, which shows the slow change underneath.
# - **Less ink.** No top or right frame, no tick marks on the far sides, no minor ticks. The y axis does
#   not start at zero because the quantity is a temperature.
# - **Labels on the data.** Lines are named directly, so no legend is needed. Units sit on the axis.
# - **Colour.** One hue for the data, grey for the context line, and it still works in greyscale.

# %%
years = ts["time"].values / 365.0                       # model years (time is in days)
smooth = globav_xr.rolling(time=12, center=True).mean()

fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
ax.plot(years, globav_xr, color="0.65", lw=0.9)
ax.plot(years, smooth, color="#c0392b", lw=2.2)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.set_xlabel("Model year")
ax.set_ylabel(f"{globav_xr.long_name} ({globav_xr.units})")
ax.set_title("Global-mean surface temperature", loc="left", fontweight="bold")
ax.annotate("monthly", (years[10], globav_xr.values[10]), xytext=(0, 8),
            textcoords="offset points", color="0.4", ha="center")
ax.annotate("12-month running mean", (years[60], smooth.values[60]), xytext=(0, -26),
            textcoords="offset points", color="#c0392b", ha="center", fontweight="bold")
fig.savefig(FIG / "ave_1_better.png", dpi=150)

# %% [markdown]
# ## Plotly (for exposure)
#
# The same series in plotly. Hover reads out the values, and the figure zooms and pans.

# %%
fig_px = go.Figure(go.Scatter(x=years, y=globav_xr.values, mode="lines", name="monthly"))
fig_px.update_layout(
    title="Global-mean surface temperature", template="simple_white",
    xaxis_title="Model year", yaxis_title=f"{globav_xr.long_name} ({globav_xr.units})",
)
fig_px.write_html(FIG / "ave_1_plotly.html", include_plotlyjs="cdn")
fig_px

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's `wgt_areaave` needs `copy_VarAtts` to keep metadata. xarray keeps attributes through
#   `.weighted().mean()`.
# - NCL weights by Gaussian weights `gw`. With no `gw` in the file, use `cos(lat)`
#   (`hackn.ncl_funcs.lat_weights`). UXarray uses spherical face areas, so its answer differs slightly.
# - `in` is a Python keyword, so NCL's `in = addfile(...)` becomes `ds = open_dataset(...)`.
