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
# # xy_1: a basic XY plot
#
# Python version of NCL's [`xy_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_1.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Drawing a black-and-white XY plot
#
# This is 1-D data, so the tiers are xarray → numpy → pandas → polars. They all select the same
# profile: zonal wind at 300 hPa along the longitude nearest 82°E, first time step.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl

from hackn.data import open_dataset
from hackn.ncl_style import lat_formatter, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## Data
# `uv300.nc` is the NCL sample file: `U(time, lat, lon)`, 2 times on a 64 x 128 grid.

# %%
ds = open_dataset("uv300.nc")
u = ds["U"]
u

# %% [markdown]
# ## Tier 1: xarray
# NCL's `u(0,:,{82})` selects by coordinate value with braces. In xarray that is `.sel(..., method="nearest")`.

# %%
prof_xr = u.isel(time=0).sel(lon=82, method="nearest")
lat = prof_xr["lat"].values

# %% [markdown]
# ## Tier 2: numpy
# Find the index of the nearest longitude yourself.

# %%
i82 = np.abs(u["lon"].values - 82).argmin()
prof_np = u.values[0, :, i82]

# %% [markdown]
# ## Tier 3: pandas
# A table with one row per latitude. This is the natural form when the next step is a group-by, a join or a CSV.

# %%
df_pd = pd.DataFrame({"lat": lat, "U": prof_np})
df_pd.head()

# %% [markdown]
# ## Tier 4: polars
# The same table in polars. Selecting rows and columns uses expressions, and there is no index.

# %%
df_pl = pl.DataFrame({"lat": lat, "U": prof_np})
df_pl.head()

# %%
np.testing.assert_array_equal(prof_xr.values, prof_np)
np.testing.assert_array_equal(df_pd["U"].to_numpy(), prof_np)
np.testing.assert_array_equal(df_pl["U"].to_numpy(), prof_np)
print("all tiers identical; selected lon =", float(u["lon"][i82]))

# %% [markdown]
# ## Plot 1: NCL look
# NCL's `gsn_csm_xy` knows `lat` is a latitude, so the axis is labelled 90S ... 90N and the y label comes
# from `long_name`. The axes are square.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(lat, prof_np)
    ax.set_xlim(-90, 90)
    ax.set_xticks(np.arange(-90, 91, 30))
    ax.xaxis.set_major_formatter(lat_formatter())
    ax.set_ylabel(u.attrs["long_name"])
    ax.set_box_aspect(1)
    ncl_titles(ax, main="Basic XY plot")
    fig.savefig(FIG / "xy_1_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Say what and where.** The title states what is plotted, at which level and along which longitude.
# - **Units on the axis**, not a bare variable name, and a labelled zero line since the wind changes sign.
# - **Less ink.** No top or right frame, and a wide plot suits a latitude profile.
# - **Annotate the story.** The strongest jet is labelled directly.

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.axhline(0, color="0.7", lw=0.8)
ax.plot(lat, prof_np, color="#1f4e79", lw=2)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_xlim(-90, 90)
ax.set_xticks(np.arange(-90, 91, 30))
ax.xaxis.set_major_formatter(lat_formatter())
ax.set_xlabel("Latitude")
ax.set_ylabel(f"{u.attrs['long_name']} ({u.attrs['units']})")
ax.set_title("Zonal wind at 300 hPa along 82°E", loc="left", fontweight="bold")
jet_n, jet_s = prof_np.argmax(), prof_np.argmin()
ax.annotate("northern jet", (lat[jet_n], prof_np[jet_n]), xytext=(-60, -6), textcoords="offset points",
            ha="right", va="top", arrowprops=dict(arrowstyle="-", color="0.5"))
fig.savefig(FIG / "xy_1_better.png", dpi=150)

# %% [markdown]
# ## Plotly

# %%
fig_px = go.Figure(go.Scatter(x=df_pl["lat"], y=df_pl["U"], mode="lines"))
fig_px.update_layout(title="Zonal wind at 300 hPa along 82°E", template="simple_white",
                     xaxis_title="Latitude (°N)", yaxis_title=f"{u.attrs['long_name']} ({u.attrs['units']})")
fig_px.write_html(FIG / "xy_1_plotly.html", include_plotlyjs="cdn")
fig_px

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL `{82}` (coordinate subscript) → `.sel(lon=82, method="nearest")`; `(0)` → `.isel(time=0)`.
# - `gsn_csm_xy` adds the latitude tick labels, axis names and four-sided ticks for you; in matplotlib these are
#   `hackn.ncl_style` (`lat_formatter`, `ncl_style`).
