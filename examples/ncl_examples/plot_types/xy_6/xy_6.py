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
# # xy_6: explicit axis labelling
#
# Python version of NCL's [`xy_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_6.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Putting your own labels on the x axis (`tmXBMode = "Explicit"`, `tmXBValues`, `tmXBLabels`)
#
# Nino-3 SST anomalies (`Jsst.nc`, ×0.1), sampled in January of eleven warm years. Tiers: xarray → numpy → pandas → polars.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from hackn.data import open_dataset
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("Jsst.nc")
warm = np.array([1951, 1953, 1957, 1963, 1965, 1969, 1972, 1976, 1982, 1987, 1991])
want = warm * 100 + 1                    # YYYYMM of January, to match `date`

# %% [markdown]
# ## Tiers
# NCL loops with `ind(warm_date_yrs(n) .eq. date)`. In xarray, put `date` on the index and select; numpy uses `isin`;
# pandas `isin`; polars `is_in`. `date` is a float, so it is compared after casting to int.

# %%
sst = ds["SST"] * 0.1
y_xr = sst.where(ds["date"].astype(int).isin(want), drop=True).values

date_i = ds["date"].values.astype(int)
y_np = (ds["SST"].values * 0.1)[np.isin(date_i, want)]

df_pd = pd.DataFrame({"date": date_i, "sst": ds["SST"].values * 0.1})
y_pd = df_pd[df_pd["date"].isin(want)]["sst"].to_numpy()

df_pl = pl.DataFrame({"date": date_i, "sst": ds["SST"].values * 0.1})
y_pl = df_pl.filter(pl.col("date").is_in(want))["sst"].to_numpy()

for y in (y_xr, y_pd, y_pl):
    np.testing.assert_allclose(y, y_np, rtol=1e-6)
assert len(y_np) == len(warm)
y = y_np
x = np.arange(len(warm))
print(dict(zip(warm, y.round(2))))

# %% [markdown]
# ## Plot 1: NCL look
# The points are equally spaced at 0, 1, ..., 10 with year labels at those positions. NCL's `tmLabelAutoStride`
# drops labels that would collide; matplotlib does not, so with 11 labels at this size they all fit.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(x, y, color="black")
    ax.set_xticks(x, warm)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ncl_titles(ax, main="Explicit axis labeling")
    fig.savefig(FIG / "xy_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A line through events that are years apart is misleading.** The x spacing is by event, not by time,
#   so this is a set of eleven values, not a time series. Points (or bars) say so; a line implies continuity.
# - Labels under the points, the unit on the y axis, and the zero line.

# %%
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
ax.axhline(0, color="0.6", lw=0.8)
ax.plot(x, y, "o", color="#0072B2")
ax.vlines(x, 0, y, color="#0072B2", lw=1)
ax.set_xticks(x, warm)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(ylabel="Nino-3 SST anomaly (°C)", xlabel="January of warm event year")
ax.set_title("Nino-3 anomaly at the start of 11 warm events", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `tmXBMode="Explicit"` + `tmXBValues` + `tmXBLabels` → one call: `ax.set_xticks(positions, labels)`.
# - `tmLabelAutoStride` has no equivalent; thin the labels yourself if they collide.
# - Years are plotted at equal spacing on purpose, as in the NCL example.
