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
# # panel_16: three stacked maps in a reduced-size panel for publication
#
# Python version of NCL's [`panel_16.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_16.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling three plots vertically on a page
# - Making paneled plots smaller on the page (`gsnPanelTop`, `gsnPanelBottom`) and adding text below them (`gsn_text_ndc`)
# - Adding a common labelbar and a common title
#
# Surface (level index 17) zonal wind, meridional wind and wind speed from `80.nc`, time 0. Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from hackn.data import open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_funcs import area_mean_tiers
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
ds = open_dataset("80.nc", decode_times=False)
u = ds["U"].isel(time=0, lev=17)
v = ds["V"].isel(time=0, lev=17)
print("level 17 is", float(u.lev), "hPa")

# %% [markdown]
# ## Tiers
# Wind speed is computed in all three tiers, and its area-weighted global mean is compared.

# %%
spd_ux = np.sqrt(to_ux(u) ** 2 + to_ux(v) ** 2)
spd_xr = np.hypot(u, v)
spd_np = np.hypot(u.values, v.values)
np.testing.assert_allclose(spd_ux.values, spd_np.ravel(), rtol=1e-5)
np.testing.assert_allclose(spd_xr.values, spd_np, rtol=1e-6)
m_ux, m_xr, m_np = area_mean_tiers(spd_xr.astype("float64"))
np.testing.assert_allclose(m_xr, m_np, rtol=1e-9)
assert abs(m_ux - m_xr) < 5e-3 * m_xr
print(f"mean wind speed: UXarray {m_ux:.3f}  xarray {m_xr:.3f}  numpy {m_np:.3f} m/s")

# %% [markdown]
# ## Plot 1: NCL look
# `gsnPanelTop = 0.9` and `gsnPanelBottom = 0.2` leave room around the panel; the caption is placed with `fig.text`, which is `gsn_text_ndc`.

# %%
lev = np.arange(-10, 36, 5.0)
cols = ncl_palette(np.asarray(cmaps.gui_default.colors)[:-2], len(lev) + 1)
with ncl_style():
    fig, axs = plt.subplots(3, 1, figsize=(6.5, 9), subplot_kw=dict(projection=PC), gridspec_kw=dict(top=0.86, bottom=0.30, hspace=0.35, left=0.12, right=0.9))
    for ax, a, name in zip(axs, (u, v, spd_xr), ("zonal wind component", "meridional wind component", "wind speed")):
        cf = ax.contourf(*cyclic(a), levels=lev, colors=cols, extend="both", transform=PC)
        geo(ax, land="none")
        ax.tick_params(labelsize=8)
        ncl_titles(ax, left=name, right="m/s")
    cax = fig.add_axes([0.15, 0.20, 0.7, 0.022])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=lev, format="%g", drawedges=True)
    cb.ax.tick_params(length=0)
    fig.suptitle("A common title", y=0.95)
    fig.text(0.5, 0.14, "Figure 16: A smaller panel plot", ha="center", fontsize=10)
    fig.savefig(FIG / "panel_16_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **u and v share a diverging scale centred on zero**, so sign is the colour. Speed is never negative, so it gets its own sequential scale and colour bar.
#   NCL puts all three on one scale from -10 to 35, which wastes the lower half of the bar on speed.
# - The caption is a real **figure caption** in the document, not text pasted into the picture; the picture carries only the panel titles.

# %%
fig, axs = plt.subplots(3, 1, figsize=(6.5, 9), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
vmax = float(max(abs(u).max(), abs(v).max()))
norm = mcolors.TwoSlopeNorm(0, -vmax, vmax)
for ax, a, t in zip(axs[:2], (u, v), ("Zonal wind", "Meridional wind")):
    pm = ax.pcolormesh(*cyclic(a), cmap="RdBu_r", norm=norm, transform=PC)
    ax.set_title(t, loc="left")
fig.colorbar(pm, ax=axs[:2], shrink=0.7, label="m/s")
pm2 = axs[2].pcolormesh(*cyclic(spd_xr), cmap="viridis", transform=PC)
axs[2].set_title("Wind speed", loc="left")
fig.colorbar(pm2, ax=axs[2], shrink=0.7, label="m/s")
for ax in axs:
    ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.3")
    ax.spines["geo"].set_visible(False)
fig.savefig(FIG / "panel_16_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPanelTop/Bottom` → `gridspec_kw(top=..., bottom=...)`; `gsn_text_ndc` → `fig.text` in figure fractions.
# - NCL's `gsnPanelLabelBar` makes one labelbar for all plots, which is only right when they share levels; matplotlib needs `fig.colorbar` called once on any of the mappables.
# - `gsnPanelYWhiteSpacePercent = 5` → `hspace`.
