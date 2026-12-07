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
# # panel_43: four maps paneled with extra space between the columns, a z-score plot in the gap and angled text around it
#
# Python version of NCL's [`panel_43.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/panel_43.ncl)
# (gallery page: [Panels](https://www.ncl.ucar.edu/Applications/panel.shtml)).
#
# **Concepts illustrated**
# - Paneling with extra space between the figure columns (`gsnPanelXWhiteSpacePercent`); identifying letters A, B, C, D (`gsnPanelFigureStrings`)
# - Scaling an input array to a specified range (`scale_values`), here to -2 to 2
# - Placing an entirely different contour plot in the open space; text around it at angles (`gsn_text_ndc`, `txAngleF`)
#
# **The centre plot is synthetic:** its 4 x 4 "z-scores" come from NCL's `generate_2d_array(2,2,-2,2,0,(/4,4/))`, which cannot be reproduced; `hackn.ncl_funcs.generate_2d_array` stands in, so that field is not NCL's. The maps are real data (`uv300.nc`).
# The top-left and bottom-left maps show the same field (`UW = uw`), as do the right ones; the script only needs four plots. Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import cyclic
from hackn.ncl_funcs import area_mean_tiers, generate_2d_array
from hackn.ncl_style import ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

uv = open_dataset("uv300.nc", decode_times=False)
uw, us = uv["U"].isel(time=0), uv["U"].isel(time=1)          # January and July
tval = generate_2d_array(2, 2, -2, 2, 0, (4, 4))
print(uw.shape, float(uw.min()), float(uw.max()), float(us.min()), float(us.max()))

# %% [markdown]
# ## Tiers
# The map data are `U` at the first two times of `uv300.nc` (January and July), each scaled linearly onto [-2, 2] as `scale_values` does. A linear map commutes with the area-weighted mean, so the mean of the scaled field must equal the scaled mean of the original: that is the check, in all three tiers.

# %%
def scale_values(x, lo, hi):
    """NCL's `scale_values`: linear map of x onto [lo, hi]."""
    return lo + (hi - lo) * (x - x.min()) / (x.max() - x.min())


tw, ts = scale_values(uw, -2, 2), scale_values(us, -2, 2)
for raw, new in [(uw, tw), (us, ts)]:
    m_raw = area_mean_tiers(raw)
    m_new = area_mean_tiers(new)
    expect = [-2 + 4 * (m - float(raw.min())) / float(raw.max() - raw.min()) for m in m_raw]
    np.testing.assert_allclose(m_new[1], expect[1], rtol=1e-6)      # the data are float32
    np.testing.assert_allclose(m_new[2], expect[2], rtol=1e-6)
    assert abs(m_new[0] - expect[0]) < 1e-4
    assert np.isclose(float(new.min()), -2) and np.isclose(float(new.max()), 2)
    print("scaled mean (UXarray, xarray, numpy):", np.round(m_new, 4))
A, B = tw, ts

# %% [markdown]
# ## Plot 1: NCL look
# A 2 x 2 panel of maps with 25% extra space between the columns; the left and right columns are the January and July fields, each twice. Letters A to D at the top left, y strings "Negative NBP" and "Positive NBP" at the left,
# one panel labelbar below (NCV_jaisnd), and the extra plot placed by its figure position in the gap between the columns, with four angled labels at its corners.

# %%
levels = np.arange(-2, 2.01, 0.2)
cols = ncl_palette(np.asarray(cmaps.NCV_jaisnd.colors), len(levels) + 1)
tlev = np.arange(-2, 2.01, 0.2)
tcols = ncl_palette(np.asarray(cmaps.NCV_jaisnd.colors), len(tlev) + 1)
with ncl_style():
    fig = plt.figure(figsize=(10, 7.5))
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.88, bottom=0.2, hspace=0.25, wspace=0.5)
    axs = np.array([[fig.add_subplot(gs[r, c], projection=PC) for c in range(2)] for r in range(2)])
    for (r, c), f in zip([(0, 0), (0, 1), (1, 0), (1, 1)], [A, B, A, B]):
        ax = axs[r, c]
        lon, lat, z = cyclic(f)
        cf = ax.contourf(lon, lat, z, levels=levels, colors=cols, extend="both", transform=PC)
        ax.coastlines(lw=0.4)
        ax.set_global()
        ax.set_xticks([-180, -120, -60, 0, 60, 120, 180], crs=PC); ax.set_yticks([-60, -30, 0, 30, 60], crs=PC)
        ax.tick_params(labelbottom=False, labelleft=False, labelsize=6)
        ax.text(0.01, 0.97, "ABCD"[2 * r + c], transform=ax.transAxes, ha="left", va="top", fontsize=9, bbox=dict(fc="w", ec="none", pad=1))
    ncl_titles(axs[0, 0], center="LPJ GUESS"); ncl_titles(axs[0, 1], center="TRENDY")
    axs[0, 0].text(-0.06, 0.5, "Negative NBP", transform=axs[0, 0].transAxes, rotation=90, ha="right", va="center", fontsize=9)
    axs[1, 0].text(-0.06, 0.5, "Positive NBP", transform=axs[1, 0].transAxes, rotation=90, ha="right", va="center", fontsize=9)
    cax = fig.add_axes([0.2, 0.09, 0.6, 0.025])
    fig.colorbar(cf, cax=cax, orientation="horizontal", ticks=levels[::2] if len(levels) > 12 else levels).ax.tick_params(labelsize=7)

    # the extra plot in the gap: 0.125 of the figure width, centred between the columns and the rows
    fig.canvas.draw()
    p00, p01, p10 = axs[0, 0].get_position(), axs[0, 1].get_position(), axs[1, 0].get_position()
    xm, ym = (p00.x1 + p01.x0) / 2, (p00.y0 + p10.y1) / 2
    w, h = 0.125, 0.125 * 10 / 7.5
    tax = fig.add_axes([xm - w / 2, ym - h / 2, w, h])
    tcf = tax.contourf(np.arange(4), np.arange(4), tval, levels=tlev, colors=tcols, extend="both")
    tax.set_xlabel("T z-score", fontsize=6); tax.set_ylabel("P z-score", fontsize=6)
    tax.tick_params(labelsize=5)
    tax.grid(True, color="k", lw=0.5, ls=(0, (2, 2)) if False else ":", zorder=5)
    tax.set_axisbelow(False)
    ylo = ym - h / 2 - 0.06
    yhi = ym + h / 2 + 0.035
    for txt, x, y, ang, colr in [("UpperLeft", xm - w / 2 - 0.02, yhi, 45, "k"), ("UpperRight", xm + w / 2 + 0.02, yhi, -45, "b"),
                                 ("LowerLeft", xm - w / 2 - 0.02, ylo, -45, "r"), ("LowerRight", xm + w / 2 + 0.02, ylo, 45, "g")]:
        fig.text(x, y, txt, rotation=ang, rotation_mode="anchor", ha="center", va="center", fontsize=6, color=colr)
    fig.savefig(FIG / "panel_43_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **The extra plot is part of the layout:** a middle column in the `GridSpec` (width ratios 1 : 0.55 : 1) holds it, so nothing is positioned by typed-in fractions of the page, and it moves with the maps when the figure is resized.
# - **The corner labels belong to the plot's own coordinates:** they are drawn inside the z-score axes at the four quadrants, not floating around it at angles.
# - **One colour scale for the two map columns,** with a diverging palette whose neutral colour is the value 0 (the data were scaled to be symmetric about 0).

# %%
from matplotlib.colors import TwoSlopeNorm
fig = plt.figure(figsize=(10, 6.2), layout="constrained")
gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.55, 1])
maps = [fig.add_subplot(gs[r, c], projection=ccrs.Robinson()) for r in range(2) for c in (0, 2)]
norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
for ax, f, lab in zip(maps, [A, B, A, B], "ABCD"):
    lon, lat, z = cyclic(f)
    im = ax.pcolormesh(lon, lat, z, cmap="RdBu_r", norm=norm, transform=PC, shading="auto")
    ax.coastlines(lw=0.4)
    ax.set_title(lab, loc="left", fontweight="bold")
maps[0].set_title("A   LPJ GUESS", loc="left", fontweight="bold"); maps[1].set_title("B   TRENDY", loc="left", fontweight="bold")
fig.colorbar(im, ax=maps, orientation="horizontal", shrink=0.6, pad=0.04, extend="both", label="scaled U (relative units)")
tax = fig.add_subplot(gs[:, 1])
tim = tax.pcolormesh(np.arange(4), np.arange(4), tval, cmap="PuOr_r", vmin=-2, vmax=2, shading="nearest")
tax.set_aspect("equal"); tax.set_xticks(range(4)); tax.set_yticks(range(4))
tax.set_xlabel("T z-score"); tax.set_ylabel("P z-score")
for txt, (x, y), ha, va in [("UpperLeft", (0.03, 0.97), "left", "top"), ("UpperRight", (0.97, 0.97), "right", "top"),
                            ("LowerLeft", (0.03, 0.03), "left", "bottom"), ("LowerRight", (0.97, 0.03), "right", "bottom")]:
    tax.text(x, y, txt, transform=tax.transAxes, ha=ha, va=va, fontsize=8, bbox=dict(fc="w", ec="none", alpha=0.8, pad=1.5))
fig.colorbar(tim, ax=tax, orientation="vertical", shrink=0.6, label="z-score (synthetic)")
fig.suptitle("panel_43: maps with a z-score panel in the gap (z-scores synthetic)", fontweight="bold")
fig.savefig(FIG / "panel_43_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnPanelXWhiteSpacePercent = 25` → `GridSpec(wspace=...)`; the extra plot's `vpXF`, `vpYF`, `vpWidthF`, `vpHeightF` (NCL's figure fractions, `vpYF` the top edge) → `fig.add_axes([x, y_bottom, w, h])`, with the height scaled by the figure aspect ratio to keep it square.
# - `gsn_text_ndc(wks, text, x, y, txres)` with `txAngleF`, `txFontColor` → `fig.text(x, y, text, rotation=..., color=...)`.
# - `tmXMajorGrid`, `tmXMajorGridLineDashPattern` → `ax.grid(..., ls=...)`.
# - `scale_values` (a user function in the script) → a one-line xarray expression; coordinates are kept automatically (NCL's `copy_VarCoords`).
# - `generate_2d_array(2,2,-2,2,0,(/4,4/))` → seeded stand-in; the z-scores are not NCL's.
