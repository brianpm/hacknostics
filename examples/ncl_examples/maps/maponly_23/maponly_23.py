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
# # maponly_23: the shapes of map projections
#
# Python version of NCL's [`maponly_23.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_23.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - Projections grouped by outline shape (circle, rectangle, ellipse), with a land-masked graticule
#
# No data: coastlines and borders come from Natural Earth through cartopy, so there are no library tiers.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import matplotlib.pyplot as plt
import numpy as np

from hackn.ncl_style import ncl_map_ticks, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()


def dress(ax, scale="110m", land="0.8", ocean=None, coast="black", lw=0.4):
    """NCL's default map: grey land, black coastlines."""
    if ocean:
        ax.add_feature(cfeature.OCEAN.with_scale(scale), facecolor=ocean, zorder=0)
    ax.add_feature(cfeature.LAND.with_scale(scale), facecolor=land, zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale(scale), lw=lw, edgecolor=coast)


def region(ax, x0, x1, y0, y1, step=(10, 10)):
    ax.set_extent([x0, x1, y0, y1], PC)
    ncl_map_ticks(ax, *step)


def admin1(countries, scale="10m"):
    """States / provinces of the named countries, as (record, geometry)."""
    path = shpreader.natural_earth(resolution=scale, category="cultural", name="admin_1_states_provinces")
    return [r for r in shpreader.Reader(path).records() if r.attributes["admin"] in countries]


def countries(scale="50m"):
    path = shpreader.natural_earth(resolution=scale, category="cultural", name="admin_0_countries")
    return {r.attributes["NAME"]: r.geometry for r in shpreader.Reader(path).records()}


def bare(ax):
    ax.spines["geo"].set_visible(False)

LON0 = 0
projections = {
    "Stereographic": ccrs.Stereographic(), "LambertEqualArea": ccrs.LambertAzimuthalEqualArea(), "Orthographic": ccrs.Orthographic(),
    "Gnomonic": ccrs.Gnomonic(), "AzimuthalEquidistant": ccrs.AzimuthalEquidistant(), "Satellite": ccrs.NearsidePerspective(),
    "Mercator": ccrs.Mercator(), "Mollweide": ccrs.Mollweide(), "CylindricalEquidistant": ccrs.PlateCarree(),
    "RotatedMercator": ccrs.ObliqueMercator(azimuth=45), "Robinson": ccrs.Robinson(), "LambertConformal": ccrs.LambertConformal(),
    "CylindricalEqualArea": ccrs.EqualEarth(),
}


def gallery(names, ncols, extent=None, **style):
    nrows = -(-len(names) // ncols)
    fig = plt.figure(figsize=(3.6 * ncols, 3 * nrows), layout="constrained")
    for k, name in enumerate(names):
        ax = fig.add_subplot(nrows, ncols, k + 1, projection=projections[name])
        if extent:
            ax.set_extent(extent, PC)
        elif name == "Gnomonic":                          # cannot show a whole hemisphere; cartopy draws streaks if asked to
            ax.set_extent([-40, 40, -40, 40], PC)
        else:
            ax.set_global()
        dress(ax, **style)
        ax.set_title(name, fontsize=10)
    return fig

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    names = ["Orthographic", "LambertEqualArea", "AzimuthalEquidistant", "Satellite", "Stereographic", "Gnomonic", "Mercator", "LambertConformal",
             "RotatedMercator", "Mollweide", "Robinson", "CylindricalEquidistant", "CylindricalEqualArea"]
    fig = gallery(names, 4, land="tan", ocean="lightblue")
    for ax in fig.axes:
        ax.gridlines(color="black", linestyle=":", lw=0.5)
    fig.savefig(FIG / "maponly_23_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Show the distortion rather than the outline: Tissot circles are equal on the globe, so their size and shape on the map show what each projection does.

# %%
names = ["Mollweide", "Robinson", "CylindricalEquidistant", "CylindricalEqualArea", "Orthographic", "Stereographic"]
fig = gallery(names, 3, land="#d9d4c7", coast="#8a8577", lw=0.3)
for ax in fig.axes:
    for lat in (-45, 0, 45):
        ax.tissot(rad_km=700, lons=np.arange(-150, 181, 60), lats=[lat], facecolor="#0072B2", alpha=0.5)
fig.savefig(FIG / "maponly_23_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
