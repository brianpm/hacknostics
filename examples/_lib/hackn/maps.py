"""Map helpers shared by the contour-on-map examples (cartopy; imported lazily so `hackn` stays light)."""
import numpy as np

from .ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_titles


def ncl_contour_map(da, levels, colors, title, left=None, right=None, label_stride=1, land="white", land_on_top=False,
                    extent=(-180, 180, -90, 90), figsize=(9, 6), extend="both"):
    """NCL-look filled-contour map of a regular lat/lon DataArray (dims lat, lon) on a PlateCarree map.
    `colors` is a palette (N x 3); it is thinned like NCL if longer than needed. `land` is a fill colour
    or None. Call inside `with ncl_style():`. Returns the figure."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cartopy.util as cutil
    import matplotlib.pyplot as plt

    cols = ncl_palette(colors, len(levels) + 1)
    z, lon = cutil.add_cyclic_point(da.values, coord=da["lon"].values)
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    if land and not land_on_top:
        ax.add_feature(cfeature.LAND, facecolor=land, edgecolor="none", zorder=0)
    cf = ax.contourf(lon, da["lat"].values, z, levels=levels, colors=cols, extend=extend, transform=ccrs.PlateCarree(), zorder=1)
    if land and land_on_top:
        ax.add_feature(cfeature.LAND, facecolor=land, edgecolor="none", zorder=2)
    ax.add_feature(cfeature.COASTLINE, lw=0.6, zorder=3)
    ncl_map_ticks(ax, extent=extent)
    ncl_titles(ax, main=title, left=left, right=right)
    cb = ncl_labelbar(fig, ax, cf, levels, shrink=0.8)
    for i, lab in enumerate(cb.ax.get_xticklabels()):
        lab.set_visible(i % label_stride == 0)
    return fig


def ux_cells(ax, uda, cmap, vmin, vmax):
    """Draw a UxDataArray's cells as polygons on a cartopy axes; returns the PolyCollection (for a colourbar)."""
    import cartopy.crs as ccrs
    pc = uda.to_polycollection()
    pc.set_cmap(cmap)
    pc.set_clim(vmin, vmax)
    pc.set_transform(ccrs.PlateCarree())
    pc.set_antialiased(False)
    ax.add_collection(pc)
    ax.set_global()
    return pc


def tri_contourf(ax, lon, lat, triangles, values, levels, colors, extend="both", max_span=180.0):
    """Filled contours of node data on a triangular mesh (NCL `trGridType = "TriangularMesh"`).
    Triangles that straddle the date line (lon span > max_span) are dropped instead of being drawn across the map."""
    import cartopy.crs as ccrs
    import matplotlib.tri as mtri
    lon, tri = np.asarray(lon), np.asarray(triangles)
    span = np.ptp(lon[tri], axis=1)
    t = mtri.Triangulation(lon, np.asarray(lat), tri, mask=span > max_span)
    return ax.tricontourf(t, np.asarray(values), levels=levels, colors=colors, extend=extend, transform=ccrs.PlateCarree())
