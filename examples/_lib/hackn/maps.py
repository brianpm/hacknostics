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


def map_with_zonal(da, levels, colors, title, zonal_xlim=None, zonal_ref=None, zonal_ticks=None, left=None, right=None,
                   label_stride=1, land=None, figsize=(10, 6), zonal_color="black"):
    """NCL `gsnZonalMean` look: a filled-contour map with the zonal mean (value vs latitude) in a narrow panel on its right.
    `da` is a regular (lat, lon) DataArray. Call inside `with ncl_style():`. Returns (fig, map_axes, zonal_axes)."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cartopy.util as cutil
    import matplotlib.pyplot as plt
    from .ncl_style import lat_formatter

    cols = ncl_palette(colors, len(levels) + 1)
    z, lon = cutil.add_cyclic_point(da.values, coord=da["lon"].values)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.14], wspace=0.04)
    ax = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
    cf = ax.contourf(lon, da["lat"].values, z, levels=levels, colors=cols, extend="both", transform=ccrs.PlateCarree())
    if land:
        ax.add_feature(cfeature.LAND, facecolor=land, edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE, lw=0.6, zorder=3)
    ncl_map_ticks(ax, extent=(-180, 180, -90, 90))
    ncl_titles(ax, main=title, left=left, right=right)
    zax = fig.add_subplot(gs[1])
    zm = da.mean("lon")
    zax.plot(zm.values, da["lat"].values, color=zonal_color, lw=1)
    if zonal_ref is not None:
        zax.axvline(zonal_ref, color="black", lw=0.8, ls="--")
    zax.set_ylim(-90, 90)
    if zonal_xlim:
        zax.set_xlim(*zonal_xlim)
    if zonal_ticks is not None:
        zax.set_xticks(zonal_ticks)
    zax.yaxis.set_major_formatter(lat_formatter())
    zax.set_yticks([-90, -60, -30, 0, 30, 60, 90])
    zax.tick_params(labelleft=False, labelright=True, left=True, right=True, labelsize=9)
    cb = ncl_labelbar(fig, ax, cf, levels, shrink=0.8)
    for i, lab in enumerate(cb.ax.get_xticklabels()):
        lab.set_visible(i % label_stride == 0)
    match_height(fig, ax, zax)
    return fig, ax, zax


def match_height(fig, ax, side):
    """Give `side` the same bottom and height as the map axes `ax`, so their latitude axes line up. Call last."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    a, s = ax.get_position(), side.get_position()
    side.set_position([s.x0, a.y0, s.width, a.height])


def cyclic(a):
    """(lon, lat, values) of a (lat, lon) DataArray with the first longitude repeated at the end."""
    from cartopy.util import add_cyclic_point
    v, lon = add_cyclic_point(a.values, coord=a[a.dims[-1]].values)
    return lon, a[a.dims[-2]].values, v


def geo(ax, land="0.8", extent=None, lon_step=60, lat_step=30):
    """NCL's default map dressing: grey land, coastlines, lat/lon tick labels."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from .ncl_style import ncl_map_ticks
    if extent is None:
        ax.set_global()
    else:
        ax.set_extent(extent, ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor=land, zorder=0)
    ax.add_feature(cfeature.COASTLINE, lw=0.4)
    ncl_map_ticks(ax, lon_step, lat_step)


def to_ux(a):
    """A (lat, lon) DataArray as a UXarray face variable on the matching structured grid (lat made ascending)."""
    import uxarray as ux
    lat, lon = a.dims[-2], a.dims[-1]
    a = a.sortby(lat)
    grid = ux.Grid.from_structured(lon=a[lon].values, lat=a[lat].values)
    return ux.UxDataArray(a.values.reshape(a.shape[:-2] + (-1,)), dims=list(a.dims[:-2]) + ["n_face"], uxgrid=grid, name=a.name)


def mpas_to_ux(ds):
    """UXarray grid of an MPAS mesh file (cells as faces, vertices as nodes), from `verticesOnCell`.

    Each row is cut at `nEdgesOnCell`: the unused columns are not zero in every file."""
    import numpy as np
    import uxarray as ux
    voc = ds["verticesOnCell"].values.astype(int) - 1          # Fortran indices count from 1
    voc[np.arange(voc.shape[1])[None, :] >= ds["nEdgesOnCell"].values[:, None]] = -1
    return ux.Grid.from_topology(node_lon=np.rad2deg(ds["lonVertex"].values), node_lat=np.rad2deg(ds["latVertex"].values),
                                 face_node_connectivity=voc, fill_value=-1)
