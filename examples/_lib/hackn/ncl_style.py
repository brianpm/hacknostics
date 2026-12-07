"""Matplotlib settings and helpers that make plots look like NCL's defaults.

    with ncl_style():
        fig, ax = plt.subplots()
        ax.plot(x, y)
        ncl_titles(ax, main="Global Weighted Average", left="TS", right="K")

Colour tables / labelbar helpers arrive with the first contour example.
"""
import matplotlib as mpl
import matplotlib.ticker  # noqa: F401  (mpl.ticker used below)

NCL_RC = {
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 12,
    "axes.linewidth": 1.0,
    "axes.titlesize": 14,
    "axes.titlepad": 14,
    "axes.grid": False,
    # NCL draws ticks on all four sides, pointing outward
    "xtick.top": True, "ytick.right": True,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.minor.size": 3, "ytick.minor.size": 3,
    "lines.linewidth": 1.0,
    "lines.color": "black",
    "axes.prop_cycle": mpl.cycler(color=["black", "red", "blue", "green", "magenta", "cyan"]),
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
}


def ncl_style():
    """Context manager: `with ncl_style(): ...`"""
    return mpl.rc_context(NCL_RC)


def lat_formatter():
    """Tick formatter giving NCL-style latitude labels: 90S 60S 0 30N ..."""
    return mpl.ticker.FuncFormatter(lambda v, _: f"{abs(v):g}{'N' if v > 0 else 'S' if v < 0 else ''}")


def lon_formatter():
    """Tick formatter giving NCL-style longitude labels: 120W 0 60E 180 ..."""
    def f(v, _):
        v = (v + 180) % 360 - 180 if v != 180 else v
        return f"{abs(v):g}{'E' if 0 < v < 180 else 'W' if v < 0 else ''}"
    return mpl.ticker.FuncFormatter(f)


def ncl_titles(ax, main=None, left=None, right=None, center=None):
    """NCL-style titles: `main` centred above the plot, `left`/`center`/`right` sub-titles
    on the axes' top edge (gsnLeftString / gsnCenterString / gsnRightString)."""
    if main:  # an annotation, because matplotlib gives all of an axes' titles the same pad
        ax.annotate(main, (0.5, 1), xycoords="axes fraction", textcoords="offset points",
                    xytext=(0, 30 if (left or center or right) else 18), ha="center", va="bottom",
                    fontsize=NCL_RC["axes.titlesize"])
    for text, loc in ((left, "left"), (center, "center"), (right, "right")):
        if text:
            ax.set_title(text, loc=loc, fontsize=10, pad=6)


def ncl_palette(colors, n):
    """Pick `n` colours from `colors` (N x 3, 0-1) the way NCL does for cnFillPalette when the palette
    is longer than the number of fill regions: evenly spaced, rounding halves up."""
    import numpy as np
    colors = np.asarray(colors)
    if len(colors) == n:
        return colors
    return colors[np.floor(np.linspace(0, len(colors) - 1, n) + 0.5).astype(int)]


def ncl_labelbar(fig, ax, cf, levels, label=None, **kw):
    """NCL-like horizontal labelbar: boxes with outlines, labels on the box boundaries."""
    opts = dict(orientation="horizontal", location="bottom", pad=0.1, shrink=0.9, aspect=25,
                ticks=levels, drawedges=True, extendrect=True, format="%g")
    opts.update(kw)
    cb = fig.colorbar(cf, ax=ax, **opts)
    cb.outline.set_linewidth(0.8)
    cb.dividers.set_linewidth(0.8)
    cb.ax.tick_params(which="both", length=0)
    if label:
        cb.set_label(label)
    return cb


def ncl_map_ticks(ax, lon_step=60, lat_step=30, extent=None):
    """NCL-style tick labels (120W, 30N, ...) on a cartopy PlateCarree-type GeoAxes, ticks on all four sides."""
    import cartopy.crs as ccrs
    pc = ccrs.PlateCarree()
    if extent is not None:
        ax.set_extent(extent, crs=pc)
    x0, x1, y0, y1 = ax.get_extent(crs=pc)
    xt = [v for v in range(-360, 361, lon_step) if x0 <= v <= x1]
    yt = [v for v in range(-90, 91, lat_step) if y0 <= v <= y1]
    ax.set_xticks(xt, crs=pc)
    ax.set_yticks(yt, crs=pc)
    ax.xaxis.set_major_formatter(lon_formatter())
    ax.yaxis.set_major_formatter(lat_formatter())
    ax.tick_params(top=True, right=True, direction="out", length=5)
