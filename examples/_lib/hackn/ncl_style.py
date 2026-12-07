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
    if main:
        ax.set_title(main, fontsize=NCL_RC["axes.titlesize"], pad=26)
    for text, loc in ((left, "left"), (center, "center"), (right, "right")):
        if text:
            ax.set_title(text, loc=loc, fontsize=10, pad=6)
