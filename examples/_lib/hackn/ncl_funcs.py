"""xarray/numpy equivalents of NCL functions used by more than one example."""
import numpy as np
import xarray as xr


def lat_weights(lat: xr.DataArray) -> xr.DataArray:
    """cos(latitude) area weights (use gaussian weights `gw` instead when the file has them)."""
    return np.cos(np.deg2rad(lat))


def wgt_areaave(x: xr.DataArray, wgty=None, wgtx=1.0, lat="lat", lon="lon") -> xr.DataArray:
    """NCL wgt_areaave(x, wgty, wgtx, 0): weighted mean over lat/lon, skipping NaNs.
    wgty defaults to cos(lat). Keeps attributes (NCL needs copy_VarAtts for that)."""
    wgty = lat_weights(x[lat]) if wgty is None else wgty
    w = wgty * wgtx if np.ndim(wgtx) else wgty
    out = x.weighted(w).mean((lat, lon))
    out.attrs = x.attrs
    return out


def yyyymm_to_yyyyfrac(yyyymm, mon_offset=0.0):
    """NCL yyyymm_to_yyyyfrac: 188003 -> 1880 + (3 - 1 + mon_offset)/12 (0 = start of month, 0.5 = mid)."""
    d = np.asarray(yyyymm).astype(int)
    return d // 100 + ((d % 100) - 1 + mon_offset) / 12


def hist_counts_pd(x, edges):
    """Counts per bin with numpy's convention ([lo, hi) except the last bin, which is closed), via pandas."""
    import pandas as pd
    edges = np.asarray(edges, float)
    e = edges.copy()
    e[-1] = np.nextafter(e[-1], np.inf)
    return pd.cut(pd.Series(x), bins=e, right=False).value_counts(sort=False).to_numpy()


def hist_counts_pl(x, edges):
    """Same as hist_counts_pd, via polars (its own `Series.hist` bins are (lo, hi], which differs on exact edges)."""
    import polars as pl
    edges = np.asarray(edges, float)
    n = len(edges) - 1
    s = pl.Series("x", np.asarray(x))
    df = (pl.DataFrame({"i": pl.Series(edges).search_sorted(s, side="right") - 1, "x": s})
          .filter((pl.col("x") >= edges[0]) & (pl.col("x") <= edges[-1]))
          .with_columns(pl.col("i").clip(upper_bound=n - 1))
          .group_by("i").len())
    return pl.DataFrame({"i": np.arange(n, dtype=np.uint32)}).join(df, on="i", how="left").fill_null(0).sort("i")["len"].to_numpy()


def runave(x, n):
    """NCL runave(x, n, 0): n-point running mean along a 1-D array, centred, NaN where the window does not fit.
    For even n the window is i-(n/2-1) .. i+n/2 (NCL's convention; pandas' `rolling(n, center=True)` is shifted by one)."""
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    if n > len(x):
        return out
    v = np.convolve(x, np.ones(n) / n, mode="valid")        # v[s] = mean(x[s:s+n])
    s0 = (n - 1) // 2
    out[s0:s0 + len(v)] = v
    return out


def area_mean_tiers(a: xr.DataArray, lat="lat", lon="lon", uneven_lat=False):
    """Area-weighted mean of a (lat, lon) field, skipping NaNs, three ways: (UXarray, xarray, numpy).

    UXarray: true face areas of the structured grid (`Grid.from_structured`, which also handles Gaussian latitudes), weighted by hand so that NaNs are skipped.
    xarray / numpy: cos(latitude) weights, in float64 (files often store float32 coordinates). The first differs a little from the other two because
    cos(lat) is the area of a cell centred on `lat` only for a regular grid; compare with a tolerance. For a grid whose latitude spacing varies
    (an ocean model's Mercator-like rows, say) pass `uneven_lat=True`: the xarray and numpy weights then include the row height, cos(lat) * dlat."""
    import uxarray as ux
    a = a.sortby(lat).transpose(lat, lon).astype("float64")
    grid = ux.Grid.from_structured(lon=a[lon].values, lat=a[lat].values)
    area = grid.face_areas.values
    v = a.values.ravel()
    ok = np.isfinite(v)
    m_ux = float((area[ok] * v[ok]).sum() / area[ok].sum())
    w = np.cos(np.deg2rad(a[lat].astype("float64")))
    if uneven_lat:
        w = w * np.gradient(np.deg2rad(a[lat].values.astype("float64")))
    m_xr = float(a.weighted(w).mean())
    wv = np.broadcast_to(w.values[:, None], a.shape)
    good = np.isfinite(a.values)
    m_np = float((np.where(good, a.values, 0) * wv).sum() / (wv * good).sum())
    return m_ux, m_xr, m_np
