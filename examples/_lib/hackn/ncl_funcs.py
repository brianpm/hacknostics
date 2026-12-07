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
