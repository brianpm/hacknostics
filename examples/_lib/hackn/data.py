"""Fetch NCL example data files into a local cache (default: OS cache dir / hacknostics).

    from hackn.data import fetch, open_dataset
    path = fetch("uv300.nc")
    ds = open_dataset("b003_TS_200-299.nc")

Local files win: set HACKN_DATA to one or more directories (os.pathsep separated, searched recursively).
Otherwise sources are tried in order: the NCAR geocat-datafiles repo, then the NCL website.
Add a file to FILES with its sha256 to pin it; unknown names are fetched unpinned.
"""
import hashlib
import os
import warnings
from pathlib import Path

import pooch
import xarray as xr

CACHE = pooch.os_cache("hacknostics")
SOURCES = [
    "https://github.com/NCAR/geocat-datafiles/raw/main/netcdf_files/",
    "https://github.com/NCAR/geocat-datafiles/raw/main/ascii_files/",
    "https://github.com/NCAR/geocat-datafiles/raw/main/binary_files/",
    "https://www.ncl.ucar.edu/Applications/Data/cdf/",
    "https://www.ncl.ucar.edu/Applications/Data/asc/",
]
FILES = {  # name -> sha256 (None = not pinned yet)
    "MPAS_FalkoJudt_dyamond_1_30km_x1.655362.grid_subset.nc": "92e9da761cbb9b75f61f8b2286efdc5e74cab2967ff4ca5e14f74aace920a48d",
    "h_avg_Y0191_D000.00.nc": "1a184981e1b9a5af9682dd5186186653d0e35c5ed31e80035983c3d29c39ab0f",
    "ipoind_8yrTrend.asc": "8dc78796ef8aa23776a668cc6b31b201db21e329de262cf64f0e3ccc0e3c743b",
    "law_school_15.txt": "e99bd5dfd7cc21ae73b518e3cf4cec3afcf318183746bace32474e479962d1e3",
    "law_school_82.txt": "96831baaaaff737ba9984da864921432714988b51c52600a20a4fe829a74fbd1",
    "regress_1.txt": "792440abcfef153b7b47d1110336276c9bb38ef54ca1120878c2d5e3b2adba5d",
    "sst8292a.nc": "4bfbb711bf1c351f8f9771962e6dc64038e2879ccc1c8da009a842d4a5ee2551",
    "triangular_grid_ICON.nc": "d9d9afaab9cb273904ae788a4a34ae1a78b8ff8c97a917b28b622a4cfa073e74",
    "tsind_8yrTrend.asc": "16ee8c8ba2140e009c0588776b23bbbda2908cef77f73dee30e824df6dfb04cb",
    "xy.asc": "713b914d86771e6799d2f5d4c1238e7c07be1e1a5ea8e9974b0f7c30ef4efdce",
    "b003_TS_200-299.nc": "26a3b2a6ff0518e4f31a87d92938d6c24715c0fb95e12c32cf2433f14defce2f",
    "soi.nc": "db9d510a1754cd93809fe0e59cbd63e5d84cf9afb8d1bf46231558c2022041c5",
    "xieArkin-T42.nc": "3bac3b85943cc1f07d8a30295d2f880087945f38d11ca64d61e1c0434c90377f",
    "atmos.nc": "0ba3de88f5483aa3852689e3818629ba761e4553343672b9d993956ca89d5472",
    "Jsst.nc": "bdb9b34bca8956b0beb24753e276b4594189ef746a1e7bc8c096932480fa83f7",
    "TestData.xy3.nc": "eac5f3b38c3db60a20ca79f0971d73d0a7abd4467d36a438184c31fb4b0eeaa7",
    "wind_hourly.txt": "e73a2f483714b1edcc3ed076f4f414775a92918fd4d2afb54278b23a9b8b35f0",
    "MPAS.nc": "3bb8883954668ce83829b41e51647b2dd1eeb76b1ebb07d6513517647c5b346d",
    "seam.nc": "3a0f6483da36e91eab870734ecd1fd214a1b7f170399d61a916371e4395f4869",
    "ctcbay.nc": "20eb742b3b06003fa7b991234002d2518823900e98ae5e4e0ec256ebdc0778e8",
    "83.nc": "2f7075f8ce482d95d701e61cce82be57b4da2cb00e164ab466e52dfcd40566b0",
    "ETOPO5.DAT": "471d3dd534144aa9a6551fe3e76320a06a45dade6fd8d45f7d6ad981d59f93c3",
    "uvt.nc": "50c4445a0a6f255970aa7ec26de5c8bc638d39e941943529ab856999d795c2e0",
    "Ustorm.cdf": "bc48e58747245f9218c86b840ebbd1512326f654a2fab954d4704442b62a82ba",
    "Vstorm.cdf": "c35ade1ba2fd89eb62fd694d0280190e870731f56bf77ba0056c9b420854ed5c",
    "Pstorm.cdf": "b788360247015255de8eb46c4e2be04ea06d7713c2f4af9c85820e568506e934",
    "Tstorm.cdf": "85c860ea1b0815505fc006c4e2156791d7d855ec6957e50830bab4fc10ea7996",
    "U500storm.cdf": "6175dbcdc27b0435e4f7aaaf0902ad842abc0994a2c2e7d58cf21b499b1ca915",
    "V500storm.cdf": "bd991a911fc8b6d452d9ee0a9080c700d2be91049a24112ed3825d63b660a5a4",
    "mainprf.nc": "a795db73cf67f21859179d4eb5b7657124755b8abeb7fdc58944e33ffd9811db",
    "mm5_d1.nc": "8923d8c1418120a49a0c2dea1da2ff1e2fc59d92d40849cda43a7732dd49458d",
    "mm5_d2.nc": "692ad8d928cb5084829ed28f1614a77fd00d3fc338d5f181a3b6ab4a505d5111",
    "mm5_d3.nc": "b848c5db2c62b9cdebe71f95beb3f99f71183633a3ada27984d6bc410d004d5d",
    "mxclim.nc": "f0fc2e8ae0b1da6314772adcff108423f9139826a2f775cf6c966ea3e92f3bfb",
    "ts.nc": "f64c502dc1d5aa89036445b28c1141efa0189a3ba4975129f02a0bce27d9d37e",
    "chi200_ud_smooth.nc": "42def041c018b3049431f76adc6c45a86c03b78c81a29a7b4ffa4276e97258ad",
    "sst.nc": "78cc9285b00bb3367e22db9bda2583fd7d5c2d9d323ff6ed7e54592aa71d0848",
    "T2m.nc": "dcee27fcfeca981e4de19674815e28a8f2943999a08452e3f2b47110b699b698",
    "T2m_1x1.nc": "476595f25b04156194316a49ad1eb16797726e63a4df7c77eb32131adcc97966",
    "TEST.TRMM_3B43V6_CLM.1998-2005.nc": "2446b359444619fa772f3b86fcc0d08a70f65c2def7030d27499af9f0537b742",
    "MPASOcean60km.nc": "7058fbaeed25986aff41c9c22d74e61c4a3613db609b6eada079810245eb54d0",  # from D. Shea's MPAS/MPASOcean60km.nc.gz (not on the NCL site)
    "ETOPO2_GLOBAL_2_ELEVATION.nc": "73fd2aa788d3baaf2c3a59cd99f6b7ede9b0e08035cf9f6417a5f733782930bd",  # from D. Shea's netCDF_Misc/*.nc.gz
    "ETOPO1_Bedrock.nc": "d024e29c42dbe715760f3e75edf7c2dbdfef9b608f233b94f7244b4df47bd90b",  # grid-registered ETOPO1 (NCL uses the cell-registered ETOPO1_Bed_c_gmt4.grd.nc); from D. Shea's netCDF_Misc/*.nc.gz
    "windbarb.nc": "a033cc4318760164b3eb0e6d60b6b6aecf0efd3d0bd9e75d0c98daa2bcc2504d",
    "uvdata0.asc": "757ed8b949bed0c90d96ba277a2159658387e4ee1254a25324c45ab76ac76eca",
    "941110_UV.cdf": "fbb27532cc17175328d57394530c5c40ff8577961e117b2e3befbaea40554cf7",
    "80.nc": "5074bf84c473f593901e3666cf468d499ee2d458ee9be2cda3b78c242451bbac",
    "olr7991a.nc": "96c47c76730b24928a22db3540cd09b7159bf005fe2f9288e22ce0cc3183e0c8",
    "HGT500_MON_1958-1997.nc": "95349a71a7f18f70d2ab3903849b137902ebf31caa9a676e669736cd706322c3",
    "contour.cdf": "93e1cd72dcd2cd9a1a182e433065f6cc541cca8fc81bc025566886e8f355225b",
    "uv300.nc": "ce36d7b097d426ce7e0b1da32f1a58473c5185474a86cef591ab01152602d13d",
    "rectilinear_grid_2D.nc": "3a503a4e236664b4e26020ead06247a50cf3608550e4e5f63a7de652208797b5",
    "TS.cam3.toga_ENS.1950-2000.nc": "49c32c8efc0a364f9d5e26ecdba84e94a7e1cf0c5b013c5b8f17665984184ddc",  # from D. Shea's CAM/*.nc.gz (not on the NCL site)
    "sounding.testdata": "2749882ace9af6cbed26c915b276d7f22515e63f8888ed3aa3469a328db971cd",
    "sounding_ATS.dat": "3dd751ef01b9bf5c34707d989a438c7afe620ded2a714a1f59f04486deaede75",
    "Athens_latest.txt": "7e81ecaff5cc98ce5ce451d8beba0a95832103cc61ae7d5844fae20adfc2dee5",
    "nao.obs.nc": "7e66290775a2d99720027e22b19952ec199ff9c7c32ec07ed851e4c7a8dd5140",
    # Alaska climdex files (panel_29): not on the NCL site; copied from D. Shea's NCL_WKSHOP/ALASKA/Bennett (18 small files, 3 periods x 6 models)
    "AK_climdex_JJA_2040_2070_txxETCCDI_mon_CanESM2_rcp85_ann.nc": "72455e9489b62e2e1629af496de03b9a0eb2aaa79d73908030fb37adadbea103",
    "AK_climdex_JJA_2040_2070_txxETCCDI_mon_CCSM4_rcp85_ann.nc": "5fbab32fc3732eeded5ed80acac2110f05fb756d2619cb3031c4411d0829c745",
    "AK_climdex_JJA_2040_2070_txxETCCDI_mon_CNRM-CM5_rcp85_ann.nc": "e936aa6709bd686b497b2170882e0cfb414c16ecd1cb75845be458d48bc3c294",
    "AK_climdex_JJA_2040_2070_txxETCCDI_mon_IPSL-CM5A-LR_rcp85_ann.nc": "d130d5d8af6e4535c0ef4bdaea28f4b22f34af232372b867cba2af0ae32d5cce",
    "AK_climdex_JJA_2040_2070_txxETCCDI_mon_MPI-ESM-LR_rcp85_ann.nc": "ad597bba29003c94b2bca4c67b1e897aeb81133c9816a46e5e12ab3d2e4e4432",
    "AK_climdex_JJA_2040_2070_txxETCCDI_mon_MRI-CGCM3_rcp85_ann.nc": "a0f61284ef750d56700530fd9e4cd345d660537a3462d1193b9c5a312f148b0c",
    "AK_climdex_JJA_2070_2100_txxETCCDI_mon_CanESM2_rcp85_ann.nc": "eb6820abf4e69b53d33ab005cb23a7dd86ee726c4f14fe4015ee96c9feb2cebc",
    "AK_climdex_JJA_2070_2100_txxETCCDI_mon_CCSM4_rcp85_ann.nc": "c18764c0bdbd1a2629339b92132008619aaef343c8bcd7ebb0ea09e8b4fab698",
    "AK_climdex_JJA_2070_2100_txxETCCDI_mon_CNRM-CM5_rcp85_ann.nc": "b4a7e63bc388e2c252cf5b575ee65eaebc0f3f6fb29a40b9d5a0bb85cbafe22a",
    "AK_climdex_JJA_2070_2100_txxETCCDI_mon_IPSL-CM5A-LR_rcp85_ann.nc": "67f9a5127fa09ccae5986cd625d7a0e6bb6d3792ae564f28413eb23b0f126fbe",
    "AK_climdex_JJA_2070_2100_txxETCCDI_mon_MPI-ESM-LR_rcp85_ann.nc": "e391329b3066c25802715b2f9ffadf49c11a23e19a69b6a6ddf1aa41ca55535a",
    "AK_climdex_JJA_2070_2100_txxETCCDI_mon_MRI-CGCM3_rcp85_ann.nc": "659e802dda5c40f63b5192b523afb96b6498dbde0bce19477a3a0cd0fe0586aa",
    "ymf_AK_JJA_climdex_1970_2000_txxETCCDI_mon_CanESM2_historical_r1i1p1_185001-200512.nc": "1d6e0650e050977218d05fa45b37f1155dc14f3dbad636029ef898cbee401898",
    "ymf_AK_JJA_climdex_1970_2000_txxETCCDI_mon_CCSM4_historical_r1i1p1_185001-200512.nc": "efff8cc18371724255152e64f33e85d0d066c74e57153ed9c1f43ef961de1d40",
    "ymf_AK_JJA_climdex_1970_2000_txxETCCDI_mon_CNRM-CM5_historical_r1i1p1_185001-200512.nc": "2d82601a7096582fac5715f905c5a54ce006435f1113c62a20257b36e0a9d733",
    "ymf_AK_JJA_climdex_1970_2000_txxETCCDI_mon_IPSL-CM5A-LR_historical_r1i1p1_185001-200512.nc": "6ad6855711599b792359501b6be37334e3274b6546de1c22757e1c5d38ff8911",
    "ymf_AK_JJA_climdex_1970_2000_txxETCCDI_mon_MPI-ESM-LR_historical_r1i1p1_185001-200512.nc": "60d2818067600164cd297977569a82f2d55067a9e5cbab78fc1270ccea98e1af",
    "ymf_AK_JJA_climdex_1970_2000_txxETCCDI_mon_MRI-CGCM3_historical_r1i1p1_185001-200512.nc": "6283d99a786f3f360fa9a08a42869e87ed384bace93f8632bf70fd318f09e276",
}


def find_local(name: str):
    """First file called `name` under the HACKN_DATA directories, or None."""
    for d in filter(None, os.environ.get("HACKN_DATA", "").split(os.pathsep)):
        for root, _, files in os.walk(Path(d).expanduser()):
            if name in files:
                return os.path.join(root, name)
    return None


def fetch(name: str) -> str:
    """Return the local path of `name`: from HACKN_DATA if it is there, else downloaded on first use."""
    local = find_local(name)
    if local:
        if FILES.get(name):
            with open(local, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != FILES[name]:
                    warnings.warn(f"{local} differs from the pinned copy of {name}")
        return local
    errors = []
    for base in SOURCES:
        try:
            return pooch.retrieve(base + name, known_hash=FILES.get(name), fname=name, path=CACHE)
        except Exception as e:  # try the next source
            errors.append(f"{base}: {e}")
    raise FileNotFoundError(f"could not fetch {name}:\n" + "\n".join(errors))


def open_dataset(name: str, **kw) -> xr.Dataset:
    return xr.open_dataset(fetch(name), **kw)


def open_etopo5() -> xr.DataArray:
    """NCL's ETOPO5.DAT: 5-arc-minute elevation (m), 2160 x 4320 big-endian int16, as in NCL's `read_elev_data`
    (lat 90..-90, lon 0..360 as `fspan`s, i.e. including both ends)."""
    import numpy as np
    z = np.fromfile(fetch("ETOPO5.DAT"), dtype=">i2").reshape(2160, 4320).astype("int16")
    return xr.DataArray(z, dims=("lat", "lon"), name="elev", attrs={"units": "m"},
                        coords={"lat": np.linspace(90, -90, 2160), "lon": np.linspace(0, 360, 4320)})
