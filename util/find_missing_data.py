"""Which data files do the deferred examples need, and which of them are on this machine?

Usage: python util/find_missing_data.py DIR [DIR ...]
Walks each DIR once and reports, per missing file, where it was found and which examples it unblocks.
"""
import os
import sys

# NCL file name -> deferred examples that need it (data-blocked only; see examples/NOTES.md)
NEEDED = {
    "AtmJan360.nc": "xy_4",
    "expl_33.txt": "xy_33",
    "slpNCEP.nc": "climo_1 (deferred for effort; check availability)",
    "TREFHT.B06.57.atm.1890-1999ANN.nc": "xy_18 (plus .59 .60 .61 .66 .67 .68 .69)",
    "jones_glob_ann_2002.asc": "xy_18",
    "gw.nc": "xy_18",
    "MPASOcean60km.nc": "mpas_2 mpas_4",
    "x1.2621442.output.2010-10-23_00.00.00.nc": "mpas_3",
    "init.nc": "mpas_5..11 (NCL used its 2017082400 run; check it has `ter`)",
    "diag.2017-08-24_12.00.00.nc": "mpas_7..11",
    "vertices_on_cell.nc": "mpas_10",
    "DIV850_day9.nc": "icon_2 icon_3",
    "DIV850_hex_day9.nc": "icon_5",
    "MRWB4N6_DOM01_R2B04L31_0002_VOR_T19_L26.nc": "icon_6 (plus DOM02, DOM03)",
    "ETOPO2_GLOBAL_2_ELEVATION.nc": "topo_3 topo_4 topo_7 topo_raster_7",
    "ETOPO1_Bed_c_gmt4.grd.nc": "topo_5 topo_6 topo_8",
    "Poland_map_and_levels.txt": "topo_6",
    "wrfout_d01_2003-07-15_00:00:00.nc": "topo_7 topo_raster_7",
    "EarthMap_2500x1250.nc": "topo_9",
}

if len(sys.argv) < 2:
    sys.exit(__doc__)
found = {}
for top in sys.argv[1:]:
    for root, _, files in os.walk(os.path.expanduser(top)):
        for f in NEEDED.keys() & set(files):
            found.setdefault(f, os.path.join(root, f))
for name, who in NEEDED.items():
    print(f"{'FOUND  ' if name in found else 'missing'} {name:45s} {who}" + (f"\n        {found[name]}" if name in found else ""))
