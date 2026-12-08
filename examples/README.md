# NCL → Python examples

Python versions of the [NCL Applications](https://www.ncl.ucar.edu/Applications/) gallery. Each example shows the
same computation with several libraries (UXarray → xarray → numpy for spatial data; pandas and polars for tabular
data) and two plots: one that looks like NCL's, and a better one. Plotly appears for simple plots.

## Setup
```
mamba env create -f environment.yml && mamba activate hacknostics
```
Example data is downloaded on first use (`hackn.data`) and cached. Each example is a jupytext pair (`.py` percent
script + `.ipynb`) in `examples/ncl_examples/<category>/<name>/`. Run one from its folder with `python <name>.py`.
To use data already on disk, set `HACKN_DATA` to its folder; `python util/find_missing_data.py DIR` looks for the files
that deferred examples need. Design rules, lessons learned and next steps are in [NOTES.md](NOTES.md).

## Progress  (281 done, 35 deferred, 871 to do, 118 skipped of 1305)
Tiers: A spatial/UXarray-capable, B regular lat/lon only, C tabular/1-D, P plotting technique only.
The full triaged list is [catalog.csv](catalog.csv); `util/` has the scripts that build and update it.

| Example | Tier | Notes |
|---|---|---|
| ✅ [ave_1](https://www.ncl.ucar.edu/Applications/ave.shtml) | A | examples/ncl_examples/data_analysis/ave_1 (template: UXarray/xarray/numpy, NCL + better plot, plotly) |
| ✅ [bar_1](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | examples/ncl_examples/plot_types/bar_1 |
| ✅ [bar_10](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | overlaid horizontal bars; better = dumbbell |
| ✅ [bar_14](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | bars + twinx line |
| ✅ [bar_16](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | stacked bars |
| ✅ [bar_19](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | equal physical bar width across panels |
| ✅ [bar_2](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | soi.nc bars; xarray/numpy/pandas/polars |
| ✅ [bar_20](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | RGB/RGBA bar colours |
| ✅ [bar_21](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | bar chart of binned counts |
| ✅ [bar_3](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | bar width |
| ✅ [bar_4](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | bar outline colour |
| ✅ [bar_6](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | per-bar colour cycling |
| ✅ [bar_7](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | tabular; numpy/pandas/polars; labels + legend |
| ✅ [bar_8](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | hatch patterns (NCL pattern indices are an approximate mapping) |
| ✅ [bar_horz_1](https://www.ncl.ucar.edu/Applications/bar.shtml) | C | barh, soi |
| ✅ [barb_1](https://www.ncl.ucar.edu/Applications/barb.shtml) | P | default wind barbs, thinned with regrid_shape |
| ✅ [barb_2](https://www.ncl.ucar.edu/Applications/barb.shtml) | P | barbs coloured by T; better = shade T, halo barbs |
| ✅ [barb_3](https://www.ncl.ucar.edu/Applications/barb.shtml) | P | regional SE Asia barbs; tick size mapping approximate |
| ✅ [barb_4](https://www.ncl.ucar.edu/Applications/barb.shtml) | P | wind profile barbs on log-p axis; colour-table row offset unchecked |
| ✅ [binning_2](https://www.ncl.ucar.edu/Applications/binning.shtml) | B | examples/ncl_examples/plot_types/binning_2 (numpy/pandas/polars binning; cmaps for NCL colour tables) |
| ✅ [box_1](https://www.ncl.ucar.edu/Applications/box.shtml) | C | examples/ncl_examples/plot_types/box_1 |
| ✅ [box_2](https://www.ncl.ucar.edu/Applications/box.shtml) | C | per-box colours/thickness |
| ✅ [box_3](https://www.ncl.ucar.edu/Applications/box.shtml) | C | polymarkers on box plot |
| ✅ [box_5](https://www.ncl.ucar.edu/Applications/box.shtml) | C | stats from data using NCL's percentile rule (differs from np.percentile) |
| ✅ [ce_1](https://www.ncl.ucar.edu/Applications/cylineq.shtml) | B | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [ce_2](https://www.ncl.ucar.edu/Applications/cylineq.shtml) | B | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [ce_3](https://www.ncl.ucar.edu/Applications/cylineq.shtml) | B | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [ce_4](https://www.ncl.ucar.edu/Applications/cylineq.shtml) | B | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [ce_5](https://www.ncl.ucar.edu/Applications/cylineq.shtml) | B | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ⏸ [climo_1](https://www.ncl.ucar.edu/Applications/climo.shtml) | A | legacy: examples/ncl_to_python/climo_1.py; deferred: needs seasonal runave, decadal ttest, stipple overlay, NCL contour/labelbar helpers (do after a simpler map example); data slpNCEP.nc |
| ✅ [climo_4](https://www.ncl.ucar.edu/Applications/climo.shtml) | A | examples/ncl_examples/plot_types/climo_4 (UXarray zonal_mean; ncl_palette/ncl_labelbar helpers) |
| ✅ [conLab_1](https://www.ncl.ucar.edu/Applications/contourLab.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLab_2](https://www.ncl.ucar.edu/Applications/contourLab.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLab_3](https://www.ncl.ucar.edu/Applications/contourLab.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLab_4](https://www.ncl.ucar.edu/Applications/contourLab.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLab_5](https://www.ncl.ucar.edu/Applications/contourLab.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLab_7](https://www.ncl.ucar.edu/Applications/contourLab.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLab_8](https://www.ncl.ucar.edu/Applications/contourLab.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLev_1](https://www.ncl.ucar.edu/Applications/contourLev.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLev_2](https://www.ncl.ucar.edu/Applications/contourLev.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLev_4](https://www.ncl.ucar.edu/Applications/contourLev.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLev_5](https://www.ncl.ucar.edu/Applications/contourLev.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conLev_6](https://www.ncl.ucar.edu/Applications/contourLev.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [conOncon_1](https://www.ncl.ucar.edu/Applications/conOncon.shtml) | P | zonal-mean pres/hgt section, no UXarray tier; log-p axis assumed |
| ✅ [conOncon_2](https://www.ncl.ucar.edu/Applications/conOncon.shtml) | P | SST fill + OLR lines on two grids; centred-180 map, tick labels shifted |
| ✅ [conOncon_3](https://www.ncl.ucar.edu/Applications/conOncon.shtml) | P | polar U fill + V lines; blwhre -> BlWhRe assumed |
| ⏸ [conOncon_4](https://www.ncl.ucar.edu/Applications/conOncon.shtml) | P | slpDiffProb.nc not on NCL/geocat servers or in Shea's tree |
| ✅ [conOncon_5](https://www.ncl.ucar.edu/Applications/conOncon.shtml) | P | spaghetti 5500 gpm: the 19 maps are Feb 1958-1976 |
| ✅ [conOncon_6](https://www.ncl.ucar.edu/Applications/conOncon.shtml) | P | contour.cdf two times + legend; dash pattern 12 not looked up |
| ✅ [conOncon_9](https://www.ncl.ucar.edu/Applications/conOncon.shtml) | P | three nested MM5 terrain domains, Lambert corners; pinned mm5_d1..3 |
| ✅ [coneff_1](https://www.ncl.ucar.edu/Applications/coneff.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [coneff_2](https://www.ncl.ucar.edu/Applications/coneff.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [coneff_3](https://www.ncl.ucar.edu/Applications/coneff.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [coneff_4](https://www.ncl.ucar.edu/Applications/coneff.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [coneff_5](https://www.ncl.ucar.edu/Applications/coneff.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [dev_1](https://www.ncl.ucar.edu/Applications/dev.shtml) | A | 3 tiers; NCL defaults approximated |
| ✅ [h_lat_2](https://www.ncl.ucar.edu/Applications/height_lat.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_lat_3](https://www.ncl.ucar.edu/Applications/height_lat.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_lat_4](https://www.ncl.ucar.edu/Applications/height_lat.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_lat_5](https://www.ncl.ucar.edu/Applications/height_lat.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_lat_6](https://www.ncl.ucar.edu/Applications/height_lat.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_lat_8](https://www.ncl.ucar.edu/Applications/height_lat.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_lat_9](https://www.ncl.ucar.edu/Applications/height_lat.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_long_1](https://www.ncl.ucar.edu/Applications/height_long.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_long_2](https://www.ncl.ucar.edu/Applications/height_long.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_long_3](https://www.ncl.ucar.edu/Applications/height_long.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_long_4](https://www.ncl.ucar.edu/Applications/height_long.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_long_5](https://www.ncl.ucar.edu/Applications/height_long.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_time_1](https://www.ncl.ucar.edu/Applications/height_time.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_time_2](https://www.ncl.ucar.edu/Applications/height_time.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_time_3](https://www.ncl.ucar.edu/Applications/height_time.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_time_4](https://www.ncl.ucar.edu/Applications/height_time.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [h_time_5](https://www.ncl.ucar.edu/Applications/height_time.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [histo_1](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | numpy/pandas/polars; hist_counts_* helpers match numpy edge rule; rand() replaced by numpy rng |
| ✅ [histo_10](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_11](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_13](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_14](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_15](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_16](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_17](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_2](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_3](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | numpy/pandas/polars; hist_counts_* helpers match numpy edge rule; rand() replaced by numpy rng |
| ✅ [histo_4](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | numpy/pandas/polars; hist_counts_* helpers match numpy edge rule; rand() replaced by numpy rng |
| ✅ [histo_5](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | numpy/pandas/polars; hist_counts_* helpers match numpy edge rule; rand() replaced by numpy rng |
| ✅ [histo_6](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_7](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_8](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [histo_9](https://www.ncl.ucar.edu/Applications/histo.shtml) | C | histogram; synthetic data (NCL random) |
| ✅ [homme_1](https://www.ncl.ucar.edu/Applications/homme.shtml) | A | from_points delaunay; seam.nc has duplicate nodes (7352 distinct of 9600) |
| ✅ [hov_1](https://www.ncl.ucar.edu/Applications/time_lon.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [hov_2](https://www.ncl.ucar.edu/Applications/time_lon.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [hov_3](https://www.ncl.ucar.edu/Applications/time_lon.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [hov_4](https://www.ncl.ucar.edu/Applications/time_lon.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [hov_5](https://www.ncl.ucar.edu/Applications/time_lon.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [hov_6](https://www.ncl.ucar.edu/Applications/time_lon.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ✅ [hov_7](https://www.ncl.ucar.edu/Applications/time_lon.shtml) | B | section/Hovmoller; 7 km scale height; NCL default levels approximated |
| ⏸ [icon_2](https://www.ncl.ucar.edu/Applications/icon.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ⏸ [icon_3](https://www.ncl.ucar.edu/Applications/icon.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ⏸ [icon_5](https://www.ncl.ucar.edu/Applications/icon.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ⏸ [icon_6](https://www.ncl.ucar.edu/Applications/icon.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ✅ [lb_1](https://www.ncl.ucar.edu/Applications/labelbar.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [lb_10](https://www.ncl.ucar.edu/Applications/labelbar.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [lb_2](https://www.ncl.ucar.edu/Applications/labelbar.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [lb_3](https://www.ncl.ucar.edu/Applications/labelbar.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [lb_4](https://www.ncl.ucar.edu/Applications/labelbar.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [lb_6](https://www.ncl.ucar.edu/Applications/labelbar.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [lb_8](https://www.ncl.ucar.edu/Applications/labelbar.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [lb_9](https://www.ncl.ucar.edu/Applications/labelbar.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [maponly_1](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_11](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_12](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_13](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_14](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_16](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_17](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_18](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_19](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_2](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_21](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_22](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_23](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_24](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_26](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_27](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_29](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_3](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_4](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_5](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_6](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_7](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_8](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [maponly_9](https://www.ncl.ucar.edu/Applications/maponly.shtml) | P | map only, no data tiers; Natural Earth replaces NCL map databases |
| ✅ [mask_1](https://www.ncl.ucar.edu/Applications/mask.shtml) | A | UXarray where / xarray / numpy; added ncl_map_ticks; better = uxarray polycollection on shared scale |
| ✅ [mask_2](https://www.ncl.ucar.edu/Applications/mask.shtml) | A | land over contours; added hackn.maps |
| ✅ [mask_3](https://www.ncl.ucar.edu/Applications/mask.shtml) | A | value-range mask; 3 tiers |
| ✅ [mpas_1](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | UXarray from_points voronoi/delaunay; ConvexHull check; added tri_contourf |
| ⏸ [mpas_10](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ⏸ [mpas_11](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ✅ [mpas_2](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | MPAS-O edges; data from Shea's MPASOcean60km.nc.gz; UXarray edges == verticesOnEdge |
| ⏸ [mpas_3](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ✅ [mpas_4](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | MPAS-O ssh cells; same data; ssh is an anomaly (area-weighted mean 0) |
| ⏸ [mpas_5](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ⏸ [mpas_6](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ⏸ [mpas_7](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ⏸ [mpas_8](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ⏸ [mpas_9](https://www.ncl.ucar.edu/Applications/mpas.shtml) | A | NCL data file not on the NCL site or in geocat-datafiles (geocat has MPAS.nc, a 30 km dyamond subset and triangular_grid_ICON.nc); revisit with those |
| ✅ [overlay_1](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | T fill + U lines at 501 hPa (NCL {500} = nearest level); better swaps roles |
| ✅ [overlay_10](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | 18 hatch patterns over colours, two labelbars; better = lines |
| ✅ [overlay_11](https://www.ncl.ucar.edu/Applications/mask.shtml) | A | contours clipped to China (Natural Earth); better = full field, China outlined |
| ✅ [overlay_13](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | overlays with different x/y ranges; base plot clips |
| ✅ [overlay_14](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | lat-pressure section over Tibet; air is theta, omega rescaled in file; pinned mainprf.nc |
| ✅ [overlay_15](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | overlay inherits base axes and clips; better = shared autoscaled axes |
| ✅ [overlay_16](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | overlay_15 with expanded axes; better = small multiples |
| ✅ [overlay_2](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | same picture as overlay_1 in one NCL call; better: U shaded diverging, T lines |
| ✅ [overlay_3](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | second map drawn on first; better: side-by-side panels |
| ✅ [overlay_4](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | two histograms in one frame; floattointeger truncation artefact |
| ✅ [overlay_5](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | pattern shading (gsn_contour_shade) over filled contours |
| ✅ [overlay_6](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | storm SLP + streamlines + T-coloured vectors; pinned 6 storm files; better = surface vs 500 hPa panels |
| ✅ [overlay_7](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | three uv300 curves + legend annotation |
| ✅ [overlay_8](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | markers on bullseye contours; interpolation tiers |
| ✅ [overlay_9](https://www.ncl.ucar.edu/Applications/overlay.shtml) | P | two y axes via twinx; better = two panels |
| ✅ [panel_1](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 3 tiers; NCL defaults approximated |
| ✅ [panel_10](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | Hovmoeller with attached zonal-average plot via sharey; time-lon section, no UXarray tier |
| ✅ [panel_11](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | gsnPanelRowSpec (1,3,2,1) centred and left-justified via GridSpec; no UXarray tier |
| ✅ [panel_12](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | two panels, two labelbars via subfigures; NCL S levels (+-0.001) don't fit data, reproduced and flagged |
| ✅ [panel_13](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | contour+vector maps paneled; CurlyVector replaced by quiver; contours use full grid, vectors every 4th |
| ✅ [panel_14](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | XY profiles + sections via add_axes; no UXarray tier (profiles/sections); lon 180/270 tie noted |
| ✅ [panel_15](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | panel_two_sets as subfigures; shared scale in better plot |
| ✅ [panel_15_old](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | same data as panel_15; page split by gsnPanelBottom/Top (figure fractions) |
| ✅ [panel_16](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 3 stacked maps, common labelbar and caption; u,v diverging in better plot |
| ✅ [panel_17](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | two sets of Lambert maps on synthetic data (hackn.ncl_funcs.generate_2d_array, not NCL's numbers); subfigures |
| ✅ [panel_18](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | two sets with own colour tables; TS.cam3 from Shea's dir; NCL's 1999 label is Jan 2000 |
| ✅ [panel_19](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | panel XF/YF adjustment via set_position; 180-centred map ticks shifted |
| ✅ [panel_2](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 3 tiers; NCL defaults approximated |
| ✅ [panel_20](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | XY plus map panel placed with add_axes (vp* to fractions); better plot uses GridSpec |
| ✅ [panel_21](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | analytic vortex tendency, 3 tiers (loops/numpy/xarray); common axis labels; no random data |
| ✅ [panel_22](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | two panel columns with own titles and labelbars; synthetic data |
| ✅ [panel_23](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 12 abutting plots with shared axes; synthetic data; uses nice_mnmxintvl |
| ✅ [panel_24](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | XY panel; gsnPanelScalePlotIndex emulated by label margin; seeded random |
| ⏸ [panel_25](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | data file(s) not available (not on NCL/geocat servers or in Shea's tree) |
| ✅ [panel_26](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 9 Aitoff maps, 3 colormaps, row labelbars; seeded random |
| ✅ [panel_27](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 9 maps of overlaid psl fill + hatched pcp, two labelbars; synthetic data |
| ✅ [panel_28](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 60 small maps 10x6, raster fill, outer-only ticks; seeded random |
| ✅ [panel_29](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | Alaska 6 models x 3 periods, 2 colour tables/labelbars; data from Shea's NCL_WKSHOP/ALASKA/Bennett (18 pinned files) |
| ✅ [panel_3](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 3 tiers; NCL defaults approximated |
| ✅ [panel_30](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic bars; 4x8 map tiles with two overlaid bar charts |
| ⏸ [panel_31](https://www.ncl.ucar.edu/Applications/panel.shtml) | A | data file(s) not available (not on NCL/geocat servers or in Shea's tree) |
| ⏸ [panel_32](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | data file(s) not available (not on NCL/geocat servers or in Shea's tree) |
| ✅ [panel_33](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | TS.cam3 Jan fields and differences; two subfigure sets (panel_two_sets) |
| ✅ [panel_34](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic dummy data; two layouts of two-set panels (second frame saved as _ncl_2) |
| ✅ [panel_35](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic data; three attached plots with shared labelbar (no UXarray tier: index grids) |
| ✅ [panel_36](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic; 2x2 with common labelbar for two plots (NCL's bar is right for plot 3 only) |
| ✅ [panel_37](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic lat-year fields; 4x3 with row labelbars (no UXarray tier) |
| ✅ [panel_38](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic; three 1x4 rows via subfigures, white-ocean mask, labelbars on rows 2-3 |
| ✅ [panel_39](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic; 2x2 with four colour tables; second frame at printed viewport positions (_ncl_2) |
| ✅ [panel_4](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 3 tiers; NCL defaults approximated |
| ✅ [panel_40](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic; four attached maps over South America with one labelbar; title frame (_ncl_nt = no title) |
| ✅ [panel_41](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | rectilinear_grid_2D tsurf, 3x2 with date strings and added panel titles |
| ✅ [panel_42](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | uv300 maps, 25% column gap, synthetic z-score inset with angled text |
| ✅ [panel_43](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | like panel_42 with scale_values to [-2,2] (three-tier linearity check), NCV_jaisnd |
| ✅ [panel_5](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 3 tiers; NCL defaults approximated |
| ✅ [panel_5x2_33](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | panel_33 with a middle year: 3x2 fields + 2x2 differences |
| ✅ [panel_6](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 4 polar ocean maps; uneven-lat weights (uneven_lat) in tiers; better plot shares scale per row |
| ✅ [panel_7](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 3 stacked maps, hatch via contourf(hatches); NCL patterns 3/17 approximated |
| ✅ [panel_8](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | 2x2 shaded-contour panel; tick trimming via tick_params; hatches approximate NCL patterns |
| ✅ [panel_9](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | NH polar NAO map + XY with above/below fill and weighted running mean; BlWhRe index offset assumed; nao.obs.nc pinned |
| ⏸ [panel_GWLs_Rain](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | data file(s) not available (not on NCL/geocat servers or in Shea's tree) |
| ✅ [panel_old_34](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic; 3x3 with two hand-built vertical labelbars spanning 1 and 2 rows |
| ✅ [panel_trilbar_17](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | synthetic; Lambert maps with data in NDC viewport; triangle end caps (tiers show plot 4 has data below lowest level) |
| ✅ [panel_trilbar_18](https://www.ncl.ucar.edu/Applications/panel.shtml) | P | TS.cam3 two maps + diff, two sets; NCL 'Jan. 1999' label is Jan 2000 in data |
| ✅ [regress_1](https://www.ncl.ucar.edu/Applications/regress.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ⏸ [regress_5](https://www.ncl.ucar.edu/Applications/regress.shtml) | C | KENTUCKY.TXT not available |
| ✅ [regress_6](https://www.ncl.ucar.edu/Applications/regress.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [regress_7](https://www.ncl.ucar.edu/Applications/regress.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [regrid_1](https://www.ncl.ucar.edu/Applications/regrid.shtml) | A | UXarray remap + xarray/numpy or hackn.regrid; not compared with NCL output numerically |
| ✅ [regrid_11](https://www.ncl.ucar.edu/Applications/regrid.shtml) | A | UXarray remap + xarray/numpy or hackn.regrid; not compared with NCL output numerically |
| ✅ [regrid_2](https://www.ncl.ucar.edu/Applications/regrid.shtml) | A | UXarray remap + xarray/numpy or hackn.regrid; not compared with NCL output numerically |
| ✅ [regrid_3](https://www.ncl.ucar.edu/Applications/regrid.shtml) | A | UXarray remap + xarray/numpy or hackn.regrid; not compared with NCL output numerically |
| ✅ [regrid_4](https://www.ncl.ucar.edu/Applications/regrid.shtml) | A | UXarray remap + xarray/numpy or hackn.regrid; not compared with NCL output numerically |
| ✅ [regrid_5](https://www.ncl.ucar.edu/Applications/regrid.shtml) | A | UXarray remap + xarray/numpy or hackn.regrid; not compared with NCL output numerically |
| ✅ [scatter_1](https://www.ncl.ucar.edu/Applications/scatter.shtml) | C | random_chi scatter; numpy/pandas/polars |
| ✅ [scatter_10](https://www.ncl.ucar.edu/Applications/polyg.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [scatter_11](https://www.ncl.ucar.edu/Applications/scatter.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [scatter_12](https://www.ncl.ucar.edu/Applications/scatter.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [scatter_13](https://www.ncl.ucar.edu/Applications/panel.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [scatter_4](https://www.ncl.ucar.edu/Applications/scatter.shtml) | C | runave + regline; added hackn.ncl_funcs.runave |
| ✅ [scatter_5](https://www.ncl.ucar.edu/Applications/scatter.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [scatter_6](https://www.ncl.ucar.edu/Applications/polar.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [scatter_7](https://www.ncl.ucar.edu/Applications/scatter.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [scatter_8](https://www.ncl.ucar.edu/Applications/scatter.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [scatter_9](https://www.ncl.ucar.edu/Applications/interp1d.shtml) | C | lspoly cubic; NCL evaluates the fit at y, we use x |
| ✅ [skewt_1](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | hackn.skewt ports NCL's chart; better: MetPy SkewT with a key, °F and height axes |
| ⏸ [skewt_10](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | needs wrfout_d01_2017-09-02_05_00_00.ATC_P+FCST (not on NCL/geocat) |
| ✅ [skewt_2](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | MetPy LCL/PW/Showalter match NCL; CAPE 3200 vs NCL's 4455 (parcel method); better shades CAPE/CIN, drops the made-up winds |
| ✅ [skewt_3](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | column 4 is RH; Showalter needs extrapolation (station above 850 hPa); better: barbs every 50 hPa + hodograph |
| ✅ [skewt_4](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | second sounding synthetic (seeded rng); better: legend, one barb column, LCLs marked |
| ✅ [skewt_5](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | GridSpec 2-1-2 panel; better: surface / mixed-layer / most-unstable parcels side by side (CAPE 3212 vs 525) |
| ⏸ [skewt_6](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | needs ruc2anl_130_20120501_0000_000.grb2 (not on NCL/geocat); D. Shea has ruc2anl_130_20090410_0200_000.grb2 as a possible stand-in (GRIB2 reader needed) |
| ⏸ [skewt_7](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | needs Unidata IDD upper-air netCDF files (Upperair*.nc, ds336.0), not on NCL/geocat |
| ✅ [skewt_8](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | manual 2x2 with barbs; pibal heights->p three ways (3.208 typo noted); better: skew-T + RH, theta/theta-e, mixing-ratio panels |
| ✅ [skewt_9](https://www.ncl.ucar.edu/Applications/skewt.shtml) | C | numpy port reproduces all 15 script-computed indices in NCL's figure; MetPy standard definitions differ (LI, SWEAT, freezing level); CAPE 305 vs NCL 1379; plot 3 redraws the full panel by standard definitions from hackn.indices |
| ✅ [stream_1](https://www.ncl.ucar.edu/Applications/stream.shtml) | B | 3 tiers; NCL defaults approximated |
| ✅ [stream_2](https://www.ncl.ucar.edu/Applications/stream.shtml) | B | see notebook; synthetic data where NCL uses random numbers |
| ✅ [stream_3](https://www.ncl.ucar.edu/Applications/stream.shtml) | B | see notebook; synthetic data where NCL uses random numbers |
| ✅ [stream_4](https://www.ncl.ucar.edu/Applications/stream.shtml) | B | 3 tiers; NCL defaults approximated |
| ✅ [stream_5](https://www.ncl.ucar.edu/Applications/stream.shtml) | B | see notebook; synthetic data where NCL uses random numbers |
| ✅ [title_1](https://www.ncl.ucar.edu/Applications/title.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [title_2](https://www.ncl.ucar.edu/Applications/title.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [title_3](https://www.ncl.ucar.edu/Applications/title.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [title_4](https://www.ncl.ucar.edu/Applications/title.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [title_5](https://www.ncl.ucar.edu/Applications/title.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [title_6](https://www.ncl.ucar.edu/Applications/title.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [title_7](https://www.ncl.ucar.edu/Applications/title.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [title_8](https://www.ncl.ucar.edu/Applications/title.shtml) | P | plotting technique; 3-tier or 2-tier check; NCL defaults approximated |
| ✅ [topo_1](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | see notebook |
| ✅ [topo_2](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | see notebook |
| ✅ [topo_3](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | 2' ETOPO2 global; data from Shea's ETOPO2_GLOBAL_2_ELEVATION.nc.gz |
| ✅ [topo_4](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | ETOPO2 zoom on Australia (window excludes NZ despite NCL text) |
| ✅ [topo_5](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | ETOPO1 land/ocean panels; SUBSTITUTE data: grid-registered ETOPO1_Bedrock.nc from Shea, not NCL's cell-registered c_gmt4 file |
| ⏸ [topo_6](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | needs ETOPO2/ETOPO1/EarthMap file, 404 on the NCL site and in geocat-datafiles (could substitute an ETOPO file from NOAA) |
| ⏸ [topo_7](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | needs ETOPO2/ETOPO1/EarthMap file, 404 on the NCL site and in geocat-datafiles (could substitute an ETOPO file from NOAA) |
| ⏸ [topo_8](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | needs ETOPO2/ETOPO1/EarthMap file, 404 on the NCL site and in geocat-datafiles (could substitute an ETOPO file from NOAA) |
| ⏸ [topo_9](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | needs ETOPO2/ETOPO1/EarthMap file, 404 on the NCL site and in geocat-datafiles (could substitute an ETOPO file from NOAA) |
| ⏸ [topo_raster_7](https://www.ncl.ucar.edu/Applications/topo.shtml) | A | needs ETOPO2/ETOPO1/EarthMap file, 404 on the NCL site and in geocat-datafiles (could substitute an ETOPO file from NOAA) |
| ✅ [trimesh_1](https://www.ncl.ucar.edu/Applications/trimesh.shtml) | A | from_topology; node->face topological_mean; ele minus 1 |
| ✅ [trimesh_3](https://www.ncl.ucar.edu/Applications/trimesh.shtml) | A | see notebook |
| ✅ [trimesh_4](https://www.ncl.ucar.edu/Applications/trimesh.shtml) | A | see notebook |
| ✅ [veceff_1](https://www.ncl.ucar.edu/Applications/veceff.shtml) | P | line arrows via hackn.vectors.line_arrows; no UXarray tier (index grid) |
| ✅ [veceff_2](https://www.ncl.ucar.edu/Applications/veceff.shtml) | P | uniform arrow heads; no UXarray tier |
| ✅ [veceff_3](https://www.ncl.ucar.edu/Applications/veceff.shtml) | P | filled arrows via hackn.vectors.fill_arrows; NCL default shape assumed; no UXarray tier |
| ✅ [veceff_4](https://www.ncl.ucar.edu/Applications/veceff.shtml) | P | vcMinDistanceF via own thin(); counts differ from NCL |
| ✅ [vector_3](https://www.ncl.ucar.edu/Applications/vector.shtml) | B | 3 tiers; NCL defaults approximated |
| ✅ [vector_4](https://www.ncl.ucar.edu/Applications/vector.shtml) | B | 3 tiers; NCL defaults approximated |
| ✅ [vector_6](https://www.ncl.ucar.edu/Applications/vector.shtml) | B | see notebook; synthetic data where NCL uses random numbers |
| ✅ [vector_7](https://www.ncl.ucar.edu/Applications/vector.shtml) | B | see notebook; synthetic data where NCL uses random numbers |
| ⏸ [wind_1](https://www.ncl.ucar.edu/Applications/wind.shtml) | B | legacy: examples/ncl_to_python/wind_1.py; deferred: spectral divergence (uv2dvG/dv2uvg) needs windspharm or geocat; decide on spectral dependency first |
| ⏸ [wind_3](https://www.ncl.ucar.edu/Applications/wind.shtml) | B | legacy: examples/ncl_to_python/wind_3.py; deferred: same spectral-wind dependency as wind_1 |
| ✅ [xy_1](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | examples/ncl_examples/plot_types/xy_1 |
| ✅ [xy_12](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | highlight part of a line; uv300.nc |
| ✅ [xy_13](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | errorbar |
| ✅ [xy_14](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | label a line |
| ✅ [xy_15](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | spines/ticks |
| ✅ [xy_16](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | multi-profile, log axis; labels are nearest lat |
| ✅ [xy_17](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | fill between two curves |
| ⏸ [xy_18](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | needs 8 TREFHT ensemble files + jones_glob_ann_2002.asc; large data |
| ✅ [xy_19](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [xy_2](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | examples/ncl_examples/plot_types/xy_2 |
| ✅ [xy_22](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [xy_23](https://www.ncl.ucar.edu/Applications/panel.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [xy_24](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | fill between curves; above/below pairing assumed |
| ✅ [xy_25](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | twin axes + extra curve |
| ✅ [xy_26](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [xy_28](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | hodograph; ascii free-format read; wind_hourly.txt from geocat-datafiles ascii_files |
| ✅ [xy_3](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | profile, reversed axis, dashes; atmos.nc |
| ✅ [xy_30](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [xy_31](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ✅ [xy_32](https://www.ncl.ucar.edu/Applications/overlay.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ⏸ [xy_33](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | expl_33.txt is 404 on the NCL site and in geocat-datafiles |
| ✅ [xy_35](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | opacity panel |
| ✅ [xy_36](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | multiple x ref lines |
| ✅ [xy_37](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | see notebook; synthetic data where NCL uses random numbers |
| ⏸ [xy_4](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | needs AtmJan360.nc, which is 404 on both the NCL site and geocat-datafiles |
| ✅ [xy_5](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | filled XY + polyline; soi.nc |
| ✅ [xy_6](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | explicit x labels; Jsst.nc |
| ✅ [xy_7](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | twinx dual axis; better = stacked panels; TestData.xy3.nc |
| ⏸ [xy_8](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | needs NCL specx_anal (tapered/smoothed spectrum); scipy.signal.welch is similar but not identical. Do with xy_9 and other spectra |
| ⏸ [xy_9](https://www.ncl.ucar.edu/Applications/xy.shtml) | C | same specx_anal spectrum as xy_8; only the grid differs |
| ✅ [zonal_1](https://www.ncl.ucar.edu/Applications/zonal.shtml) | A | UXarray zonal_mean / xarray / numpy |
| ✅ [zonal_2](https://www.ncl.ucar.edu/Applications/zonal.shtml) | A | zonal-mean section, 3 tiers; axis styling vs gallery not checked |
| ✅ [zonal_3](https://www.ncl.ucar.edu/Applications/zonal.shtml) | A | UXarray zonal_mean / xarray / numpy |
| ✅ [zonal_4](https://www.ncl.ucar.edu/Applications/zonal.shtml) | A | zonal-mean section, 3 tiers; axis styling vs gallery not checked |
| ✅ [zonal_5](https://www.ncl.ucar.edu/Applications/zonal.shtml) | A | zonal-mean section, 3 tiers; axis styling vs gallery not checked |
| ✅ [zonal_6](https://www.ncl.ucar.edu/Applications/zonal.shtml) | A | zonal-mean section, 3 tiers; axis styling vs gallery not checked |
| ✅ [zonal_7](https://www.ncl.ucar.edu/Applications/zonal.shtml) | A | UXarray zonal_mean / xarray / numpy |
| ⏸ [zonal_8](https://www.ncl.ucar.edu/Applications/zonal.shtml) | A | map with zonal panel plus an arbitrary overlaid XY curve; low value, use map_with_zonal |

Older, unorganized examples are described in [README_legacy.md](README_legacy.md).
