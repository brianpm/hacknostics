# Working notes: NCL → Python examples

Last updated 2026-12-08. 281 examples done (200 plus mpas_2, mpas_4, topo_3, topo_4, topo_5 from Shea's data, then barb_1..4, veceff_1..4, overlay_1..3, conOncon_1,2,3,5,6, panel_6,7,8,12,13,14,15,16,18,19,20, panel_17,21,22,23,24,26, panel_9,10,11,27,28,29, panel_33,34,35, panel_30,36,37, panel_38,39,40, panel_41,42,43, panel_15_old,trilbar_17,trilbar_18,5x2_33,old_34, overlay_4..11,13..16, conOncon_9, skewt_1..5,8,9); all of them ran in one headless pass (with a warm data cache). Everything needed to continue on any machine is in this repo.

## Goal (the user's words, condensed)
Translate the [NCL Applications gallery](https://www.ncl.ucar.edu/Applications/) to Python, systematically.
- Library priority **UXarray → xarray → numpy**; show *all* of them for spatial data that could live on a spherical unstructured grid.
- Tabular examples: **pandas and polars** as well as numpy/xarray.
- Plot with **matplotlib** (primary); **plotly** only for simple plots, for exposure.
- Each figure twice: one that looks *very* like NCL, one that is **better** (colour, labels, data-ink), with the reasons written down.
- 2026-12-07: asked to do the regridding examples and continue to at least 200 (reached).
- Standing permission: keep doing examples and commit each (or each small family) on `main`. If one takes more effort than expected, note it, set it aside, move on. Pushing was not part of that permission: push only when asked (done on request 2026-12-07).

## Set up on a new machine
```sh
mamba env create -f environment.yml   # env "hacknostics"; installs examples/_lib as the editable `hackn` package
mamba activate hacknostics
```
Run from the repo root (the `pip: -e ./examples/_lib` path is relative).

### Data
`hackn.data.fetch(name)` looks in `$HACKN_DATA` first, then downloads (geocat-datafiles, then the NCL site) into pooch's cache.
```sh
export HACKN_DATA=/path/one:/path/two          # searched recursively; fish: set -x HACKN_DATA /path/one:/path/two
python util/find_missing_data.py /path/one     # which blocked examples this machine can now do
```
Pin the sha256 of any new file in `FILES` (`examples/_lib/hackn/data.py`). A local file that differs from its pin only warns.
**Dennis Shea's directories (NCAR CGD machines)** hold much of the data that is gone from the web: `/home/shea`, `/project/cas/shea` (520 GB), `/fs/cgd/data0/shea`.
Many files are **gzipped** (`name.nc.gz`), so `find_missing_data.py` (exact names) misses them: search a file listing with partial names (`find ... -printf '%s\t%p\n'`), then `gunzip -c` a copy into a data
folder of your own (Brian's is `/project/amp/brianpm/hackn_data`, because `$HOME` is small; `/project/cas/brianpm` does not exist; never write into Shea's tree) and point `$HACKN_DATA` at that. Found this way, 2026-12-07: `MPASOcean60km.nc` (`MPAS/`), `ETOPO2_GLOBAL_2_ELEVATION.nc` and `ETOPO1_Bedrock.nc` (`netCDF_Misc/`).
Still not found there by exact or partial name: `AtmJan360`, `expl_33`, `slpNCEP`, `TREFHT.B06.*`, `jones_glob_ann_2002`, `gw.nc`, ICON `DIV850*` and `MRWB4N6_DOM*_VOR*`, MPAS `x1.2621442*`, `init.nc`, `diag.*`, `EarthMap_2500x1250`, `Poland_map_and_levels`, the WRF `wrfout_d01_2003-07-15_00:00:00`.
Checked and **not usable** for `mpas_5`..`mpas_11` (2026-12-07): `/project/cas/shea/MPAS/README.files` says `mpas.sample.nc` and `MPAS.sample_subset.nc` were removed (they are not on disk); `/project/cas/shea/grid.nc` is a 6,048-cell MPAS grid with no `ter`; `MIRIN_ART/mpas_1024aq_5e14x1*.nc` is CAM output on the 40,962-point MPAS grid (no mesh topology). NCL needs a 2.6 M-cell (15 km) `init.nc` with `ter` and `diag.*` files; there is no 15 km, 3 km or mixed-resolution MPAS-Atmosphere file in Shea's trees.
Other leads: `/project/cas/shea/MaxPlanck/DWD/MRWB4N6_R2B04L19_0001.nc` (an ICON file, not the one NCL names), many `wrfout_*` files under `/project/cas/shea/WRF`.
Avoid pointing HACKN_DATA at a huge tree: it is walked on every fetch. Generic names (`init.nc`, `gw.nc`) can match the wrong file, so check contents.

## Layout and workflow
```
examples/catalog.csv          source of truth for status: todo | done | deferred | skipped, with notes
examples/README.md            GENERATED: python util/make_examples_readme.py (don't edit)
examples/ncl_examples/<category>/<name>/{name.py, name.ipynb, figures/}
examples/_lib/hackn/          shared helpers
examples/ncl_to_python/, notebooks/, README_legacy.md   older work, not migrated or deleted
```
Per example:
1. Read the real script: `https://www.ncl.ucar.edu/Applications/Scripts/<name>.ncl`. Don't translate from the description.
2. Write `<name>.py` (jupytext percent; the source of truth). Sections: NCL link + concepts → data → tiers → agreement assertions → NCL-look plot → better plot (bulleted reasons) → plotly (simple plots only) → translation notes.
3. Run it from its own folder: `MPLBACKEND=Agg python <name>.py`.
4. **Open the PNGs and look.** Most bugs found so far were visible only in the figure.
5. `jupytext --set-formats ipynb,py:percent <name>.py`
6. `python util/finish_example.py <name> done|deferred "note"` (from repo root), then `python util/make_examples_readme.py`.
7. Commit.

Website (GitHub Pages, http://skymath.org/hacknostics/ — the account's custom domain; brianpm.github.io/hacknostics redirects): `util/build_site.py` turns every `done` example's `.py` + `figures/`
into static pages (nothing is executed; each figure is placed after the code cell whose `savefig` names it). Styles and JS are in
`site/assets/`. `.github/workflows/pages.yml` rebuilds and deploys on pushes to `main`. Preview locally:
`python util/build_site.py && python -m http.server -d _site`. Library chips come from imports (plus the UXarray-based `hackn`
helpers); the category is the folder name. Keep figure names as string literals in `savefig(FIG / "...")` so they get placed.

Re-run everything (not yet done from a clean cache; it rewrites the PNGs, so `git checkout` unchanged figures afterwards):
```sh
for f in examples/ncl_examples/*/*/*.py; do (cd $(dirname $f) && MPLBACKEND=Agg python $(basename $f) >/dev/null 2>&1 || echo FAIL $f); done
```

## Design principles and decisions
- Tiers in the catalog: A spatial/UXarray-capable, B regular lat/lon only, C tabular/1-D, P plotting technique, skip NCL-specific. Priority 1 = legacy scripts, 2 = core, 3 = long tail. Triage was rule-based and is rough ("Paleo-Climatology" landed in A; some B rows could use UXarray).
- Tiers must be *checked against each other* with assertions. Where they legitimately differ (area vs Gaussian weights, coarsened grid), say why and use an honest tolerance.
- A single column or profile gets no UXarray tier. Say why in the notebook.
- Never claim in a notebook what the code does not show. State assumptions (missing units, unverified NCL defaults, approximated colour tables or dash patterns).
- NCL `rand`/`random_*` cannot be reproduced: use a seeded numpy generator and say so. `generate_2d_array` has a stand-in, `hackn.ncl_funcs.generate_2d_array(mlow, mhigh, dmin, dmax, seed, shape)` (smooth random highs/lows spanning exactly [dmin, dmax]); notebooks using it say the numbers are not NCL's.
- Add to `hackn` only when a second example needs it.
- Notebooks are committed without outputs. `nbstripout` is in the env but not installed as a git filter.

## Helpers
- `hackn.data`: `fetch`, `open_dataset`, `open_etopo5`.
- `hackn.ncl_style`: `ncl_style()`, `ncl_titles`, `lat_formatter`, `lon_formatter`, `ncl_palette`, `ncl_labelbar`, `ncl_map_ticks`.
- `hackn.maps`: `ncl_contour_map`, `map_with_zonal`, `match_height`, `ux_cells`, `tri_contourf`, `cyclic`, `geo`, `to_ux`, `mpas_to_ux` (MPAS mesh file → UXarray grid).
- `hackn.contour`: `nice_levels`, `nice_mnmxintvl` (written from NCL's docs, unverified), `lines`, `shade` (pattern fill), `pressure_axis`.
- `hackn.regrid`: `gauss_lat`, `spectral` (g2gsh/g2fsh/f2fsh/f2gsh), `conservative`; self-check: `python -m hackn.regrid`.
- `hackn.vectors`: `line_arrows` (NCL line arrows, head scales with length), `fill_arrows` (NCL filled-arrow shape fractions, approximate); both work in data units, so use `aspect="equal"` or the angles are wrong.
- `hackn.ncl_funcs`: `generate_2d_array`, `area_mean_tiers(a)` (UXarray face areas / xarray / numpy area-weighted mean, NaN-aware, returns the three numbers), `lat_weights`, `wgt_areaave`, `yyyymm_to_yyyyfrac`, `runave`, `hist_counts_pd`, `hist_counts_pl`.

## Lessons learned
**UXarray**
- `UxDataset.from_structured` rejects Gaussian grids. Use `ux.Grid.from_structured(lon=, lat=)` and stack data as `stack(n_face=("lat","lon"))` (lon fastest; ascending latitude).
- `Grid.from_points((lon, lat), method="spherical_delaunay"|"spherical_voronoi")` turns point clouds into meshes (Delaunay: data on nodes; Voronoi: on faces, input order).
- `Grid.from_topology(node_lon=, node_lat=, face_node_connectivity=, fill_value=-1)`; NCL/Fortran connectivity counts from 1, so subtract 1.
- Node → face: `topological_mean(destination="face")`. Draw cells with `to_polycollection()` (see `ux_cells`).
- `zonal_mean(lat=...)` returns a plain DataArray with dim `latitudes`. `weighted_mean()` uses face areas.

**Batching**
- Families of near-identical NCL scripts were written from one throwaway generator per batch. The committed `.py` files are the source of truth; edit those.
- Screen data availability first (HEAD requests against the sources in `hackn.data`); about 600 short scripts still have all their data.
- Review figures as a contact sheet. Many examples in the 2026-12-07 batches were checked only by running them, not by eye.
- A generator that writes files at import time must not be imported by the next one: it silently rewrites committed `.py` files
  (dropping jupytext's version line). Keep shared pieces in a module with no side effects.
- Check a file's values against its own metadata. `mainprf.nc` (overlay_14) labels `air` as air temperature but holds potential temperature,
  and its `omega` exceeds its own `actual_range` 30-fold; the Storm files (overlay_6) have 224 missing points, so use `nanargmin`.
- NCL's `vcMapDirection = True` maps arrow direction through the axes, so on a reversed pressure axis plot `-omega` with `angles="uv"`.
- Skew-T: `hackn.skewt` ports NCL's `skewT_BackGround`/`skewT_PlotData` (NCL draws in a flat x–y plane, not on log p) for the NCL-look plots; better plots use MetPy's `SkewT`. NCL's default `Wthin` is 2 (every other barb). MetPy's `showalter_index` fails when a sounding starts above 850 hPa; `hackn.skewt.showalter` extrapolates. NCL's CAPE is far larger than MetPy's for the same parcel (4455 vs 3212 J/kg in skewt_2, 1379 vs 305 in skewt_9): quote the method; not yet traced to its cause. `hackn.indices.sounding_indices` computes the whole skewt_9 index panel by published definitions (interpolated levels, layers from the station, Bunkers storm motion, NaN instead of −999) as a table that the panel is drawn from; reuse it for any sounding index panel.

**Regridding**
- UXarray has bilinear / nearest / IDW remapping, no conservative or spectral. Its bilinear is poor outside the source latitude range.
- `linint2(..., True, ...)` is cyclic; xarray `interp` is not (wrap a column first).

**NCL vs Python**
- `runave` with even n is centred half a step right of pandas `rolling(center=True)`.
- Histogram edges: numpy is `[lo, hi)` (last closed); pandas `cut` and polars `hist` default to `(lo, hi]`.
- NCL percentile indexing in `box_5` differs from `np.percentile` by one rank.
- A palette longer than needed is thinned evenly (`ncl_palette`).
- Matplotlib gives all titles on an axes one pad, so the NCL main title is an annotation.
- Side panels next to cartopy maps need `match_height` or latitudes do not line up.
- Triangles crossing the date line must be masked.
- cartopy `quiver(..., regrid_shape=)` silently drops points given as longitudes 180..360: wrap to -180..180 first.
- A circular polar boundary needs a densely sampled path (`Path.unit_circle()` comes out as a polygon).
- cartopy draws streaks for a global Gnomonic map; restrict its extent.
- Natural Earth 50m admin-1 lacks Mexican states (use 10m).
- `streamplot` on a polar projection can leave a gap along the 180 meridian (seen in `stream_4`, not fixed).
- NCL curly vectors have no matplotlib equivalent: use straight arrows and say so.
- UXarray `zonal_mean` on a Gaussian grid differs from the row mean by ~0.014 K on a few rows.
- MPAS `verticesOnCell` is padded to `maxEdges` with junk, not zeros: cut each row at `nEdgesOnCell` (`mpas_to_ux`). Then UXarray's derived edges equal `verticesOnEdge` exactly.
- `to_polycollection(periodic_elements="split")` draws cells across the date line without a seam.
- `MPASOcean60km.nc` `ssh` has an area-weighted mean of 0 (an anomaly). Ocean cells only: the Mediterranean, Black Sea and Hudson Bay are holes.
- The ETOPO1 file available is grid-registered (`ETOPO1_Bed_g_gmt4`), not NCL's cell-registered one; `topo_5` says so. The NCL `topo_4` window (110-155E) excludes New Zealand despite its description.
- Float32 coordinates (ETOPO2): cast cos(lat) weights to float64 or xarray and numpy means differ at 1e-6.
- A diverging map through white (`BrBG`) hides coastlines on topography; two ramps (`Blues_r` below 0, `terrain` above) joined by `TwoSlopeNorm` work.
- `seam.nc` has duplicated element-edge nodes (7352 distinct of 9600).
- `b003_TS_200-299.nc` and friends have invalid time units: `decode_times=False`.
- The SOI series has NaNs; `y >= 0` / `y < 0` do not cover them.

- `ax.barbs(..., regrid_shape=)` works like quiver (wrap longitudes to -180..180 first); `sizes=dict(height=, spacing=)` maps NCL's barb tick resources (assumed); `pivot="middle"` centres barbs in a grid cell.
- White arrows or barbs vanish on pale shading: use black with `patheffects.withStroke(foreground="white")`.
- Vector examples on an index grid or a (time, level) section get no UXarray tier; say so in the notebook.
- NCL's `vcMinDistanceF` is NDC-based and depends on the viewport: `veceff_4` has its own `thin()`; counts differ from NCL's.

- A map centred on 180 (`PlateCarree(central_longitude=180)`) has axis values = longitude - 180: shift them back in the tick formatter. `ncl_map_ticks` is only right for central_longitude 0, so give regional windows (e.g. 230-300E) a plain PlateCarree and `set_extent(..., crs=PlateCarree())`.
- `add_feature(cfeature.STATES, color=...)` fills the polygons: use `edgecolor=`.
- Ocean-model grids (`h_avg_Y0191_D000.00.nc`, lat_t/lon_t) have **uneven latitude rows**: cos(lat) weights give a surface mean 2.5 C too low. Use `area_mean_tiers(a, lat=..., lon=..., uneven_lat=True)` (adds the row height dlat); then the three tiers agree within 0.1%.
- `panel_two_sets` (NCL helper, panel_15/17/18/22/33) = `fig.subfigures(2, 1, height_ratios=[2, 1])` (or 1 x 2), one colorbar per subfigure. `gsnPanelLeft/Right/Top/Bottom` = subfigures or `gridspec_kw`. `gsnPanelXF/YF` = `ax.set_position`.
- panel_12's NCL levels for S (+-0.001) do not fit the data (5 to 40 psu), so the right panel is one flat colour; reproduced and flagged. panel_18's "Jan. 1999" label is January 2000 in the data (index 600 of a series starting Jan 1950).
- Hand-placed NCL viewports (`vpXF/vpYF`, `gsn_attach_plots`, bounding-box titles/labelbars) all become `GridSpec(wspace=0)`, `fig.add_axes` (NCL's `vpYF` is the *top* edge), or `ax.get_position()` after `fig.canvas.draw()`; panel_39-43 show each. A 'PostDraw white ocean' (panel_38, 40) is `NaturalEarthFeature('physical','ocean','50m', facecolor='white')` above the contours.
- panel_43/42: float32 data, so a linearity check on `scale_values` needs rtol ~1e-6, not 1e-9. `rectilinear_grid_2D.nc` (Gaussian 96 x 192 grid) is pinned in `data.py`.
- panel_29's 18 Alaska climdex files are small and live in Shea's `/project/cas/shea/NCL_WKSHOP/ALASKA/Bennett` (also AlaskaState_Mask shapefile there); all are pinned in `data.py`.
- `TS.cam3.toga_ENS.1950-2000.nc` comes from Shea's `/project/cas/shea/CAM/*.nc.gz`; it is pinned in `data.py`.
- NCL `{500}` coordinate subscripting takes the *nearest* level (80.nc has 501.28 hPa, not 500).
- `contourf(levels=..., cmap=ListedColormap(pal[1:-1], over=, under=), extend="both")` reproduces NCL's palette-thinning with out-of-range colours; do not also pass a `BoundaryNorm`.

**Environment**
- macOS `sed -i` needs `-i ''`. `cmaps` supplies NCL colour tables (`geocat.viz` does not).

## Deferred work
Per-row reasons are in `catalog.csv`. Summary:
- **Data missing** (404 on NCL site and geocat-datafiles, and not in Shea's directories; see above): `xy_4`, `xy_33`, `mpas_3`, `mpas_5`..`mpas_11`, `icon_2/3/5/6`, `topo_6`..`topo_9`, `topo_raster_7`. (`topo_6`, `topo_8` need ETOPO1/ETOPO2 *and* a shapefile or text file that is missing; `topo_7` needs the WRF file.) Filenames: `util/find_missing_data.py`.
- **Needs large/many files**: `xy_18`.
- **Needs a method decision**: `wind_1`, `wind_3` (spectral divergence: `hackn.regrid` could be extended, or windspharm), `xy_8`, `xy_9` (NCL `specx_anal`; `scipy.signal.welch` is not identical).
- **Deferred for missing data**: `panel_25` (apcp PRISM/refcst files), `panel_31` (EarthMap_2500x1250.nc), `panel_32` (aveSIC_*_rcp45 files), `panel_GWLs_Rain` (CORDEX CLMcom mean_INT_pr files), `conOncon_4` (slpDiffProb.nc), `skewt_7` (IDD Upperair*.nc), `skewt_10` (WRF ATC_P+FCST file), `skewt_6` (ruc2anl_130_20120501 GRIB2; Shea's GRIB/ruc2anl_130_20090410_0200_000.grb2 could stand in); none are on the NCL or geocat servers or in Shea's tree.
- **Effort**: `climo_1` (seasonal runave, t-test, stippling), `zonal_8` (low value).
- Also skipped without a catalog entry: `bar_5`, `bar_11/12/13/15/17/18/22` (extra data or custom labelbar/polygon code), most `bar_horz_*`, `mask_7`.

## Possible next work
1. Re-run everything from an empty data cache and a fresh clone (not done).
2. Compare figures with the NCL gallery images (not done systematically).
3. Fill the data gaps with `$HACKN_DATA` (`util/find_missing_data.py`), NOAA ETOPO files, or geocat's MPAS/ICON files.
4. Families not started, with data available: color, colormap, polyg, leg, annotate, mapgrid, mptick, tm, taylor, rose, pdf, table, spec, skewt (done except 6, 7, 10: data), conwomap, filters, interp1d.
5. Skipped within started families: `maponly_10/15/20/25/28/30` (counties, climate divisions, shapefile), `ESMF_regrid_*` and `regrid_6-9, 12-17` (missing files; `regrid_10` has its data and is still to do), `regress_5` (missing data), `conLev_3`, `conLab_6`.
6. Housekeeping: nbstripout git filter, re-triage tiers, pytest runner.
