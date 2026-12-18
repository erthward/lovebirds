"""
Standalone data prep for the A3 Wet Tropics demo (run on Petrichor).

1. Reads the three HAVPlot tables, joins them (species records -> plot visits
   -> plots, as in koala_food_trees/fit_sdm.py), subsets them to the Wet
   Tropics box, and writes:
     - wt_plots.csv:       one row per plot (plotID, lon, lat, projectID,
                           coordinate uncertainty)
     - wt_records.csv:     one row per plot x taxon (long format)
     - wt_site_by_spp.csv: plot x species 0/1 matrix (plotID, lon, lat,
                           then one column per species), for GDM
2. Clips every GeoTIFF in the four climate directories to the same box and
   writes each one, under its original filename, to <out_dir>/env/<dir>/.

Usage (defaults mirror fit_sdm.py's Petrichor paths):
    python prep_wet_tropics.py [--havplot_dir ...] [--env_dir ...] [--out_dir ...]
"""
import os
import argparse
import time
import numpy as np
import pandas as pd
import rioxarray as rxr


#####################
# BEHAVIORAL PARAMS #
#####################
# Wet Tropics box (DETH, 2026-12-16): lower left, upper right (lon, lat)
# NOTE: HAVPlot coordinates are GDA94 (EPSG:4283); I treat the box as GDA94
#       too (GDA94 vs WGS84 differ by ~1 m here, far below the ~1 km grid)
BOX = dict(minx=141.9156, miny=-19.5220, maxx=146.6837, maxy=-15.1183)
BOX_CRS = 'EPSG:4283'
# climate directories to clip (names as in fit_sdm.py's --dirs_to_include)
ENV_DIRS = ['clim_ppt',      # annual precip (mm)
            'clim_tmp_max',  # annual mean max temp (deg C)
            'clim_tmp_min',  # annual mean min temp (deg C)
            'clim_arid',     # mean annual aridity index (ppt/pet) (no unit)
            ]
# whether to only clip historical-period climate rasters
ONLY_HIST = True

#############
# ARGUMENTS #
#############
def get_args():
    """command-line args, defaulting to fit_sdm.py's Petrichor paths"""
    base = '/datasets/work/lw-nkmp'
    p = argparse.ArgumentParser(description='Subset HAVPlot and climate '
                                            'layers to the Wet Tropics box')
    p.add_argument('--havplot_dir', type=str,
                   default=f'{base}/source/HAVPlot/harmonised_data/HAVPlot_data_2021-09-29')
    p.add_argument('--env_dir', type=str,
                   default=f'{base}/work/ter066/feed_tree_modeling/data/')
    p.add_argument('--out_dir', type=str,
                   default=f'{base}/work/ter066/feed_tree_modeling/data/TERN_wet_tropics_data/')
    return p.parse_args()


def read_havplot_csv(path, **kw):
    """read a HAVPlot table with the same settings as fit_sdm.py"""
    # NOTE: fit_sdm.py used on_bad_lines='skip', which drops malformed rows
    #       silently; 'warn' still drops them but prints each one, so I can
    #       see how many there are
    return pd.read_csv(path, encoding='unicode_escape', on_bad_lines='warn', **kw)


##############
# HAVPLOT DATA
##############
def prep_havplot(havplot_dir, out_dir, verbose=True):
    """join the HAVPlot tables, subset to BOX, and write the 3 CSVs"""
    # STEP 1: plots, subset to the box first (the smallest table, so the
    #         larger joins below only carry plots we need)
    plots = read_havplot_csv(os.path.join(havplot_dir, 'plot.csv'),
                             usecols=['plotID', 'projectID', 'decimalLongitude',
                                      'decimalLatitude',
                                      'coordinateUncertaintyInMetres'])
    n_nan_xy = plots[['decimalLongitude', 'decimalLatitude']].isna().any(axis=1).sum()
    # NOTE: plots with missing coordinates can't be placed in the box, so the
    #       box filter excludes them; I report how many
    if verbose:
        print(f'{len(plots)} plots in HAVPlot; {n_nan_xy} lack coordinates')
    lon, lat = plots['decimalLongitude'], plots['decimalLatitude']
    in_box = (lon.between(BOX['minx'], BOX['maxx']) &
              lat.between(BOX['miny'], BOX['maxy']))
    plots = plots[in_box].rename(columns={'decimalLongitude': 'lon',
                                          'decimalLatitude': 'lat'})
    assert len(plots) > 0, 'no HAVPlot plots fall in the box'
    assert plots['plotID'].is_unique, 'plotID is not unique in plot.csv'
    if verbose:
        print(f'{len(plots)} plots in the Wet Tropics box')

    # STEP 2: plot visits (plotObservationID -> plotID) for those plots
    visits = read_havplot_csv(os.path.join(havplot_dir, 'plotObservation.csv'),
                              usecols=['plotID', 'plotObservationID'])
    visits = visits[visits['plotID'].isin(plots['plotID'])]
    if verbose:
        print(f'{len(visits)} visits to those plots')

    # STEP 3: species records for those visits
    recs = read_havplot_csv(os.path.join(havplot_dir,
                                         'aggregateOrganismObservation.csv'),
                            usecols=['plotObservationID', 'scientificName'])
    recs = recs.merge(visits, on='plotObservationID', how='inner')
    n_nan_name = recs['scientificName'].isna().sum()
    if verbose:
        print(f'{len(recs)} species records; {n_nan_name} lack a scientificName')

    # STEP 4: genus + species from the name's first two words
    # NOTE: this lumps subspecies/varieties into their species; names that
    #       aren't binomials (e.g., 'Eucalyptus sp.') pass through unchanged,
    #       for me to inspect before GDM
    recs['genus_species'] = recs['scientificName'].str.split().str[:2].str.join(' ')

    # STEP 5: one row per plot x taxon
    # NOTE: repeat visits to a plot are pooled (a taxon recorded on any visit
    #       counts as present at that plot)
    long = (recs.drop_duplicates(['plotID', 'scientificName'])
                [['plotID', 'plotObservationID', 'scientificName', 'genus_species']])

    # STEP 6: plot x species 0/1 matrix, on genus_species
    # NOTE: records without a name are left out of the matrix (reported above)
    named = long.dropna(subset=['genus_species'])
    wide = pd.crosstab(named['plotID'], named['genus_species']).clip(upper=1)
    # NOTE: plots in the box with no named records are kept as all-zero rows,
    #       so they're visible rather than silently missing
    wide = (plots[['plotID', 'lon', 'lat']]
            .merge(wide, left_on='plotID', right_index=True, how='left')
            .fillna({c: 0 for c in wide.columns}))
    wide[list(wide.columns[3:])] = wide[list(wide.columns[3:])].astype(np.int8)
    n_empty = (wide.iloc[:, 3:].sum(axis=1) == 0).sum()
    if verbose:
        print(f'site x species: {wide.shape[0]} plots x {wide.shape[1] - 3} '
              f'species; {n_empty} plots have no named records')

    # STEP 7: write
    plots.to_csv(os.path.join(out_dir, 'wt_plots.csv'), index=False)
    long.to_csv(os.path.join(out_dir, 'wt_records.csv'), index=False)
    wide.to_csv(os.path.join(out_dir, 'wt_site_by_spp.csv'), index=False)


#############
# ENV LAYERS
#############
def clip_env(env_dir, out_dir, verbose=True):
    """clip every GeoTIFF in ENV_DIRS to BOX, keeping the original encoding"""
    for d in ENV_DIRS:
        src_dir = os.path.join(env_dir, d)
        dst_dir = os.path.join(out_dir, 'env', d)
        os.makedirs(dst_dir, exist_ok=True)
        tifs = sorted(f for f in os.listdir(src_dir) if f.lower().endswith('.tif'))
        tifs = [t for t in tifs if "_cut_to_koala_states" not in t]
        if ONLY_HIST:
            tifs = [t for t in tifs if '_1990' in t]
        assert len(tifs) > 0, f'no GeoTIFFs in {src_dir}'
        for f in tifs:
            # NOTE: masked=False keeps the original values and nodata flag
            #       untouched (no NA conversion or filling)
            r = rxr.open_rasterio(os.path.join(src_dir, f), masked=False)
            # NOTE: clip_box transforms the box into the raster's CRS; cells
            #       touching the box edge are kept (rioxarray's default)
            r = r.rio.clip_box(**BOX, crs=BOX_CRS)
            assert r.size > 0, f'{f}: clip is empty (box outside raster?)'
            r.rio.to_raster(os.path.join(dst_dir, f))
            if verbose:
                print(f'  {d}/{f}: {r.shape[-2]} x {r.shape[-1]} cells')


if __name__ == '__main__':
    t0 = time.time()
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)
    print('HAVPlot...')
    prep_havplot(args.havplot_dir, args.out_dir)
    print('climate layers...')
    clip_env(args.env_dir, args.out_dir)
    print(f'done in {time.time() - t0:.0f} s')
