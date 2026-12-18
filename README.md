# gcmflow-viz

Browser pages for exploring LLC4320 fields and the fronts found in them.

| Page | Shows |
|---|---|
| `/surface`, `/depth` | Statistics of one field over a box you draw on the map |
| `/bivariate` | Every front coloured by two fields at once |
| `/tiles` | One front in 3-D and in cross-section |
| `/evolution` | One front followed through consecutive timesteps |

## Install

```bash
pip install -e ../llc4320-native-grid-preprocessing
pip install -e ../front-finding
pip install -e .
```

## Run

```bash
gcmflow-viz --show                # synthetic data, needs nothing
gcmflow-viz --show --data s3      # real data
```

## Where the data comes from

- Fields and grid: the zarr stores written by `llc4320-native-grid-preprocessing` (`dbof`).
- Fronts: the `fronts.zarr` stores written by `front-finding`.

| Used by | Front store |
|---|---|
| surface, bivariate, tiles | `globals_for_cutouts/v2_2_03/Fronts/V5/SURF` (100 dates) |
| depth | `globals_for_chunks_depth/V5/Fronts/V5/DEPTH` (4 dates) |
| evolution | `globals_for_chunks/V5/Fronts/V5/SURF` (chunk timesteps) |

The last two are built with the configs in `configs/front-finding/`.
Locations are set in `src/gcmflow_viz/config.py` and can be overridden with `GCMFLOW_*` environment variables.

## Clusters

Put (or link) the parquet a clustering run exports in `data/` and a Cluster selector appears on the surface and bivariate pages:

```bash
mkdir -p data
ln -s ../../front-grouping-vis-tool/data/nemi_out_tomato_k150g50_tau0.6_v4_fronts.parquet data/
```

The newest parquet in `data/` is used. Set `GCMFLOW_CLUSTERS` to point somewhere else.

Clusters are matched to fronts by date and label, so the parquet must come from the same `fronts.zarr` the tool reads. If it does not, clusters are left off and a line in the terminal says why.

## Layout

```
src/gcmflow_viz/
  serve.py     entry point, one route per page
  config.py    data locations, dates, field lists
  data/        providers (s3, synthetic), front store, tiles, cache
  figures/     matplotlib and pyvista figure builders, no web code
  analysis/    front tracking, mixed-layer depth
  pages/       the pages and their shared state, widgets and basemap
  tools/       build-tiles, warm, checks
tests/
```

## Tests

```bash
pytest -q
```

Run on synthetic data, no network.
