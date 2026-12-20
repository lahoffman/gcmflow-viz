# Litterbox

Trial figures. Nothing here is imported by the working tool in `src/gcmflow_viz`, so it can be changed or deleted freely. When a figure is worth keeping, port it over.

```bash
python -m litterbox.serve --show              # from the repo root, port 5007
```

| Page | Shows | Needs S3 |
|---|---|---|
| `/seasonality` | Where and when each cluster shows up: counts by date, properties, day-of-year map | Only to draw front pixels |
| `/tiles` | The main Tiles page (pick a front, plan view, sections) on the three raw tiles at all 100 dates, with bathymetry and cluster colours on the tile map, and mixed-layer depth and cluster counts through the year | Yes |
| `/profiles` | Vertical profiles and mean curtains of fronts, from the stores `python -m hiinet.curtains` writes: background, all fronts, by cluster, one front, along one front | Yes |

All read the cluster parquet in `data/` (the same one the main tool uses).

| File | What it is |
|---|---|
| `seasonality.py` | The seasonality page |
| `profiles.py`, `profile_figures.py` | The profiles page and its figures. Needs `hiinet` installed (`pip install -e ../hiinet-papers`) |
| `tiles.py` | The tiles page, a thin layer over `gcmflow_viz.pages.tiles.app` |
| `tiledata.py` | Provider for the raw tiles (`LLC4320_RAW/CHUNKS`), bathymetry, cluster colours, mixed-layer depth |
| `figures.py`, `tile_figures.py` | The matplotlib figures |
| `data.py` | Loads the parquet, counts fronts per cluster and snapshot |
| `colors.py` | Cluster colours and groups from the Front Groups figure |

To add a tile, add its chunk folder and tile number to `TILES` in `tiledata.py`.
