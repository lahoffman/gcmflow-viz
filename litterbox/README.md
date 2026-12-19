# Litterbox

Trial figures. Nothing here is imported by the working tool in `src/gcmflow_viz`, so it can be changed or deleted freely. When a figure is worth keeping, port it over.

```bash
python -m litterbox.serve --show              # from the repo root, port 5007
```

It reads the cluster parquet in `data/` (the same one the main tool uses) and needs no S3, except for drawing front pixels on the seasonality map.

| File | What it is |
|---|---|
| `seasonality.py` | The page: region picker and three figures |
| `figures.py` | The figures themselves (matplotlib) |
| `data.py` | Loads the parquet, counts fronts per cluster and snapshot |
| `colors.py` | Cluster colours and groups from the Front Groups figure |
