# water-timeseries-v2

Automated analysis of water timeseries data from satellite imagery and remote sensing sources.

## Documentation

**📖 Full Documentation**: [View Documentation](https://PermafrostDiscoveryGateway.github.io/water-timeseries-v2/)

The documentation includes:

- Getting started guide
- API reference (auto-generated from code)
- Usage examples
- Tutorial notebooks

Documentation is automatically built and deployed on every push to `main` using GitHub Actions.

## Features

- **Dynamic World Handler**: Process Dynamic World land cover classifications
- **JRC Water Handler**: Handle JRC water occurrence and classification data
- **OPERA DSWx-S1 Handler**: Radar (Sentinel-1) surface water classes, downloadable per
  acquisition and monthly, from 2024-08 onward
- **Earth Engine Downloader**: Download data directly from Google Earth Engine
- **Data Normalization**: Automatic normalization and scaling of time series
- **Breakpoint Detection**: Statistical (SimpleBreakpoint) and advanced (RBEAST) methods for detecting water extent changes
- **Batch Processing**: Efficient processing of multiple spatial entities
- **Comprehensive Testing**: Full test coverage including breakpoint detection, normalization, and integration tests

## Dashboard

Interactive Streamlit dashboard for visualizing lake polygons and time series data.
For millions of lakes, use **PMTiles** vector tiles (MapLibre GL) instead of loading all polygons into Folium:

```bash
uv sync --extra pmtiles   # tylertoo: GeoParquet -> PMTiles, no system binary
uv run water-timeseries build-pmtiles lakes.parquet tiles/lakes.pmtiles
uv run water-timeseries dashboard --vector-file lakes.parquet --pmtiles-file tiles/lakes.pmtiles
```

That builds the shared base archive. The drained lakes live in separate overlays
(`build-drained-pmtiles`, `build-nrt-pmtiles`) -- see
[docs/tile_generation.md](docs/tile_generation.md) for how the three archives fit
together and how to verify one before it goes live.

Interactive Streamlit dashboard (Folium mode for smaller datasets):

```bash
export EE_PROJECT=<YOUR GEE PROJECT>
uv run water-timeseries dashboard
```


Features:
- Interactive map with lake polygons from parquet files
- Hover to see attributes (id_geohash, area, net change)
- Click to select and view time series
- Automatic download from Google Earth Engine if data not available
- Satellite timelapse animations (Sentinel-2 and Landsat)

![Dashboard](figures/dashboard.png)

### Near Real Time (NRT) monthly tilesets

In NRT mode (`viz_configuration: nrt_drainage`), each month's results come from that
month's own PMTiles archive instead of per-lake values pushed into the browser on
every rerun. Two layers:

- `drained` — the lakes that drained that month, with the drainage signal. This is the
  "Drainage Status" overlay.
- `scored` — every lake the month's full NRT run predicted for, with that prediction
  (observed vs predicted area, confidence interval, residual, confidence). This is
  what a **non-drained** lake hovers; without it such a lake has nothing
  month-specific to show, since it is in no overlay and the base archive is shared
  between modes. Built for the months `nrt_run_dir` has a full run parquet for — only
  a full run predicts per lake, so other months carry `drained` alone.

Build one archive per month after each new NRT month lands (see
[docs/nrt_monthly_update.md](docs/nrt_monthly_update.md)), then point the dashboard
config at the output directory with `nrt_pmtiles_dir`:

```bash
uv run water-timeseries build-nrt-pmtiles \
    --breaks-file precomputed/nrt/nrt_monthly_drain_breaks.parquet \
    --geometry-file data/lakes_with_allgeoms.parquet \
    --output-dir data/nrt_tiles --nrt-run-dir data/DW_NRT
```

You can also point it at the dashboard config YAML directly, so there's nothing to
keep in sync between the two commands:

```bash
uv run water-timeseries build-nrt-pmtiles --config-file configs/dashboard_panarctic.yaml --months 2026-08
```

This reads the config's `nrt_drainage` mode -- `precomputed_nrt_dir`
(+ `nrt_monthly_drain_breaks.parquet`), `vector_file`, `nrt_pmtiles_dir` and
`nrt_run_dir` from the config for breaks_file, geometry_file, output_dir and the full
runs to score from respectively; any `--breaks-file`/`--geometry-file`/`--output-dir`/
`--nrt-run-dir`/`--months` flag passed on the CLI takes priority over the config file. `nrt_pmtiles_dir` may also be
an `http(s)://` or `gs://` prefix if the tilesets are hosted rather than local; months
with no tileset there fall back to the slower runtime feature-state path.

Add the resulting directory to the dashboard config:

```yaml
# configs/dashboard_panarctic.yaml
modes:
  nrt_drainage:
    nrt_pmtiles_dir: data/nrt_tiles
    # Where the full NRT runs live, for the `scored` layer. Read by
    # build-nrt-pmtiles, not by the dashboard.
    nrt_run_dir: data/DW_NRT
```

#### Adding a new NRT month

This tileset is one of five artifacts a new month touches -- it also brings a new
Dynamic World cube, a new NRT run for `vector_file`/`pmtiles_file`, and a drainage
confidence merge that has to happen *before* the tileset is baked.
[docs/nrt_monthly_update.md](docs/nrt_monthly_update.md) is the runbook.

## Quick Start

### Python API

```python
from water_timeseries.dataset import DWDataset
import xarray as xr

# Load data
ds = xr.open_dataset("water_data.nc")

# Process with Dynamic World handler
processor = DWDataset(ds)

# Access time series
water_extent = processor.ds_normalized[processor.water_column]

# Access normalized time series
water_extent = processor.ds_normalized["water"]
```

### Download from Google Earth Engine

```python
import os
from loguru import logger
from water_timeseries.downloader import EarthEngineDownloader

# Set your EE project (or pass directly as ee_project parameter)
os.environ["EE_PROJECT"] = "your-project"

# Create downloader instance
dl = EarthEngineDownloader(ee_auth=True, logger=logger)

# Basic download - download all features
ds = dl.download_dw_monthly(
    vector_dataset="tests/data/lake_polygons.parquet",
    name_attribute="id_geohash",
    years=[2024],
    months=[7, 8],
)

# Download only specific IDs
ds = dl.download_dw_monthly(
    vector_dataset="tests/data/lake_polygons.parquet",
    name_attribute="id_geohash",
    id_list=["b7g6g1ny1mf7", "b7g4yc12k4yj", "b7g6c8gye56e"],  # Filter by specific geohash IDs
    years=[2024],
    months=[7, 8],
)

# Parallel download (faster for large datasets)
ds = dl.download_dw_monthly(
    vector_dataset="tests/data/lake_polygons.parquet",
    name_attribute="id_geohash",
    n_parallel=4,  # Use 4 parallel workers
    max_total_requests=500,  # Request limit per chunk
    years=[2024],
    months=[7, 8],
)

# Preview download without actually downloading (useful for testing)
ds = dl.download_dw_monthly(
    vector_dataset="tests/data/lake_polygons.parquet",
    name_attribute="id_geohash",
    no_download=True,  # Only logs parameters, skips actual download
)

# Save to file (auto-detects format from extension: .zarr or .nc)
ds = dl.download_dw_monthly(
    vector_dataset="tests/data/lake_polygons.parquet",
    name_attribute="id_geohash",
    years=[2024],
    months=[7, 8],
    save_to_file="data.zarr",  # Saves to downloads/data.zarr (relative path)
)

# Absolute path example
ds = dl.download_dw_monthly(
    vector_dataset="tests/data/lake_polygons.parquet",
    name_attribute="id_geohash",
    years=[2024],
    months=[7, 8],
    save_to_file="/path/to/output/data.nc",  # Saves to absolute path as NetCDF
)
```

### Snow-free scene filtering

`download_dw_monthly` builds one mode composite per month (`ee.Reducer.mode()` on the label
band) and reports its class areas. That has a known artefact: in a month that is
snow-covered for most of its days the modal class is `snow_and_ice`, so the month is reported
as **`water = 0 ha`** even where the lake opened up late in the month.

`snow_free=True` filters the acquisitions **per polygon** before compositing:

- a scene counts as snow-free for a lake when `snow_and_ice / valid_area` — the snow/ice share
  of that lake's *observed* surface — is at or below `max_snow_fraction` (default **0.05**, the
  same threshold `DWDataset._mask_invalid` uses, so ice is included);
- polygons are grouped by the acquisitions that are snow-free for them, and one mode composite
  is built per distinct set — so each lake is composited from *its own* snow-free scenes;
- a month with no snow-free acquisition for a lake is **absent** for that lake rather than
  reported as zero — the honest answer, and it removes the false "drainage" signal.

```python
# historical behaviour, default
ds_mode = dl.download_dw_monthly(vector_dataset, years=[2020], months=[6, 7, 8, 9])

# modal composite per lake over its own snow-free scenes (recommended for Arctic lakes)
ds_snowfree = dl.download_dw_monthly(
    vector_dataset,
    years=[2020],
    months=[5, 6, 7, 8, 9],
    snow_free=True,
    max_snow_fraction=0.05,   # default: the same threshold DWDataset._mask_invalid uses
)
```

Cost: one survey request plus one mode composite per distinct snow-free scene set per
(chunk, month) — usually one or two sets inside a spatially coherent chunk. The plain
product remains the cheaper option.

The dataset records the setting: `ds.attrs["snow_free"]` (bool) and
`ds.attrs["max_snow_fraction"]` when the filter is on.

### Download per-acquisition (unaggregated) data

`download_dw_daily` returns one row per Dynamic World acquisition inside a within-year
window, instead of the monthly mode composite. It is **not** a gap-filled daily series:
a lake gets roughly 20-50 observations per May-September season, and dates that are
missing are cloud/coverage gaps rather than download failures.

```python
ds = dl.download_dw_daily(
    vector_dataset="tests/data/lake_polygons.parquet",
    name_attribute="id_geohash",
    years=[2022, 2023],
    start_date="05-01",  # 'MM-DD', inclusive, applied to every year
    end_date="09-30",    # 'MM-DD', inclusive
    max_nodata=0.02,     # mask observations with more than 2 % of the polygon missing
    id_list=["b7g4rf3n3x43"],
)
```

An observation is masked when more than `max_nodata` of the polygon has no data, and
fully masked acquisitions are dropped entirely - "no observation" is not the same thing
as a zero water area. Pass `max_nodata=1.0` to keep every acquisition.

`months` and `date_list` behave exactly as in `download_dw_monthly`, so an existing monthly
call can be pointed at per-acquisition data by changing the method name only:

```python
ds = dl.download_dw_daily(
    vector_dataset="tests/data/lake_polygons.parquet",
    years=[2024], months=[6, 7, 8, 9],  # same arguments as download_dw_monthly
)
```

The result carries the same variables and dimension names as the monthly product, so
`DWDataset` and its plotting methods work unchanged:

```python
from water_timeseries.dataset import DWDataset
from water_timeseries.utils.plotting import plot_water_time_series_dw

dataset = DWDataset(ds)  # default masking additionally drops snow/ice-covered rows
fig = dataset.plot_timeseries("b7g4rf3n3x43", save_path="lake_daily.png")

# long format for plot_water_time_series_dw: melt to numeric 'value' and rename
# flooded_vegetation -> vegetation so the wetland line is drawn
long = (
    dataset.ds_normalized[["water", "flooded_vegetation", "snow_and_ice"]]
    .sel(id_geohash="b7g4rf3n3x43")
    .to_dataframe()
    .reset_index()
    .drop(columns=["id_geohash"])
    .melt(id_vars="date", var_name="variable", value_name="value")
)
long["value"] = pd.to_numeric(long["value"])
long["variable"] = long["variable"].replace({"flooded_vegetation": "vegetation"})
plot_water_time_series_dw(long, first_break=None, lake_id="b7g4rf3n3x43")
```

Per-polygon observation counts and coverage are logged during the download and available
afterwards via `water_timeseries.utils.data.dw_coverage_stats(ds)`.

#### Download speed

Chunks are the unit of parallelism, so the worker count is capped by how many chunks the
lake set splits into. For a few hundred lakes the defaults leave the pool idle; this
setting was measured at **7m54s → 1m58s** on 118 lakes, 11 seasons (identical dates and
rows):

```python
ds = dl.download_dw_daily(
    vector_dataset="lakes_200.parquet",
    years=list(range(2016, 2027)),
    start_date="05-01", end_date="09-30",   # or months=[5, 6, 7, 8, 9, 10]
    max_nodata=0.02,
    max_total_requests=150,   # chunk size: smaller -> more chunks -> more usable workers
    n_parallel=6,             # keep chunks >= workers
    save_to_file="dw_daily.zarr",
)
```

For very large lake sets (thousands) leave `max_total_requests` near its default — chunks
beyond what the workers can run only add per-request overhead. Values are unchanged to
~1e-10 ha across settings, but only a fixed `max_total_requests` with `n_parallel=1` is
bit-reproducible.

### OPERA DSWx-S1 (radar surface water)

`download_dswx_daily` / `download_dswx_monthly` pull OPERA DSWx-S1 (Sentinel-1,
30 m) for the same polygons, and take **the same date arguments** as the Dynamic World
pair — so a DW call is repointed by changing the method name. Per acquisition:

```python
ds = dl.download_dswx_daily(
    vector_dataset="tests/data/lake_polygons.parquet",
    years=[2025], months=[6, 7, 8, 9],   # or date_list=["2025-06", ...]
)   # or start_date="05-01", end_date="09-30"

ds_m = dl.download_dswx_monthly(
    vector_dataset="tests/data/lake_polygons.parquet",
    years=[2025], months=[6, 7, 8, 9],
)

from water_timeseries.dataset import DSWxDataset

dataset = DSWxDataset(ds)
fig = dataset.plot_timeseries("b7g4rf3n3x43")            # total water + open + vegetation
html = dataset.plot_timeseries_interactive("b7g4rf3n3x43")
```

The product splits one water body into three classes, published as area bands:
`area_open_water` (WTR 1), `area_inundated_vegetation` (WTR 3) and `area_not_water`
(WTR 0). `DSWxDataset` adds `area_water` = open + inundated vegetation, the union that is
comparable with Dynamic World's `water + flooded_vegetation`. `water_column` is
`area_open_water`, so **a cross-source comparison has to add the vegetation class itself** —
open water alone is ~63 % of DW's water, open + vegetation is 95–97 %.

**Three limits you must know before reading a series:**

- **The archive starts 2024-08** (measured: no images in July 2024, five in August), so this
  is a forward-looking supplement, never a 2016-forward retrospective source.
- **Water bodies below ~3 ha / 200 m width are not mapped.** Sub-MMU polygons read as "no
  water" by design; the downloader warns with the count, and the 118-lake test set (median
  5 ha) contains many such polygons.
- **There is no snow/ice class, and the artefact lands in the vegetation band.** A frozen
  basin is classified as *inundated vegetation*: measured on a 207 ha basin, January gave
  3.4 ha open water + 182 ha inundated vegetation while DW reported 100 % `snow_and_ice`.
  Winter rows are an ice signal, not hydrology. The product's own HAND (250) and
  layover/shadow (251) masks measured empty in every acquisition and high confidence
  changed nothing, so the gate must come from DW's `snow_and_ice` for the same polygon and
  date — which only the per-acquisition product can do, because a monthly composite has
  already mixed ice and open water.

Tiles are collapsed, never summed: a polygon covered by several MGRS tiles on one date
appears once, using the best-covered tile (tie-break: larger not-water area). A month or
acquisition with no usable observation is **absent**, not zero. The no-data tolerance is
`max(max_nodata, min_masked_pixels/polygon_pixels)` — 2 % with a two-pixel floor, because a
0.5 ha pond spans ~6 pixels at 30 m. Product provenance and these caveats are written into
`ds.attrs` by `annotate_xr_dataset_dswx`.

### OPERA DSWx-HLS (optical surface water)

`download_dswx_hls_daily` / `download_dswx_hls_monthly` pull **OPERA DSWx-HLS** (Harmonized
Landsat 8/9 + Sentinel-2, 30 m) with the same date arguments as the other downloaders:

```python
ds = dl.download_dswx_hls_daily(
    vector_dataset="tests/data/lake_polygons.parquet",
    years=[2025], months=[6, 7, 8, 9],
)
ds_m = dl.download_dswx_hls_monthly(vector_dataset="tests/data/lake_polygons.parquet", years=[2025], months=[6, 7, 8, 9])

from water_timeseries.dataset import DSWxHLSDataset

dataset = DSWxHLSDataset(ds)
dataset.plot_timeseries("b7g4rf3n3x43")
```

Its class set is **not** the S1 one: `area_open_water` (WTR 1), `area_partial_water` (WTR 2, sub-pixel
water) and `area_not_water` (WTR 0). There is no inundated-vegetation class, and 253 in the WTR band
is the mask/cloud value. `area_water` = open + partial, which is the product's own
`BWTR_Binary_water` — and it is the headline column here, because partial water is not a rounding
detail: on the 377 ha test basin one July scene read **11 ha open against 201 ha partial**, so an
open-water-only series would call that lake nearly dry in midsummer.

`area_land_cover` comes from the product's LAND layer. It is an independent, near-static quantity —
measured 114 ha of LAND against 175 ha of WTR `not water` on the same image — so it is published as
its own band and deliberately kept out of `area_data` (adding it would double-count the polygon).

**Two caveats, both measured:**

- **The archive has two eras with a 28-month hole**: 2016-03 … 2020-09, then 2023-02 onwards. Years
  are not clamped, so the gap shows up as absent months rather than an error; it may be backfilled.
- **It is optical.** Cloud and snow remove observations: in July 2019 about half the acquisition dates
  over the test lakes reduced to zero classified pixels, and a scene can exist in the collection while
  being almost entirely mask. Winter rows are cloud/snow, not hydrology, and usable density in the
  Arctic is far below the scene count — much sparser than DSWx-S1 despite a similar revisit.

### Command Line Interface

```bash
# Launch the interactive dashboard
uv run water-timeseries dashboard

# Run breakpoint analysis
uv run water-timeseries breakpoint-analysis-historical \
    data.zarr \
    output.parquet \
    --chunksize 100 \
    --n-jobs 4

# Run Near real-time breakpoint analysis
uv run water-timeseries breakpoint-analysis-nrt \
    --dataset-file data.zarr \
    --analysis-date 2026-06 \
    --output-dir ./output \
```

#### Using a Config File

You can also use a YAML configuration file:

```bash
uv run water-timeseries breakpoint-analysis-historical --config-file configs/config.yaml
```

Example config file:

```yaml
# config.yaml
water_dataset_file: /path/to/data.zarr
output_file: /path/to/output.parquet

# Optional: vector dataset for bbox filtering
vector_dataset_file: /path/to/lakes.parquet

# Bounding box filter (optional)
bbox_west: -160
bbox_east: -155
bbox_north: 68
bbox_south: 66

# Processing options
chunksize: 100
n_jobs: 20
min_chunksize: 10
```

#### CLI Options

| Option | Short | Description | Default |
|--------|-------|-------------|--------|
| `water_dataset_file` | | Path to water dataset (zarr or parquet) | Required* |
| `output_file` | | Path to output parquet file | Required* |
| `--config-file` | | Path to config YAML/JSON file | None |
| `--vector-dataset-file` | `-v` | Path to vector dataset (gpkg, shp, geojson) | None |
| `--chunksize` | `-c` | Number of IDs per chunk | 100 |
| `--n-jobs` | `-j` | Number of parallel jobs (>1 for Ray) | 1 |
| `--min-chunksize` | `-m` | Minimum chunk size | 10 |
| `--bbox-west` | | Minimum longitude (west) | -180 |
| `--bbox-south` | | Minimum latitude (south) | 60 |
| `--bbox-east` | | Maximum longitude (east) | 180 |
| `--bbox-north` | | Maximum latitude (north) | 90 |
| `--output-geometry` | | Export output with geometries | True |
| `--output-geometry-all` | | Export output all geometries including non breakpoints | True |

*Can also be provided via config file

#### Plot Timeseries

Plot time series for a specific lake:

```bash
# Plot lake timeseries
uv run water-timeseries plot-timeseries data.zarr --lake-id b7uefy0bvcrc

# Save figure to file
uv run water-timeseries plot-timeseries data.zarr --lake-id b7uefy0bvcrc --output-figure plot.png

# Save only (no popup window)
uv run water-timeseries plot-timeseries data.zarr --lake-id b7uefy0bvcrc --output-figure plot.png --no-show

# Use config file
uv run water-timeseries plot-timeseries --config-file configs/plot_config.yaml

# Plot lake timeseries
uv run water-timeseries plot-timeseries tests/data/lakes_dw_test.zarr --lake-id b7uefy0bvcrc --output-figure examples/dw_example_b7uefy0bvcrc.png --break-method beast

```

![Example Timeseries Plot](examples/dw_example_b7uefy0bvcrc.png)

```python
# Plot lake timeseries
uv run water-timeseries plot-timeseries tests/data/lakes_jrc_test.zarr --lake-id b7uefy0bvcrc --output-figure examples/jrc_example_b7uefy0bvcrc.png --break-method beast
```

![Example Timeseries Plot](examples/jrc_example_b7uefy0bvcrc.png)

Plot options:

| Option | Short | Description | Default |
|--------|-------|-------------|--------|
| `water_dataset_file` | | Path to water dataset (zarr or netCDF) | Required* |
| `--lake-id` | | Geohash ID of the lake | Required* |
| `--output-figure` | | Path to save output figure | None |
| `--break-method` | | Break method to overlay (beast or simple) | None |
| `--no-show` | | Don't show popup window, only save if output-figure is provided | False |
| `--config-file` | | Path to config YAML/JSON file | None |

*Can also be provided via config file

## Installation

```bash
git clone https://github.com/PermafrostDiscoveryGateway/water-timeseries-v2
cd water-timeseries-v2
```

`pip install .` or `uv sync`

Or for development:

```bash
git clone https://github.com/PermafrostDiscoveryGateway/water-timeseries-v2
cd water-timeseries-v2
pip install -e ".[dev]"
```

Building PMTiles needs `tylertoo` (GeoParquet to PMTiles in Rust), which ships as an optional
extra (it is not needed for downloads, datasets or breakpoints):

```bash
pip install -e ".[pmtiles]"   # or: uv sync --extra pmtiles
```

That installs a wheel: no compiler and no system package. `WTS_TILER=tippecanoe` selects the
previous engine instead, for one release, when the `pmtiles-tippecanoe` extra is installed.

## Helm deployment

Helm deployment templates are provided in the `helm` directory, and provide an easy, repeatable
means for deploying the application to kubernetes and setting options. Like the standalone streamlit app, the
helm chart is primarily configured via a configuration file (typically `dashboard-config.yaml`, but can be named
differently by providing the file path of the config file as a helm value. In our typical deployment, the
config file is mounted at `/data/dashboard-config.yaml`. For a typical production deployment, the 
app is started with an existing PVC mounted at `/data` that contains both the config file and the data
files that are needed by the application. The config file lists the individual data sources at their
fully-qualified, helm-mounted paths (e.g., `/data/DW_NRT_2026-06_run2025-06-25_allGeoms_v3.pmtiles`).

Typical prerequisities for deployment are:

1. Create or identify the PVC to be used for data and config files (e.g., `lostlakes-vardata`).
2. Copy the config file and data files to that PVC volume at the paths set in the config file.
3. Create or identify the secret containtaing Google Earth Engine service account credentials (e.g., `lostlakes-ee-sa-secret`).
4. Create or identify the secret containing the CARTODB_KEY environment setting (e.g., `lostlakes-carto-secret`)
5. Optionally, set `dashboard.gaMeasurementId` to a Google Analytics 4 measurement ID (e.g., `G-ABC123XYZ`)
   to enable usage analytics. It is passed to the app as the `GA_MEASUREMENT_ID` environment variable; when it
   is empty or unset (the default), no analytics code is loaded. For example:
   `helm upgrade --install -n lostlakes lostlakes ./helm --set dashboard.gaMeasurementId=G-ABC123XYZ`

In our typical deployment, the dashboard app is installed or upgraded using helm in the `lostlakes` namespace,
with the following command, executed from the root of the water-timeseries-v2 repository:

```bash
helm upgrade --install -n lostlakes lostlakes ./helm
```

That assumes that the default values in `./helm/values.yaml` are set as you wish for deployment, including the tag
name of the image to be deployed. Values keys re defined below in [Helm Parameters](#helm-parameters).  With a 
typical release, the `helm/values.yaml` will be updated with the release tag for the current release (e.g., `image.tag` 
in values.yaml would be set to `v0.15.3`), and will be the image used by default for deployments. You can use 
typical helm approaches to set and use alternative values such as image tags, but the defaults represent typical usage.


## Main Classes

### Datasets

- **DWDataset**: Dynamic World land cover processor
- **JRCDataset**: JRC water classification processor

### Download

- **EarthEngineDownloader**: Download data from Google Earth Engine

### Breakpoints

- **SimpleBreakpoint**: Statistical breakpoint detection
- **BeastBreakpoint**: Advanced RBEAST-based detection
- **NRTBreakpoint**: Near‑Real‑Time breakpoint detection based on AutoARIMA

## Testing

The package includes comprehensive tests covering:

- Dataset normalization and masking
- Breakpoint detection methods (Simple and RBEAST)
- Batch processing functionality
- Integration tests with real and synthetic data

Run tests with: `pytest`

## Contributing

We welcome contributions! Please ensure you:

1. Add docstrings to new functions and classes (Google style)
2. Update documentation in the `docs/` folder
3. Run tests before submitting PRs

## License

[Add your license here]

## Author

Ingmar Nitze


## Helm Parameters

### Global

| Name           | Description                              | Value |
| -------------- | ---------------------------------------- | ----- |
| `replicaCount` | Number of dashboard pod replicas to run. | `1`   |

### Image

| Name               | Description                                                                                 | Value                                                    |
| ------------------ | ------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| `image.repository` | Container image repository path.                                                            | `ghcr.io/permafrostdiscoverygateway/water-timeseries-v2` |
| `image.tag`        | Container image tag to deploy.                                                              | `v0.15.3`                                                |
| `image.pullPolicy` | Image pull policy. Use 'Always' to force re-pulling on every pod start.                     | `IfNotPresent`                                           |
| `nameOverride`     | Override the chart name used in resource labels. Leave empty to use the chart name.         | `""`                                                     |
| `fullnameOverride` | Override the fully-qualified app name used in resource names. Leave empty to auto-generate. | `""`                                                     |

### Dashboard

| Name                     | Description                                                                             | Value                         |
| ------------------------ | --------------------------------------------------------------------------------------- | ----------------------------- |
| `dashboard.port`         | Port the dashboard container listens on.                                                | `8501`                        |
| `dashboard.offlineMode`  | Run the dashboard without outbound network access (disables live Earth Engine calls).   | `false`                       |
| `dashboard.eeProject`    | Google Earth Engine project ID used for authenticated GEE API calls.                    | `pdg-project-406720`          |
| `dashboard.eeSecretName` | Name of the Kubernetes secret containing the Earth Engine service account key.          | `lostlakes-ee-sa-secret`      |
| `dashboard.configFile`   | Path inside the container to the dashboard YAML config file (typically in a pvc mount). | `/data/dashboard-config.yaml` |
| `dashboard.pmtilesFile`  | Explicit path to a .pmtiles file. If empty, the path is read from configFile.           | `""`                          |

### PMTiles server

| Name                   | Description                                                         | Value |
| ---------------------- | ------------------------------------------------------------------- | ----- |
| `pmtiles.replicaCount` | Number of PMTiles server pod replicas to run.                       | `1`   |
| `pmtiles.resources`    | Resource requests and limits for the PMTiles server container.      | `{}`  |
| `pmtiles.nodeSelector` | Node label selector constraints for PMTiles server pod scheduling.  | `{}`  |
| `pmtiles.affinity`     | Affinity and anti-affinity rules for PMTiles server pod scheduling. | `{}`  |
| `pmtiles.tolerations`  | Tolerations for PMTiles server pod scheduling on tainted nodes.     | `[]`  |

### Persistence

| Name                           | Description                                                                          | Value               |
| ------------------------------ | ------------------------------------------------------------------------------------ | ------------------- |
| `persistence.enabled`          | Enable persistent volume claim mounting.                                             | `true`              |
| `persistence.existingClaim`    | Name of a pre-existing PVC to use. If set, no new PVC is created.                    | `lostlakes-vardata` |
| `persistence.mountPath`        | Path inside the container where the volume is mounted.                               | `/data`             |
| `persistence.accessModes`      | Access modes for the persistent volume.                                              | `[]`                |
| `persistence.size`             | Requested storage size when creating a new PVC.                                      | `50Mi`              |
| `persistence.storageClassName` | Storage class name for dynamic provisioning. Leave empty to use the cluster default. | `""`                |
| `persistence.annotations`      | Annotations to add to the PVC resource.                                              | `{}`                |

### Services

| Name       | Description                                                              | Value |
| ---------- | ------------------------------------------------------------------------ | ----- |
| `services` | List of service definitions. Each entry requires a name, type, and port. | `[]`  |

### Workload scheduling

| Name             | Description                                                    | Value |
| ---------------- | -------------------------------------------------------------- | ----- |
| `resources`      | Resource requests and limits for the dashboard container.      | `{}`  |
| `podAnnotations` | Annotations to add to dashboard pods.                          | `{}`  |
| `podLabels`      | Additional labels to add to dashboard pods.                    | `{}`  |
| `nodeSelector`   | Node label selector constraints for dashboard pod scheduling.  | `{}`  |
| `tolerations`    | Tolerations for dashboard pod scheduling on tainted nodes.     | `[]`  |
| `affinity`       | Affinity and anti-affinity rules for dashboard pod scheduling. | `{}`  |

### Ingress

| Name                                                 | Description                                                               | Value                    |
| ---------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------ |
| `ingress.enabled`                                    | Enable ingress to allow web traffic. Ingress settings ignored if 'false'  | `true`                   |
| `ingress.className`                                  | The class of the ingress controller to use.                               | `nginx`                  |
| `ingress.hosts`                                      | Full ingress host/path subtree (advanced mode).                           | `[]`                     |
| `ingress.tlsEnabled`                                 | Set to 'false', to disable rendering Ingress TLS (HTTP-only).             | `true`                   |
| `ingress.tlsSecretName`                              | Secret name used by inferred TLS when `ingress.tls` is empty.             | `ingress-nginx-tls-cert` |
| `ingress.annotations.cert-manager.io/cluster-issuer` | cert-manager cluster issuer to use for provisioning certificates          | `letsencrypt-prod`       |
| `ingress.tls`                                        | Full TLS subtree (advanced mode). Ignored unless ingress.enabled is true. | `[]`                     |

