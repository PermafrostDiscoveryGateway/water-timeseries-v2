# Hierarchical CLI for water-timeseries using cyclopts
"""Hierarchical CLI for water-timeseries.

Usage:
    water-timeseries breakpoint-analysis-historical data.zarr output.parquet
    water-timeseries breakpoint-analysis-historical data.zarr output.parquet -c 100 -j 20
    water-timeseries plot-timeseries data.zarr --lake-id b7uefy0bvcrc
"""

import re
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import cyclopts
import pandas as pd
import yaml
from loguru import logger

# Analysis modules (break_pipeline, plot_pipeline, precompute_nrt_monthly) are
# imported lazily inside their subcommands: they pull in Rbeast's C extension,
# which is unavailable on some platforms, and must not block e.g. `dashboard`.
from water_timeseries.scripts.merge_nrt_confidence import merge_nrt_confidence as merge_nrt_confidence_file
from water_timeseries.scripts.repartition_parquet import repartition_parquet as repartition_parquet_file
from water_timeseries.utils.cli import (
    flatten_mode,
    load_config,
    load_required_config,
    merge_config_with_args,
    mode_configs,
)
from water_timeseries.utils.pmtiles_build import (
    HISTORICAL_TILE_PROPERTIES,
    SHARED_GEOMETRY_POINT_PROPERTIES,
    SHARED_GEOMETRY_TILE_PROPERTIES,
    build_pmtiles_historical_drained,
    build_pmtiles_nrt_all_lakes,
    build_pmtiles_nrt_monthly,
    find_nrt_run_parquets,
    historical_drained_tiles_path,
    require_tiler,
)
from water_timeseries.utils.pmtiles_build import (
    build_pmtiles as build_pmtiles_archive,
)
from water_timeseries.utils.pmtiles_serve import PmtilesServer

# Create the main app
app = cyclopts.App(name="water-timeseries", help="Water timeseries analysis tools")


# Helper function to configure logging


def setup_logging(logfile: str | None = None, verbose: int = 0):
    """Configure logging with verbosity control.

    Args:
        logfile: Path to log file. If not provided, logs to console only.
        verbose: Verbosity level (0=INFO, 1=DEBUG)

    Verbosity flags:
        - No flag or -v: INFO level (default)
        - -v: DEBUG level
    """
    # Determine log level based on verbosity count
    if verbose >= 1:
        log_level = "DEBUG"
    else:
        log_level = "INFO"

    # Generate default logfile name from subcommand and timestamp
    if logfile is None:
        try:
            # sys.argv[0] is the script name, sys.argv[1] is the subcommand
            if len(sys.argv) >= 2:
                subcommand = sys.argv[1].replace("-", "_")
                timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
                logfile = f"{subcommand}_{timestamp}.log"
                print(f"Using default logfile: {logfile}")  # Use print to avoid circular logging
        except Exception:  # noqa: BLE001
            pass
        # If no logfile set, log to console only
        if logfile is None:
            return

    logger.add(logfile, rotation="10 MB", retention="1 week", level=log_level)
    print(f"Logging to file: {logfile} with level: {log_level}")  # Use print to avoid circular logging
    return logfile


# Subcommand: dashboard
@app.command(group="Visualization")
def dashboard(
    vector_file: str | None = None,
    dw_dataset_file: str | None = None,
    jrc_dataset_file: str | None = None,
    precomputed_nrt_dir: str | None = None,
    offline_mode: bool | None = None,
    ee_project: str | None = None,
    dw_start_year: int | None = None,
    dw_end_year: int | None = None,
    dw_start_month: int | None = None,
    dw_end_month: int | None = None,
    viz_configuration: str | None = None,
    pmtiles_file: str | None = None,
    pmtiles_url: str | None = None,
    nrt_pmtiles_dir: str | None = None,
    drained_pmtiles_file: str | None = None,
    port: int | None = None,
    logfile: str | None = None,
    verbose: int = 0,
    config_file: Path | None = None,
):
    """Launch the Streamlit dashboard.

    Args:
        vector_file: Path to vector dataset file (GeoParquet)
        dw_dataset_file: Path to Dynamic World dataset file (zarr)
        jrc_dataset_file: Path to JRC dataset file (zarr)
        precomputed_nrt_dir: Directory with pre-computed NRT parquet files.
            Auto-detected from ``precomputed/nrt/`` in the repo root when present.
        offline_mode: If set, disables Google Earth Engine download functionality.
            Use this when running without internet access or Earth Engine authentication.
        ee_project: Google Earth Engine project ID. Required for EE downloads.
        dw_start_year: Start year for Dynamic World dataset
        dw_end_year: End year for Dynamic World dataset
        dw_start_month: Start month for Dynamic World dataset
        dw_end_month: End month for Dynamic World dataset
viz_configuration: The visualization configuration name for the map viewer.
            Valid options:
            - "drainage_year": Data displayed by drainage year.
            - "nrt_drainage": Near-real-time drainage data.
        pmtiles_file: Path to a .pmtiles archive for fast vector-tile rendering.
        pmtiles_url: HTTP(S) URL to a hosted .pmtiles file (e.g. on S3).
        drained_pmtiles_file: Historical drained-lakes overlay tileset. Defaults to
            ``<pmtiles_file>_drained.pmtiles`` beside the base archive; name it here
            when the two do not sit together (as with a shared base archive).
        nrt_pmtiles_dir: Location of the per-month NRT drainage tilesets built by
            ``build-nrt-pmtiles`` (local directory, http(s):// or gs:// prefix).
            Auto-detected from an ``nrt_tiles`` directory next to the .pmtiles
            file when present.
        port: Port to run the dashboard on (default: 8501)
        logfile: Path to log file
        verbose: Verbosity level (-v for DEBUG)
        config_file: Path to a YAML or JSON configuration file containing default
            parameters. CLI arguments take priority over config file values.

    Example usage:
        water-timeseries dashboard
        water-timeseries dashboard --port 8502
        water-timeseries dashboard --vector-file data/lakes.parquet --dw-dataset-file data/lakes.zarr
        water-timeseries dashboard --vector-file tests/data/lake_polygons.parquet \\
            --dw-dataset-file downloads/data.zarr \\
            --jrc-dataset-file downloads/downloads/lakes_jrc_viz.zarr \\
            --precomputed-nrt-dir precomputed/nrt-demo
        water-timeseries dashboard --offline-mode
        water-timeseries dashboard --config-file configs/dashboard_config.yaml
    """
    # Load config file if provided"
    raw_config = load_required_config(config_file, logger)
    # A multi-mode config launches on its `default_mode`; the sidebar switcher
    # re-reads the same file for the others (see dashboard.modes).
    config_dict = flatten_mode(raw_config)

    # Debug: Log loaded config
    logger.debug(f"Loaded config from {config_file}: {config_dict}")
    logger.debug(f"CLI args: offline_mode={offline_mode}, port={port}")

    # Merge config with CLI args (CLI takes priority)
    # For boolean values, we need to handle the case where CLI doesn't pass the flag
    # In that case, we want to preserve the config file value
    config_dict = merge_config_with_args(
        config_dict,
        vector_file=vector_file,
        dw_dataset_file=dw_dataset_file,
        jrc_dataset_file=jrc_dataset_file,
        precomputed_nrt_dir=precomputed_nrt_dir,
        offline_mode=offline_mode,
        ee_project=ee_project,
        dw_start_year=dw_start_year,
        dw_end_year=dw_end_year,
        dw_start_month=dw_start_month,
        dw_end_month=dw_end_month,
        viz_configuration=viz_configuration,
        pmtiles_file=pmtiles_file,
        pmtiles_url=pmtiles_url,
        nrt_pmtiles_dir=nrt_pmtiles_dir,
        drained_pmtiles_file=drained_pmtiles_file,
        port=port,
        logfile=logfile,
        verbose=verbose,
        config_file=config_file,
    )

    if config_file and not any(config_dict.get(k) for k in ("vector_file", "pmtiles_file", "pmtiles_url")):
        logger.warning(
            f"{config_file} names no vector_file/pmtiles_file/pmtiles_url, so the dashboard will start on the "
            "test-data fixture. Did you mean configs/dashboard_panarctic.yaml?"
        )

    # Get values from merged config with defaults
    vector_file = config_dict.get("vector_file")
    dw_dataset_file = config_dict.get("dw_dataset_file")
    jrc_dataset_file = config_dict.get("jrc_dataset_file")
    precomputed_nrt_dir = config_dict.get("precomputed_nrt_dir")
    offline_mode = config_dict.get("offline_mode", False)
    ee_project = config_dict.get("ee_project")
    dw_start_year = config_dict.get("dw_start_year", 2017)
    dw_end_year = config_dict.get("dw_end_year", 2025)
    dw_start_month = config_dict.get("dw_start_month", 6)
    dw_end_month = config_dict.get("dw_end_month", 9)
    viz_configuration = config_dict.get("viz_configuration", "drainage_year")
    pmtiles_file = config_dict.get("pmtiles_file")
    pmtiles_url = config_dict.get("pmtiles_url")
    nrt_pmtiles_dir = config_dict.get("nrt_pmtiles_dir")
    drained_pmtiles_file = config_dict.get("drained_pmtiles_file")
    port = config_dict.get("port", 8501)
    logfile = config_dict.get("logfile")
    verbose = config_dict.get("verbose", 0)
    config_file = config_dict.get("config_file")

    # Setup logging
    logfile = setup_logging(logfile=logfile, verbose=verbose)

    # Build streamlit command with optional arguments
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).parent.parent / "dashboard" / "app.py"),
        "--server.port",
        str(port),
    ]

    # Add optional data file arguments (single "--" separates streamlit args from script args)
    script_args = []
    if vector_file:
        script_args.extend(["--vector-file", vector_file])
    if dw_dataset_file:
        script_args.extend(["--dw-dataset-file", dw_dataset_file])
    if jrc_dataset_file:
        script_args.extend(["--jrc-dataset-file", jrc_dataset_file])
    if precomputed_nrt_dir:
        script_args.extend(["--precomputed-nrt-dir", precomputed_nrt_dir])
    if offline_mode:
        script_args.append("--offline-mode")
    if ee_project:
        script_args.extend(["--ee-project", ee_project])
    if dw_start_year is not None:
        script_args.extend(["--dw-start-year", str(dw_start_year)])
    if dw_end_year is not None:
        script_args.extend(["--dw-end-year", str(dw_end_year)])
    if dw_start_month is not None:
        script_args.extend(["--dw-start-month", str(dw_start_month)])
    if dw_end_month is not None:
        script_args.extend(["--dw-end-month", str(dw_end_month)])
    if viz_configuration:
        script_args.extend(["--viz-configuration", viz_configuration])
    if pmtiles_file:
        script_args.extend(["--pmtiles-file", pmtiles_file])
    if pmtiles_url:
        script_args.extend(["--pmtiles-url", pmtiles_url])
    if config_file:
        script_args.extend(["--config-file", str(config_file)])
    if nrt_pmtiles_dir:
        script_args.extend(["--nrt-pmtiles-dir", str(nrt_pmtiles_dir)])
    if drained_pmtiles_file:
        script_args.extend(["--drained-pmtiles-file", str(drained_pmtiles_file)])
    if logfile:
        script_args.extend(["--logfile", logfile])
    if script_args:
        cmd.extend(["--"] + script_args)

    logger.info(f"Starting dashboard with command: {' '.join(cmd)}")
    logger.info(
        f"Dashboard config: port={port}, vector_file={vector_file}, "
        f"dw_dataset_file={dw_dataset_file}, jrc_dataset_file={jrc_dataset_file}, "
        f"precomputed_nrt_dir={precomputed_nrt_dir}, offline_mode={offline_mode}, "
        f"ee_project={ee_project}, viz_configuration={viz_configuration}, "
        f"dw_start_year={dw_start_year}, dw_end_year={dw_end_year}, "
        f"dw_start_month={dw_start_month}, dw_end_month={dw_end_month}, "
        f"logfile={logfile}"
    )
    subprocess.run(cmd, check=False)


@app.command(group="Visualization")
def build_pmtiles(
    vector_file: Path | None = None,
    output_file: Path | None = None,
    pmtiles_file: Path | None = None,
    prioritise_drained: bool = False,
    break_date: bool = False,
    keep_geojsonl: bool | None = None,
    logfile: str | None = None,
    verbose: int = 0,
    config_file: Path | None = None,
    mode: str | None = None,
):
    """Build the shared base archive: one .pmtiles of every lake polygon, for both viz modes.

    This is the grey lake layer under both Historical and Near Real-Time. The two
    modes cover the same lake table with the same geometry and neither styles from
    a baked property, so one archive serves both -- point each mode's
    ``pmtiles_file`` at the result. The per-year and per-month drainage data lives
    in the overlays, which build separately and far more cheaply
    (``build-drained-pmtiles`` and ``build-nrt-pmtiles``); rebuild this one only
    when the lake geometry itself changes. ~35 min for 4M lakes.

    ``--break-date`` bakes ``date_break`` and ``date_break_month`` into the
    polygons, so the historical hover can show the month and not just the year.
    Tylertoo only: the pandas GeoJSONL export would stringify 4M null break dates
    to "NaT" instead of dropping them.

    ``--prioritise-drained`` ranks the centroids by ``date_break_year`` before
    the per-level feature budget runs, so lakes that drained stay on screen when
    a zoomed-out tile has to drop features instead of being thinned at the same
    rate as the stable ones. Tylertoo only.

    Requires tippecanoe on PATH (``brew install tippecanoe``). Upload the resulting
    ``.pmtiles`` file to object storage (S3, GCS, etc.) and pass ``--pmtiles-url`` to
    the dashboard, or use ``--pmtiles-file`` for local development.

    The same dashboard config that hosts the dashboard can be reused here: its
    ``pmtiles_file`` key is accepted as the build output path, so ``--config-file``
    works for both building and serving tiles. A multi-mode config builds one mode
    at a time -- ``--mode`` picks which, defaulting to the config's ``default_mode``.

    Example:
        water-timeseries build-pmtiles lakes.parquet data/lake_geometry/lakes.pmtiles
        water-timeseries build-pmtiles --config-file configs/dashboard_panarctic.yaml
        water-timeseries dashboard --pmtiles-file data/lake_geometry/lakes.pmtiles --vector-file lakes.parquet
    """
    # Load config file if provided, selecting one mode from a multi-mode config
    config_dict = flatten_mode(load_required_config(config_file, logger), mode)

    # Merge config with CLI args
    config_dict = merge_config_with_args(
        config_dict,
        vector_file=str(vector_file) if vector_file else None,
        output_file=str(output_file) if output_file else None,
        pmtiles_file=str(pmtiles_file) if pmtiles_file else None,
        keep_geojsonl=keep_geojsonl,
        logfile=logfile,
        verbose=verbose,
    )

    vector_file_str = config_dict.get("vector_file")
    # `output_file` and `pmtiles_file` are aliases here: dashboard configs name the
    # tiles path `pmtiles_file`, so accept either to let the same config build tiles.
    output_file_str = config_dict.get("output_file") or config_dict.get("pmtiles_file")

    if not vector_file_str:
        logger.error("vector_file is required. Provide via CLI arguments or config file.")
        raise SystemExit(1)
    if not output_file_str:
        logger.error("output_file (or pmtiles_file) is required. Provide via CLI arguments or config file.")
        raise SystemExit(1)

    vector_file_path = Path(vector_file_str)
    output_file_path = Path(output_file_str)
    keep_geojsonl_val = config_dict.get("keep_geojsonl", False)
    logfile_val = config_dict.get("logfile")
    verbose_val = config_dict.get("verbose", 0)

    if logfile_val:
        logfile_val = setup_logging(logfile=logfile_val, verbose=verbose_val)

    require_tiler()

    print(f"Building PMTiles from {vector_file_path} -> {output_file_path}")
    build_pmtiles_archive(
        vector_file_path,
        output_file_path,
        property_columns=HISTORICAL_TILE_PROPERTIES if break_date else SHARED_GEOMETRY_TILE_PROPERTIES,
        point_property_columns=SHARED_GEOMETRY_POINT_PROPERTIES,
        keep_geojsonl=keep_geojsonl_val,
        class_from="date_break_year" if prioritise_drained else None,
    )
    print(f"Wrote PMTiles archive: {output_file_path}")


@app.command(group="Visualization")
def build_drained_pmtiles(
    vector_file: Path | None = None,
    pmtiles_file: Path | None = None,
    output_file: Path | None = None,
    keep_geojsonl: bool | None = None,
    logfile: str | None = None,
    verbose: int = 0,
    config_file: Path | None = None,
    mode: str = "drainage_year",
):
    """Build the historical drained-lakes overlay: every lake with a break date.

    The base archive holds all 4M lakes and tippecanoe samples them to fit its
    tile budget, so zooming out drops drained lakes along with the stable ones --
    the very lakes the map exists to show. There are only ~9,800 with a break
    date in the whole record, so they get their own tileset built with no size or
    feature limit and nothing dropped, drawn over the sampled grey base. Complete
    at every zoom, seconds to build, ~24 MB.

    The output must land beside the base archive as ``<base>_drained.pmtiles``,
    which is where the dashboard looks for it; that is the default when
    ``--pmtiles-file`` is given (or read from the config) and ``--output-file`` is
    not. Rebuild it whenever the historical breaks change -- a stale one is picked
    up silently and shows the previous run's drained lakes.

    Args:
        vector_file: Historical lake table with ``id_geohash``, geometry and
            ``date_break_year`` (the ``*_with_allgeoms_*`` parquet).
        pmtiles_file: The base archive the overlay belongs beside. Used only to
            derive the default output path.
        output_file: Write here instead of ``<pmtiles_file>_drained.pmtiles``.
        keep_geojsonl: Keep the intermediate GeoJSONL file next to the output.
        config_file: A dashboard config YAML; its ``vector_file``, ``pmtiles_file``
            and ``drained_pmtiles_file`` are read when the flags aren't set.
            ``--mode`` picks which mode to read them from (default
            ``drainage_year``). CLI flags always take priority.

    Example:
        water-timeseries build-drained-pmtiles --config-file configs/dashboard_panarctic.yaml
        water-timeseries build-drained-pmtiles \\
            --vector-file data/DW_historicalbp_simple_merged_breaks_with_allgeoms_v4.parquet \\
            --pmtiles-file data/lake_geometry/lakes.pmtiles
    """
    config_dict = flatten_mode(load_config(config_file, logger), mode) if config_file else {}
    # The config names the overlay `drained_pmtiles_file`; treat it as the output
    # path so a config-driven build writes exactly where the dashboard reads.
    if not config_dict.get("output_file") and config_dict.get("drained_pmtiles_file"):
        config_dict["output_file"] = config_dict["drained_pmtiles_file"]

    config_dict = merge_config_with_args(
        config_dict,
        vector_file=str(vector_file) if vector_file else None,
        pmtiles_file=str(pmtiles_file) if pmtiles_file else None,
        output_file=str(output_file) if output_file else None,
        keep_geojsonl=keep_geojsonl,
        logfile=logfile,
        verbose=verbose,
    )

    vector_file_str = config_dict.get("vector_file")
    output_file_str = config_dict.get("output_file")
    pmtiles_file_str = config_dict.get("pmtiles_file")

    if not vector_file_str:
        logger.error("vector_file is required. Provide via CLI arguments or config file.")
        raise SystemExit(1)
    if not output_file_str and not pmtiles_file_str:
        logger.error("Either output_file or pmtiles_file is required, to know where to write the overlay.")
        raise SystemExit(1)

    output_file_path = (
        Path(output_file_str) if output_file_str else historical_drained_tiles_path(Path(pmtiles_file_str))
    )

    logfile_val = config_dict.get("logfile")
    if logfile_val:
        setup_logging(logfile=logfile_val, verbose=config_dict.get("verbose", 0))

    require_tiler()

    print(f"Building drained-lakes overlay from {vector_file_str} -> {output_file_path}")
    build_pmtiles_historical_drained(
        Path(vector_file_str),
        output_file_path,
        keep_geojsonl=bool(config_dict.get("keep_geojsonl", False)),
    )
    print(f"Wrote drained-lakes overlay: {output_file_path}")


@app.command(group="Visualization")
def build_nrt_pmtiles(
    breaks_file: Path | None = None,
    geometry_file: Path | None = None,
    output_dir: Path | None = None,
    output_file: Path | None = None,
    nrt_run_dir: Path | None = None,
    run_file: Path | None = None,
    months: str | None = None,
    all_lakes: bool = False,
    keep_geojsonl: bool | None = None,
    poly_max_zoom: int | None = None,
    config_file: Path | None = None,
    logfile: str | None = None,
    verbose: int = 0,
):
    """Build one PMTiles archive of a month's NRT results per analysis month.

    Each archive holds that month's data and nothing else, so the dashboard
    switches months with a source-URL swap instead of shipping per-lake values
    into the browser on every rerun. Two layers:

    * ``drained`` -- the lakes that drained that month, with the drainage signal.
    * ``scored`` -- every lake the month's full NRT run predicted for, with that
      prediction (observed vs predicted area, confidence interval, residual,
      confidence). This is what a non-drained lake hovers. Built for the months
      ``--nrt-run-dir`` has a run parquet for; only a full run scores every
      lake, so other months get the drained layers alone.

    Re-run this after each new NRT month lands (``aggregate-nrt``), then point
    the dashboard at the output with ``--nrt-pmtiles-dir``.

    Pass ``--all-lakes`` for a **complete** month instead: every lake in the
    month's full run parquet becomes a feature, the ones the run scored carrying
    their month columns and the rest geometry-only, so nothing has to fall back
    to the base archive for month values. That path needs no breaks table and no
    geometry file -- either a directory of runs to discover (``--nrt-run-dir``,
    one archive per month) or a single file named directly (``--run-file``), with
    ``--output-dir`` (one archive per month, named for the dashboard) or
    ``--output-file`` (exactly that path, single month only). Layers stay
    ``drained`` / ``drained_points``, so the style is unchanged. Budget a few GB
    per month: the archive covers the whole lake table, not just the drained
    lakes.

    Example -- one month, explicit input and output:

        water-timeseries build-nrt-pmtiles --all-lakes \
            --run-file data/DW_NRT/NRT_5x2_2026-08_2026-08-26/NRT_5x2_2026-08_2026-08-26_allGeoms_v2.parquet \
            --output-file data/nrt_tiles_complete/nrt_2026-08_drainage.pmtiles

    Args:
        breaks_file: Aggregated NRT breaks table (``nrt_monthly_drain_breaks.parquet``).
        geometry_file: Lake table with ``id_geohash`` + geometry (the ``*_with_allgeoms_*``
            parquet). Scanned once for all months.
        output_dir: Directory to write ``nrt_<month>_drainage.pmtiles`` into.
        nrt_run_dir: Root holding the full NRT runs
            (``DW_NRT_<month>_run<date>/DW_NRT_<month>_run<date>_allGeoms_v*_repartitioned.parquet``,
            i.e. ``data/DW_NRT``). Each month found there gets the ``scored``
            layer. Omit it to build the drained layers only, as before.
        months: Comma-separated ``YYYY-MM`` list. Defaults to every month in the breaks table.
        keep_geojsonl: Keep the intermediate GeoJSONL files next to the output.
        poly_max_zoom: Highest zoom to bake polygon geometry at (default 14). The
            top zooms dominate archive size -- for 2026-07, z13+z14 were 43% of
            the file -- so ``--poly-max-zoom 12`` roughly halves the polygon
            layer while only quantizing coordinates above z12 (MapLibre
            overzooms the z12 tiles, which already carry full-detail geometry).
        config_file: A dashboard config YAML (e.g. the one deployed as
            ``dashboard-config.yaml``) or a config using these flags' own names.
            Its ``precomputed_nrt_dir`` (+ ``nrt_monthly_drain_breaks.parquet``),
            ``vector_file``, ``nrt_pmtiles_dir`` and ``nrt_run_dir`` are read as
            breaks_file, geometry_file, output_dir and nrt_run_dir respectively
            when those keys aren't set directly. CLI flags always take priority
            over the config file.

    Example:
        water-timeseries build-nrt-pmtiles \\
            --breaks-file precomputed/nrt/nrt_monthly_drain_breaks.parquet \\
            --geometry-file data/lakes_with_allgeoms.parquet \\
            --output-dir data/nrt_tiles --nrt-run-dir data/DW_NRT
        water-timeseries build-nrt-pmtiles --config-file configs/dashboard_panarctic.yaml --months 2026-08
        water-timeseries dashboard --pmtiles-file data/lakes.pmtiles \\
            --nrt-pmtiles-dir data/nrt_tiles --viz-configuration nrt_drainage
    """
    setup_logging(logfile=logfile, verbose=verbose)

    # A multi-mode dashboard config keeps these keys under its `nrt_drainage`
    # mode, so flatten that mode out before reading them.
    config_dict = flatten_mode(load_config(config_file, logger), "nrt_drainage") if config_file else {}
    if not config_dict.get("breaks_file") and config_dict.get("precomputed_nrt_dir"):
        config_dict["breaks_file"] = str(Path(config_dict["precomputed_nrt_dir"]) / "nrt_monthly_drain_breaks.parquet")
    if not config_dict.get("geometry_file") and config_dict.get("vector_file"):
        config_dict["geometry_file"] = config_dict["vector_file"]
    if not config_dict.get("output_dir") and config_dict.get("nrt_pmtiles_dir"):
        config_dict["output_dir"] = config_dict["nrt_pmtiles_dir"]

    config_dict = merge_config_with_args(
        config_dict,
        breaks_file=str(breaks_file) if breaks_file else None,
        geometry_file=str(geometry_file) if geometry_file else None,
        output_dir=str(output_dir) if output_dir else None,
        output_file=str(output_file) if output_file else None,
        nrt_run_dir=str(nrt_run_dir) if nrt_run_dir else None,
        run_file=str(run_file) if run_file else None,
        months=months,
        all_lakes=all_lakes or None,
        keep_geojsonl=keep_geojsonl,
        poly_max_zoom=poly_max_zoom,
    )

    breaks_file = Path(config_dict["breaks_file"]) if config_dict.get("breaks_file") else None
    geometry_file = Path(config_dict["geometry_file"]) if config_dict.get("geometry_file") else None
    output_dir = Path(config_dict["output_dir"]) if config_dict.get("output_dir") else None
    output_file = Path(config_dict["output_file"]) if config_dict.get("output_file") else None
    nrt_run_dir = Path(config_dict["nrt_run_dir"]) if config_dict.get("nrt_run_dir") else None
    run_file = Path(config_dict["run_file"]) if config_dict.get("run_file") else None
    months = config_dict.get("months")
    if isinstance(months, list):
        months = ",".join(months)
    keep_geojsonl = bool(config_dict.get("keep_geojsonl", False))
    poly_max_zoom = int(config_dict.get("poly_max_zoom", 14))
    all_lakes = bool(config_dict.get("all_lakes", False))

    if all_lakes:
        # A complete month comes from the run parquet alone: no breaks table and
        # no separate geometry source to join. Input is either one named file or
        # a directory to discover; output is either one named archive or a dir.
        if not (run_file or nrt_run_dir) or not (output_file or output_dir):
            logger.error(
                "--all-lakes needs an input (--run-file or --nrt-run-dir) and an "
                "output (--output-file or --output-dir)."
            )
            raise SystemExit(1)
        if output_file and run_file is None and not months:
            logger.error(
                "--output-file with --nrt-run-dir needs --months: one file cannot hold every discovered month."
            )
            raise SystemExit(1)
    elif not breaks_file or not geometry_file or not output_dir:
        logger.error(
            "breaks_file, geometry_file and output_dir are all required "
            "(via CLI flags, or a --config-file with precomputed_nrt_dir/vector_file/nrt_pmtiles_dir)."
        )
        raise SystemExit(1)
    require_tiler()

    month_list = [m.strip() for m in months.split(",") if m.strip()] if months else None

    if all_lakes:
        if run_file:
            if not run_file.exists():
                logger.error(f"Run parquet not found: {run_file}")
                raise SystemExit(1)
            month = month_list[0] if month_list else None
            if month is None:
                found = re.search(r"(\d{4}-\d{2})", run_file.name)
                month = found.group(1) if found else None
            if month is None and output_file is None:
                logger.error(
                    "Cannot tell the month of --run-file (no YYYY-MM in the name); "
                    "pass --months or --output-file."
                )
                raise SystemExit(1)
            run_parquets = {month or "run": run_file}
        else:
            run_parquets = find_nrt_run_parquets(nrt_run_dir, months=month_list)
            if not run_parquets:
                logger.error(f"No full NRT run parquets found under {nrt_run_dir} for months={month_list}.")
                raise SystemExit(1)
        logger.info(f"Complete month from full runs: {', '.join(sorted(run_parquets))}")
        outputs = build_pmtiles_nrt_all_lakes(
            run_parquets,
            output_dir if output_dir is not None else output_file.parent,
            months=month_list,
            keep_geojsonl=keep_geojsonl,
            poly_max_zoom=poly_max_zoom,
            output_path=output_file,
        )
        for month, path in sorted(outputs.items()):
            print(f"Wrote complete tileset for {month}: {path}")
        return

    # Months with no full run keep the drained layers alone, so say which got
    # the scored layer rather than leaving it to the build log.
    run_parquets = find_nrt_run_parquets(nrt_run_dir, months=month_list) if nrt_run_dir else {}
    if nrt_run_dir and not run_parquets:
        logger.warning(
            f"No full NRT run parquets found under {nrt_run_dir}; building the drained layers only (no 'scored' layer)."
        )
    elif run_parquets:
        logger.info(f"Scored layer from full runs: {', '.join(sorted(run_parquets))}")

    outputs = build_pmtiles_nrt_monthly(
        breaks_file,
        geometry_file,
        output_dir,
        months=month_list,
        keep_geojsonl=keep_geojsonl,
        poly_max_zoom=poly_max_zoom,
        run_parquet_by_month=run_parquets,
    )
    print(f"Wrote {len(outputs)} monthly drainage tilesets to {output_dir}")


@app.command(group="Analysis")
def merge_nrt_confidence(
    month: str,
    gcs_glob: str,
    breaks_file: Path | None = None,
    gcs_prefix: str | None = None,
    drain_threshold: float | None = None,
    config_file: Path | None = None,
    logfile: str | None = None,
    verbose: int = 0,
):
    """Extract a month's real drainage_confidence from a full GCS NRT run and merge it in.

    A full NRT pipeline run on GCS already bakes a real per-lake
    ``drainage_confidence`` column, but nothing downstream reads that file
    directly -- ``build-nrt-pmtiles`` and the dashboard's runtime fallback
    both only read ``nrt_monthly_drain_breaks.parquet``. This extracts the
    month's drained-lake rows (filtered on ``water_residual`` like
    ``precompute-nrt-monthly`` does) and merges them into that breaks table,
    backing up the previous file to ``<breaks_file>.bak`` first. Cheaper than
    computing confidence from scratch with the ~30h/month ARIMA batch
    (``breakpoint-analysis-nrt``).

    Re-run ``build-nrt-pmtiles`` afterwards to bake the merged confidence into
    that month's overlay tileset.

    Args:
        month: Analysis month as ``YYYY-MM``, e.g. ``2026-06``.
        gcs_glob: Filename glob for the GCS run, e.g.
            ``DW_NRT_2026-06_run2025-06-25_allGeoms_v*.parquet``.
        breaks_file: Path to ``nrt_monthly_drain_breaks.parquet``. Read from
            ``precomputed_nrt_dir`` in ``--config-file`` when not given.
        gcs_prefix: GCS bucket/path prefix the glob is resolved against.
            Defaults to ``pdg-storage-default/workflows_optimization/dashboard_nrt``.
        drain_threshold: ``water_residual`` cutoff for a drained lake
            (default ``-0.25``, must match ``precompute-nrt-monthly``).
        config_file: A dashboard config YAML; its ``precomputed_nrt_dir`` is
            read as breaks_file when ``--breaks-file`` isn't set directly.
            Top-level keys only -- a multi-mode config (``configs/dashboard_panarctic.yaml``)
            keeps ``precomputed_nrt_dir`` under ``modes.nrt_drainage``, where this
            does not look, so pass ``--breaks-file`` for those.

    Example:
        water-timeseries merge-nrt-confidence 2026-06 \\
            "DW_NRT_2026-06_run2025-06-25_allGeoms_v*.parquet" \\
            --breaks-file data/precomputed_nrt/nrt_monthly_drain_breaks.parquet
    """
    logfile = setup_logging(logfile=logfile, verbose=verbose)

    config_dict = load_config(config_file, logger) if config_file else {}
    if not config_dict.get("breaks_file") and config_dict.get("precomputed_nrt_dir"):
        config_dict["breaks_file"] = str(Path(config_dict["precomputed_nrt_dir"]) / "nrt_monthly_drain_breaks.parquet")

    config_dict = merge_config_with_args(
        config_dict,
        breaks_file=str(breaks_file) if breaks_file else None,
        gcs_prefix=gcs_prefix,
        drain_threshold=drain_threshold,
    )

    breaks_file = Path(config_dict["breaks_file"]) if config_dict.get("breaks_file") else None
    if not breaks_file:
        logger.error("breaks_file is required (via --breaks-file, or a --config-file with precomputed_nrt_dir).")
        raise SystemExit(1)

    gcs_prefix = config_dict.get("gcs_prefix") or "pdg-storage-default/workflows_optimization/dashboard_nrt"
    drain_threshold = float(config_dict.get("drain_threshold", None))

    merge_nrt_confidence_file(
        breaks_file,
        month,
        gcs_glob,
        gcs_prefix=gcs_prefix,
        drain_threshold=drain_threshold,
    )
    print(f"Merged {month} confidence into {breaks_file}")


@app.command(group="Visualization")
def serve_tiles(
    path: Path,
    host: str = "localhost",
    port: int = 8080,
    logfile: str | None = None,
    verbose: int = 0,
):
    """Serve PMTiles over HTTP with Range request support.

    PATH may be a .pmtiles file, a directory of files, or a dashboard config
    YAML. For a multi-mode config every mode's ``pmtiles_file`` is served, since
    switching modes in the browser fetches the other mode's tiles from this same
    server; a flat config contributes its single ``pmtiles_file``.

    Example:
        water-timeseries serve-tiles tiles/lakes.pmtiles --port 8080
        water-timeseries serve-tiles configs/dashboard_panarctic.yaml --port 8080
    """
    if logfile:
        logfile = setup_logging(logfile=logfile, verbose=verbose)
    resolved = Path(path).resolve()

    extra_archives: list[Path] = []
    if resolved.suffix in (".yaml", ".yml", ".json"):
        cfg = load_config(resolved, logger)
        modes = mode_configs(cfg)
        fields = [flatten_mode(cfg, key).get("pmtiles_file") for key in modes] if modes else [cfg.get("pmtiles_file")]
        archives = [Path(field).resolve() for field in fields if field]
        if not archives:
            raise ValueError(f"No pmtiles_file key found in {resolved}")
        serve_path, extra_archives = archives[0], archives[1:]
    else:
        serve_path = resolved

    with PmtilesServer(serve_path, host=host, port=port) as server:
        for archive in extra_archives:
            server.register_pmtiles(archive)
        logger.info(f"Serving {1 + len(extra_archives)} archive(s) at {server.base_url} (Ctrl+C to stop)")
        try:
            import time

            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            logger.info("Stopped tile server")


# Subcommand: breakpoint analysis
@app.command(group="Analysis")
def breakpoint_analysis_historical(
    water_dataset_file: Path | None = None,
    output_file: Path | None = None,
    config_file: Path | None = None,
    vector_dataset_file: Path | None = None,
    id_field: str | None = None,
    chunksize: int | None = None,
    parallel_backend: str | None = None,
    break_method: str | None = None,
    n_jobs: int | None = None,
    min_chunksize: int | None = None,
    bbox_west: float | None = None,
    bbox_south: float | None = None,
    bbox_east: float | None = None,
    bbox_north: float | None = None,
    output_geometry: bool = True,
    output_geometry_all: bool = True,
    logfile: str | None = None,
    verbose: int = 0,
):
    """Run historical breakpoint analysis on water dataset.

    This command performs breakpoint detection on lake water area time series
    data to identify significant changes in water availability. It supports
    multiple detection methods (simple statistical and Bayesian RBEAST) and
    can process datasets in parallel using Ray or Joblib.

    The analysis identifies points where water area undergoes significant
    changes, which can indicate events like drought, water diversion, or
    land use changes affecting the lake.

    Parameters
    ----------
    water_dataset_file : Path, optional
        Path to water dataset file in zarr or parquet format. Can be
        specified via CLI argument or config file.
    output_file : Path, optional
        Path to output parquet file where results will be saved.
        A YAML config file with the same name will also be created
        with the parameters used.
    config_file : Path, optional
        Path to a YAML or JSON configuration file containing default
        parameters. CLI arguments take priority over config file values.
    vector_dataset_file : Path, optional
        Path to vector dataset file (e.g., GeoParquet) containing
        lake boundary geometries for spatial analysis.
    id_field : str, optional
        Name of the identifier coordinate/column shared by the water dataset and
        the vector file. Defaults to the name recorded in the dataset's
        ``id_field`` attribute, else ``"id_geohash"``. Output artefacts keep an
        ``id_geohash`` column beside the source name.
    chunksize : int, optional
        Number of lake IDs to process per chunk. Controls memory
        usage during parallel processing. Default is 100.
    parallel_backend : str, optional
        Parallelization backend to use. Options: "joblib" or "ray".
        Default is "ray" for better performance with large datasets.
    break_method : str, optional
        Breakpoint detection method. Options: "simple" (rolling window
        statistical detector) or "beast" (Bayesian RBEAST-based detector).
        Default is "beast".
    n_jobs : int, optional
        Number of parallel jobs. Use >1 for parallel processing.
        Default is 1 (sequential).
    min_chunksize : int, optional
        Minimum chunk size for parallel processing. Default is 10.
    bbox_west : float, optional
        Western boundary of bounding box for spatial filtering
        (minimum longitude).
    bbox_south : float, optional
        Southern boundary of bounding box for spatial filtering
        (minimum latitude).
    bbox_east : float, optional
        Eastern boundary of bounding box for spatial filtering
        (maximum longitude).
    bbox_north : float, optional
        Northern boundary of bounding box for spatial filtering
        (maximum latitude).
    output_geometry : bool, optional
        Whether to include geometry data in the output. Default is True.
    output_geometry_all : bool, optional
        Whether to include geometry for all lakes (not just those with
        breakpoints). Default is True.
    logfile : str, optional
        Path to log file. If not provided, a default logfile is created
        with the format `{subcommand}_{timestamp}.log`.
    verbose : int, optional
        Verbosity level. 0 = INFO (default), 1 or more = DEBUG.

    Returns
    -------
    None
        Results are written directly to the output parquet file.
        A companion YAML file with the same name (but .yaml extension)
        is also created containing the parameters used for the run.

    Raises
    ------
    SystemExit
        If required arguments (water_dataset_file and output_file) are
        not provided via CLI or config file.

    Notes
    -----
    The SimpleBreakpoint method uses a rolling window statistical approach
    comparing current values against rolling mean/median/max to detect drops
    in water area.

    The BeastBreakpoint method uses the RBEAST library for Bayesian
    change-point detection, which can identify more nuanced changes in
    time series properties.

    Example usage
    ------------
    Basic usage with required arguments::

        water-timeseries breakpoint-analysis-historical tests/data/lakes_dw_test.zarr output.parquet

    With custom chunk size and parallel jobs::

        water-timeseries breakpoint-analysis-historical tests/data/lakes_dw_test.zarr output.parquet -c 100 -j 20

    Using a configuration file::

        water-timeseries breakpoint-analysis-historical --config-file configs/config.yaml

    Spatial filtering with bounding box::

        water-timeseries breakpoint-analysis-historical data.zarr output.parquet \\
            --bbox-west 100 --bbox-south 20 --bbox-east 110 --bbox-north 30
    """
    # Load config file if provided
    config_dict = load_config(config_file, logger) if config_file else {}

    # Merge config with CLI args (CLI takes priority)
    config_dict = merge_config_with_args(
        config_dict,
        water_dataset_file=str(water_dataset_file) if water_dataset_file else None,
        output_file=str(output_file) if output_file else None,
        vector_dataset_file=str(vector_dataset_file) if vector_dataset_file else None,
        chunksize=chunksize,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
        break_method=break_method,
        min_chunksize=min_chunksize,
        bbox_west=bbox_west,
        bbox_south=bbox_south,
        bbox_east=bbox_east,
        bbox_north=bbox_north,
        output_geometry=output_geometry,
        output_geometry_all=output_geometry_all,
        logfile=logfile,
        verbose=verbose,
    )

    # Get values from merged config
    water_dataset_file = config_dict.get("water_dataset_file")
    output_file = config_dict.get("output_file")
    if not output_file:
        output_file = "downloads/nrt/historical_drain_breaks.parquet"
    logfile_val = config_dict.get("logfile")
    verbose_val = config_dict.get("verbose", 0)

    # Validate required arguments
    if not water_dataset_file:
        logger.error("water_dataset_file is required. Provide via CLI arguments or config file.")
        raise SystemExit(1)

    # Setup logging AFTER config is loaded
    logfile = setup_logging(logfile=logfile_val, verbose=verbose_val)

    # Run the pipeline
    from water_timeseries.scripts.break_pipeline import BreakpointPipeline

    pipeline = BreakpointPipeline(
        water_dataset_file=water_dataset_file,
        output_file=output_file,
        vector_dataset_file=config_dict.get("vector_dataset_file"),
        chunksize=config_dict.get("chunksize") or 100,
        parallel_backend=config_dict.get("parallel_backend") or "ray",
        break_method=config_dict.get("break_method") or "beast",
        n_jobs=config_dict.get("n_jobs") or 1,
        min_chunksize=config_dict.get("min_chunksize") or 10,
        bbox_west=config_dict.get("bbox_west"),
        bbox_south=config_dict.get("bbox_south"),
        bbox_east=config_dict.get("bbox_east"),
        bbox_north=config_dict.get("bbox_north"),
        output_geometry=config_dict.get("output_geometry", True),
        output_geometry_all=config_dict.get("output_geometry_all", False),
        id_field=config_dict.get("id_field"),
        logger=logger,
    )
    pipeline.run_breaks()
    pipeline.save_to_parquet()

    # Save the used parameters to a config file next to the output file
    output_path = Path(output_file)
    config_output_path = output_path.with_suffix(".yaml")
    used_config = {
        "water_dataset_file": water_dataset_file,
        "output_file": output_file,
        "vector_dataset_file": config_dict.get("vector_dataset_file"),
        "id_field": pipeline.id_field,
        "chunksize": config_dict.get("chunksize"),
        "parallel_backend": config_dict.get("parallel_backend"),
        "break_method": config_dict.get("break_method"),
        "n_jobs": pipeline.n_jobs,  # Use actual n_jobs (may have been reduced)
        "min_chunksize": config_dict.get("min_chunksize"),
        "bbox_west": config_dict.get("bbox_west"),
        "bbox_south": config_dict.get("bbox_south"),
        "bbox_east": config_dict.get("bbox_east"),
        "bbox_north": config_dict.get("bbox_north"),
        "output_geometry": config_dict.get("output_geometry"),
        "output_geometry_all": config_dict.get("output_geometry_all"),
    }
    with open(config_output_path, "w") as f:
        yaml.dump(used_config, f, default_flow_style=False)
    logger.info(f"Saved used parameters to {config_output_path}")


# Subcommand: plot timeseries
@app.command(group="Plotting")
def plot_timeseries(
    water_dataset_file: Path | None = None,
    lake_id: str | None = None,
    output_figure: Path | None = None,
    break_method: str | None = None,
    config_file: Path | None = None,
    show: bool = True,
    logfile: str | None = None,
    verbose: int = 0,
):
    """Plot time series for a specific lake.

    Args:
        water_dataset_file: Path to water dataset file (zarr or netCDF)
        lake_id: Geohash ID of the lake to plot
        output_figure: Path to save the output figure
        break_method: Break method to overlay (optional)
        config_file: Path to config YAML/JSON file
        logfile: Path to log file
        verbose: Verbosity level (-v for DEBUG)

    Example usage:
        water-timeseries plot-timeseries data.zarr --lake-id b7uefy0bvcrc
        water-timeseries plot-timeseries data.zarr --lake-id b7uefy0bvcrc --output-figure plot.png
        water-timeseries plot-timeseries --config-file configs/plot_config.yaml
    """
    # Load config file if provided
    config_dict = load_config(config_file, logger) if config_file else {}

    # Merge config with CLI args (CLI takes priority)
    # Note: show is handled separately since it's a bool
    config_dict = merge_config_with_args(
        config_dict,
        water_dataset_file=str(water_dataset_file) if water_dataset_file else None,
        lake_id=lake_id,
        output_figure=str(output_figure) if output_figure else None,
        break_method=break_method,
        logfile=logfile,
        verbose=verbose,
    )

    # Get values from merged config
    water_dataset_file = config_dict.get("water_dataset_file")
    lake_id = config_dict.get("lake_id")
    output_figure = config_dict.get("output_figure")
    break_method = config_dict.get("break_method")
    logfile_val = config_dict.get("logfile")
    verbose_val = config_dict.get("verbose", 0)

    # Validate required arguments
    if not water_dataset_file or not lake_id:
        logger.error("water_dataset_file and lake_id are required. Provide via CLI arguments or config file.")
        raise SystemExit(1)

    # Setup logging AFTER config is loaded
    logfile = setup_logging(logfile=logfile_val, verbose=verbose_val)

    # Log key parameters
    logger.info(
        f"Plotting lake timeseries with parameters: "
        f"water_dataset_file={water_dataset_file}, "
        f"lake_id={lake_id}, "
        f"output_figure={output_figure}, "
        f"break_method={break_method}, "
        f"show={show}"
    )

    from water_timeseries.scripts.plot_pipeline import plot_lake_timeseries

    plot_lake_timeseries(
        water_dataset_file=water_dataset_file,
        lake_id=lake_id,
        output_figure=output_figure,
        break_method=break_method,
        show=show,
    )


def resolve_lake_subset(
    vector_file: Path | None,
    bbox_west: float | None = None,
    bbox_south: float | None = None,
    bbox_east: float | None = None,
    bbox_north: float | None = None,
) -> list[str] | None:
    """Resolve the subset of lakes to process for ``breakpoint-analysis-nrt``.

    Behaviour:

    * no bbox boundary and no vector file → ``None`` (all lakes in the dataset).
    * vector file, no bbox boundary → all ``id_geohash`` values in the file.
    * vector file and at least one bbox boundary → only lakes whose centroid
      falls inside the box, using
      :func:`water_timeseries.utils.spatial.filter_gdf_by_bbox` (the same
      helper the historical command uses, so the two remain consistent).
    * bbox boundary given but no vector file → ``SystemExit(1)`` with an error
      message. Fail fast rather than silently processing the full extent — a
      full NRT month is a ~30 h ARIMA batch, so the cost of a silently
      skipped filter is the entire point of adding this flag.
    """
    has_bbox = any(v is not None for v in (bbox_west, bbox_south, bbox_east, bbox_north))

    if has_bbox and vector_file is None:
        logger.error(
            "--bbox-* requires --vector-file: the box is applied to that file's lake geometries "
            "(centroid must fall inside the box)."
        )
        raise SystemExit(1)

    if vector_file is None:
        return None

    import geopandas as gpd

    from water_timeseries.utils.spatial import filter_gdf_by_bbox

    gdf = gpd.read_parquet(vector_file)
    if "id_geohash" not in gdf.columns:
        logger.error(f"vector_file {vector_file} does not contain an 'id_geohash' column")
        raise SystemExit(1)

    if has_bbox:
        logger.info(f"Applying bbox filter: west={bbox_west}, south={bbox_south}, east={bbox_east}, north={bbox_north}")
        gdf = filter_gdf_by_bbox(
            gdf,
            bbox_west=bbox_west,
            bbox_south=bbox_south,
            bbox_east=bbox_east,
            bbox_north=bbox_north,
            id_column="id_geohash",
        )

    lake_ids = gdf["id_geohash"].dropna().unique().tolist()
    logger.info(f"Loaded {len(lake_ids)} lake IDs from vector file: {vector_file}")
    return lake_ids


# Subcommand: NRT monthly pre-computation
@app.command(group="Analysis")
def breakpoint_analysis_nrt(
    dataset_file: Path,
    analysis_date: str | None = None,
    analysis_date_start: str | None = None,
    analysis_date_end: str | None = None,
    output_file: Path | None = None,
    output_dir: Path | None = None,
    no_resume: bool = False,
    drain_threshold: float | None = None,
    data_aggregation_period: str = "all",
    lake_chunk_size: int = 5000,
    n_jobs: int = 4,
    vector_file: Path | None = None,
    bbox_west: float | None = None,
    bbox_south: float | None = None,
    bbox_east: float | None = None,
    bbox_north: float | None = None,
    aggregate: bool = True,
    logfile: str | None = None,
    verbose: int = 0,
):
    """Pre-compute near real-time drained-lake results for one month or a date range.

    **Single-month mode** (``--analysis-date``): runs for exactly one month
    and writes results to ``--output-file``.

    **Range mode** (``--analysis-date-start`` + ``--analysis-date-end``): runs
    for every month in the inclusive range and writes one parquet file per
    month to ``--output-dir``, auto-named
    ``nrt_<YYYY-MM>_drain_breaks.parquet``.  Already-present files are skipped
    unless ``--no-resume`` is set.

    Both modes produce per-lake NRT break results (drained lakes only) with an
    ``analysis_month`` column, ready for the dashboard map overlay.

    Parameters
    ----------
    dataset_file:
        Path to the DW dataset file (``.ncin`` / ``.nc`` NetCDF or ``.zarr``).
    analysis_date:
        Single month to analyse, as ``YYYY-MM`` (e.g. ``2024-01``).
        Mutually exclusive with ``--analysis-date-start`` /
        ``--analysis-date-end``.
    analysis_date_start:
        First month of an inclusive range, as ``YYYY-MM``.
        Must be used together with ``--analysis-date-end``.
    analysis_date_end:
        Last month of an inclusive range, as ``YYYY-MM``.
        Must be used together with ``--analysis-date-start``.
    output_file:
        Destination parquet file (single-month mode only).  Defaults to
        ``nrt_<analysis_date>_drain_breaks.parquet`` next to *dataset_file*.
    output_dir:
        Destination directory for range mode.  One file per month is written
        as ``nrt_<YYYY-MM>_drain_breaks.parquet``.  Defaults to the parent
        directory of *dataset_file*.
    no_resume:
        Range mode only.  When set, re-process months even if their output
        file already exists in ``--output-dir``.
    drain_threshold:
        ``water_residual`` threshold below which a lake is classified as
        drained (default ``-0.25``, must match ``merge-nrt-confidence``).
    data_aggregation_period:
        Passed to ``NRTBreakpoint.calculate_break`` (default ``"all"``).
    lake_chunk_size:
        Lakes processed per chunk. Smaller = less RAM. Default 5000.
    n_jobs:
        Parallel ARIMA workers per chunk. Reduce if RAM is tight. Default 4.
    vector_file:
        Optional GeoParquet vector file.  When provided, only the
        ``id_geohash`` values present in that file are processed.
        Required when any ``--bbox-*`` is given.
    bbox_west:
        Western boundary of the bounding box for spatial filtering
        (minimum longitude).  Applied via the vector file's geometries:
        only lakes whose centroid falls inside the box are processed.
        At least one bbox parameter must be set; partial boxes are allowed.
    bbox_south:
        Southern boundary of the bounding box (minimum latitude).
    bbox_east:
        Eastern boundary of the bounding box (maximum longitude).
    bbox_north:
        Northern boundary of the bounding box (maximum latitude).
    aggregate:
        Automatically aggregate the monthly Parquet files in the output
        directory into consolidated files for the dashboard (default True).
    logfile:
        Path to log file. Auto-generated if not provided.
    verbose:
        Verbosity level (0 = INFO, 1 = DEBUG).

    Example usage
    -------------
    .. code-block:: bash

        # Single month
        water-timeseries breakpoint-analysis-nrt downloads/lakes_dw_V2d.nc \\
            --analysis-date 2024-01 \\
            --output-file precomputed/nrt/nrt_2024-01_drain_breaks.parquet

        # Date range (one file per month written to --output-dir)
        water-timeseries breakpoint-analysis-nrt downloads/lakes_dw_V2d.nc \\
            --analysis-date-start 2024-01 \\
            --analysis-date-end 2024-06 \\
            --output-dir precomputed/nrt

        # Resume a previously interrupted range run
        water-timeseries breakpoint-analysis-nrt downloads/lakes_dw_V2d.nc \\
            --analysis-date-start 2024-01 \\
            --analysis-date-end 2024-12 \\
            --output-dir precomputed/nrt

        # Force re-process all months in range
        water-timeseries breakpoint-analysis-nrt downloads/lakes_dw_V2d.nc \\
            --analysis-date-start 2024-01 \\
            --analysis-date-end 2024-12 \\
            --output-dir precomputed/nrt \\
            --no-resume

        # Spatial subset: only lakes inside the box (a vector file is required)
        water-timeseries breakpoint-analysis-nrt downloads/lakes_dw_V2d.nc \\
            --analysis-date 2024-01 \\
            --vector-file precomputed/lakes_test.parquet \\
            --bbox-west 100 --bbox-south 20 --bbox-east 110 --bbox-north 30
    """
    from water_timeseries.scripts.precompute_nrt_monthly import precompute_nrt_monthly

    logfile = setup_logging(logfile=logfile, verbose=verbose)

    # --- Validate mode selection -------------------------------------------
    range_mode = analysis_date_start is not None or analysis_date_end is not None
    single_mode = analysis_date is not None

    if single_mode and range_mode:
        logger.error("--analysis-date cannot be combined with --analysis-date-start / --analysis-date-end")
        raise SystemExit(1)

    if not single_mode and not range_mode:
        logger.error(
            "Provide either --analysis-date (single month) or both "
            "--analysis-date-start and --analysis-date-end (range)."
        )
        raise SystemExit(1)

    if range_mode and (analysis_date_start is None or analysis_date_end is None):
        logger.error("--analysis-date-start and --analysis-date-end must both be provided.")
        raise SystemExit(1)

    # --- Resolve lake subset (vector file, optionally bbox-filtered) ------------
    # resolve_lake_subset also enforces that any --bbox-* requires --vector-file.
    lake_ids = resolve_lake_subset(
        vector_file=vector_file,
        bbox_west=bbox_west,
        bbox_south=bbox_south,
        bbox_east=bbox_east,
        bbox_north=bbox_north,
    )

    shared_kwargs = {
        "dataset_file": dataset_file,
        "drain_threshold": drain_threshold,
        "data_aggregation_period": data_aggregation_period,
        "lake_chunk_size": lake_chunk_size,
        "n_jobs": n_jobs,
        "lake_ids": lake_ids,
    }

    # --- Single-month mode --------------------------------------------------
    if single_mode:
        resolved_output_file = (
            output_file
            if output_file is not None
            else Path("downloads/nrt") / f"nrt_{analysis_date}_drain_breaks.parquet"
        )
        logger.info(
            "Starting NRT pre-computation (single month):\n"
            f"  dataset_file      = {dataset_file}\n"
            f"  analysis_date     = {analysis_date}\n"
            f"  output_file       = {resolved_output_file}\n"
            f"  drain_threshold   = {drain_threshold}\n"
            f"  data_aggregation  = {data_aggregation_period}\n"
            f"  lake_chunk_size   = {lake_chunk_size}\n"
            f"  n_jobs            = {n_jobs}\n"
            f"  lake_ids filter   = {len(lake_ids) if lake_ids is not None else 'all'}"
        )
        breaks_df = precompute_nrt_monthly(
            output_file=resolved_output_file,
            analysis_date=analysis_date,
            **shared_kwargs,
        )
        logger.info(
            "Pre-computation complete.\n"
            f"  analysis_date  : {analysis_date}\n"
            f"  drained lakes  : {len(breaks_df)}\n"
            f"  output_file    : {resolved_output_file}"
        )
        if aggregate:
            aggregate_nrt_directory(Path(resolved_output_file).parent)
        return

    # --- Range mode ---------------------------------------------------------
    try:
        start_ts = pd.Timestamp(analysis_date_start)
        end_ts = pd.Timestamp(analysis_date_end)
    except Exception as exc:
        logger.error("Invalid date range: %s", exc)
        raise SystemExit(1) from exc

    if end_ts < start_ts:
        logger.error(
            f"--analysis-date-end ({analysis_date_end}) must be >= --analysis-date-start ({analysis_date_start})"
        )
        raise SystemExit(1)

    months = pd.period_range(start=start_ts, end=end_ts, freq="M")
    month_strs = [str(m) for m in months]  # "YYYY-MM" format

    resolved_output_dir = output_dir if output_dir is not None else Path("downloads/nrt")
    resolved_output_dir = Path(resolved_output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Starting NRT pre-computation (range mode):\n"
        f"  dataset_file      = {dataset_file}\n"
        f"  range             = {analysis_date_start} – {analysis_date_end} "
        f"({len(month_strs)} months)\n"
        f"  output_dir        = {resolved_output_dir}\n"
        f"  resume            = {not no_resume}\n"
        f"  drain_threshold   = {drain_threshold}\n"
        f"  data_aggregation  = {data_aggregation_period}\n"
        f"  lake_chunk_size   = {lake_chunk_size}\n"
        f"  n_jobs            = {n_jobs}\n"
        f"  lake_ids filter   = {len(lake_ids) if lake_ids is not None else 'all'}"
    )

    total_drained = 0
    skipped = 0
    failed = 0

    for month_str in month_strs:
        month_file = resolved_output_dir / f"nrt_{month_str}_drain_breaks.parquet"

        if not no_resume and month_file.exists():
            logger.info(f"Skipping {month_str} — output already exists: {month_file}")
            skipped += 1
            continue

        try:
            breaks_df = precompute_nrt_monthly(
                output_file=month_file,
                analysis_date=month_str,
                **shared_kwargs,
            )
            total_drained += len(breaks_df)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Failed for {month_str}: {exc}")
            failed += 1

    logger.info(
        "Range pre-computation complete.\n"
        f"  months in range   : {len(month_strs)}\n"
        f"  skipped (existing): {skipped}\n"
        f"  failed            : {failed}\n"
        f"  processed         : {len(month_strs) - skipped - failed}\n"
        f"  total drained rows: {total_drained}\n"
        f"  output_dir        : {resolved_output_dir}"
    )
    if aggregate:
        aggregate_nrt_directory(resolved_output_dir)


# Aggregation reads whatever a run happened to name its monthly files: the
# `nrt_*` outputs this CLI writes, and the `DW_*` ones that come back from a
# full GCS run.
NRT_MONTHLY_PATTERNS = ["nrt_*_drain_breaks.parquet", "DW_*breaks.parquet*"]


def find_nrt_monthly_files(nrt_dirs: Path | Sequence[Path], recursive: bool = False) -> list[Path]:
    """Collect the per-month NRT parquet files under one or more directories.

    A month is not always one file in one place: a full run tiles the Arctic and
    drops each tile's parquet (next to its .nc) into that month's own subdir, so
    a single consolidated parquet has to be built from many directories. Hence
    both a sequence of *nrt_dirs* and *recursive*, which walks subdirectories of
    each -- point it at the parent and it finds every month.

    Files are returned deduplicated by resolved path, so overlapping arguments
    (a parent passed with ``recursive`` alongside one of its children) cannot
    double-count a month's rows.
    """
    if isinstance(nrt_dirs, str | Path):
        nrt_dirs = [Path(nrt_dirs)]

    seen: dict[Path, Path] = {}
    for nrt_dir in nrt_dirs:
        nrt_dir = Path(nrt_dir)
        if not nrt_dir.is_dir():
            logger.warning(f"Skipping {nrt_dir}: not a directory")
            continue
        for pattern in NRT_MONTHLY_PATTERNS:
            glob_pattern = f"**/{pattern}" if recursive else pattern
            for f in nrt_dir.glob(glob_pattern):
                if f.name == "nrt_monthly_drain_breaks.parquet":
                    continue
                seen.setdefault(f.resolve(), f)

    # Sort by name, not by path: the same month tiled across subdirs should land
    # together regardless of which directory each tile came from.
    return sorted(seen.values(), key=lambda f: (f.name, str(f)))


def aggregate_nrt_directory(
    nrt_dirs: Path | Sequence[Path],
    output_dir: Path | None = None,
    recursive: bool = False,
) -> None:
    """Aggregate individual monthly NRT files from one or more directories.

    *nrt_dirs* is a single directory or a sequence of them; *output_dir*
    defaults to the first. Set *recursive* to search subdirectories too.
    """
    if isinstance(nrt_dirs, str | Path):
        nrt_dirs = [Path(nrt_dirs)]
    nrt_dirs = [Path(d) for d in nrt_dirs]
    if not nrt_dirs:
        raise ValueError("aggregate_nrt_directory needs at least one input directory")

    if output_dir is None:
        output_dir = nrt_dirs[0]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    monthly_files = find_nrt_monthly_files(nrt_dirs, recursive=recursive)

    searched = ", ".join(str(d) for d in nrt_dirs)
    if not monthly_files:
        logger.info(f"No individual monthly NRT files found in {searched} to aggregate.")
        return

    logger.info(f"Found {len(monthly_files)} individual NRT monthly files in {searched}, aggregating...")
    dfs = []
    for file_path in monthly_files:
        try:
            df = pd.read_parquet(file_path)
            if "analysis_month" not in df.columns and "date" in df.columns:
                try:
                    df["analysis_month"] = df.date.dt.strftime("%Y-%m")
                except AttributeError:
                    pass
            if df.index.name == "id_geohash":
                df = df.reset_index(drop=False)

            dfs.append(df)
        except (OSError, ValueError) as e:
            logger.warning(f"Failed to read {file_path}: {e}")

    if not dfs:
        logger.warning("No monthly NRT files could be loaded.")
        return

    breaks_df = pd.concat(dfs, ignore_index=True)

    if "analysis_month" not in breaks_df.columns:
        if "date" in breaks_df.columns:
            logger.info("Adding column 'analysis_month' from 'date column'")
            breaks_df["analysis_month"] = df.date.dt.strftime("%Y-%m")
        else:
            logger.info("No column 'analysis_month' or 'date' found")

    breaks_path = output_dir / "nrt_monthly_drain_breaks.parquet"
    breaks_df.to_parquet(breaks_path, index=False)
    logger.info(f"Wrote consolidated breaks to {breaks_path}")

    if "analysis_month" in breaks_df.columns:
        counts_df = breaks_df.groupby("analysis_month").size().reset_index(name="drained_lake_count")

        # Ensure all processed months are included in the counts, even if they have 0 drained lakes.
        # Deduplicated: a month tiled across several files (or matched by both
        # include patterns) contributes one row, not one row per file -- without
        # this the left-merge below repeats each month's count once per tile.
        months_from_files = set()
        for f in monthly_files:
            parts = f.stem.split("_")
            if len(parts) >= 2:
                months_from_files.add(parts[1])
        all_months_df = pd.DataFrame({"analysis_month": sorted(months_from_files)})

        counts_df = pd.merge(all_months_df, counts_df, on="analysis_month", how="left").fillna(
            {"drained_lake_count": 0}
        )
        counts_df["drained_lake_count"] = counts_df["drained_lake_count"].astype(int)

        counts_path = output_dir / "nrt_monthly_drain_counts.parquet"
        counts_df.to_parquet(counts_path, index=False)
        logger.info(f"Wrote consolidated counts to {counts_path}")


@app.command(group="Analysis")
def aggregate_nrt(
    nrt_dir: list[Path],
    output_dir: Path | None = None,
    recursive: bool = False,
    logfile: str | None = None,
    verbose: int = 0,
):
    """Aggregate individual monthly NRT files into consolidated parquet files.

    Accepts one or more input directories, so a month whose tiles were written
    into separate subdirectories still aggregates into a single parquet.

    Creates ``nrt_monthly_drain_breaks.parquet`` and ``nrt_monthly_drain_counts.parquet``
    in ``output_dir`` (defaulting to the first input directory).

    Example:
        water-timeseries aggregate-nrt precomputed/nrt/2026-06 precomputed/nrt/2026-07 \
            --output-dir precomputed/nrt
        water-timeseries aggregate-nrt precomputed/nrt --recursive
    """
    logfile = setup_logging(logfile=logfile, verbose=verbose)
    aggregate_nrt_directory(nrt_dir, output_dir, recursive=recursive)


@app.command(group="Analysis")
def repartition_parquet(
    input_file: Path,
    output_file: Path,
    sort_column: str = "id_geohash",
    row_group_size: int = 2000,
    logfile: str | None = None,
    verbose: int = 0,
):
    """Rewrite a vector parquet sorted by ``sort_column`` with small row groups.

    One-time migration that makes per-lake filtered reads (dashboard lazy
    loading) touch a single small row group instead of scanning ~1M rows.
    """
    logfile = setup_logging(logfile=logfile, verbose=verbose)
    repartition_parquet_file(input_file, output_file, sort_column=sort_column, row_group_size=row_group_size)


if __name__ == "__main__":
    app()
