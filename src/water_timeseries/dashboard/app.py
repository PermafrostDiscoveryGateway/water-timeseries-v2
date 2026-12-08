"""Run the Streamlit dashboard."""

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path

from loguru import logger

from water_timeseries.dashboard.html_block import inject_css
from water_timeseries.dashboard.map_viewer import create_app

_REPO_ROOT = Path(__file__).parent.parent.parent.parent
_DEFAULT_NRT_DIR = _REPO_ROOT / "precomputed" / "nrt"
_TEST_NRT_DIR = _REPO_ROOT / "tests" / "data" / "nrt"


def setup_logging(logfile: str | None = None, verbose: int = 0):
    """Configure logging with verbosity control.

    Args:
        logfile: Path to log file. If not provided, logs to console only.
        verbose: Verbosity level (0=INFO, 1=DEBUG)

    Verbosity flags:
        - No flag or -v: INFO level (default)
        - -v: DEBUG level
    """
    # Remove default loguru handler and add custom format
    logger.remove()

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
        except Exception:  # noqa: BLE001
            pass

    # Add console output with nice formatting
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
        colorize=True,
    )

    # Add file output if logfile is provided
    if logfile is not None:
        logger.add(
            logfile,
            rotation="10 MB",
            retention="1 week",
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            compression="zip",
        )
        print(f"Logging to file: {logfile} with level: {log_level}")  # Use print to avoid circular logging

    logger.info(f"Logging started with level: {log_level}")
    return logfile


def _resolve_default_nrt_dir() -> Path | None:
    """Return the first NRT fixture directory that contains dashboard parquet files."""
    for candidate in (_DEFAULT_NRT_DIR, _TEST_NRT_DIR, Path("downloads/nrt"), Path("downloads")):
        counts_file = candidate / "nrt_monthly_drain_counts.parquet"
        breaks_file = candidate / "nrt_monthly_drain_breaks.parquet"
        if counts_file.exists() or breaks_file.exists():
            return candidate
        if candidate.exists() and list(candidate.glob("nrt_*_drain_breaks.parquet")):
            return candidate
    return None


def _resolve_default_nrt_tiles_dir(pmtiles_file: str | Path | None) -> Path | None:
    """Return the first directory holding per-month NRT drainage tilesets, if any.

    Looks next to the base ``.pmtiles`` archive first, then the conventional
    repo locations, so a local run picks the tilesets up without a flag.
    """
    from water_timeseries.utils.io import is_remote_path

    candidates = []
    if pmtiles_file and not is_remote_path(pmtiles_file):
        # Skipped for remote archives: Path() would mangle the ``gs://`` prefix,
        # and a remote sibling directory can't be probed for existence here, so
        # remote tilesets must be passed explicitly via ``--nrt-pmtiles-dir``.
        candidates.append(Path(pmtiles_file).parent / "nrt_tiles")
    candidates += [_REPO_ROOT / "precomputed" / "nrt_tiles", Path("data/nrt_tiles"), Path("downloads/nrt_tiles")]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("nrt_*_drainage.pmtiles")):
            return candidate
    return None


def parse_args():
    """Parse command line arguments for the dashboard."""
    parser = argparse.ArgumentParser(description="Run the Water Timeseries Dashboard")
    parser.add_argument(
        "--vector-file",
        type=str,
        default=None,
        help="Path to vector dataset file (GeoParquet). If not provided, uses default test data.",
    )
    parser.add_argument(
        "--dw-dataset-file",
        type=str,
        default=None,
        help="Path to Dynamic World dataset file (zarr). If not provided, uses default test data.",
    )
    parser.add_argument(
        "--jrc-dataset-file",
        type=str,
        default=None,
        help="Path to JRC water dataset file (zarr). If not provided, uses default test data.",
    )
    parser.add_argument(
        "--precomputed-nrt-dir",
        type=str,
        default=None,
        help=(
            "Directory containing pre-computed NRT parquet files "
            "(nrt_monthly_drain_counts.parquet / nrt_monthly_drain_breaks.parquet). "
            f"Defaults to {_DEFAULT_NRT_DIR} or {_TEST_NRT_DIR} when present."
        ),
    )
    parser.add_argument(
        "--offline-mode",
        action="store_true",
        default=False,
        help="Disable Google Earth Engine download functionality. Use when running without internet access or EE authentication.",
    )
    parser.add_argument(
        "--ee-project",
        type=str,
        default=None,
        help="Google Earth Engine project ID. Required for EE downloads.",
    )
    parser.add_argument(
        "--dw-start-year",
        type=int,
        default=2017,
        help="Start year for Dynamic World time series (inclusive). Default is 2017.",
    )
    parser.add_argument(
        "--dw-end-year",
        type=int,
        default=2025,
        help="End year for Dynamic World time series (inclusive). Default is 2025.",
    )
    parser.add_argument(
        "--dw-start-month",
        type=int,
        default=6,
        help="Start month for Dynamic World time series (inclusive). Default is 6.",
    )
    parser.add_argument(
        "--dw-end-month",
        type=int,
        default=9,
        help="End month for Dynamic World time series (inclusive). Default is 9.",
    )
    parser.add_argument(
        "--viz-configuration",
        type=str,
        default="drainage_year",
        help=(
            "Visualization configuration name for the map viewer. "
            "Options are 'drainage_year' (default) and 'nrt_drainage'. "
            "This controls the styling and color scheme of the map layers."
        ),
    )
    parser.add_argument(
        "--pmtiles-file",
        type=str,
        default=None,
        help="Path to a .pmtiles archive for fast vector-tile map rendering (millions of lakes).",
    )
    parser.add_argument(
        "--pmtiles-url",
        type=str,
        default=None,
        help="HTTP(S) URL to a hosted .pmtiles file (e.g. on S3). Overrides local tile server.",
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default=None,
        help="Dashboard config YAML. Its `modes:` block backs the sidebar view-mode switcher.",
    )
    parser.add_argument(
        "--nrt-pmtiles-dir",
        type=str,
        default=None,
        help=(
            "Location of the per-month NRT drainage tilesets built by "
            "`water-timeseries build-nrt-pmtiles` (local directory, http(s):// or gs:// prefix). "
            "When a tileset exists for the selected month, the drainage-status overlay renders "
            "from it instead of sending per-lake values to the browser. Auto-detected from an "
            "`nrt_tiles` directory next to the .pmtiles file when present."
        ),
    )
    parser.add_argument(
        "--drained-pmtiles-file",
        type=str,
        default=None,
        help=(
            "Historical drained-lakes overlay tileset built by "
            "`build_pmtiles_historical_drained`. Defaults to `<pmtiles_file>_drained.pmtiles` "
            "beside the base archive; pass it here when the two do not sit together, as with a "
            "base archive shared between modes. Without it drainage_year has to filter the base "
            "archive on `date_break_year`, which a shared base archive does not carry."
        ),
    )
    parser.add_argument(
        "--logfile",
        type=str,
        default=None,
        help="Path to logfile",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity. Use -v for DEBUG level, -vv for more verbose output.",
    )

    return parser.parse_args()


# Streamlit's own "running" indicator sits in the top-right corner, where it is
# easy to miss on a wide screen. Pin it to the top centre as a pill, and centre
# the in-block spinners the same way, so a slow tile load or map rebuild is
# obvious without hunting for the corner.
LOADING_CSS = r"""
/* Streamlit's running indicator: a centred pill that says what it is doing.
   The running-figure animation is hidden and replaced by the word, because an
   anonymous icon in the corner is easy to miss and says nothing. The Stop
   button stays -- it is the only way to interrupt a hung script -- but muted,
   so it is available without competing with the status. */
div[data-testid="stStatusWidget"] {
    position: fixed;
    top: 4.75rem;
    left: 50%;
    transform: translateX(-50%);
    z-index: 999999;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.35rem 0.9rem;
    background: var(--background-color, #ffffff);
    border: 1px solid rgba(128, 128, 128, 0.35);
    border-radius: 999px;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.18);
    /* Reruns that finish in milliseconds should not flash a status: hold it
       back ~350 ms, and if the run is over the widget unmounts unseen. */
    animation: wts-status-in 120ms linear 350ms both;
}
@keyframes wts-status-in {
    from { opacity: 0; }
    to   { opacity: 1; }
}
div[data-testid="stStatusWidget"] [data-testid="stStatusWidgetRunningIcon"] {
    display: none;
}
div[data-testid="stStatusWidget"]::before {
    content: "⏳ Loading…";
    font-size: 0.85rem;
    line-height: 1;
    color: var(--text-color, #222222);
    white-space: nowrap;
}
div[data-testid="stStatusWidget"] button {
    font-size: 0.75rem;
    line-height: 1;
    opacity: 0.55;
    min-height: 0;
    padding: 0 0.35rem;
}
div[data-testid="stStatusWidget"] button:hover {
    opacity: 1;
}
div[data-testid="stSpinner"] {
    justify-content: center;
}
"""


def main(
    vector_file: str | Path | None = None,
    dw_dataset_file: str | Path | None = None,
    jrc_dataset_file: str | Path | None = None,
    precomputed_nrt_dir: str | Path | None = None,
    offline_mode: bool = False,
    ee_project: str | None = None,
    viz_configuration: str | None = None,
    pmtiles_file: str | Path | None = None,
    pmtiles_url: str | None = None,
    nrt_pmtiles_dir: str | Path | None = None,
    drained_pmtiles_file: str | Path | None = None,
    dw_start_year: int | None = None,
    dw_end_year: int | None = None,
    dw_start_month: int | None = None,
    dw_end_month: int | None = None,
    config_file: str | Path | None = None,
    logfile: str | None = None,
    verbose: int = 0,
):
    """Run the dashboard app.

    Args:
        vector_file: Path to vector dataset file (GeoParquet). Defaults to test data.
        dw_dataset_file: Path to Dynamic World dataset file (zarr). Defaults to test data.
        jrc_dataset_file: Path to JRC dataset file (zarr). Defaults to test data.
        precomputed_nrt_dir: Directory with pre-computed NRT parquet files.
            Auto-detected from ``precomputed/nrt/`` in the repo root when present.
        offline_mode: If True, disables Google Earth Engine download functionality.
        viz_configuration: The visualization configuration name for the map viewer.
        config_file: Config the dashboard was launched with. Re-read here so the
            sidebar switcher can pull the other modes out of its ``modes:`` block.
        verbose: Verbosity level for logging.
    """
    setup_logging(logfile=logfile, verbose=verbose)

    # Let the sidebar mode switcher (?mode=drainage_year|nrt_drainage) swap in the other
    # config's dataset/tiles/styling before any path validation happens.
    import streamlit as st

    from water_timeseries.dashboard.modes import MODE_PARAM, apply_mode_override
    from water_timeseries.utils.cli import load_config

    inject_css(LOADING_CSS)

    launch_settings = {
        "vector_file": vector_file,
        "dw_dataset_file": dw_dataset_file,
        "jrc_dataset_file": jrc_dataset_file,
        "precomputed_nrt_dir": precomputed_nrt_dir,
        "nrt_pmtiles_dir": nrt_pmtiles_dir,
        "drained_pmtiles_file": drained_pmtiles_file,
        "viz_configuration": viz_configuration,
        "pmtiles_file": pmtiles_file,
        "pmtiles_url": pmtiles_url,
        "dw_start_year": dw_start_year,
        "dw_end_year": dw_end_year,
        "dw_start_month": dw_start_month,
        "dw_end_month": dw_end_month,
    }
    launch_config = load_config(Path(config_file), logger) if config_file else {}
    settings, active_mode, modes = apply_mode_override(
        launch_settings,
        requested_mode=st.query_params.get(MODE_PARAM),
        launch_config={**launch_config, "config_file": str(config_file)} if config_file else None,
    )
    vector_file = settings["vector_file"]
    dw_dataset_file = settings["dw_dataset_file"]
    jrc_dataset_file = settings["jrc_dataset_file"]
    precomputed_nrt_dir = settings["precomputed_nrt_dir"]
    # Each mode names its own monthly tilesets: they are built from that mode's
    # breaks and geometries, so they can't be shared across modes.
    nrt_pmtiles_dir = settings["nrt_pmtiles_dir"]
    # Historical drained-lakes overlay: complete at every zoom, unlike the
    # sampled base archive underneath it (see build_pmtiles_historical_drained).
    drained_pmtiles_file = settings["drained_pmtiles_file"]
    viz_configuration = settings["viz_configuration"]
    pmtiles_file = settings["pmtiles_file"]
    pmtiles_url = settings["pmtiles_url"]
    dw_start_year = settings["dw_start_year"]
    dw_end_year = settings["dw_end_year"]
    dw_start_month = settings["dw_start_month"]
    dw_end_month = settings["dw_end_month"]

    # Default paths to test data
    default_vector_file = _REPO_ROOT / "tests" / "data" / "lake_polygons.parquet"
    default_dw_dataset_file = _REPO_ROOT / "tests" / "data" / "lakes_dw_test.zarr"
    default_jrc_dataset_file = _REPO_ROOT / "tests" / "data" / "lakes_jrc_test.zarr"

    # Validate provided file paths and fall back to defaults if they don't exist
    from water_timeseries.utils.io import is_remote_path

    if vector_file is not None and not is_remote_path(vector_file):
        path = Path(vector_file)
        if not path.exists():
            # Loudly: with the test fixture standing in, the map still paints
            # from its own tiles but no click lands on a lake, which reads as a
            # dead map rather than a missing file (issue #229).
            message = (
                f"Vector file not found: {vector_file}. Falling back to the test fixture — "
                "map clicks will not resolve to lakes."
            )
            warnings.warn(message)
            logger.error(message)
            st.error(message)
            vector_file = None

    if dw_dataset_file is not None and not is_remote_path(dw_dataset_file):
        path = Path(dw_dataset_file)
        if not path.exists():
            warnings.warn(f"DW dataset file not found: {dw_dataset_file}. Falling back to default test data.")
            dw_dataset_file = None

    if jrc_dataset_file is not None and not is_remote_path(jrc_dataset_file):
        path = Path(jrc_dataset_file)
        if not path.exists():
            warnings.warn(f"JRC dataset file not found: {jrc_dataset_file}. Falling back to default test data.")
            jrc_dataset_file = None

    # Use provided paths or defaults
    if vector_file is None:
        vector_file = default_vector_file
    if dw_dataset_file is None:
        dw_dataset_file = default_dw_dataset_file
    if jrc_dataset_file is None:
        jrc_dataset_file = default_jrc_dataset_file

    # Auto-detect precomputed NRT directory if not explicitly provided
    if precomputed_nrt_dir is None:
        precomputed_nrt_dir = _resolve_default_nrt_dir()

    if viz_configuration is None:
        viz_configuration = "drainage_year"

    if pmtiles_url == "":
        pmtiles_url = None

    if not nrt_pmtiles_dir:
        nrt_pmtiles_dir = _resolve_default_nrt_tiles_dir(pmtiles_file)
    if nrt_pmtiles_dir:
        logger.info(f"NRT monthly drainage tilesets: {nrt_pmtiles_dir}")
    if not drained_pmtiles_file and pmtiles_file:
        # By convention it sits next to the base archive, so a rebuilt pair is
        # picked up with no config change (same idea as the NRT tiles dir above).
        from water_timeseries.utils.pmtiles_build import historical_drained_tiles_path

        candidate = historical_drained_tiles_path(pmtiles_file)
        if candidate.is_file():
            drained_pmtiles_file = candidate
        elif viz_configuration == "drainage_year":
            # Without the overlay, drainage_year falls back to filtering the base
            # archive on `date_break_year` -- which a base archive shared between
            # modes does not carry, so nothing matches and every lake renders as
            # a stable grey dot under a "Drainage Year" legend. Say so: the map
            # still draws, so nothing else here would report it.
            logger.warning(
                f"No historical drained-lakes tileset at {candidate}, and none named by "
                "drained_pmtiles_file. Drained lakes can only be coloured from that overlay when "
                "the base archive carries geometry alone -- set drained_pmtiles_file, or build the "
                "overlay beside the base archive (build_pmtiles_historical_drained)."
            )
    if drained_pmtiles_file:
        logger.info(f"Historical drained-lakes tileset: {drained_pmtiles_file}")

    create_app(
        data_path=vector_file,
        zarr_path=dw_dataset_file,
        zarr_path_jrc=jrc_dataset_file,
        precomputed_nrt_dir=precomputed_nrt_dir,
        offline_mode=offline_mode,
        ee_project=ee_project,
        dw_start_year=dw_start_year,
        dw_end_year=dw_end_year,
        dw_start_month=dw_start_month,
        dw_end_month=dw_end_month,
        viz_configuration_name=viz_configuration,
        pmtiles_file=pmtiles_file,
        pmtiles_url=pmtiles_url,
        modes=modes,
        active_mode=active_mode,
        nrt_pmtiles_dir=nrt_pmtiles_dir,
        drained_pmtiles_file=drained_pmtiles_file,
    )


if __name__ == "__main__":
    args = parse_args()
    main(
        vector_file=args.vector_file,
        dw_dataset_file=args.dw_dataset_file,
        jrc_dataset_file=args.jrc_dataset_file,
        precomputed_nrt_dir=args.precomputed_nrt_dir,
        offline_mode=args.offline_mode,
        ee_project=args.ee_project,
        dw_start_year=args.dw_start_year,
        dw_end_year=args.dw_end_year,
        dw_start_month=args.dw_start_month,
        dw_end_month=args.dw_end_month,
        viz_configuration=args.viz_configuration,
        pmtiles_file=args.pmtiles_file,
        pmtiles_url=args.pmtiles_url,
        config_file=args.config_file,
        nrt_pmtiles_dir=args.nrt_pmtiles_dir,
        drained_pmtiles_file=args.drained_pmtiles_file,
        logfile=args.logfile,
        verbose=args.verbose,
    )
