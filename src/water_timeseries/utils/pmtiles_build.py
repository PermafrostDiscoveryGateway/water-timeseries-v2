"""Build PMTiles archives from lake polygon GeoParquet files."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from water_timeseries.utils.nrt_postprocessing import DRAIN_THRESHOLD, drained_mask

# Attributes kept in vector tiles (hover, styling, selection).
DEFAULT_TILE_PROPERTIES: tuple[str, ...] = (
    "id_geohash",
    "Area_start_ha",
    "Area_end_ha",
    "NetChange_ha",
    "NetChange_perc",
)

TIPPECANOE_TEMP_DIR = Path("downloads/tippecanoe_tmp").absolute()
TIPPECANOE_TEMP_DIR.mkdir(exist_ok=True, parents=True)

# Zoom at which every lake tileset switches from centroids to polygons: below it
# a tileset carries only its point layer (`lakes_points` / `drained_points`), at
# it and above only its polygon layer (`lakes` / `drained`). One value for the
# base tiles and the NRT monthly overlay, so a lake hands off from dot to
# polygon at the same zoom whichever layer it is drawn by.
#
# Four things derive from it and have to agree: the baked per-feature zoom
# ranges (`_write_features` here), the style's circle `maxzoom` and polygon
# `minzoom`, and the hover gate (all three in `map_utils.build_pmtiles_map`).
# MapLibre hides a layer at zoom >= maxzoom but shows it at zoom >= minzoom, so
# the same number in both places covers every zoom exactly once -- and a style
# that paints circles above the zoom where point features stop being baked
# paints nothing at all.
POINT_POLY_SWITCH_ZOOM: int = 8

# Highest zoom baked into a tileset. Above it MapLibre overzooms the top tile
# rather than dropping the features, which is why the hover gate deliberately
# does not stop here (see `build_pmtiles_map`).
TILE_MAX_ZOOM: int = 14

# Zoom levels either side of the switch where BOTH layers are baked. Only the
# style decides what is actually drawn; the overlap just means the data is there
# if we move the switch later, so retuning it anywhere in
# [POINT_POLY_SWITCH_ZOOM - N, POINT_POLY_SWITCH_ZOOM + N] is a style change
# rather than a multi-hour rebuild of every archive. Cheap insurance: it adds N
# zooms of polygons below the switch and N of centroids above it, and an
# archive's size is dominated by its top two zooms (z13+z14 were 43% of the
# 2026-07 monthly file), not by these.
POINT_POLY_OVERLAP_ZOOMS: int = 1

# Tippecanoe defaults tuned for global lake polygons (millions of features).
DEFAULT_TIPPECANOE_ARGS: tuple[str, ...] = (
    "--force",
    "--drop-densest-as-needed",
    "--extend-zooms-if-still-dropping",
    "--coalesce-densest-as-needed",
    "--simplification=10",
    "--minimum-zoom=0",
    f"--maximum-zoom={TILE_MAX_ZOOM}",
    # Four times tippecanoe's 500 KB default. `--drop-densest-as-needed` throws
    # lakes away until a tile fits this, and at 500 KB it threw away most of
    # them: a z7 region holding 3,052 lakes kept 60% of them at z6 and 26% at
    # z5, so zooming out visibly emptied the map -- unlike the NRT overlay,
    # which is small enough to run with no limit at all and stays complete at
    # every zoom. At 2 MB the same region keeps 100% at z6 and 77% at z5.
    #
    # Measured, not guessed: 8 MB buys almost nothing over 2 MB (tiles stop
    # growing at ~2 MB, where a different limit binds), and the cost here is a
    # worst-case tile of 2.0 MB, a z5 p95 of 1.1 MB, and ~3% on the archive --
    # the top two zooms dominate its size and are nowhere near this cap.
    "--maximum-tile-bytes=2000000",
    f"--temporary-directory={TIPPECANOE_TEMP_DIR}",
    "-l",
    "lakes",
)

# Properties baked onto the shared base archive's polygons. Historical and NRT
# cover the same lake table with the same geometry, so a base archive per mode is
# the same 4M polygons baked twice over; what the shared one keeps is the subset
# that is true of a lake regardless of mode or month.
#
# Neither mode *styles* from these -- both paint the base lakes a flat grey
# (``get_style_pmtiles_stable_lakes``) -- but they are the last thing a stable lake
# can hover, and for many of them the only thing. Historical mode's overlay holds
# drained lakes only, so a stable lake is in no overlay at all there; NRT's monthly
# archive also carries every lake its run scored (the `scored` layer, built by the
# unmerged nrt-monthly/12-nrt-scored-layer branch and present in the deployed
# 2026-06/07 archives -- see docs/tile_generation.md), but a run scores only part of
# the table (45.8% for 2026-06, 75.2% for 2026-07), so the rest still land here.
# Stripping the base to the id alone left millions of lakes with an empty popup. The
# four area/change columns are populated for 100% of stable lakes and describe the
# lake itself, not a month, which is what makes them safe to share; per-month values
# are not, and stay in the monthly archives (see NRT_MONTHLY_TILE_PROPERTIES).
#
# ``date_break_year`` rides along because ``STABLE_LAKE_FILTER`` tests it to tell
# the two layers apart, and it is null for all 4,016,467 stable lakes -- nulls are
# dropped when a tile is baked, so it costs bytes on the ~9,800 drained lakes and
# nothing anywhere else. ``date_break`` is deliberately NOT here: it is a datetime,
# so it stringifies to "NaT" rather than dropping, which is 4M features carrying a
# placeholder the tooltip then has to filter back out.
SHARED_GEOMETRY_TILE_PROPERTIES: tuple[str, ...] = (*DEFAULT_TILE_PROPERTIES, "date_break_year")

# ...and the historical archive adds the break date itself, which is what the
# hover needs: "Drainage year: 2025" alone hides the month. `date_break` is a
# timestamp, so it is only truthful on the tylertoo path -- there a null casts to
# null and MVT drops the property, while the pandas GeoJSONL export stringifies
# 4M nulls to "NaT". Kept out of SHARED_GEOMETRY_TILE_PROPERTIES for that reason
# (a stable lake has no break date, and 4M NaT placeholders are the cost the
# tooltip then has to filter back out).
HISTORICAL_TILE_PROPERTIES: tuple[str, ...] = (
    *SHARED_GEOMETRY_TILE_PROPERTIES,
    "date_break",
    # A drained lake reports its own before/after/change rows in the hover, the
    # v0.16.7 set; the base area columns stay for stable lakes (the tooltip
    # hides them when a break date is present).
    "pre_break_median",
    "post_break_median",
    "water_change_ha",
    "water_change_perc",
)

# ...and onto its centroids: the id alone. Hover is gated to the switch zoom and
# above (``build_pmtiles_map`` passes ``min_zoom=SWITCH_GATE_ZOOM``), so it
# never reads a centroid, and every property byte spent down there is a lake
# ``--drop-densest-as-needed`` takes off the zoomed-out map -- see
# DRAINAGE_YEAR_POINT_PROPERTIES below.
SHARED_GEOMETRY_POINT_PROPERTIES: tuple[str, ...] = ("id_geohash",)

# Properties baked onto the historical drained overlay's centroids. They are
# drawn below POINT_POLY_SWITCH_ZOOM, where hover is gated off, so the only ones
# that earn their place are the id (identity, and `promoteId` for feature state)
# and what the overlay colours by (the break year) -- and they earn it twice
# over, because every byte of property spent on a centroid is a lake
# `--drop-densest-as-needed` takes off the map at low zoom. Dropping the other
# five roughly doubled how many lakes survive there (z6 32% -> 60%, z5 9% ->
# 26%) before the tile cap above was touched at all.
DRAINAGE_YEAR_POINT_PROPERTIES: tuple[str, ...] = ("id_geohash", "date_break_year")

# Properties baked into the per-month NRT drainage tilesets. These carry the
# month's drainage signal *in the tiles*, so the dashboard styles and hovers
# straight from tile properties instead of pushing a per-lake dict into the
# browser on every rerun (see build_pmtiles_nrt_monthly).
NRT_MONTHLY_TILE_PROPERTIES: tuple[str, ...] = (
    "id_geohash",
    # The month's analysis date, so the hover can print "Analysis date
    # [YYYY-MM]: 2026-08-01". `analysis_month` is not in the run parquet.
    "date",
    "drainage_confidence",
    # Hectares, not the 0-1 normalized series the run is computed in. Same fields
    # the v0.16.7 tooltip listed, in the same order.
    "water_observed_absolute",
    "water_predicted_absolute",
    "water_predicted_ci_absolute",
    "water_residual_absolute",
)

# The monthly overlay holds tens of thousands of features, not millions, and
# every one of them must survive: a dropped feature is a drained lake missing
# from the map. So no density dropping/coalescing and no tile size limits,
# unlike DEFAULT_TIPPECANOE_ARGS.
NRT_MONTHLY_TIPPECANOE_ARGS: tuple[str, ...] = (
    "--force",
    "--simplification=10",
    "--no-tile-size-limit",
    "--no-feature-limit",
    "-r1",
    f"--temporary-directory={TIPPECANOE_TEMP_DIR}",
)


# The historical drained-lakes overlay, like the NRT monthly one, holds
# thousands of features rather than millions, so it can keep every one of them:
# no density dropping and no tile size limits. That is the whole point of
# splitting it out of the base archive -- see build_pmtiles_historical_drained.
HISTORICAL_DRAINED_TIPPECANOE_ARGS: tuple[str, ...] = NRT_MONTHLY_TIPPECANOE_ARGS


def dense_layer_tippecanoe_flags() -> list[str]:
    """``DEFAULT_TIPPECANOE_ARGS`` as a ``-L`` build can use them.

    Two groups come out. ``-l lakes`` names one layer for a single input file,
    which contradicts the ``-L`` specs every builder here passes. The zoom flags
    go because the range is stamped per feature instead (see ``_write_features``);
    leaving ``--maximum-zoom`` in would also fight ``poly_max_zoom``.

    What is left is the part that matters for a layer holding millions of
    features: ``--drop-densest-as-needed`` plus the 2 MB tile cap, the opposite
    of ``NRT_MONTHLY_TIPPECANOE_ARGS``, which keeps every feature because a
    dropped drained lake is a lake missing from the map.
    """
    return [
        f
        for f in DEFAULT_TIPPECANOE_ARGS
        if not f.startswith(("--minimum-zoom", "--maximum-zoom")) and f not in ("-l", "lakes")
    ]


# The per-lake NRT prediction a full monthly run produces, as baked into the
# month's tileset. Every lake the run scored gets these -- not just the ones it
# called drained -- because a lake that did not drain still has an observed area,
# a prediction, a confidence interval and a confidence of 0, and that is what the
# dashboard shows when you hover it. Before this, the month's tileset held the
# drained lakes only and a non-drained lake had nothing month-specific to show.
#
# The "_absolute" variants are the hectare values (the bare ones are normalized),
# and they are what the nrt_drainage tooltip aliases label; ``date`` is the run's
# analysis date, which is honest here because this archive IS one month.
NRT_SCORED_TILE_PROPERTIES: tuple[str, ...] = (
    "id_geohash",
    "date",
    "water_observed_absolute",
    "water_predicted_absolute",
    "water_predicted_ci_absolute",
    "water_residual_absolute",
    "drainage_confidence",
)

# Layer name for those lakes inside the month's archive. Deliberately not
# "lakes": it covers only what the run scored (1,842,467 of 4,026,306 lakes for
# 2026-06), so it cannot stand in for the base archive's full coverage -- it
# layers over it.
NRT_SCORED_LAYER: str = "scored"

# Properties baked onto the centroid layer of a *complete* month archive
# (``build_pmtiles_nrt_all_lakes``). The id, plus the confidence the dots are
# coloured by; hover is gated to the switch zoom and above, so nothing else on a
# centroid is ever read, and every extra byte is a lake the density budget drops
# from a zoomed-out tile.
NRT_ALL_LAKES_POINT_PROPERTIES: tuple[str, ...] = ("id_geohash", "drainage_confidence")

# No centroid layer for the scored lakes. Hover is gated to SWITCH_GATE_ZOOM
# and above (``build_pmtiles_map``), the layer is invisible, and the grey dots
# below the switch already come from the base archive, so centroids here would be
# ~1.8M features per month that nothing ever reads.


def point_poly_zoom_ranges(
    switch_zoom: int = POINT_POLY_SWITCH_ZOOM,
    max_zoom: int = TILE_MAX_ZOOM,
    overlap: int = POINT_POLY_OVERLAP_ZOOMS,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the ``(poly_zoom, points_zoom)`` ranges to bake for a style switching at ``switch_zoom``.

    The ranges overlap by ``overlap`` levels on each side of the switch (see
    POINT_POLY_OVERLAP_ZOOMS), so the style can move the switch within the band
    without the tiles having to be rebuilt.
    """
    poly_zoom = (max(0, switch_zoom - overlap), max_zoom)
    points_zoom = (0, min(max_zoom, switch_zoom + overlap))
    return poly_zoom, points_zoom


DEFAULT_POLY_ZOOM, DEFAULT_POINTS_ZOOM = point_poly_zoom_ranges()


def archive_bakes_low_zoom_centroids(
    metadata: dict,
    *,
    switch_zoom: int = POINT_POLY_SWITCH_ZOOM,
    points_layer: str = "lakes_points",
) -> bool:
    """Whether an archive's centroid layer actually survives below ``switch_zoom``.

    The style hands off from centroids to polygons at ``POINT_POLY_SWITCH_ZOOM``,
    which only works if the tiles hold centroids below it. Archives built before
    the per-feature zoom ranges (`_write_features`) do not: they baked every
    point at every zoom with the tileset's maxzoom of ``TILE_MAX_ZOOM``, so
    tippecanoe's default drop rate of 2.5 per level thinned them by ~2.5^14 and
    left one or two dots per tile. The shipped pan-arctic base archive is one of
    these -- 4,026,306 centroids in ``tilestats``, ``dropped_by_rate`` of
    4,026,295 at z0 -- which is why the map goes blank below the switch when the
    polygons are gated above it.

    Tippecanoe records that in the metadata it writes, so the answer is readable
    from the archive rather than configured next to it: an archive whose points
    were rate-dropped at any zoom below the switch cannot back the handoff.
    Archives built by the current builder record no ``dropped_by_rate`` at all
    (the per-feature ranges cap the point features at ``switch_zoom + overlap``,
    so the drop schedule has almost nothing to thin); their points thin only by
    ``dropped_as_needed``, which is the tile size limit doing its job and still
    leaves a dense stipple.

    Returns False when the metadata cannot answer -- no points layer, or a
    ``strategies`` log that stops short of the switch zoom. Every archive that
    predates the fix is in that camp, and drawing polygons at every zoom is what
    those archives support.

    **Another engine's archives carry no ``strategies`` at all** (tylertoo writes
    ``vector_layers`` and ``tilestats``). For those the layer's declared
    ``maxzoom`` is the answer, and it can be trusted: it is only tippecanoe that
    misreports per-feature zoom ranges in ``vector_layers``, while an engine that
    puts each layer in its own zoom band reports that band exactly. Without this
    branch every tylertoo archive would classify as "no centroids" and the map
    would stop drawing dots below the switch zoom.
    """
    layers = {layer.get("id"): layer for layer in metadata.get("vector_layers") or []}
    if points_layer not in layers:
        return False

    strategies = metadata.get("strategies")
    if not isinstance(strategies, list) or len(strategies) < switch_zoom:
        declared_maxzoom = layers[points_layer].get("maxzoom")
        return isinstance(declared_maxzoom, int) and declared_maxzoom >= switch_zoom

    return not any((strategies[zoom] or {}).get("dropped_by_rate") for zoom in range(switch_zoom))


def find_tippecanoe() -> str | None:
    """Return path to tippecanoe executable, or None if not installed."""
    return shutil.which("tippecanoe")


# Which engine the public builders use. tylertoo reads GeoParquet directly and skips
# the GeoJSONL stage; tippecanoe stays selectable for one release so a build can be
# rolled back without a code change (Escape hatch: WTS_TILER=tippecanoe).
TILER_ENGINES = ("tylertoo", "tippecanoe")
DEFAULT_TILER = "tylertoo"


def tiler_engine() -> str:
    """Return the engine selected by ``WTS_TILER`` (defaults to ``tylertoo``)."""
    engine = (os.environ.get("WTS_TILER") or DEFAULT_TILER).strip().lower()
    if engine not in TILER_ENGINES:
        raise ValueError(f"WTS_TILER must be one of {TILER_ENGINES}, got {engine!r}")
    return engine


def require_tiler() -> None:
    """Fail before the slow work if the selected engine cannot run at all."""
    if tiler_engine() == "tippecanoe":
        if not find_tippecanoe():
            raise RuntimeError("tippecanoe is not installed. Install with: brew install tippecanoe")
        return

    from water_timeseries.utils.pmtiles_build_tylertoo import _tylertoo

    _tylertoo()


def _dispatch_engine(dest: str, **kwargs):
    """Call the same builder in ``pmtiles_build_tylertoo`` (lazy, to avoid a cycle)."""
    from water_timeseries.utils import pmtiles_build_tylertoo

    return getattr(pmtiles_build_tylertoo, dest)(**kwargs)


def _sanitize_properties(gdf: gpd.GeoDataFrame, columns: Sequence[str]) -> gpd.GeoDataFrame:
    """Keep only tile-safe property columns with JSON-serializable values."""
    keep = [c for c in columns if c in gdf.columns]
    out = gdf[keep + [gdf.geometry.name]].copy()

    for col in keep:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].astype(str)
        elif out[col].dtype == object:
            out[col] = out[col].apply(
                lambda v: (
                    None
                    if v is None or (isinstance(v, float) and pd.isna(v))
                    else (v.isoformat() if hasattr(v, "isoformat") else v)
                )
            )

    for col in keep:
        if pd.api.types.is_numeric_dtype(out[col]):
            # Round numeric float/double properties to 2 decimal places
            out[col] = pd.to_numeric(out[col], errors="coerce").round(2)

    return out


def parquet_to_geojsonseq(
    parquet_path: Path | str,
    output_path: Path | str,
    property_columns: Sequence[str] = DEFAULT_TILE_PROPERTIES,
    geometry_column: str = "geometry",
    generate_points: bool = True,
    point_property_columns: Sequence[str] | None = None,
    row_filter: Callable[[pd.DataFrame], pd.Series[bool]] | None = None,
    poly_zoom: tuple[int, int] = DEFAULT_POLY_ZOOM,
    points_zoom: tuple[int, int] = DEFAULT_POINTS_ZOOM,
) -> tuple[Path, Path | None]:
    """Export a GeoParquet file to newline-delimited GeoJSON for tippecanoe.

    Reads in chunks to prevent memory issues. Can optionally generate a second
    file containing point centroids for low-zoom density visualization.

    Args:
        parquet_path: Input GeoParquet path.
        output_path: Output ``.geojsonl`` / ``.ndjson`` path.
        property_columns: Feature properties to include in tiles.
        geometry_column: Geometry column name.
        generate_points: Whether to also create a points geojsonl file.
        poly_zoom: Zoom range to stamp on the polygon features, from
            ``point_poly_zoom_ranges``. Lowering its top end is the biggest
            size lever there is (see ``build_pmtiles_nrt_monthly``).
        points_zoom: Zoom range to stamp on the centroid features.

    Returns:
        Tuple of (polygon_geojsonl_path, point_geojsonl_path or None)
    """
    parquet_path = Path(parquet_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    points_path = None
    if generate_points:
        points_path = output_path.with_name(f"{output_path.stem}_points.geojsonl")

    pq_file = pq.ParquetFile(parquet_path)

    # Open files for writing
    fh_poly = output_path.open("w", encoding="utf-8")
    fh_points = points_path.open("w", encoding="utf-8") if generate_points else None

    try:
        for i in range(pq_file.num_row_groups):
            table = pq_file.read_row_group(i)
            # Use GeoPandas to interpret the geometry
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = table.to_pandas()
                # Filter before decoding WKB: parsing 4M geometries to keep the
                # 9,839 that have a break is most of the runtime of a subset
                # build, and none of it is needed.
                if row_filter is not None:
                    df = df[row_filter(df)]
                    if df.empty:
                        continue
                if geometry_column in df.columns and len(df) > 0 and isinstance(df[geometry_column].iloc[0], bytes):
                    df[geometry_column] = gpd.GeoSeries.from_wkb(df[geometry_column])
                gdf = gpd.GeoDataFrame(df)

            if geometry_column in gdf.columns:
                gdf = gdf.set_geometry(geometry_column)
            if gdf.crs is None:
                gdf = gdf.set_crs(epsg=4326)
            else:
                gdf = gdf.to_crs(epsg=4326)

            gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
            gdf = _sanitize_properties(gdf, property_columns)
            _write_features(
                gdf,
                property_columns,
                fh_poly,
                fh_points,
                point_property_columns=point_property_columns,
                poly_zoom=poly_zoom,
                points_zoom=points_zoom,
            )
    finally:
        fh_poly.close()
        if fh_points:
            fh_points.close()

    return output_path, points_path


def _write_features(
    gdf: gpd.GeoDataFrame,
    property_columns: Sequence[str],
    fh_poly,
    fh_points,
    *,
    point_property_columns: Sequence[str] | None = None,
    poly_zoom: tuple[int, int] = DEFAULT_POLY_ZOOM,
    points_zoom: tuple[int, int] = DEFAULT_POINTS_ZOOM,
) -> None:
    """Append ``gdf`` to open GeoJSONL handles as polygon (and centroid) features.

    ``poly_zoom``/``points_zoom`` come from ``point_poly_zoom_ranges`` and
    overlap around the switch zoom on purpose; the style, not the data, decides
    where the handoff happens. They are stamped onto each feature as its
    ``tippecanoe.minzoom``/``maxzoom`` (the documented per-feature zoom-range
    keys, see ``man tippecanoe``). This is NOT the same as the ``minzoom``/
    ``maxzoom`` keys in an ``-L`` layer spec passed to ``_run_tippecanoe`` —
    those aren't part of tippecanoe's ``-L`` JSON schema (only ``file``,
    ``layer``, ``description``, ``format`` are) and are silently ignored, so
    setting them there does not restrict a layer's zoom range at all. Confirmed
    by decoding output tiles: with only the (ignored) ``-L`` keys set, the
    "drained" polygon layer showed up at z0 anyway. Per-feature is the fix.
    """
    point_columns = property_columns if point_property_columns is None else point_property_columns

    for _, row in gdf.iterrows():
        props = {c: row[c] for c in property_columns if c in gdf.columns}
        for key, val in list(props.items()):
            # `pd.isna` rather than a float check alone: a nullable column
            # (drainage_confidence is Int64) holds pd.NA, which is not a float
            # and has no `.item()`, so it would reach json.dumps and raise.
            if val is None or (np.ndim(val) == 0 and pd.isna(val)):
                props[key] = None
            elif hasattr(val, "item"):
                props[key] = val.item()
        point_props = props if point_property_columns is None else {c: props[c] for c in point_columns if c in props}

        # Write polygon feature
        geom_poly = row.geometry.__geo_interface__
        feat_poly = {
            "type": "Feature",
            "tippecanoe": {"minzoom": poly_zoom[0], "maxzoom": poly_zoom[1]},
            "properties": props,
            "geometry": geom_poly,
        }
        fh_poly.write(json.dumps(feat_poly, separators=(",", ":")) + "\n")

        # Write point feature
        if fh_points:
            geom_pt = row.geometry.centroid.__geo_interface__
            feat_pt = {
                "type": "Feature",
                "tippecanoe": {"minzoom": points_zoom[0], "maxzoom": points_zoom[1]},
                "properties": point_props,
                "geometry": geom_pt,
            }
            fh_points.write(json.dumps(feat_pt, separators=(",", ":")) + "\n")


def _run_tippecanoe(
    output_path: Path,
    layers: Sequence[dict],
    base_flags: Sequence[str],
    tippecanoe_bin: str | None = None,
    delete_tempdir: bool = True,
) -> Path:
    """Run tippecanoe for the given ``-L`` layer specs, writing ``output_path``."""
    tippecanoe_bin = tippecanoe_bin or find_tippecanoe()
    if not tippecanoe_bin:
        raise RuntimeError("tippecanoe is not installed or not on PATH. Install it with: brew install tippecanoe")

    # An earlier build may have removed the shared temp directory on its way
    # out; tippecanoe fails outright if --temporary-directory does not exist.
    TIPPECANOE_TEMP_DIR.mkdir(exist_ok=True, parents=True)

    print(f"Running tippecanoe to build PMTiles at {output_path}...")
    args: list[str] = [tippecanoe_bin, "-o", str(output_path), *base_flags]
    for layer in layers:
        args.extend(["-L", json.dumps(layer)])

    print("Executing command: " + " ".join(args))
    subprocess.run(args, check=True)

    if delete_tempdir:
        shutil.rmtree(TIPPECANOE_TEMP_DIR, ignore_errors=True)

    return output_path


def build_pmtiles(
    parquet_path: Path | str,
    output_path: Path | str,
    *,
    property_columns: Sequence[str] = DEFAULT_TILE_PROPERTIES,
    point_property_columns: Sequence[str] | None = None,
    layer_names: tuple[str, str] = ("lakes", "lakes_points"),
    row_filter: Callable[[pd.DataFrame], pd.Series[bool]] | None = None,
    tippecanoe_args: Sequence[str] | None = None,
    tippecanoe_bin: str | None = None,
    keep_geojsonl: bool = False,
    delete_tempdir: bool = True,
    poly_zoom: tuple[int, int] | None = None,
    points_zoom: tuple[int, int] | None = None,
    class_from: str | None = None,
    class_column: str = "change_class",
    class_ranks: Mapping[str, int] | None = None,
    class_threshold: float | None = None,
) -> Path:
    """Convert a lake GeoParquet file to a single ``.pmtiles`` archive.

    Requires `tippecanoe <https://github.com/felt/tippecanoe>`_ (v2.17+ for
    direct PMTiles output) unless ``WTS_TILER=tylertoo``, which is the default and
    needs ``pip install tylertoo`` plus the release binary for the layer join.

    Args:
        parquet_path: Input GeoParquet.
        output_path: Output ``.pmtiles`` path.
        property_columns: Columns embedded in tile features.
        point_property_columns: Columns embedded in the centroid features, if the
            centroids need fewer than the polygons. Defaults to the same set.
        layer_names: ``(polygon_layer, point_layer)`` names inside the archive.
        row_filter: Optional mask over each row group, to build a tileset from a
            subset of the parquet without materializing it first.
        tippecanoe_args: Extra CLI flags (merged with sensible defaults).
        tippecanoe_bin: Path to tippecanoe binary (auto-detected if None).
        keep_geojsonl: If True, keep intermediate GeoJSONL next to output.
        poly_zoom: Zoom band for the polygon layer; defaults to
            ``DEFAULT_POLY_ZOOM`` (the switch zoom minus one overlap, up to
            ``TILE_MAX_ZOOM``). Only the top of the band is worth moving:
            lowering it is the biggest size lever a tileset has.
        points_zoom: Zoom band for the centroid layer; defaults to
            ``DEFAULT_POINTS_ZOOM``.
        class_from: Column whose non-null values mark the features that must
            survive thinning -- ``date_break_year`` for the historical archive.
            The centroid layer gets a ``class_column`` written from it, and the
            per-level feature budget keeps those dots ahead of the rest, so a
            change stays visible when a tile is zoomed out. Tylertoo only.
        class_column: Name of that derived column (default ``change_class``).
        class_ranks: Priority per class, higher wins. Defaults to
            ``{"drained": 1, "stable": 0}``.
        class_threshold: Count a feature as "drained" only when ``class_from`` is
            at least this value. NRT passes ``1`` for ``drainage_confidence``;
            without it any non-null value counts (the historical
            ``date_break_year`` case).

    Returns:
        Path to the created PMTiles file.
    """
    parquet_path = Path(parquet_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    poly_zoom = DEFAULT_POLY_ZOOM if poly_zoom is None else poly_zoom
    points_zoom = DEFAULT_POINTS_ZOOM if points_zoom is None else points_zoom

    if tiler_engine() == "tylertoo":
        # tippecanoe args are translated, not forwarded: only the no-limit pair has a
        # meaning in the new pipeline, and that is what the overlays ask for.
        keep_every_feature = tippecanoe_args is not None and any(
            flag in tippecanoe_args for flag in ("--no-tile-size-limit", "--no-feature-limit", "-r1")
        )
        return _dispatch_engine(
            "build_pmtiles",
            parquet_path=parquet_path,
            output_path=output_path,
            property_columns=property_columns,
            point_property_columns=point_property_columns,
            layer_names=layer_names,
            row_filter=row_filter,
            keep_every_feature=keep_every_feature,
            keep_intermediate=keep_geojsonl,
            poly_zoom=poly_zoom,
            points_zoom=points_zoom,
            class_from=class_from,
            class_column=class_column,
            class_ranks=class_ranks,
            class_threshold=class_threshold,
        )

    if class_from:
        raise ValueError("class_from needs the tylertoo engine: tippecanoe has no rank column")

    # Fail before the (slow) GeoJSON export rather than after it.
    tippecanoe_bin = tippecanoe_bin or find_tippecanoe()
    if not tippecanoe_bin:
        raise RuntimeError("tippecanoe is not installed or not on PATH. Install it with: brew install tippecanoe")

    geojsonl_path = output_path.with_suffix(".geojsonl")
    print(f"Generating GeoJSON sequences for {parquet_path}...")
    poly_path, point_path = parquet_to_geojsonseq(
        parquet_path,
        geojsonl_path,
        property_columns=property_columns,
        point_property_columns=point_property_columns,
        row_filter=row_filter,
        poly_zoom=poly_zoom,
        points_zoom=points_zoom,
    )

    base_flags = list(tippecanoe_args) if tippecanoe_args else dense_layer_tippecanoe_flags()

    # The zoom split (see point_poly_zoom_ranges) is enforced by the
    # per-feature "tippecanoe" property that parquet_to_geojsonseq ->
    # _write_features stamps
    # onto each feature, not by minzoom/maxzoom keys here — tippecanoe's -L JSON
    # doesn't have those (see _write_features).
    layers = [{"file": str(poly_path), "layer": layer_names[0]}]
    if point_path:
        layers.append({"file": str(point_path), "layer": layer_names[1]})

    _run_tippecanoe(
        output_path,
        layers,
        base_flags,
        tippecanoe_bin=tippecanoe_bin,
        delete_tempdir=delete_tempdir,
    )

    if not keep_geojsonl:
        poly_path.unlink(missing_ok=True)
        if point_path:
            point_path.unlink(missing_ok=True)

    return output_path


def nrt_monthly_tiles_filename(month: str) -> str:
    """Return the tileset filename the dashboard looks for, e.g. ``nrt_2026-07_drainage.pmtiles``."""
    return f"nrt_{month}_drainage.pmtiles"


def _collect_geometries(
    geometry_parquet: Path | str,
    wanted_ids: set[str],
    geometry_column: str = "geometry",
    id_column: str = "id_geohash",
    batch_size: int = 100_000,
) -> dict[str, bytes]:
    """Return ``{id_geohash: wkb}`` for ``wanted_ids``, streaming the source once.

    The geometry source is the full lake table (millions of rows, GBs of WKB),
    so it is read in batches of two columns and filtered as it goes; only the
    matched geometries are held in memory.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    pq_file = pq.ParquetFile(geometry_parquet)
    value_set = pa.array(sorted(wanted_ids), type=pa.string())
    found: dict[str, bytes] = {}

    for batch in pq_file.iter_batches(batch_size=batch_size, columns=[id_column, geometry_column]):
        ids = batch.column(id_column)
        mask = pc.is_in(ids, value_set=value_set)
        if not pc.any(mask).as_py():
            continue
        matched = batch.filter(mask)
        for gid, wkb in zip(
            matched.column(id_column).to_pylist(),
            matched.column(geometry_column).to_pylist(),
            strict=True,
        ):
            if gid is not None and wkb is not None:
                found[gid] = wkb

    return found


def nrt_scored_rows(df: pd.DataFrame, date_column: str = "date") -> pd.Series[bool]:
    """Mask of the rows a full NRT run actually scored.

    A run's parquet has a row for every lake in the table but only predicts for
    the ones it had enough of a time series for: 1,842,467 of 4,026,306 (45.8%)
    in the 2026-06 run. The rest carry nulls, or the string ``"nan : nan"`` in
    the confidence-interval column, and baking them would put ~2.2M features
    into the month's tileset whose popup reads ``NaT`` -- exactly what the
    old per-mode NRT base archive did.

    ``date`` is the marker: measured across all 4,026,306 rows of the 2026-06
    run, ``date`` and ``water_observed_absolute`` are non-null on exactly the
    same rows (1,842,467 both, 0 either-only), so one column answers it and the
    filter can run before any WKB is parsed.
    """
    if date_column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[date_column].notna()


def find_nrt_run_parquets(
    run_dir: Path | str,
    months: Sequence[str] | None = None,
) -> dict[str, Path]:
    """Map ``YYYY-MM`` to the full NRT run parquet for that month under ``run_dir``.

    Follows the two layouts the pipeline writes (see docs/nrt_monthly_update.md):

    * ``DW_NRT_<month>_run<date>/DW_NRT_<month>_run<date>_allGeoms_v*_repartitioned.parquet``
      -- the single-run layout;
    * ``NRT_5x2_<month>_<date>/NRT_5x2_<month>_<date>_allGeoms_v*.parquet`` -- the
      pan-arctic tiled runs (no ``DW_`` prefix, no ``run`` in the directory name).
      Missing this second pattern silently reported "no full run for the month".

    The repartitioned copy is preferred because it is what the dashboard reads
    and what row-group streaming here wants; a plain ``_allGeoms_v*.parquet`` is
    accepted as a fallback. ``_subset`` files are skipped -- those are the small
    local test extracts (the 2026-07 one has 124 rows), and silently baking a
    month's tileset from one would look like a successful build of an almost
    empty month.

    Months with no run directory are simply absent from the result: their
    tileset gets the drained lakes only, which is all the data that exists for
    them (only a full run scores every lake).
    """
    run_dir = Path(run_dir)
    wanted = set(months) if months else None
    found: dict[str, Path] = {}

    for child in sorted(run_dir.iterdir() if run_dir.is_dir() else []):
        if not child.is_dir():
            continue
        match = re.match(r"^(?:DW_NRT|NRT_5x2)_(\d{4}-\d{2})", child.name)
        if not match:
            continue
        month = match.group(1)
        if wanted is not None and month not in wanted:
            continue
        candidates = [c for c in sorted(child.glob("*_allGeoms_v*.parquet")) if "_subset" not in c.name]
        if not candidates:
            continue
        repartitioned = [c for c in candidates if c.name.endswith("_repartitioned.parquet")]
        # sorted() puts a later run<date> last, so the newest run for a month wins.
        found[month] = (repartitioned or candidates)[-1]

    return found


def _run_tile_join(
    output_path: Path,
    inputs: Sequence[Path],
    tippecanoe_bin: str | None = None,
) -> Path:
    """Merge PMTiles archives into one, keeping every layer and feature.

    Used to put layers with opposite tile budgets in one archive: tippecanoe's
    density and size flags are per invocation, not per ``-L`` layer, so the
    drained lakes (keep every feature) and the scored lakes (millions, so drop
    to fit) have to be tiled separately and joined. ``-pk`` is what makes the
    join lossless -- without it tile-join re-applies the 500 KB default cap and
    would drop from the drained layer, which the separate build exists to
    protect. Dropping already happened per input, and tile-join copies tiles by
    z/x/y, so the per-feature zoom ranges survive untouched.
    """
    tippecanoe_bin = tippecanoe_bin or find_tippecanoe()
    tile_join_bin = None
    if tippecanoe_bin:
        sibling = Path(tippecanoe_bin).with_name("tile-join")
        if sibling.exists():
            tile_join_bin = str(sibling)
    tile_join_bin = tile_join_bin or shutil.which("tile-join")
    if not tile_join_bin:
        raise RuntimeError("tile-join (ships with tippecanoe) is not installed or not on PATH.")

    args = [tile_join_bin, "-f", "-pk", "-o", str(output_path), *[str(i) for i in inputs]]
    print("Executing command: " + " ".join(args))
    subprocess.run(args, check=True)
    return output_path


def build_pmtiles_nrt_monthly(
    breaks_parquet: Path | str,
    geometry_parquet: Path | str,
    output_dir: Path | str,
    *,
    months: Sequence[str] | None = None,
    property_columns: Sequence[str] = NRT_MONTHLY_TILE_PROPERTIES,
    tippecanoe_args: Sequence[str] | None = None,
    tippecanoe_bin: str | None = None,
    keep_geojsonl: bool = False,
    month_column: str = "analysis_month",
    id_column: str = "id_geohash",
    drain_threshold: float = DRAIN_THRESHOLD,
    poly_max_zoom: int = TILE_MAX_ZOOM,
    run_parquet_by_month: Mapping[str, Path | str] | None = None,
    scored_property_columns: Sequence[str] = NRT_SCORED_TILE_PROPERTIES,
) -> dict[str, Path]:
    """Build one PMTiles archive of a month's NRT results per analysis month.

    Each archive holds the month's data and nothing else, so switching months in
    the dashboard is a source-URL swap: no per-lake data is inlined into the page
    and no ``setFeatureState`` push is needed. Two layers, because two different
    sets of lakes have two different kinds of value:

    * ``drained``/``drained_points`` -- the lakes that drained that month (~1-2%
      of the table), carrying the drainage signal (``NRT_MONTHLY_TILE_PROPERTIES``).
      Every one of them is kept, at every zoom.
    * ``scored`` -- every lake the month's full NRT run predicted for, carrying
      that prediction (``NRT_SCORED_TILE_PROPERTIES``: observed vs predicted
      area, the confidence interval, the residual, the confidence). Built only
      for months passed in ``run_parquet_by_month``, since only a full run
      produces per-lake predictions. This is what a *non-drained* lake hovers;
      without it the month's tileset spoke only for the drained lakes and every
      other lake fell through to the base archive, which is mode-agnostic and
      has no month-specific values at all.

    The two layers cannot be tiled in one tippecanoe run: its density and
    size-cap flags are per invocation, and the two layers need opposite ones
    (``NRT_MONTHLY_TIPPECANOE_ARGS`` vs ``dense_layer_tippecanoe_flags``, ~60k
    features that must all survive vs ~1.8M that must fit). So they are tiled
    separately and merged with ``_run_tile_join``.

    Args:
        breaks_parquet: Aggregated NRT breaks table (``nrt_monthly_drain_breaks.parquet``);
            supplies which lakes drained per month and their per-month values.
        geometry_parquet: Lake table carrying ``id_geohash`` + geometry (the
            ``*_with_allgeoms_*`` parquet). Read once for all months.
        output_dir: Directory to write ``nrt_<month>_drainage.pmtiles`` into.
        months: Months to build (``YYYY-MM``). Defaults to every month in the
            breaks table.
        property_columns: Columns to bake into tile properties (missing ones are skipped).
        drain_threshold: ``water_residual`` threshold used to decide which rows are
            drainage detections, for rows carrying no ``drainage_confidence``
            (see ``drained_mask``).
        keep_geojsonl: Keep the intermediate GeoJSONL files next to the output.
        poly_max_zoom: Highest zoom to bake polygon geometry at. Lowering this is
            by far the biggest size lever, because the top zooms dominate the
            archive: for 2026-07, z13+z14 alone were 43% of the file. Dropping
            it to 12 roughly halves the polygon layer (measured 96.6 -> 48.6 MB)
            and costs only coordinate quantization above z12, not detail —
            MapLibre overzooms the z12 tiles, and z12 already carries
            full-resolution geometry (a sample tile held 919 vertices at
            ``poly_max_zoom=12`` vs 920 at 14). Kept at 14 by default so
            rebuilds are byte-comparable with existing archives.
        run_parquet_by_month: ``{month: full NRT run parquet}`` -- the run's own
            output, carrying a row per lake with its prediction and its geometry
            (``find_nrt_run_parquets`` discovers these). A month listed here gets
            the ``scored`` layer; a month left out gets the drained layers only,
            which is all the data that exists for it.
        scored_property_columns: Columns to bake onto the scored lakes.

    Returns:
        ``{month: pmtiles_path}`` for the months actually built.
    """
    breaks_parquet = Path(breaks_parquet)
    geometry_parquet = Path(geometry_parquet)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fail before the expensive geometry scan rather than after it.
    if tiler_engine() == "tylertoo":
        require_tiler()
        return _dispatch_engine(
            "build_pmtiles_nrt_monthly",
            breaks_parquet=breaks_parquet,
            geometry_parquet=geometry_parquet,
            output_dir=output_dir,
            months=months,
            property_columns=property_columns,
            keep_geojsonl=keep_geojsonl,
            month_column=month_column,
            id_column=id_column,
            drain_threshold=drain_threshold,
            poly_max_zoom=poly_max_zoom,
            run_parquet_by_month=run_parquet_by_month,
            scored_property_columns=scored_property_columns,
        )
    tippecanoe_bin = tippecanoe_bin or find_tippecanoe()
    if not tippecanoe_bin:
        raise RuntimeError("tippecanoe is not installed or not on PATH. Install it with: brew install tippecanoe")

    run_parquets = {str(m): Path(p) for m, p in (run_parquet_by_month or {}).items()}
    missing_runs = [str(p) for p in run_parquets.values() if not p.exists()]
    if missing_runs:
        raise FileNotFoundError(f"NRT run parquet(s) not found: {', '.join(missing_runs)}")

    breaks = pd.read_parquet(breaks_parquet)
    if month_column not in breaks.columns:
        raise ValueError(f"{breaks_parquet} has no '{month_column}' column")

    breaks = breaks[breaks[month_column].notna()].copy()
    breaks[month_column] = breaks[month_column].astype(str)
    if months is not None:
        breaks = breaks[breaks[month_column].isin(set(months))]
    if breaks.empty:
        raise ValueError(f"No rows in {breaks_parquet} for months={months}")

    # Every feature in this tileset is styled and hovered as a lake that drained
    # in its month, so a row that is not a drainage detection must not get in --
    # the breaks table itself no longer guarantees that (see drained_mask).
    before = len(breaks)
    breaks = breaks[drained_mask(breaks, drain_threshold=drain_threshold)]
    if len(breaks) != before:
        print(f"Dropped {before - len(breaks)} non-drained row(s) of {before} from {breaks_parquet.name}")
    if breaks.empty:
        raise ValueError(f"No drained lakes in {breaks_parquet} for months={months}")

    # One lake can drain in several months; dedupe within a month so a month's
    # tileset has exactly one feature per lake.
    breaks = breaks.drop_duplicates(subset=[month_column, id_column], keep="last")

    wanted_ids = set(breaks[id_column].astype(str))
    print(f"Collecting geometries for {len(wanted_ids)} lakes from {geometry_parquet}...")
    geom_by_id = _collect_geometries(geometry_parquet, wanted_ids, id_column=id_column)
    print(f"Found geometries for {len(geom_by_id)}/{len(wanted_ids)} lakes")
    if not geom_by_id:
        raise ValueError(f"No geometries in {geometry_parquet} matched ids from {breaks_parquet}")

    poly_zoom, points_zoom = point_poly_zoom_ranges(max_zoom=poly_max_zoom)

    keep_columns = [c for c in property_columns if c in breaks.columns]
    outputs: dict[str, Path] = {}

    for month, month_rows in breaks.groupby(month_column, sort=True):
        month_rows = month_rows[month_rows[id_column].astype(str).isin(geom_by_id)]
        if month_rows.empty:
            print(f"[{month}] no lakes with geometry, skipping")
            continue

        geoms = gpd.GeoSeries.from_wkb(
            [geom_by_id[gid] for gid in month_rows[id_column].astype(str)],
            crs="EPSG:4326",
        )
        gdf = gpd.GeoDataFrame(month_rows[keep_columns].reset_index(drop=True), geometry=geoms.reset_index(drop=True))
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
        gdf = _sanitize_properties(gdf, keep_columns)

        output_path = output_dir / nrt_monthly_tiles_filename(str(month))
        run_parquet = run_parquets.get(str(month))
        # With a scored layer to join in, the drained layers are tiled to a
        # sidecar and tile-join writes the archive the dashboard reads; without
        # one, tippecanoe writes it directly, as it always did.
        drained_archive = output_path.with_suffix(".drained.pmtiles") if run_parquet else output_path
        poly_path = output_path.with_suffix(".geojsonl")
        points_path = poly_path.with_name(f"{poly_path.stem}_points.geojsonl")
        print(f"[{month}] writing {len(gdf)} features to {poly_path.name}...")
        with poly_path.open("w", encoding="utf-8") as fh_poly, points_path.open("w", encoding="utf-8") as fh_points:
            _write_features(
                gdf,
                keep_columns,
                fh_poly,
                fh_points,
                poly_zoom=poly_zoom,
                points_zoom=points_zoom,
            )

        # Polygons from around POINT_POLY_SWITCH_ZOOM up, centroids from
        # around it down, so drained lakes stay visible when zoomed out (where
        # the polygons are sub-pixel) without needing per-lake browser markers.
        # The split is enforced by the per-feature "tippecanoe" property written
        # above, not by these dict keys (tippecanoe's -L JSON has no
        # minzoom/maxzoom of its own; see _write_features).
        layers = [
            {"file": str(poly_path), "layer": "drained"},
            {"file": str(points_path), "layer": "drained_points"},
        ]
        _run_tippecanoe(
            drained_archive,
            layers,
            list(tippecanoe_args) if tippecanoe_args else list(NRT_MONTHLY_TIPPECANOE_ARGS),
            tippecanoe_bin=tippecanoe_bin,
            delete_tempdir=False,
        )

        if not keep_geojsonl:
            poly_path.unlink(missing_ok=True)
            points_path.unlink(missing_ok=True)

        if run_parquet:
            # Streamed row group by row group and filtered before any WKB is
            # parsed (see nrt_scored_rows), so the 2.9 GB run parquet never
            # lands in memory and the ~2.2M unscored lakes cost only the filter.
            scored_archive = output_path.with_suffix(".scored.pmtiles")
            scored_geojsonl = output_path.with_suffix(".scored.geojsonl")
            print(f"[{month}] baking '{NRT_SCORED_LAYER}' layer from {run_parquet.name}...")
            scored_poly, _ = parquet_to_geojsonseq(
                run_parquet,
                scored_geojsonl,
                property_columns=scored_property_columns,
                generate_points=False,
                row_filter=nrt_scored_rows,
                poly_zoom=poly_zoom,
            )
            _run_tippecanoe(
                scored_archive,
                [{"file": str(scored_poly), "layer": NRT_SCORED_LAYER}],
                dense_layer_tippecanoe_flags(),
                tippecanoe_bin=tippecanoe_bin,
                delete_tempdir=False,
            )
            _run_tile_join(output_path, [drained_archive, scored_archive], tippecanoe_bin=tippecanoe_bin)

            if not keep_geojsonl:
                scored_poly.unlink(missing_ok=True)
            drained_archive.unlink(missing_ok=True)
            scored_archive.unlink(missing_ok=True)

        size_mb = output_path.stat().st_size / 1e6
        print(f"[{month}] wrote {output_path.name} ({size_mb:.1f} MB)")
        outputs[str(month)] = output_path

    return outputs


def build_pmtiles_nrt_all_lakes(
    run_parquet_by_month: Mapping[str, Path | str],
    output_dir: Path | str,
    *,
    months: Sequence[str] | None = None,
    property_columns: Sequence[str] = NRT_MONTHLY_TILE_PROPERTIES,
    point_property_columns: Sequence[str] = NRT_ALL_LAKES_POINT_PROPERTIES,
    layer_names: tuple[str, str] = ("drained", "drained_points"),
    keep_geojsonl: bool = False,
    output_path: Path | str | None = None,
    poly_max_zoom: int = TILE_MAX_ZOOM,
    **build_kwargs,
) -> dict[str, Path]:
    """Bake one **complete** month archive per full NRT run parquet.

    The drained-only path (``build_pmtiles_nrt_monthly``) takes its rows from the
    breaks table, so a lake that did not drain is in no feature at all and has to
    fall back to the base archive -- a thinned grey backdrop with no month
    values. This builder instead reads the month's own all-geoms table, which
    carries every lake in the table (4,026,306 rows, geometry non-null on every
    one), and bakes them all:

    * a lake the run scored keeps its month columns (``drainage_confidence`` and
      the ``water_*`` set), so it is coloured and hovered as that month;
    * a lake the run did not score has those columns null, MVT drops null
      properties, and the style renders it through its "no data" branch -- it is
      still a feature, so it still draws and still resolves to the month.

    One input file, one archive, no geometry join and no breaks table: the
    dependencies the drained/overlay/scored split exists to manage disappear.

    Layer names stay ``drained`` / ``drained_points`` so the existing style reads
    the archive unchanged. The cost is size: the archive covers the whole table
    rather than the month's drained lakes, so budget a few GB per month and keep
    the intermediates on local disk (``WTS_TILER_WORK_DIR``).

    Args:
        run_parquet_by_month: ``{month: full NRT run parquet}``, as returned by
            ``find_nrt_run_parquets``.
        output_dir: Directory to write ``nrt_<month>_drainage.pmtiles`` into.
        months: Months to build. Defaults to every month given.
        property_columns: Columns to bake onto the polygons; missing ones are
            skipped rather than raising, so a run parquet without
            ``analysis_month`` still builds.
        point_property_columns: Columns to bake onto the centroids.
        layer_names: ``(polygon_layer, point_layer)`` inside the archive.
        keep_geojsonl: Keep the prepared parquets/overviews next to the output.
        output_path: Write the archive here instead of
            ``<output_dir>/nrt_<month>_drainage.pmtiles``. Only valid with a
            single selected month -- one file cannot hold two months.
        poly_max_zoom: Highest zoom to bake polygon geometry at; the centroid
            band is derived from it by ``point_poly_zoom_ranges``, the same way
            ``build_pmtiles_nrt_monthly`` splits its two layers.
        **build_kwargs: Forwarded to :func:`build_pmtiles` (zoom bands, tile
            caps, ``drop_rate``, ...).

    Returns:
        ``{month: pmtiles_path}`` for the months actually built.

    Raises:
        FileNotFoundError: A month's run parquet does not exist.
        ValueError: No month was selected.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wanted = set(months) if months else None
    selected = {
        str(month): Path(path)
        for month, path in run_parquet_by_month.items()
        if wanted is None or str(month) in wanted
    }
    if not selected:
        raise ValueError("no NRT run parquet selected for --all-lakes")

    missing = [str(p) for p in selected.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"NRT run parquet(s) not found: {', '.join(missing)}")

    if output_path is not None:
        if len(selected) != 1:
            raise ValueError("output_path needs exactly one month -- one archive cannot hold several")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    poly_zoom, points_zoom = point_poly_zoom_ranges(max_zoom=poly_max_zoom)

    outputs: dict[str, Path] = {}
    for month in sorted(selected):
        run_parquet = selected[month]
        target = output_path if output_path is not None else output_dir / nrt_monthly_tiles_filename(month)
        print(f"[{month}] baking every lake from {run_parquet.name} -> {target.name}")
        build_pmtiles(
            run_parquet,
            target,
            # Keep the month's detections when a zoomed-out tile is thinned. The
            # month archive carries every lake, and `drainage_confidence` 0 is a
            # lake the run evaluated and found stable, so the threshold is 1.
            class_from="drainage_confidence" if "drainage_confidence" in property_columns else None,
            class_threshold=1.0,

            property_columns=property_columns,
            point_property_columns=point_property_columns,
            layer_names=layer_names,
            keep_geojsonl=keep_geojsonl,
            poly_zoom=poly_zoom,
            points_zoom=points_zoom,
            **build_kwargs,
        )
        outputs[month] = target
        print(f"[{month}] wrote {target.name} ({target.stat().st_size / 1e6:.1f} MB)")

    return outputs


def build_pmtiles_shared_geometry(
    parquet_path: Path | str,
    output_path: Path | str,
    **kwargs,
) -> Path:
    """Build the one base archive both viz modes render their grey lakes from.

    Historical and NRT describe the same lake table -- same ids, same geometry --
    so building a base archive per mode bakes those 4M polygons twice for no
    gain: the only difference is mode-specific properties that nothing reads.
    The base layers are flat grey in both modes, and a drained lake hovers its
    overlay (``build_pmtiles_historical_drained`` for the years,
    ``build_pmtiles_nrt_monthly`` for the months). What the base still has to
    carry is what a *stable* lake hovers, since those are in no overlay: the
    mode-agnostic area/change columns, per ``SHARED_GEOMETRY_TILE_PROPERTIES``.
    Centroids keep the id alone (``SHARED_GEOMETRY_POINT_PROPERTIES``).

    Layer names stay ``lakes``/``lakes_points``, the defaults the styles ask
    for, so the centroid/polygon handoff at ``POINT_POLY_SWITCH_ZOOM`` is
    unchanged: point both modes' ``pmtiles_file`` at the result.
    """
    return build_pmtiles(
        parquet_path,
        output_path,
        property_columns=SHARED_GEOMETRY_TILE_PROPERTIES,
        point_property_columns=SHARED_GEOMETRY_POINT_PROPERTIES,
        **kwargs,
    )


def historical_drained_tiles_path(pmtiles_path: Path | str) -> Path:
    """Return the drained-overlay path that goes with a base archive.

    ``<base>.pmtiles`` -> ``<base>_drained.pmtiles``, so the two travel together
    and the dashboard can find one from the other.
    """
    pmtiles_path = Path(pmtiles_path)
    return pmtiles_path.with_name(f"{pmtiles_path.stem}_drained{pmtiles_path.suffix}")


def build_pmtiles_historical_drained(
    parquet_path: Path | str,
    output_path: Path | str,
    break_year_column: str = "date_break_year",
    **kwargs,
) -> Path:
    """Build the drained-lakes overlay for historical mode: every lake with a break.

    The base archive has to drop most of its lakes at low zoom to keep tiles
    under the byte cap -- 4M centroids do not fit in a z4 tile at any cap -- and
    the lakes with a break go with them, even though they are the ones the map
    exists to show. There are only ~9,800 of them in the whole record, a quarter
    of a single NRT month, so they get the same treatment the NRT monthly
    overlay gets: their own small tileset with no dropping and no size limits,
    drawn over the thinned grey base. Complete at every zoom, as a result.

    Layer names match the NRT overlay (``drained`` / ``drained_points``) because
    the style treats the two the same way.
    """
    columns = (
        "id_geohash",
        "date_break",
        "date_break_year",
        "date_break_month",
        "pre_break_median",
        "post_break_median",
        "water_change_ha",
        "water_change_perc",
    )
    return build_pmtiles(
        parquet_path,
        output_path,
        property_columns=columns,
        point_property_columns=DRAINAGE_YEAR_POINT_PROPERTIES,
        layer_names=("drained", "drained_points"),
        row_filter=lambda df: df[break_year_column].notna(),
        tippecanoe_args=HISTORICAL_DRAINED_TIPPECANOE_ARGS,
        **kwargs,
    )
