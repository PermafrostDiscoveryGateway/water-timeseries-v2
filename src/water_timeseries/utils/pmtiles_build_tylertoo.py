"""Build PMTiles archives with tylertoo instead of tippecanoe.

tylertoo (https://github.com/geoparquet-io/tylertoo) reads GeoParquet directly and
tiles in Rust, so the GeoJSONL bridge that ``pmtiles_build`` writes for tippecanoe
(~15 min of a ~35 min base-archive build) disappears entirely. This module keeps the
same public builders, the same layer names and the same zoom handoff, so the
dashboard cannot tell which engine produced an archive.

How the tippecanoe concepts map here:

* one ``-L`` layer -> one input GeoParquet, tiled on its own
* per-feature ``tippecanoe.minzoom/maxzoom`` -> a **zoom range per layer**, joined
  with ``pyramid``; layers may share zooms, which is what preserves the
  ``POINT_POLY_OVERLAP_ZOOMS`` band around the point/polygon switch
* ``--drop-densest-as-needed`` -> ``tile_size_limit`` (the size valve)
* ``--no-tile-size-limit -r1`` -> ``tile_size_limit=0`` and ``drop_rate=1``
* ``tile-join`` -> ``pyramid`` over two pre-tiled archives (per-layer budgets kept)
* ``tippecanoe-decode`` -> ``tylertoo decode``

Two facts about the released 0.9.x wheel shaped this module: it ships the console
script *and* the Python API (``overview``, ``export_pmtiles``, ``pyramid``,
``decode``, ``stats``, ``validate``), so one ``pip install tylertoo`` covers the
whole pipeline -- no Rust toolchain, no separate binary, no ``TYLERTOO_CLI``. The
0.8.0 wheel did not: it had the tiling calls only, which is why the join used to be
a subprocess.

Inputs are Hilbert-sorted with ``gpio sort hilbert`` (geoparquet-io is already a
dependency) because tylertoo reads rows in order and warns on unsorted input. The
sort runs on a column-pruned extract, so it also shrinks the ~3 GB source down to
what the tiles carry.

The NRT monthly build uses the same trick for its three layers: `drained` and
`drained_points` are tiled with every feature kept, `scored` with the dense cap, and
`pyramid` joins them **without size caps of its own** -- so the join copies tiles
instead of re-thinning them and each layer's budget survives, which is what
`tile-join -pk` bought in the tippecanoe path.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely

from water_timeseries.utils.nrt_postprocessing import DRAIN_THRESHOLD, drained_mask
from water_timeseries.utils.pmtiles_build import (
    DEFAULT_POINTS_ZOOM,
    DEFAULT_POLY_ZOOM,
    DEFAULT_TILE_PROPERTIES,
    DRAINAGE_YEAR_POINT_PROPERTIES,
    NRT_MONTHLY_TILE_PROPERTIES,
    NRT_SCORED_LAYER,
    NRT_SCORED_TILE_PROPERTIES,
    SHARED_GEOMETRY_POINT_PROPERTIES,
    SHARED_GEOMETRY_TILE_PROPERTIES,
    TILE_MAX_ZOOM,
    _collect_geometries,
    nrt_monthly_tiles_filename,
    nrt_scored_rows,
    point_poly_zoom_ranges,
)

GEOMETRY_COLUMN = "geometry"
ID_COLUMN = "id_geohash"

# tippecanoe's ``-M / --maximum-tile-bytes`` caps the **compressed** tile; the raw
# cap beside it is tylertoo's own 2 MiB backstop. Both reproduce the published
# archives' 2 MB ceiling without the 500 KB default that thinned the low zooms.
COMPRESSED_TILE_CAP = 2_000_000
TILE_BYTE_CAP = 2_000_000

# The rate and simplification the dense layers were tuned with (tippecanoe's
# defaults: ``-r`` 2.5, ``-S 10`` in tile units, which is about factor 2.5 here).
DENSE_DROP_RATE = 2.5
DENSE_SIMPLIFY_FACTOR = 2.5


# The first release that ships `pyramid()` in the wheel, which the joins need. A
# standalone `tylertoo` binary on PATH is not enough: this module imports the package.
REQUIRED_TYLERTOO = "0.9.2"


def _version_tuple(text: str) -> tuple[int, ...]:
    """``"0.9.2"`` -> ``(0, 9, 2)``; tolerant of ``0.9.2.post1``/``0.9.2rc1``."""
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


@lru_cache(maxsize=1)
def tiler_version() -> str:
    """Installed tylertoo version, as one string (also printed in the build log)."""
    return metadata.version("tylertoo")


@lru_cache(maxsize=1)
def _tylertoo():
    """Import the tylertoo API, failing with the install hint and the version floor."""
    try:
        import tylertoo
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "the tylertoo Python package is not importable by this interpreter, so the "
            "layer join cannot run -- a standalone `tylertoo` binary on PATH is not enough. "
            f"Install the wheel with `pip install 'tylertoo>={REQUIRED_TYLERTOO}'` "
            "(or `uv sync --extra pmtiles`), or set WTS_TILER=tippecanoe."
        ) from exc

    version = tiler_version()
    if _version_tuple(version) < _version_tuple(REQUIRED_TYLERTOO):
        raise RuntimeError(
            f"tylertoo {version} is too old: this build needs >= {REQUIRED_TYLERTOO} for "
            "pyramid() and the compressed-tile cap. Upgrade with "
            f"`pip install -U 'tylertoo>={REQUIRED_TYLERTOO}'`."
        )
    return tylertoo


def find_gpio() -> str | None:
    """Return the geoparquet-io CLI used to Hilbert-sort the input, or None."""
    return os.environ.get("GPIO_CLI") or shutil.which("gpio")


def work_directory(output_path: Path) -> Path:
    """Directory for the intermediates (pruned parquets, overviews, per-layer archives).

    Defaults to ``<output>.tylertoo`` beside the archive. Set ``WTS_TILER_WORK_DIR`` to
    keep them on local disk instead: the prepared parquet and its Hilbert-sorted copy
    are ~1.5x the source table, so on a network mount that is several GB written twice
    over the wire for nothing.
    """
    configured = os.environ.get("WTS_TILER_WORK_DIR")
    base = Path(configured) if configured else output_path.parent
    work_dir = base / f"{output_path.stem}.tylertoo"
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir


def _sanitize(table: pa.Table, columns: Sequence[str]) -> pa.Table:
    """Keep tile-safe columns: datetimes as strings, numeric floats rounded to 2 dp.

    Nulls stay nulls -- both engines drop them when baking a tile, which the
    steady-state styling in ``map_styles.pmtiles`` relies on (``date_break_year``).
    """
    keep = [c for c in columns if c in table.column_names]
    out = table.select(keep + [GEOMETRY_COLUMN])
    for col in keep:
        index = out.column_names.index(col)
        field_type = out.schema.field(col).type
        if pa.types.is_timestamp(field_type):
            # A date, not a timestamp: `pc.cast(..., string)` renders
            # "2025-08-01 00:00:00.000000", which is what the hover showed.
            out = out.set_column(index, col, pc.strftime(out.column(col), format="%Y-%m-%d"))
        elif pa.types.is_date(field_type):
            out = out.set_column(index, col, pc.cast(out.column(col), pa.string()))
        elif pa.types.is_floating(field_type):
            out = out.set_column(index, col, pc.round(pc.cast(out.column(col), pa.float64()), ndigits=2))
    return out


def prepare_parquet(
    parquet_path: Path | str,
    output_path: Path | str,
    *,
    columns: Sequence[str],
    row_filter: Callable[[pd.DataFrame], pd.Series] | None = None,
    sort: bool = True,
) -> Path:
    """Write a column-pruned (and Hilbert-sorted) copy of ``parquet_path``.

    Replaces the GeoJSONL pass: same row-group streaming and the same ``row_filter``
    hook, but the output stays GeoParquet and keeps the source's ``geo`` metadata, so
    the tiler reads only the columns the tiles carry.

    Args:
        parquet_path: Input lake GeoParquet.
        output_path: Destination parquet.
        columns: Property columns to keep (geometry is always kept).
        row_filter: Optional mask over each row group, applied before any WKB work.
        sort: Hilbert-sort the result with ``gpio sort hilbert`` when available.

    Returns:
        Path to the prepared parquet (possibly the ``*_sorted`` sibling).
    """
    parquet_path = Path(parquet_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    source = pq.ParquetFile(parquet_path)
    geo_metadata = (source.schema_arrow.metadata or {}).get(b"geo")
    read_columns = [c for c in columns if c in source.schema_arrow.names]
    read_columns.append(GEOMETRY_COLUMN)

    writer: pq.ParquetWriter | None = None
    try:
        for index in range(source.num_row_groups):
            table = source.read_row_group(index, columns=read_columns)
            if row_filter is not None:
                mask = row_filter(table.to_pandas())
                table = table.filter(pa.array(np.asarray(mask, dtype=bool)))
                if table.num_rows == 0:
                    continue
            table = _sanitize(table, columns)
            if geo_metadata is not None:
                table = table.replace_schema_metadata({b"geo": geo_metadata})
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        raise ValueError(f"{parquet_path} produced no rows for columns={list(columns)}")

    if not sort:
        return output_path

    gpio = find_gpio()
    if gpio is None:
        print(
            "gpio (geoparquet-io) is not on PATH: feeding tylertoo unsorted input. "
            "It will warn; the output stays correct but coarse-zoom selection is worse."
        )
        return output_path

    sorted_path = output_path.with_name(f"{output_path.stem}_sorted{output_path.suffix}")
    subprocess.run(
        [gpio, "sort", "hilbert", str(output_path), str(sorted_path), "--row-group-size-mb", "128"],
        check=True,
    )
    return sorted_path


def centroid_parquet(
    sorted_parquet: Path | str,
    output_path: Path | str,
    *,
    id_column: str = ID_COLUMN,
    columns: Sequence[str] = (ID_COLUMN,),
    class_from: str | None = None,
    class_column: str = "change_class",
    class_threshold: float | None = None,
) -> Path:
    """Write the low-zoom dot layer's input: the id and a centroid point per lake.

    Centroids live in their own layer partly so they can carry fewer properties:
    measured on 20 k lakes, an id-only point layer kept 26 % of the lakes at z6 where
    the six-property version kept 2 % (flags not matched, so read it as direction).
    """
    sorted_parquet = Path(sorted_parquet)
    output_path = Path(output_path)

    source = pq.ParquetFile(sorted_parquet)
    geo_metadata = (source.schema_arrow.metadata or {}).get(b"geo")
    keep = [c for c in columns if c in source.schema_arrow.names]
    if id_column not in keep:
        keep.insert(0, id_column)

    writer: pq.ParquetWriter | None = None
    try:
        rank_source = class_from if (class_from and class_from in source.schema_arrow.names) else None
        read_columns = [*keep, GEOMETRY_COLUMN]
        if rank_source and rank_source not in keep:
            read_columns.append(rank_source)

        for batch in source.iter_batches(batch_size=100_000, columns=read_columns):
            points = shapely.centroid(shapely.from_wkb(batch.column(GEOMETRY_COLUMN).to_pylist()))
            data = {col: batch.column(col) for col in keep}
            if rank_source:
                values = batch.column(rank_source)
                # A value -- not a null, not NaN -- means "this one changed".
                present = pc.is_valid(values)
                if pa.types.is_floating(values.type):
                    # Kleene: a null is not NaN either, and plain `and_` would
                    # turn the whole test null instead of false.
                    present = pc.and_kleene(present, pc.invert(pc.is_nan(values)))
                if class_threshold is not None:
                    # A value alone is not enough: NRT bakes 0 for a lake it
                    # evaluated and found stable, and only >= 1 is a detection.
                    present = pc.and_kleene(present, pc.greater_equal(values, class_threshold))
                present = pc.fill_null(present, False)
                data[class_column] = pc.if_else(present, "drained", "stable")
            data[GEOMETRY_COLUMN] = pa.array(shapely.to_wkb(points), type=pa.binary())
            table = pa.table(data)
            if geo_metadata is not None:
                geo = json.loads(geo_metadata)
                geo["columns"][GEOMETRY_COLUMN]["geometry_types"] = ["Point"]
                table = table.replace_schema_metadata({b"geo": json.dumps(geo).encode()})
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        raise ValueError(f"{sorted_parquet} produced no centroids")
    return output_path


def _layer_archive(
    source_parquet: Path | str,
    output_path: Path | str,
    *,
    layer: str,
    zoom: tuple[int, int],
    max_tile_bytes: int,
    max_compressed_bytes: int,
    drop_rate: float,
    simplify_factor: float,
    keep_every_feature: bool,
    work_dir: Path,
    keep_intermediate: bool,
    class_rank: tuple[str, Mapping[str, int]] | None = None,
) -> Path:
    """Tile one input into its own PMTiles archive: overview, then export."""
    output_path = Path(output_path)
    overview_path = work_dir / f"{output_path.stem}.overview.parquet"

    # `duplicating` is not an optimisation choice: `partitioning` writes each feature
    # once, at its coarsest visible level, and leaves the finer zooms of the band empty
    # (measured on 20k lakes: z7 only, z8-z14 blank). MapLibre fetches the tile for the
    # zoom it draws, not an ancestor, so each level must be written in full.
    api = _tylertoo()
    api.overview(
        str(source_parquet),
        str(overview_path),
        min_zoom=zoom[0],
        max_zoom=zoom[1],
        mode="duplicating",
        drop_rate=drop_rate,
        simplify_factor=simplify_factor,
        # Visibility gates drop features smaller than N GSDs. They are what keeps a
        # dense 4M-lake coverage readable at coarse zooms -- and exactly what must not
        # run on an overlay that promises every feature at every zoom.
        polygon_visibility=0.0 if keep_every_feature else 2.0,
        # A point grid of exactly 0 is degenerate (it put all 20k points in the z0 level
        # and left z1-z9 empty); 0.05 GSD is the practical "no thinning" setting.
        point_thinning=0.05 if keep_every_feature else None,
        # Who wins the per-level feature budget. With a class ranking the
        # features that matter (a drained lake) survive a zoomed-out tile while
        # the context is thinned around them, instead of every class thinning at
        # the same rate -- which is what lost the drainage signal above the
        # switch zoom.
        class_rank_column=class_rank[0] if class_rank else None,
        class_ranks=dict(class_rank[1]) if class_rank else None,
    )
    api.export_pmtiles(
        str(overview_path),
        str(output_path),
        layer_name=layer,
        tile_size_limit=max_tile_bytes,
        max_compressed_tile_size=max_compressed_bytes,
        # tippecanoe's --drop-densest-as-needed raised one threshold per zoom; `drop`
        # with zoom scope is the same behaviour (the 0.9 default is `merge`/`smooth`).
        size_valve="drop",
        valve_scope="zoom",
        tile_buffer=5,
        max_zoom_simplify_factor=simplify_factor,
    )
    if not keep_intermediate:
        overview_path.unlink(missing_ok=True)
    return output_path


def _pyramid(bands: Sequence[str], output_path: Path) -> Path:
    """Join per-layer archives into one, keeping every layer at the zooms they share.

    This is the ``tile-join -pk`` replacement. Both size caps are passed as 0 -- no
    limit -- on purpose: each band was already thinned with its own budget, and a cap
    here would re-thin the joined tile and drop drained lakes that the separate build
    exists to protect. That is exactly what ``-pk`` bought in the tippecanoe path.
    """
    _tylertoo().pyramid(
        list(bands),
        str(output_path),
        tile_size_limit=0,
        max_compressed_tile_size=0,
    )
    print(f"Joined {len(bands)} layer(s) into {output_path}")
    return output_path


def build_pmtiles(
    parquet_path: Path | str,
    output_path: Path | str,
    *,
    property_columns: Sequence[str] = DEFAULT_TILE_PROPERTIES,
    point_property_columns: Sequence[str] | None = None,
    layer_names: tuple[str, str] = ("lakes", "lakes_points"),
    row_filter: Callable[[pd.DataFrame], pd.Series] | None = None,
    keep_every_feature: bool = False,
    max_tile_bytes: int = TILE_BYTE_CAP,
    max_compressed_bytes: int = COMPRESSED_TILE_CAP,
    drop_rate: float = DENSE_DROP_RATE,
    simplify_factor: float = DENSE_SIMPLIFY_FACTOR,
    poly_zoom: tuple[int, int] = DEFAULT_POLY_ZOOM,
    points_zoom: tuple[int, int] = DEFAULT_POINTS_ZOOM,
    id_column: str = ID_COLUMN,
    keep_intermediate: bool = False,
    class_from: str | None = None,
    class_column: str = "change_class",
    class_ranks: Mapping[str, int] | None = None,
    class_threshold: float | None = None,
) -> Path:
    """Convert a lake GeoParquet file to a single ``.pmtiles`` archive with tylertoo.

    Same contract as ``pmtiles_build.build_pmtiles``: a polygon layer (from
    ``poly_zoom`` up) and a centroid layer (to ``points_zoom``), overlapping around
    ``POINT_POLY_SWITCH_ZOOM`` so the style can move the switch without a rebuild.

    Args:
        parquet_path: Input GeoParquet.
        output_path: Output PMTiles path.
        property_columns: Columns embedded in the polygon features.
        point_property_columns: Columns embedded in the centroid features; defaults
            to the polygon set. The base archive passes the id alone.
        layer_names: ``(polygon_layer, point_layer)``.
        row_filter: Mask over each source row group, so an overlay can be built from a
            subset without materializing the whole table first.
        keep_every_feature: Disable both size caps, the density budget and the
            visibility gates (tippecanoe's ``--no-tile-size-limit --no-feature-limit -r1``).
        max_tile_bytes: Raw-tile cap; the backstop behind the compressed cap.
        max_compressed_bytes: Compressed-tile cap -- tippecanoe's ``-M``.
        drop_rate: Density-budget decay; ``2.5`` matches the published archives.
        simplify_factor: RDP tolerance in GSD multiples; ``2.5`` is tippecanoe's
            ``-S 10`` in tile units.
        poly_zoom: Zoom range for the polygon layer.
        points_zoom: Zoom range for the centroid layer.
        id_column: Column carrying the lake id.
        keep_intermediate: Keep the prepared parquets and overviews beside the output.
        class_from: Column whose non-null values mark the features that must
            survive thinning. The centroid layer gets a `class_column` written
            from it: "drained" where `class_from` has a value, "stable" where it
            does not. Nothing is added when this is None.
        class_column: Name of that derived column (default `change_class`).
        class_ranks: Priority per class, higher wins; only meaningful with
            `class_from`. Defaults to {"drained": 1, "stable": 0}.
        class_threshold: When set, a feature counts as "drained" if `class_from`
            is at least this value (the NRT months pass 1 for
            `drainage_confidence`; 0 means "evaluated, stable" there). Without
            it, any non-null value counts.

    Returns:
        Path to the created PMTiles file.
    """
    parquet_path = Path(parquet_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    point_columns = tuple(property_columns if point_property_columns is None else point_property_columns)
    if class_from and class_from not in point_columns:
        # The style separates stable from drained with a filter on this column,
        # and that filter runs on the centroid layer too. Baking it only as a
        # build-time ranking input left every dot "stable" and the drained point
        # layer matching nothing.
        point_columns = (*point_columns, class_from)
    work_dir = work_directory(output_path)

    if keep_every_feature:
        max_tile_bytes, max_compressed_bytes, drop_rate = 0, 0, 1.0

    _tylertoo()  # fail on a missing/too-old package before the multi-minute read
    print(f"Preparing {len(property_columns)} property column(s) from {parquet_path} (tylertoo {tiler_version()})...")
    started = time.perf_counter()
    polys = prepare_parquet(
        parquet_path,
        work_dir / "lakes.parquet",
        columns=property_columns,
        row_filter=row_filter,
        sort=True,
    )
    points = centroid_parquet(
        polys,
        work_dir / "lakes_points.parquet",
        id_column=id_column,
        columns=point_columns,
        class_from=class_from,
        class_column=class_column,
        class_threshold=class_threshold,
    )
    rank = None
    if class_from:
        rank = (class_column, dict(class_ranks or {"drained": 1, "stable": 0}))
    print(f"Prepared and sorted the input in {time.perf_counter() - started:.0f}s ({work_dir})")

    poly_archive = _layer_archive(
        polys,
        work_dir / f"{layer_names[0]}.pmtiles",
        layer=layer_names[0],
        zoom=poly_zoom,
        max_tile_bytes=max_tile_bytes,
        max_compressed_bytes=max_compressed_bytes,
        drop_rate=drop_rate,
        simplify_factor=simplify_factor,
        keep_every_feature=keep_every_feature,
        work_dir=work_dir,
        keep_intermediate=keep_intermediate,
    )
    point_archive = _layer_archive(
        points,
        work_dir / f"{layer_names[1]}.pmtiles",
        layer=layer_names[1],
        zoom=points_zoom,
        max_tile_bytes=max_tile_bytes,
        max_compressed_bytes=max_compressed_bytes,
        drop_rate=drop_rate,
        simplify_factor=simplify_factor,
        keep_every_feature=keep_every_feature,
        work_dir=work_dir,
        keep_intermediate=keep_intermediate,
        class_rank=rank,
    )

    _pyramid(
        [
            f"{points_zoom[0]}-{points_zoom[1]}:{point_archive}:{layer_names[1]}",
            f"{poly_zoom[0]}-{poly_zoom[1]}:{poly_archive}:{layer_names[0]}",
        ],
        output_path,
    )

    size_mb = output_path.stat().st_size / 1e6
    print(
        f"Wrote {output_path} ({size_mb:.1f} MB) with tylertoo in "
        f"{time.perf_counter() - started:.0f}s of tiling"
    )
    if not keep_intermediate:
        # The per-layer archives and overviews are inputs to the join, not outputs;
        # leaving them beside the dashboard archive would accumulate hundreds of MB
        # per build (the tippecanoe path deletes its temp dir the same way).
        shutil.rmtree(work_dir, ignore_errors=True)
    return output_path


def build_pmtiles_shared_geometry(parquet_path: Path | str, output_path: Path | str, **kwargs) -> Path:
    """Build the shared base archive both dashboard modes render their grey lakes from."""
    return build_pmtiles(
        parquet_path,
        output_path,
        property_columns=SHARED_GEOMETRY_TILE_PROPERTIES,
        point_property_columns=SHARED_GEOMETRY_POINT_PROPERTIES,
        **kwargs,
    )


def build_pmtiles_historical_drained(
    parquet_path: Path | str,
    output_path: Path | str,
    break_year_column: str = "date_break_year",
    **kwargs,
) -> Path:
    """Build the historical drained-lakes overlay: every lake with a break, every zoom.

    The overlay exists because the base archive thins its lakes at low zoom; this one
    keeps every feature, so ``keep_every_feature`` disables both the cap and the
    density budget (the equivalent of ``NRT_MONTHLY_TIPPECANOE_ARGS``).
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
        keep_every_feature=True,
        **kwargs,
    )


def _month_parquet(
    month_rows: pd.DataFrame,
    geom_by_id: Mapping[str, bytes],
    output_path: Path,
    *,
    columns: Sequence[str],
    id_column: str,
    geometry_template: bytes | None,
) -> Path:
    """Write one month's drained lakes -- properties plus geometry -- as GeoParquet."""
    keep = [c for c in columns if c in month_rows.columns]
    ids = month_rows[id_column].astype(str)
    table = pa.Table.from_pandas(month_rows[keep].reset_index(drop=True), preserve_index=False)
    table = table.append_column(
        GEOMETRY_COLUMN,
        pa.array([geom_by_id[gid] for gid in ids], type=pa.binary()),
    )
    table = _sanitize(table, keep)
    if geometry_template is None:
        raise ValueError("the geometry parquet carries no 'geo' metadata; tylertoo cannot read it")
    geo = json.loads(geometry_template)
    geo["columns"][GEOMETRY_COLUMN]["geometry_types"] = ["Polygon", "MultiPolygon"]
    table = table.replace_schema_metadata({b"geo": json.dumps(geo).encode()})
    pq.write_table(table, output_path, compression="zstd")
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
    """Build one PMTiles archive of a month's NRT results per analysis month, with tylertoo.

    Same three layers as the tippecanoe build -- ``drained``, ``drained_points`` and
    ``scored`` -- and the same per-layer budgets, which is the whole difficulty here:

    * ``drained``/``drained_points`` keep **every** feature (``tile_size_limit=0``,
      ``drop_rate=1``): a dropped drained lake is a lake missing from the map.
    * ``scored`` holds ~1.8 M lakes and is thinned to the dense-layer cap.

    tippecanoe could only express that with two invocations plus ``tile-join -pk``.
    Here each layer is tiled on its own and ``pyramid`` joins them **with no size caps
    of its own**, so it copies tiles and merges layers without re-thinning -- the
    per-layer budgets survive by construction, exactly as ``-pk`` made them survive.
    A joined tile may therefore exceed the dense cap, which is also what ``-pk`` did.

    Args:
        breaks_parquet: Aggregated NRT breaks table (``nrt_monthly_drain_breaks.parquet``).
        geometry_parquet: Lake table carrying ``id_column`` + geometry.
        output_dir: Directory to write ``nrt_<month>_drainage.pmtiles`` into.
        months: Months to build (``YYYY-MM``); defaults to every month in the table.
        property_columns: Columns baked onto the drained layers.
        tippecanoe_args: Accepted for signature compatibility; only the "no limit"
            pair is honoured, and that is already how this builder runs.
        tippecanoe_bin: Accepted for signature compatibility; unused.
        keep_geojsonl: Keep the prepared parquets next to the output (there is no
            GeoJSONL any more).
        month_column: Column naming the month.
        id_column: Column naming the lake id.
        drain_threshold: ``water_residual`` threshold for rows with no
            ``drainage_confidence`` (see ``drained_mask``).
        poly_max_zoom: Highest zoom for the polygon layers.
        run_parquet_by_month: ``{month: full NRT run parquet}``; a month listed here gets
            the ``scored`` layer.
        scored_property_columns: Columns baked onto the scored lakes.

    Returns:
        ``{month: pmtiles_path}`` for the months actually built.
    """
    breaks_parquet = Path(breaks_parquet)
    geometry_parquet = Path(geometry_parquet)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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

    # A row that is not a drainage detection must not get in: every feature in this
    # tileset is styled and hovered as a lake that drained in its month.
    before = len(breaks)
    breaks = breaks[drained_mask(breaks, drain_threshold=drain_threshold)]
    if len(breaks) != before:
        print(f"Dropped {before - len(breaks)} non-drained row(s) of {before} from {breaks_parquet.name}")
    if breaks.empty:
        raise ValueError(f"No drained lakes in {breaks_parquet} for months={months}")

    # One lake can drain in several months; dedupe within a month.
    breaks = breaks.drop_duplicates(subset=[month_column, id_column], keep="last")

    wanted_ids = set(breaks[id_column].astype(str))
    _tylertoo()  # fail on a missing/too-old package before the geometry scan
    print(
        f"Collecting geometries for {len(wanted_ids)} lakes from {geometry_parquet} "
        f"(tylertoo {tiler_version()})..."
    )
    geom_by_id = _collect_geometries(geometry_parquet, wanted_ids, id_column=id_column)
    print(f"Found geometries for {len(geom_by_id)}/{len(wanted_ids)} lakes")
    if not geom_by_id:
        raise ValueError(f"No geometries in {geometry_parquet} matched ids from {breaks_parquet}")

    geometry_template = (pq.ParquetFile(geometry_parquet).schema_arrow.metadata or {}).get(b"geo")
    poly_zoom, points_zoom = point_poly_zoom_ranges(max_zoom=poly_max_zoom)
    keep_columns = [c for c in property_columns if c in breaks.columns]
    outputs: dict[str, Path] = {}

    for month, month_rows in breaks.groupby(month_column, sort=True):
        month_rows = month_rows[month_rows[id_column].astype(str).isin(geom_by_id)]
        if month_rows.empty:
            print(f"[{month}] no lakes with geometry, skipping")
            continue

        output_path = output_dir / nrt_monthly_tiles_filename(str(month))
        work_dir = work_directory(output_path)
        run_parquet = run_parquets.get(str(month))

        # Drained layers: every feature, at every zoom.
        month_parquet = _month_parquet(
            month_rows,
            geom_by_id,
            work_dir / "drained_raw.parquet",
            columns=keep_columns,
            id_column=id_column,
            geometry_template=geometry_template,
        )
        drained = prepare_parquet(
            month_parquet,
            work_dir / "drained.parquet",
            columns=keep_columns,
            sort=True,
        )
        drained_points = centroid_parquet(
            drained,
            work_dir / "drained_points.parquet",
            id_column=id_column,
            columns=keep_columns,
        )
        print(f"[{month}] tiling {month_rows.shape[0]} drained lake(s)...")
        points_archive = _layer_archive(
            drained_points,
            work_dir / "drained_points.pmtiles",
            layer="drained_points",
            zoom=points_zoom,
            max_tile_bytes=0,
            max_compressed_bytes=0,
            drop_rate=1.0,
            simplify_factor=DENSE_SIMPLIFY_FACTOR,
            keep_every_feature=True,
            work_dir=work_dir,
            keep_intermediate=keep_geojsonl,
        )
        drained_archive = _layer_archive(
            drained,
            work_dir / "drained.pmtiles",
            layer="drained",
            zoom=poly_zoom,
            max_tile_bytes=0,
            max_compressed_bytes=0,
            drop_rate=1.0,
            simplify_factor=DENSE_SIMPLIFY_FACTOR,
            keep_every_feature=True,
            work_dir=work_dir,
            keep_intermediate=keep_geojsonl,
        )
        bands = [
            f"{points_zoom[0]}-{points_zoom[1]}:{points_archive}:drained_points",
            f"{poly_zoom[0]}-{poly_zoom[1]}:{drained_archive}:drained",
        ]

        if run_parquet:
            # Streamed row group by row group and filtered before any WKB is parsed,
            # so the ~3 GB run parquet never lands in memory and the unscored lakes
            # cost only the filter.
            print(f"[{month}] baking '{NRT_SCORED_LAYER}' layer from {run_parquet.name}...")
            scored = prepare_parquet(
                run_parquet,
                work_dir / "scored.parquet",
                columns=scored_property_columns,
                row_filter=nrt_scored_rows,
                sort=True,
            )
            scored_archive = _layer_archive(
                scored,
                work_dir / "scored.pmtiles",
                layer=NRT_SCORED_LAYER,
                zoom=poly_zoom,
                max_tile_bytes=TILE_BYTE_CAP,
                max_compressed_bytes=COMPRESSED_TILE_CAP,
                drop_rate=DENSE_DROP_RATE,
                simplify_factor=DENSE_SIMPLIFY_FACTOR,
                keep_every_feature=False,
                work_dir=work_dir,
                keep_intermediate=keep_geojsonl,
            )
            bands.append(f"{poly_zoom[0]}-{poly_zoom[1]}:{scored_archive}:{NRT_SCORED_LAYER}")

        # No caps on the join: each band was already thinned with its own budget, and
        # re-applying one here would drop drained lakes the separate build exists to
        # protect (that is what `-pk` bought in the tippecanoe path).
        _pyramid(bands, output_path)

        if not keep_geojsonl:
            shutil.rmtree(work_dir, ignore_errors=True)

        size_mb = output_path.stat().st_size / 1e6
        print(f"[{month}] wrote {output_path.name} ({size_mb:.1f} MB)")
        outputs[str(month)] = output_path

    return outputs


__all__ = [
    "COMPRESSED_TILE_CAP",
    "DENSE_DROP_RATE",
    "DENSE_SIMPLIFY_FACTOR",
    "GEOMETRY_COLUMN",
    "ID_COLUMN",
    "REQUIRED_TYLERTOO",
    "TILE_BYTE_CAP",
    "build_pmtiles",
    "build_pmtiles_historical_drained",
    "build_pmtiles_nrt_monthly",
    "build_pmtiles_shared_geometry",
    "centroid_parquet",
    "find_gpio",
    "prepare_parquet",
    "tiler_version",
    "work_directory",
]
