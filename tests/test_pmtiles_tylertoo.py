"""Tests for the tylertoo tiling engine and its dispatch from ``pmtiles_build``."""

import importlib.util
import json

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import pytest
import shapely
from shapely.geometry import Polygon

from water_timeseries.utils import pmtiles_build
from water_timeseries.utils.pmtiles_build import tiler_engine
from water_timeseries.utils.pmtiles_build_tylertoo import (
    REQUIRED_TYLERTOO,
    _tylertoo,
    centroid_parquet,
    prepare_parquet,
    tiler_version,
    work_directory,
)
from water_timeseries.utils.pmtiles_reader import read_pmtiles_metadata

HAS_TYLERTOO = importlib.util.find_spec("tylertoo") is not None


def lakes_fixture(tmp_path, count: int = 3):
    """A tiny GeoParquet with the real schema's column names and CRS."""
    polygons = []
    rows = []
    for index in range(count):
        lon = -160.0 + index * 0.5
        polygons.append(Polygon([(lon, 66.0), (lon + 0.4, 66.0), (lon + 0.4, 66.4), (lon, 66.4)]))
        rows.append(
            {
                "id_geohash": f"lake{index}",
                "Area_start_ha": 10.0 + index,
                "Area_end_ha": 5.0 + index,
                "NetChange_ha": -5.0,
                "NetChange_perc": -50.0,
                "date_break_year": None if index else 2020.0,
                "unused_column": "drop me",
            }
        )
    gdf = gpd.GeoDataFrame(rows, geometry=polygons, crs="EPSG:4326")
    path = tmp_path / "lakes.parquet"
    gdf.to_parquet(path)
    return path


def test_tiler_engine_defaults_to_tylertoo(monkeypatch):
    monkeypatch.delenv("WTS_TILER", raising=False)
    assert tiler_engine() == "tylertoo"


def test_tiler_engine_honours_the_escape_hatch(monkeypatch):
    monkeypatch.setenv("WTS_TILER", "tippecanoe")
    assert tiler_engine() == "tippecanoe"


def test_tiler_engine_rejects_an_unknown_engine(monkeypatch):
    monkeypatch.setenv("WTS_TILER", "mapnik")
    with pytest.raises(ValueError, match="WTS_TILER"):
        tiler_engine()


@pytest.mark.skipif(not HAS_TYLERTOO, reason="tylertoo is not installed")
def test_installed_tylertoo_meets_the_version_floor():
    """The joins need pyramid() in the wheel, which arrived in 0.9.2."""
    assert _tylertoo() is not None
    assert tiler_version() and REQUIRED_TYLERTOO == "0.9.2"


def test_an_old_tylertoo_is_refused_with_the_upgrade_hint(monkeypatch):
    monkeypatch.setattr("water_timeseries.utils.pmtiles_build_tylertoo.metadata.version", lambda _name: "0.8.0")
    _tylertoo.cache_clear()
    tiler_version.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="too old"):
            _tylertoo()
    finally:
        _tylertoo.cache_clear()
        tiler_version.cache_clear()


def test_work_directory_follows_the_env_var(tmp_path, monkeypatch):
    """The intermediates are ~2-3x the source table; on a network mount they belong on local disk."""
    monkeypatch.setenv("WTS_TILER_WORK_DIR", str(tmp_path / "local"))
    output = tmp_path / "tiles" / "lakes.pmtiles"
    output.parent.mkdir()
    assert work_directory(output) == tmp_path / "local" / "lakes.tylertoo"
    assert work_directory(output).is_dir()

    monkeypatch.delenv("WTS_TILER_WORK_DIR")
    assert work_directory(output) == output.parent / "lakes.tylertoo"


def test_prepare_parquet_keeps_only_requested_columns_and_filtered_rows(tmp_path):
    source = lakes_fixture(tmp_path, count=4)
    prepared = prepare_parquet(
        source,
        tmp_path / "prepared.parquet",
        columns=["id_geohash", "Area_start_ha", "date_break_year"],
        row_filter=lambda df: df["date_break_year"].notna(),
        sort=False,
    )
    table = pq.read_table(prepared)
    assert table.column_names == ["id_geohash", "Area_start_ha", "date_break_year", "geometry"]
    assert table.num_rows == 1, "row_filter must drop rows before any tile work"
    metadata = table.schema.metadata or {}
    assert b"geo" in metadata, "the geo metadata is what lets tylertoo read the file"
    assert json.loads(metadata[b"geo"])["primary_column"] == "geometry"


def test_prepare_parquet_renders_datetimes_as_strings(tmp_path):
    source = lakes_fixture(tmp_path, count=2)
    gdf = gpd.read_parquet(source)
    gdf["date_break"] = pd.to_datetime(gdf["date_break_year"], errors="coerce")
    gdf.to_parquet(source)

    prepared = prepare_parquet(source, tmp_path / "prepared.parquet", columns=["date_break"], sort=False)
    table = pq.read_table(prepared)
    assert str(table.schema.field("date_break").type) == "string"
    # A date the tooltip can print: the raw cast carried microseconds
    # ("2025-08-01 00:00:00.000000"), which is not a hover value.
    values = [v for v in table.column("date_break").to_pylist() if v]
    assert values and all(len(v) == 10 and v[4] == "-" and v[7] == "-" for v in values), values


def test_centroid_parquet_writes_points_in_lon_lat(tmp_path):
    source = lakes_fixture(tmp_path)
    prepared = prepare_parquet(
        source,
        tmp_path / "prepared.parquet",
        columns=["id_geohash"],
        sort=False,
    )
    points = centroid_parquet(prepared, tmp_path / "centroids.parquet")
    table = pq.read_table(points)
    assert table.num_rows == 3
    geo = json.loads((table.schema.metadata or {})[b"geo"])
    assert geo["columns"]["geometry"]["geometry_types"] == ["Point"]

    first = shapely.from_wkb(table.column("geometry")[0].as_py())
    assert first.geom_type == "Point"
    assert -161 < first.x < -159 and 65 < first.y < 67


def test_centroid_parquet_derives_the_change_class(tmp_path):
    """The dot layer carries the class the feature budget ranks by."""
    source = lakes_fixture(tmp_path)
    prepared = prepare_parquet(
        source,
        tmp_path / "prepared.parquet",
        columns=["id_geohash", "date_break_year"],
        sort=False,
    )
    points = centroid_parquet(prepared, tmp_path / "centroids.parquet", class_from="date_break_year")
    table = pq.read_table(points)

    assert "change_class" in table.column_names
    classes = table.column("change_class").to_pylist()
    # The fixture sets date_break_year on the first lake only.
    assert classes == ["drained", "stable", "stable"]
    # The ranking column is not lifted into the tiles as well.
    assert "date_break_year" not in table.column_names


def test_centroid_parquet_threshold_marks_only_detections(tmp_path):
    """With a threshold, a present-but-low value is not a detection.

    NRT bakes `drainage_confidence` 0 for a lake the run evaluated and found
    stable, so "non-null" would rank every scored lake as drained.
    """
    source = lakes_fixture(tmp_path)
    prepared = prepare_parquet(
        source,
        tmp_path / "prepared.parquet",
        columns=["id_geohash", "Area_start_ha"],
        sort=False,
    )
    points = centroid_parquet(
        prepared,
        tmp_path / "centroids.parquet",
        class_from="Area_start_ha",
        class_threshold=11.0,
    )
    classes = pq.read_table(points).column("change_class").to_pylist()
    # The fixture's Area_start_ha is 10, 11, 12.
    assert classes == ["stable", "drained", "drained"]


def test_centroid_parquet_without_a_class_column_is_unchanged(tmp_path):
    source = lakes_fixture(tmp_path)
    prepared = prepare_parquet(source, tmp_path / "prepared.parquet", columns=["id_geohash"], sort=False)
    points = centroid_parquet(prepared, tmp_path / "centroids.parquet")
    assert pq.read_table(points).column_names == ["id_geohash", "geometry"]


def test_class_ranking_needs_the_tylertoo_engine(tmp_path, monkeypatch):
    """tippecanoe has no rank column, so asking for one must fail loudly."""
    monkeypatch.setenv("WTS_TILER", "tippecanoe")
    monkeypatch.setattr(pmtiles_build, "find_tippecanoe", lambda: "/usr/bin/tippecanoe")

    with pytest.raises(ValueError, match="class_from needs the tylertoo engine"):
        pmtiles_build.build_pmtiles(
            lakes_fixture(tmp_path),
            tmp_path / "lakes.pmtiles",
            class_from="date_break_year",
        )


@pytest.mark.skipif(not HAS_TYLERTOO, reason="tylertoo is not installed")
def test_build_pmtiles_dispatches_to_tylertoo(tmp_path, monkeypatch):
    monkeypatch.delenv("WTS_TILER", raising=False)
    source = lakes_fixture(tmp_path, count=6)
    output = tmp_path / "lakes.pmtiles"

    pmtiles_build.build_pmtiles(
        source,
        output,
        property_columns=["id_geohash", "Area_start_ha"],
        point_property_columns=["id_geohash"],
    )

    assert output.exists() and output.stat().st_size > 0
    metadata = read_pmtiles_metadata(output)
    layers = {layer["id"]: (layer["minzoom"], layer["maxzoom"]) for layer in metadata["vector_layers"]}
    assert layers == {
        "lakes": (pmtiles_build.POINT_POLY_SWITCH_ZOOM - 1, pmtiles_build.TILE_MAX_ZOOM),
        "lakes_points": (0, pmtiles_build.POINT_POLY_SWITCH_ZOOM + 1),
    }, "both layers must be present, overlapping around the switch zoom"
    assert "strategies" not in metadata, "tippecanoe's metadata is gone; no code may read it"
    assert pmtiles_build.archive_bakes_low_zoom_centroids(metadata) is True, (
        "the dashboard must still hand off from dots to polygons: a tylertoo archive "
        "declares the points layer's real zoom band, which is the answer when strategies is absent"
    )


def test_centroid_handoff_is_read_from_declared_zoom_ranges_without_strategies():
    """tylertoo archives carry no strategies; their vector_layers band is the answer."""
    bands = {"vector_layers": [{"id": "lakes", "minzoom": 7, "maxzoom": 14}]}
    assert pmtiles_build.archive_bakes_low_zoom_centroids(
        {**bands, "vector_layers": [*bands["vector_layers"], {"id": "lakes_points", "minzoom": 0, "maxzoom": 9}]}
    )
    assert not pmtiles_build.archive_bakes_low_zoom_centroids(
        {**bands, "vector_layers": [*bands["vector_layers"], {"id": "lakes_points", "minzoom": 0, "maxzoom": 4}]}
    ), "a points band that stops short of the switch zoom cannot back the handoff"
    assert not pmtiles_build.archive_bakes_low_zoom_centroids(bands)


@pytest.mark.skipif(not HAS_TYLERTOO, reason="tylertoo is not installed")
def test_every_zoom_of_each_band_holds_features(tmp_path, monkeypatch):
    """Structure is not coverage: catch a band that is empty at some of its zooms.

    Two real regressions this guards: an overview built with ``mode="partitioning"``
    writes each feature once at its coarsest level, leaving the finer zooms of the band
    blank; and a point grid of exactly 0 collapses every point into the coarsest level.
    """
    pytest.importorskip("pmtiles", reason="per-zoom check needs the pmtiles reader")
    pytest.importorskip("mapbox_vector_tile", reason="per-zoom check needs an MVT decoder")
    import collections
    import gzip

    from mapbox_vector_tile import decode
    from pmtiles.reader import MmapSource, all_tiles

    monkeypatch.delenv("WTS_TILER", raising=False)
    source = lakes_fixture(tmp_path, count=6)
    output = tmp_path / "lakes.pmtiles"
    pmtiles_build.build_pmtiles(source, output, property_columns=["id_geohash"])

    seen = collections.defaultdict(set)
    with output.open("rb") as handle:
        for (zoom, _x, _y), data in all_tiles(MmapSource(handle)):
            for layer in decode(gzip.decompress(data)):
                seen[layer].add(zoom)

    poly_zooms = set(range(pmtiles_build.POINT_POLY_SWITCH_ZOOM - 1, pmtiles_build.TILE_MAX_ZOOM + 1))
    point_zooms = set(range(pmtiles_build.POINT_POLY_SWITCH_ZOOM + 2))
    assert poly_zooms <= seen["lakes"], f"lakes missing at {sorted(poly_zooms - seen['lakes'])}"
    assert point_zooms <= seen["lakes_points"], f"lakes_points missing at {sorted(point_zooms - seen['lakes_points'])}"


@pytest.mark.skipif(not HAS_TYLERTOO, reason="tylertoo is not installed")
def test_nrt_monthly_keeps_three_layers_with_their_own_budgets(tmp_path, monkeypatch):
    """The NRT archive needs drained + drained_points (keep everything) and scored."""
    monkeypatch.delenv("WTS_TILER", raising=False)

    geometry = lakes_fixture(tmp_path, count=4)
    breaks = pd.DataFrame(
        {
            "analysis_month": ["2026-07"] * 4,
            "id_geohash": [f"lake{i}" for i in range(4)],
            "drainage_confidence": [1.0, 2.0, pd.NA, pd.NA],
            "water_change_perc": [-70.0, -65.0, -1.0, -1.0],
        }
    )
    breaks_path = tmp_path / "breaks.parquet"
    breaks.to_parquet(breaks_path)

    run = gpd.read_parquet(geometry)
    run["date"] = pd.to_datetime(["2026-07-01", "2026-07-01", pd.NaT, pd.NaT])
    run["water_observed_absolute"] = [3.0, 4.0, 10.0, 11.0]
    run_path = tmp_path / "run.parquet"
    run.to_parquet(run_path)

    out_dir = tmp_path / "tiles"
    outputs = pmtiles_build.build_pmtiles_nrt_monthly(
        breaks_path,
        geometry,
        out_dir,
        months=["2026-07"],
        run_parquet_by_month={"2026-07": run_path},
    )

    archive = outputs["2026-07"]
    assert archive.name == "nrt_2026-07_drainage.pmtiles"
    metadata = read_pmtiles_metadata(archive)
    layers = {layer["id"]: (layer["minzoom"], layer["maxzoom"]) for layer in metadata["vector_layers"]}
    assert layers == {
        "drained": (pmtiles_build.POINT_POLY_SWITCH_ZOOM - 1, pmtiles_build.TILE_MAX_ZOOM),
        "drained_points": (0, pmtiles_build.POINT_POLY_SWITCH_ZOOM + 1),
        "scored": (pmtiles_build.POINT_POLY_SWITCH_ZOOM - 1, pmtiles_build.TILE_MAX_ZOOM),
    }, "all three layers must be present, each in its own zoom band"
