def test_build_pmtiles_map_returns_folium_map():
    import folium

    from water_timeseries.map_utils import build_pmtiles_map

    m = build_pmtiles_map("https://example.com/lakes.pmtiles")
    assert isinstance(m, folium.Map)
    # PMTiles child should be present
    children = list(m._children.values())
    assert any("pmtiles" in str(type(c)).lower() for c in children)


def test_inject_css_uses_st_html_and_falls_back(monkeypatch):
    """A stylesheet goes in through st.html (hoisted to <head>), not the body."""
    import streamlit as st

    from water_timeseries.dashboard import html_block

    calls: dict = {}
    monkeypatch.setattr(st, "html", lambda text: calls.setdefault("html", text), raising=False)
    monkeypatch.setattr(
        st, "markdown", lambda *args, **kwargs: calls.setdefault("markdown", (args, kwargs)), raising=False
    )

    html_block.inject_css("body { color: red; }")
    assert calls["html"] == "<style>body { color: red; }</style>"
    assert "markdown" not in calls, "st.html must win when the release has it"

    # Older Streamlit: the style element lands in the body instead.
    monkeypatch.delattr(st, "html", raising=False)
    calls.clear()
    html_block.inject_css("body { color: red; }")
    args, kwargs = calls["markdown"]
    assert args[0] == "<style>body { color: red; }</style>"
    assert kwargs["unsafe_allow_html"] is True


def test_high_confidence_month_counts_only_counts_level_three():
    """The month radio names the high-confidence shortlist, not every detection.

    A month's breaks table holds every detection (hundreds of thousands), so a
    total is unreadable; confidence 3 is the class the map draws red.
    """
    import pandas as pd

    from water_timeseries.dashboard.map_viewer import high_confidence_month_counts

    breaks = pd.DataFrame(
        {
            "analysis_month": ["2026-07", "2026-07", "2026-07", "2026-08", "2026-08"],
            "drainage_confidence": [3, 3, 1, 2, 3],
        }
    )
    counts = high_confidence_month_counts(breaks)
    assert counts.to_dict() == {"2026-07": 2, "2026-08": 1}

    # A table with no confidence column (historical backfill) counts nothing.
    assert high_confidence_month_counts(breaks.drop(columns=["drainage_confidence"])).empty
    # Null confidences never count.
    nulls = pd.DataFrame({"analysis_month": ["2026-09"], "drainage_confidence": [None]})
    assert high_confidence_month_counts(nulls).empty


def test_build_pmtiles_map_with_drained_ids():
    import folium

    from water_timeseries.map_utils import build_pmtiles_map

    drained_ids = ["geohash1", "geohash2"]
    m = build_pmtiles_map("https://example.com/lakes.pmtiles", drained_ids=drained_ids)
    assert isinstance(m, folium.Map)
    children = list(m._children.values())

    # Find the PMTilesMapLibreLayer child
    lake_layer = None
    for c in children:
        if "pmtiles" in str(type(c)).lower():
            lake_layer = c
            break

    assert lake_layer is not None
    # Let's inspect the style passed to PMTilesMapLibreLayer
    style = getattr(lake_layer, "style", None)
    assert style is not None
    assert "layers" in style

    fill_layer = next(lyr for lyr in style["layers"] if lyr["id"] == "lakes-fill")
    line_layer = next(lyr for lyr in style["layers"] if lyr["id"] == "lakes-line")

    # Check that fill-color is a match expression with drained_ids
    fill_color = fill_layer["paint"]["fill-color"]
    assert fill_color[0] == "match"
    assert fill_color[1] == ["get", "id_geohash"]
    assert fill_color[2] == drained_ids
    assert fill_color[3] == "#d73027"

    # Check that line-color is a match expression with drained_ids
    line_color = line_layer["paint"]["line-color"]
    assert line_color[0] == "match"
    assert line_color[1] == ["get", "id_geohash"]
    assert line_color[2] == drained_ids
    assert line_color[3] == "#7f0000"


def test_resolve_pmtiles_url_passthrough():
    from water_timeseries.map_utils import resolve_pmtiles_url

    url = "https://storage.googleapis.com/bucket/lakes.pmtiles"
    assert resolve_pmtiles_url(url) == url


def _pmtiles_style_layers(m):
    """Return the MapLibre style layers of the PMTiles child layer of a folium map."""
    for child in m._children.values():
        if "pmtiles" in str(type(child)).lower():
            return child.style["layers"]
    raise AssertionError("No PMTiles layer found on the map")


def test_build_pmtiles_map_without_selection_has_no_highlight():
    from water_timeseries.map_utils import build_pmtiles_map

    m = build_pmtiles_map("https://example.com/lakes.pmtiles")
    layer_ids = [lyr["id"] for lyr in _pmtiles_style_layers(m)]
    assert "lakes-line-selected" not in layer_ids


def test_build_pmtiles_map_highlights_selected_lake():
    from water_timeseries.map_utils import build_pmtiles_map

    selected_id = "bd7jm4wqnb0h"
    m = build_pmtiles_map("https://example.com/lakes.pmtiles", selected_id=selected_id)
    layers = _pmtiles_style_layers(m)
    layer_ids = [lyr["id"] for lyr in layers]

    # Casing below the red core, and both on top of every other layer.
    assert layer_ids[-2:] == ["lakes-line-selected-casing", "lakes-line-selected"]

    highlight = layers[-1]
    assert highlight["type"] == "line"
    assert highlight["filter"] == ["==", ["get", "id_geohash"], selected_id]
    assert highlight["paint"]["line-color"] == "#ff2d2d"


def test_build_pmtiles_map_highlight_respects_id_column():
    from water_timeseries.map_utils import build_pmtiles_map

    m = build_pmtiles_map(
        "https://example.com/lakes.pmtiles",
        selected_id="lake-42",
        id_column="lake_id",
    )
    highlight = _pmtiles_style_layers(m)[-1]
    assert highlight["filter"] == ["==", ["get", "lake_id"], "lake-42"]


def test_build_pmtiles_map_highlight_survives_hide_stable_lakes():
    """The highlight carries its own filter, so hiding stable lakes can't drop it."""
    from water_timeseries.map_utils import build_pmtiles_map

    selected_id = "bd7jm4wqnb0h"
    m = build_pmtiles_map(
        "https://example.com/lakes.pmtiles",
        viz_configuration_name="drainage_year",
        hide_stable_lakes=True,
        selected_id=selected_id,
    )
    layers = {lyr["id"]: lyr for lyr in _pmtiles_style_layers(m)}

    # Stable lakes are their own grey layer now, so hiding them drops that layer
    # rather than filtering the coloured one.
    assert "lakes-stable-fill" not in layers
    assert layers["lakes-line-selected"]["filter"] == ["==", ["get", "id_geohash"], selected_id]


def test_map_viewer_keeps_gs_uri_intact():
    """A gs:// archive must not be normalized to a local path (issue #224)."""
    from water_timeseries.dashboard.map_viewer import MapViewer

    uri = "gs://bucket/dashboard_nrt/DW_NRT_2026-06_allGeoms_v3.pmtiles"
    viewer = MapViewer(pmtiles_file=uri, map_backend="pmtiles")

    assert str(viewer.pmtiles_file) == uri
    from water_timeseries.map_utils import resolve_pmtiles_url

    assert resolve_pmtiles_url(str(viewer.pmtiles_file)).startswith("https://storage.googleapis.com/bucket/")


def test_default_nrt_tiles_dir_skips_remote_pmtiles(tmp_path, monkeypatch):
    """Remote archives must not be probed as local sibling directories."""
    from water_timeseries.dashboard import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app, "_REPO_ROOT", tmp_path)
    assert app._resolve_default_nrt_tiles_dir("gs://bucket/nrt/lakes.pmtiles") is None
