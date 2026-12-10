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


def test_dataset_availability_uses_the_index_not_the_id_list(dw_test_dataset):
    """Membership must not materialise the 4 M-id list: the coordinate index answers it.

    `id in dataset.object_ids_` builds the whole list (~1.2 s and a few hundred MB
    on the pan-Arctic store) and then scans it, and the dashboard runs the check
    for two datasets on every rerun.
    """
    from water_timeseries.dataset import DWDataset
    from water_timeseries.utils.dashboard import check_dataset_availability, check_dataset_availability_ds_raw

    ds = DWDataset(dw_test_dataset)
    present = str(dw_test_dataset.id_geohash.values[0])

    assert check_dataset_availability(ds, present) is True
    assert check_dataset_availability(ds, "zzzzzzzzzzzz") is False
    assert check_dataset_availability_ds_raw(dw_test_dataset, present) is True
    assert check_dataset_availability_ds_raw(dw_test_dataset, "zzzzzzzzzzzz") is False
    assert check_dataset_availability(None, present) is False

    # has_object short-circuits through the index, so the id list is never built.
    assert ds.__dict__.get("_object_ids_cache") is None, "has_object built the full id list"

    # ...and when something does ask for it, it is built once.
    first = ds.object_ids_
    assert ds.object_ids_ is first
    assert len(first) == len(dw_test_dataset.id_geohash)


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
    """The drained ids ride on the overlay layers' filter, not a match expression.

    Carting the id list inside four ``["match", …]`` paint expressions serialized
    it four times into the page; the layers below carry one filter each instead.
    The markers that used to be added here are gone -- they were one
    ``CircleMarker`` per drained lake (up to ~60k) carrying a ``folium.Icon``,
    which is not a CircleMarker option and made the map fail to serialize.
    """
    import folium

    from water_timeseries.map_utils import build_pmtiles_map

    drained_ids = ["b7g4rf3n3x43", "b7g6d4zhynr0"]
    m = build_pmtiles_map("https://example.com/lakes.pmtiles", viz_configuration_name="drainage_year", drained_ids=drained_ids)

    assert isinstance(m, folium.Map)
    # No per-lake marker group: the overlay layers draw the drained lakes.
    assert not [c for c in m._children.values() if isinstance(c, folium.FeatureGroup)]

    lake_layer = next(c for c in m._children.values() if "pmtiles" in str(type(c)).lower())
    layers = {layer["id"]: layer for layer in lake_layer.style["layers"]}

    # The base layers paint a constant colour...
    assert isinstance(layers["lakes-fill"]["paint"]["fill-color"], str)
    # ...and the drained lakes come from their own layers, filtered by id.
    expected = ["in", ["get", "id_geohash"], ["literal", drained_ids]]
    for layer_id in ("lakes-fill-drained", "lakes-line-drained"):
        assert layers[layer_id]["filter"] == expected, layer_id

    # Below the switch zoom the same selection is drawn as dots: polygons there
    # are sub-pixel, and the heatmap click lands on a zoomed-out view.
    dots = layers["lakes-points-drained"]
    assert dots["filter"] == expected
    assert dots["maxzoom"] == layers["lakes-points"]["maxzoom"]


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
