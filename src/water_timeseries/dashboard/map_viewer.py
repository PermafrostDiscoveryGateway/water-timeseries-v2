"""Map Viewer dashboard component using Streamlit for mapping."""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pygeohash
import streamlit as st
from loguru import logger
from streamlit_folium import st_folium

from water_timeseries.dashboard.analytics import render_google_analytics
from water_timeseries.dashboard.modes import render_mode_switcher
from water_timeseries.dashboard.share_state import (
    adopt_live_view,
    apply_theme_param,
    apply_url_state_once,
    render_copy_link_button,
    render_state_bridge,
    set_desired_view,
    share_button_enabled,
    sync_flag_param,
    update_live_view,
)
from water_timeseries.dashboard.tutorial_popup import show_help_button, show_tutorial_popup
from water_timeseries.dataset import DWDataset, JRCDataset
from water_timeseries.downloader import EarthEngineDownloader
from water_timeseries.map_utils import (
    geohash_to_human_readable_name,
    pmtiles_has_layer,
    resolve_nrt_monthly_tiles_url,
)
from water_timeseries.utils.dashboard import (
    check_dataset_availability,
    check_dataset_availability_ds_raw,
    dw_tooltip_info,
    load_dataset,
    load_lake_polygon_cached,
    load_xarray_dataset_cached,
    plot_time_series_data,
)
from water_timeseries.utils.earthengine import (
    cached_get_rioxarray_ds_from_lake,
    cached_visualize_cube,
    get_unique_dates_from_xee_ds,
    initialize_earth_engine,
)
from water_timeseries.utils.io import is_remote_path, load_vector_dataset
from water_timeseries.utils.map_styling import (
    format_tooltip_columns,
    get_colored_style_function,
    get_default_style_function,
)
from water_timeseries.utils.nrt_postprocessing import drained_mask
from water_timeseries.utils.pmtiles_build import NRT_SCORED_LAYER
from water_timeseries.utils.visualization import (
    DEFAULT_HOVER_COLUMNS,
    get_legend_html_net_change,
)

# Initialize Earth Engine when credentials are available
_ee_project = os.environ.get("EE_PROJECT") or None


# Lake-scope labels shared by the sidebar radio and the heatmap flip.
SHOW_ALL = "Show all"
SHOW_DRAINED = "Show drained only"

# Zoom the map returns to when the selected month changes: far enough out to see
# the region's drained lakes as a whole, which is the question a month change
# asks ("what happened that month?"), not the lake that was open before.
REGIONAL_OVERVIEW_ZOOM = 6

def _init_ee() -> None:
    try:
        env_token = os.environ.get("EARTHENGINE_TOKEN")
        if env_token:
            print("setting up EE with EARTHENGINE_TOKEN env var")
            initialize_earth_engine(project=_ee_project)
            return
        try:
            secret_token = st.secrets.get("EARTHENGINE_TOKEN")
            if secret_token:
                print("setting up EE with EARTHENGINE_TOKEN from Streamlit secrets")
                os.environ["EARTHENGINE_TOKEN"] = secret_token
                project = _ee_project or st.secrets.get("EE_PROJECT")
                initialize_earth_engine(project=project)
                return
        except Exception:  # noqa: BLE001
            pass
        print("setting up EE with credentials file")
        initialize_earth_engine(project=_ee_project)
    except Exception as exc:  # noqa: BLE001
        print(f"Earth Engine initialization failed: {exc}")


_init_ee()


class MapViewer:
    """Interactive map viewer for GeoDataFrames using Streamlit.

    Features:
    - Display GeoDataFrame on an interactive map (high performance for large datasets)
    - Hover tooltips showing feature attributes
    - Click to select features and store their id_geohash value
    - Supports multiple backends: folium, pmtiles
    """

    def __init__(
        self,
        gdf: gpd.GeoDataFrame | None = None,
        parquet_path: Path | str | None = None,
        geometry_column: str = "geometry",
        id_column: str = "id_geohash",
        hover_columns: list[str] | None = None,
        map_center: dict | None = None,
        zoom: int = 10,
        map_backend: str = "folium",  # "folium" or "pmtiles"
        max_features: int | None = None,  # Limit features for faster loading
        pmtiles_file: Path | str | None = None,
        pmtiles_url: str | None = None,
        drained_gdf: gpd.GeoDataFrame | None = None,
        drained_label: str | None = None,
        show_main_layer: bool = True,
        viz_configuration_name: str | None = "drainage_year",
        hide_stable_lakes: bool = False,
        hidden_nrt_categories: frozenset[str] | None = None,
        logger=None,
    ):
        """Initialize the MapViewer.

        Args:
            gdf: GeoDataFrame to display. If None, will load from parquet_path.
            parquet_path: Path to parquet file to load as GeoDataFrame.
            geometry_column: Name of the geometry column in the GeoDataFrame.
            id_column: Name of the column containing unique identifiers.
            hover_columns: List of column names to show on hover. If None, shows all.
            map_center: Dictionary with 'lat' and 'lon' keys for map center.
            zoom: Initial zoom level for the map.
            map_backend: Which mapping backend to use ("folium" or "pmtiles").
            max_features: Maximum number of features to display (for performance).
            pmtiles_file: ``.pmtiles`` archive (vector tiles; fast for millions of lakes).
                Either a local path or a remote ``gs://``/``http(s)://`` URI.
            pmtiles_url: Remote HTTP(S) URL to a ``.pmtiles`` file (e.g. on S3).
            drained_gdf: Optional GeoDataFrame of recently drained lakes to overlay.
            drained_label: Optional label to show in the legend for the drained layer.
            show_main_layer: Whether to show the main layer (gdf) by default. If False, it will be added but initially hidden.
            viz_configuration_name: The visualization configuration name to determine styling and tooltip content.
        """
        self.geometry_column = geometry_column
        self.id_column = id_column
        # Default hover columns if not specified (use from visualization module)
        self.hover_columns = hover_columns or DEFAULT_HOVER_COLUMNS
        self.zoom = zoom
        self.map_center = map_center
        self.map_backend = map_backend  # "folium" or "pmtiles"
        self.max_features = max_features  # Limit features for faster loading
        # Remote URIs (gs://, http(s)://) must stay strings: Path() collapses the
        # double slash to ``gs:/`` and downstream resolution then treats it as a
        # local path. resolve_pmtiles_url() maps the remote form to a URL.
        self.pmtiles_file: Path | str | None = None
        if pmtiles_file:
            self.pmtiles_file = str(pmtiles_file) if is_remote_path(pmtiles_file) else Path(pmtiles_file)
        self.pmtiles_url = pmtiles_url
        self._parquet_path = Path(parquet_path) if parquet_path else None
        self.drained_gdf = drained_gdf
        self.drained_label = drained_label
        self.show_main_layer = show_main_layer
        self.drained_ids: list[str] | None = None
        self.viz_configuration_name = viz_configuration_name
        self.hide_stable_lakes = hide_stable_lakes
        self.hidden_nrt_categories = frozenset(hidden_nrt_categories) if hidden_nrt_categories else frozenset()
        # Optional NRT monthly overlay (nrt_drainage viz only), attached by the
        # dashboard before render(). Preferred: a per-month drained-lakes
        # tileset URL, whose properties are baked at build time. The per-lake
        # dicts below are the fallback for deployments without those tilesets;
        # they travel to the browser inline on every rerun, so they are much
        # more expensive (see build_pmtiles_map).
        self.nrt_monthly_tiles_url: str | None = None
        # Whether that tileset also holds the month's prediction for every lake
        # it scored, not just the drained ones -- only months with a full NRT
        # run do (see NRT_SCORED_LAYER).
        self.nrt_monthly_has_scored: bool = False
        self.historical_drained_tiles_url: str | None = None
        self.nrt_confidence_by_id: dict[str, int | None] | None = None
        self.nrt_tooltip_overrides: dict[str, dict] | None = None

        use_pmtiles = map_backend == "pmtiles" or pmtiles_file or pmtiles_url
        if use_pmtiles and map_backend != "pmtiles":
            self.map_backend = "pmtiles"

        # Load vector data when needed (folium or drained-layer merges)
        if gdf is not None:
            self.gdf = gdf
        elif parquet_path is not None and self.map_backend != "pmtiles":
            self.gdf = self._load_parquet(parquet_path)
        elif parquet_path is not None:
            self.gdf = None  # lazy load for NRT overlay only
        elif use_pmtiles:
            self.gdf = None
        else:
            raise ValueError("Either gdf, parquet_path, or pmtiles_file/pmtiles_url must be provided")

        # Initialize session state for storing selected id_geohash
        if "selected_geohash" not in st.session_state:
            st.session_state.selected_geohash = None
        if "selected_geohash_readable" not in st.session_state:
            st.session_state.selected_geohash_readable = None
        if "clicked_features" not in st.session_state:
            st.session_state.clicked_features = []

    def _load_parquet(self, path: Path | str) -> gpd.GeoDataFrame:
        """Load a GeoDataFrame from a parquet file.

        Args:
            path: Path to the parquet file.

        Returns:
            GeoDataFrame loaded from parquet.
        """
        logger.info(f"Loading GeoDataFrame from parquet: {path}")
        # Use the utility function to load the vector dataset

        # TODO: perhaps with caching for performance
        gdf = load_vector_dataset(path)

        # Ensure the geometry column is properly set
        if self.geometry_column in gdf.columns:
            gdf = gdf.set_geometry(self.geometry_column)

        # Set CRS if not already set
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=4326)

        # Filter out rows with invalid/empty geometries
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
        gdf.sort_values(by="Area_start_ha", ascending=False, inplace=True)

        return gdf

    def _ensure_gdf(self) -> gpd.GeoDataFrame:
        """Load GeoDataFrame from parquet when required (e.g. NRT overlay)."""
        if self.gdf is not None:
            return self.gdf
        if self._parquet_path is None:
            raise ValueError("parquet_path is required to load lake attributes for overlays")
        self.gdf = self._load_parquet(self._parquet_path)
        return self.gdf

    def load_drained_gdf(self, drained_ids: list[str]) -> gpd.GeoDataFrame:
        """Load only the subset of geometries for drained_ids using parquet filters."""
        if not drained_ids:
            return gpd.GeoDataFrame(columns=[self.id_column], geometry=[])

        if self.gdf is not None:
            return self.gdf[self.gdf[self.id_column].isin(drained_ids)].copy()

        if self._parquet_path is None:
            raise ValueError("parquet_path is required to load lake attributes for overlays")

        gdf = gpd.read_parquet(self._parquet_path, filters=[(self.id_column, "in", list(drained_ids))])

        if self.geometry_column in gdf.columns:
            gdf = gdf.set_geometry(self.geometry_column)
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=4326)

        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
        return gdf

    def find_lake_id_at_point(self, lat: float, lng: float) -> str | None:
        """Find the lake containing a clicked point without loading the full parquet.

        Since ``id_geohash`` encodes the lake's location, a geohash-prefix range
        filter on the ID column prunes the parquet read to the click's
        neighborhood (the precision-4 cell of the click plus its 8 neighbors,
        ~40x20 km each) before running the exact point-in-polygon test.
        """
        from shapely.geometry import Point

        click_point = Point(lng, lat)

        if self.gdf is not None and not self.gdf.empty:
            sindex = self.gdf.sindex
            possible_idx = list(sindex.intersection((lng, lat, lng, lat)))
            matching = self.gdf.iloc[possible_idx]
            matching = matching[matching.geometry.contains(click_point)]
            return matching.iloc[0][self.id_column] if not matching.empty else None

        if self._parquet_path is None:
            return None

        # Precision-4 geohash cells are 0.352 deg lon x 0.176 deg lat; offsetting
        # by one cell in each direction yields the 3x3 neighborhood prefixes.
        prefixes = set()
        for dlat in (-0.176, 0.0, 0.176):
            for dlng in (-0.352, 0.0, 0.352):
                p_lat = max(-90.0, min(90.0, lat + dlat))
                p_lng = ((lng + dlng + 180.0) % 360.0) - 180.0
                prefixes.add(pygeohash.encode(p_lat, p_lng, precision=4))

        # 'z' is the last character of the geohash base32 alphabet, so padding
        # with 'z' gives an inclusive upper bound for each prefix range.
        filters = [[(self.id_column, ">=", p), (self.id_column, "<=", p + "z" * 8)] for p in sorted(prefixes)]
        try:
            candidates = gpd.read_parquet(self._parquet_path, filters=filters)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Spatial-fallback parquet lookup failed: {e}")
            return None

        if candidates.empty:
            return None
        if candidates.crs is None:
            candidates = candidates.set_crs(epsg=4326)
        matching = candidates[candidates.geometry.notna() & candidates.geometry.contains(click_point)]
        return matching.iloc[0][self.id_column] if not matching.empty else None

    def render(self) -> str | None:
        """Render the interactive map in Streamlit using the selected backend.

        Returns:
            The selected id_geohash value if a feature was clicked, None otherwise.
        """
        # st.subheader("Interactive Map Viewer")

        logger.info(f"Map Backend: {self.map_backend}")
        if self.map_backend == "pmtiles":
            return self._render_pmtiles(viz_configuration_name=self.viz_configuration_name)

        gdf = self._ensure_gdf()

        # Get valid indices (after filtering out invalid geometries)
        valid_mask = gdf.geometry.notna() & ~gdf.geometry.is_empty
        valid_gdf = gdf[valid_mask].copy()

        # Apply sampling if max_features specified (for faster loading)
        if self.max_features and len(valid_gdf) > self.max_features:
            valid_gdf = valid_gdf.head(n=self.max_features).reset_index(drop=True)
            logger.info(f"Sampling applied: showing {self.max_features} of {len(gdf)} features")
            st.caption(f"Showing largest {self.max_features} of {len(gdf)} features (use max_features to change)")

        # Ensure geometry is in proper shapely format
        valid_gdf = valid_gdf.reset_index(drop=True)

        if len(valid_gdf) == 0:
            logger.warning("No valid geometries found in GeoDataFrame")
            st.warning("No valid geometries found.")
            return None

        # Default: use folium
        return self._render_folium(
            valid_gdf,
            layer_column=getattr(self, "layer_column", None),
            viz_configuration_name=self.viz_configuration_name,
        )

    def _render_pmtiles(
        self,
        # valid_gdf: gpd.GeoDataFrame,
        viz_configuration_name: str | None = "drainage_year",
    ) -> str | None:
        """Render MapLibre map backed by PMTiles (viewport tile loading)."""
        from water_timeseries.map_utils import (
            build_pmtiles_map,
            pmtiles_has_low_zoom_centroids,
            resolve_pmtiles_url,
        )

        st.caption("Click a lake to show interactive water area timeseries plots below. \n")
        logger.info("PMTiles map view rendered")

        pmtiles_source = self.pmtiles_url or (str(self.pmtiles_file) if self.pmtiles_file else None)
        # A month tileset is looked up first and, when one resolves, it is the
        # whole map (see build_pmtiles_map), so a base archive is optional then.
        if not pmtiles_source and not self.nrt_monthly_tiles_url:
            st.error("No pmtiles_file or pmtiles_url provided, and no monthly tileset found.")
            logger.error("No PMTiles source provided")
            return None

        if self.pmtiles_file:
            logger.info(f"Using PMTiles file: {self.pmtiles_file}")
            # st.caption(f"Tiles: `{self.pmtiles_file}`")

        pmtiles_url = resolve_pmtiles_url(pmtiles_source) if pmtiles_source else None
        logger.info(f"PMTiles url: {pmtiles_url}")

        # Whether this archive holds centroids below the switch zoom decides
        # whether the style hands off to them there or keeps drawing polygons;
        # read it off the archive so a rebuild needs no config change.
        base_has_centroids = pmtiles_has_low_zoom_centroids(pmtiles_source) if pmtiles_source else False
        if pmtiles_source and not base_has_centroids:
            logger.info(
                "PMTiles archive bakes no usable centroids below the switch zoom; "
                "drawing base lake polygons at every zoom instead"
            )

        # # Determine center of map (lat, lon)
        # if self.map_center is None:
        #     center = [66.5, -164.1]  # Default fallback center
        #     logger.info("Using default map center")
        # else:
        #     center = [self.map_center.get("lat", 0), self.map_center.get("lon", 0)]
        #     logger.info(f"Using provided map center: lat={center[0]}, lon={center[1]}")
        center = [self.map_center.get("lat", 65.5), self.map_center.get("lon", -164.1)]
        logger.info(f"Using provided map center: lat={center[0]}, lon={center[1]}")

        drained_ids = getattr(self, "drained_ids", None) or None
        if drained_ids is not None:
            logger.info(f"Drained data overlay: {len(drained_ids)} lakes")
        logger.info("Setting up map")
        tooltip = None
        m = build_pmtiles_map(
            pmtiles_url,
            center=tuple(center),
            zoom_start=self.zoom,
            drained_ids=drained_ids,
            viz_configuration_name=viz_configuration_name,
            tooltip=tooltip,
            hide_stable_lakes=self.hide_stable_lakes,
            drained_label=getattr(self, "drained_label", None),
            hidden_categories=self.hidden_nrt_categories,
            nrt_confidence_by_id=self.nrt_confidence_by_id,
            nrt_tooltip_overrides=self.nrt_tooltip_overrides,
            nrt_monthly_tiles_url=self.nrt_monthly_tiles_url,
            nrt_monthly_has_scored=self.nrt_monthly_has_scored,
            historical_drained_tiles_url=self.historical_drained_tiles_url,
            selected_id=st.session_state.get("selected_geohash"),
            id_column=self.id_column,
            base_has_centroids=base_has_centroids,
        )

        # Render the map and get click data. This is the streamlit-folium
        # component call: it serializes `m` to HTML and round-trips it to the
        # browser iframe.
        map_data = st_folium(
            m,
            width="100%",
            height=600,
            key="map_viewer_pmtiles",
            returned_objects=[
                "last_active_drawing",
                "last_object_clicked",
                "last_object_clicked_tooltip",
                "last_clicked",
                "center",
                "zoom",
            ],
        )

        # Track the user's live view (feeds the shareable URL, not map construction)
        update_live_view(map_data.get("center"), map_data.get("zoom"))

        # The click fields below echo the *last* click the frontend map widget saw,
        # unchanged across reruns that weren't triggered by a new click (e.g. our
        # own st.rerun() after clearing the selection). Comparing clicked_id against
        # selected_geohash can't tell "stale echo of an old click" apart from "user
        # clicked the same lake again", so track the raw click signature instead.
        raw_click_signature = (
            str(map_data.get("last_object_clicked")),
            str(map_data.get("last_active_drawing")),
            str(map_data.get("last_object_clicked_tooltip")),
            str(map_data.get("last_clicked")),
        )
        is_new_click_event = raw_click_signature != st.session_state.get("_last_raw_click_signature_pmtiles")
        st.session_state["_last_raw_click_signature_pmtiles"] = raw_click_signature

        # Extract clicked feature's id_geohash for time-series lookup
        clicked_id = None
        clicked_data = map_data.get("last_object_clicked")
        if clicked_data and "properties" in clicked_data:
            clicked_id = clicked_data["properties"].get(self.id_column)

        if not clicked_id:
            clicked_active = map_data.get("last_active_drawing")
            if clicked_active and "properties" in clicked_active:
                clicked_id = clicked_active["properties"].get(self.id_column)

        if not clicked_id:
            clicked_tooltip = map_data.get("last_object_clicked_tooltip")
            if clicked_tooltip:
                import re

                match = re.search(r"id_geohash.*?(?:>|:|\s|^)([a-zA-Z0-9]{12})", clicked_tooltip, re.DOTALL)
                if match:
                    clicked_id = match.group(1)
                else:
                    match = re.search(r"\b([a-z0-9]{12})\b", clicked_tooltip)
                    if match:
                        clicked_id = match.group(1)

        # Fallback spatial search: check map click coordinates
        if not clicked_id and map_data:
            clicked_map = map_data.get("last_clicked")
            if clicked_map:
                lat = clicked_map.get("lat")
                lng = clicked_map.get("lng")
                if lat is not None and lng is not None:
                    clicked_id = self.find_lake_id_at_point(lat, lng)
                    if clicked_id:
                        logger.info(f"Found lake via spatial search: {clicked_id}")
                        clicked_lat, clicked_lon = pygeohash.decode(clicked_id)
                        set_desired_view(clicked_lat, clicked_lon, 12)
                        st.session_state["_centered_selection"] = clicked_id
                        logger.info(f"Clicked on lake {clicked_id} and coordinate {clicked_lat} {clicked_lon}")

        # Update session state only if this is a genuinely new click event
        if clicked_id and is_new_click_event:
            st.session_state.selected_geohash = clicked_id
            st.query_params["selected_lake"] = clicked_id
            logger.info(f"New lake selected: {clicked_id}")

            clicked_lat, clicked_lon = pygeohash.decode(clicked_id)
            set_desired_view(clicked_lat, clicked_lon, 12)
            st.session_state["_centered_selection"] = clicked_id
            logger.info(f"Clicked on lake {clicked_id} and coodinate {clicked_lat} {clicked_lon}")
            if clicked_id not in st.session_state.get("clicked_features", []):
                if "clicked_features" not in st.session_state:
                    st.session_state.clicked_features = []
                st.session_state.clicked_features.append(clicked_id)
            logger.info(
                f"Added {clicked_id} to clicked_features list (total: {len(st.session_state.clicked_features)})"
            )
            logger.info(f"Reload map and center to lake {clicked_id}")
            st.rerun()

        return st.session_state.get("selected_geohash")

    # TODO: create configuration option
    def _render_folium(
        self,
        valid_gdf: gpd.GeoDataFrame,
        layer_column: str | None = None,
        viz_configuration_name: str | None = "drainage_year",
    ) -> str | None:
        """Render using folium with optional layer selection.

        Args:
            valid_gdf: The GeoDataFrame to render.
            layer_column: Column name to split into separate layers. Each unique
                         value becomes a toggleable layer. If None, shows single layer.

        Returns:
            The selected id_geohash value if a feature was clicked, None otherwise.
        """
        print("Using Folium map backend")
        # Determine center of map
        if self.map_center is None:
            centroid = valid_gdf.geometry.unary_union.centroid
            center = [centroid.y, centroid.x]  # [lat, lon]
        else:
            center = [self.map_center.get("lat", 0), self.map_center.get("lon", 0)]

        # folium names its built-in base layer after the lowercased tile string,
        # so the layer control reads "openstreetmap"; add it by hand to spell it out.
        m = folium.Map(location=center, zoom_start=self.zoom, tiles=None)
        folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)

        # # Add tile layers using utility function

        # Add WMS layer for permafrost data
        wms_url = "https://maps.awi.de/services/common/permafrost/ows"
        tcvis_tile_layer = folium.WmsTileLayer(
            url=wms_url,
            name="TCVIS Landsat Trends 2005-2024 (AWI)",
            styles="composite",
            transparent=True,
            overlay=False,
            layers="tcvis",
        )
        tile_layer_darkmatter = folium.TileLayer("CartoDB.DarkMatter", name="Dark Matter (CartoDB)")
        tile_layer_esriworld = folium.TileLayer("Esri.WorldImagery", name="ESRI World Imagery")

        tooltip_columns = None

        if viz_configuration_name == "drainage_year":
            # Create style function based on whether NetChange_perc column exists
            if "water_residual" in valid_gdf.columns:
                # add tile layers
                tcvis_tile_layer.add_to(m)
                tile_layer_esriworld.add_to(m)
                tile_layer_darkmatter.add_to(m)

                style_function = get_colored_style_function(
                    color_column="date_break_year",
                    vmin=2017,
                    vmax=2025,
                    colormap=plt.cm.Reds,
                    edge_weight=2,
                    fill_opacity=0.8,
                    edge_color="#dddddd",
                )

                # Format tooltip columns using utility function
                # Include Area columns for full tooltip display
                tooltip_columns = [
                    ("pre_break_median", "Water area before break [ha]:", "{:.2f}", ""),
                    ("post_break_median", "Water area after break [ha]:", "{:.2f}", ""),
                ]
            else:
                style_function = get_default_style_function()

        else:
            style_function = get_default_style_function()

        valid_gdf = _sanitize_geojson_properties(valid_gdf)
        valid_gdf, fields_to_show, aliases_to_show = format_tooltip_columns(
            valid_gdf,
            id_column=self.id_column,
            tooltip_columns=tooltip_columns,
        )

        folium.GeoJson(
            valid_gdf,
            name="Lakes",
            show=self.show_main_layer,
            style_function=style_function,
            tooltip=folium.GeoJsonTooltip(
                fields=fields_to_show,
                aliases=aliases_to_show,
            ),
        ).add_to(m)

        drained_gdf = getattr(self, "drained_gdf", None)
        if drained_gdf is not None and len(drained_gdf) > 0:
            drained_gdf = drained_gdf[drained_gdf.geometry.notna() & ~drained_gdf.geometry.is_empty].copy()
            if len(drained_gdf) > 0:
                drained_gdf = _sanitize_geojson_properties(drained_gdf)
                drained_tooltip_columns = [
                    ("water_residual", "Water residual:", "{:.2f}", ""),
                    ("water_observed", "Observed water:", "{:.2f}", ""),
                    ("water_predicted", "Predicted water:", "{:.2f}", ""),
                ]
                drained_gdf, drained_fields, drained_aliases = format_tooltip_columns(
                    drained_gdf,
                    id_column=self.id_column,
                    tooltip_columns=drained_tooltip_columns,
                )
                drained_label = getattr(self, "drained_label", None)
                drained_layer_name = "Drained last month"
                if drained_label:
                    drained_layer_name = f"{drained_layer_name} ({drained_label})"
                folium.GeoJson(
                    drained_gdf,
                    name=drained_layer_name,
                    style_function=get_default_style_function(
                        fill_color="#d73027",
                        edge_color="#7f0000",
                        edge_weight=2,
                        fill_opacity=0.5,
                    ),
                    tooltip=folium.GeoJsonTooltip(
                        fields=drained_fields,
                        aliases=drained_aliases,
                    ),
                ).add_to(m)

                # -----------------------------------------------

        # Outline the current selection on top of everything else, so it stays
        # identifiable after the map re-centers on it. Loaded by id rather than
        # taken from valid_gdf, which may have been sampled down by max_features.
        selected_id = st.session_state.get("selected_geohash")
        if selected_id:
            try:
                selected_gdf = self.load_drained_gdf([selected_id])
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Could not load geometry for selected lake {selected_id}: {e}")
                selected_gdf = None
            if selected_gdf is not None and len(selected_gdf) > 0:
                selected_geojson = _sanitize_geojson_properties(selected_gdf)
                # Dark casing under a red core, so the outline reads over the
                # red end of the net-change ramp as well as over pale lakes.
                for edge_color, edge_weight in (("#1a1a1a", 7), ("#ff2d2d", 3)):
                    folium.GeoJson(
                        selected_geojson,
                        name="Selected lake",
                        style_function=get_default_style_function(
                            fill_color="#ff2d2d",
                            edge_color=edge_color,
                            edge_weight=edge_weight,
                            fill_opacity=0.0,
                        ),
                        # The layer sits above the lakes, so let hover/click
                        # fall through to the feature underneath it.
                        interactive=False,
                        control=False,
                    ).add_to(m)

        folium.LayerControl().add_to(m)

        m.get_root().html.add_child(folium.Element(get_legend_html_net_change()))

        # Render the map and get click data
        # Note: returned_objects includes 'last_active_drawing' for click detection
        result = st_folium(
            m,
            height=600,
            width="100%",
            key="map_viewer",
            returned_objects=["last_active_drawing", "center", "zoom"],
        )
        # Track the user's live view (feeds the shareable URL, not map construction)
        update_live_view(result.get("center"), result.get("zoom"))

        # Extract id_geohash from clicked feature
        clicked_id = None
        if result and "last_active_drawing" in result:
            clicked_data = result["last_active_drawing"]
            if clicked_data and "properties" in clicked_data:
                clicked_id = clicked_data["properties"].get(self.id_column)

        # `last_active_drawing` echoes the last click unchanged across reruns that
        # weren't triggered by a new click (e.g. our own st.rerun() after clearing
        # the selection), so track the raw signature rather than diffing against
        # selected_geohash directly -- see the matching fix in _render_pmtiles.
        raw_click_signature = str(result.get("last_active_drawing")) if result else None
        is_new_click_event = raw_click_signature != st.session_state.get("_last_raw_click_signature_folium")
        st.session_state["_last_raw_click_signature_folium"] = raw_click_signature

        # Update session state only if this is a genuinely new click event
        if clicked_id and is_new_click_event:
            st.session_state.selected_geohash = clicked_id
            st.query_params["selected_lake"] = clicked_id
            if clicked_id not in st.session_state.clicked_features:
                st.session_state.clicked_features.append(clicked_id)

            st.rerun()

        return None

    def get_selected_geohash(self) -> str | None:
        """Get the currently selected geohash from session state.

        Returns:
            The selected id_geohash value or None.
        """
        return st.session_state.get("selected_geohash")

    def get_clicked_features(self) -> list[str]:
        """Get list of all clicked features.

        Returns:
            List of clicked id_geohash values.
        """
        return st.session_state.get("clicked_features", [])

    def clear_selection(self) -> None:
        """Clear the current selection.

        Removes the currently selected geohash from the session state,
        allowing the user to make a new selection.
        """
        if "selected_lake" in st.query_params:
            logger.info(f"Dropping ID {st.session_state.selected_geohash} from selection")
            st.query_params.pop("selected_lake", None)
        st.session_state.pop("selected_geohash", None)
        st.session_state.pop("selected_geohash_readable", None)
        st.session_state.pop("_pmtiles_last_rerun", None)
        st.session_state.pop("_centered_selection", None)

    def _fix_current_view(self) -> None:
        """Fix the current map view (center and zoom) in session state.

        This is useful for preserving the map view across reruns.
        """
        if "map_center" not in st.session_state:
            st.session_state.map_center = self.map_center or {"lat": 66.5, "lon": -164.1}
        if "zoom_level" not in st.session_state:
            st.session_state.zoom_level = self.zoom


def high_confidence_month_counts(breaks: pd.DataFrame, level: int = 3) -> pd.Series:
    """Rows per ``analysis_month`` at ``drainage_confidence == level``.

    What the NRT month radio counts. The table holds every detection, and a month
    can carry hundreds of thousands of them, so a total is not a number a reader
    can act on -- the high-confidence class is the one the map already colours
    red, and it is the shortlist worth naming.

    A table without the confidence column (historical rows backfilled into the
    same parquet) counts nothing: those rows were never scored.
    """
    if breaks is None or breaks.empty or "analysis_month" not in breaks.columns:
        return pd.Series(dtype="int64")
    if "drainage_confidence" not in breaks.columns:
        return pd.Series(dtype="int64")
    confidence = pd.to_numeric(breaks["drainage_confidence"], errors="coerce")
    return breaks.loc[confidence == level, "analysis_month"].value_counts()


def _sanitize_geojson_properties(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Convert non-JSON-serializable values (e.g., Timestamp) to strings."""
    sanitized = gdf.copy()
    geometry_col = sanitized.geometry.name

    datetime_cols = sanitized.select_dtypes(include=["datetime", "datetimetz"]).columns
    for col in datetime_cols:
        if col != geometry_col:
            sanitized[col] = sanitized[col].astype(str)

    object_cols = sanitized.select_dtypes(include=["object"]).columns
    for col in object_cols:
        if col == geometry_col:
            continue
        sanitized[col] = sanitized[col].apply(
            lambda value: (
                pd.to_datetime(value).isoformat() if isinstance(value, (pd.Timestamp, np.datetime64)) else value
            )
        )

    return sanitized


_MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _render_drain_heatmap(
    precomputed_counts: pd.DataFrame,
    precomputed_breaks: pd.DataFrame | None,
    container=None,
    selected_month: str | None = None,  #'YYYY-MM'
) -> None:
    """Render an interactive month × year heatmap of drained lake counts.

    Args:
        precomputed_counts: DataFrame with columns ``analysis_month`` and
            ``drained_lake_count``.
        precomputed_breaks: Optional per-lake detail DataFrame.
        container: Streamlit container to render into (e.g. ``st.sidebar``).
            Defaults to the main content area (``st``).
    """
    c = container if container is not None else st

    c.caption("Click a cell to pre-select that month below.")

    # Parse analysis_month ("YYYY-MM") into numeric year/month
    df = precomputed_counts.copy()
    df["year"] = df["analysis_month"].str[:4].astype(int)
    df["month"] = df["analysis_month"].str[5:7].astype(int)

    pivot = df.pivot_table(index="year", columns="month", values="drained_lake_count", fill_value=0)
    pivot = pivot.sort_index(ascending=False)  # newest year at top

    years = pivot.index.tolist()
    months_in_data = pivot.columns.tolist()
    month_labels = [_MONTH_NAMES[m - 1] for m in months_in_data]

    z_values = pivot.values.tolist()
    text_values = [[str(int(v)) if v > 0 else "" for v in row] for row in pivot.values]

    # Build flat lists for the invisible scatter overlay (the only way to capture
    # single-click events in Streamlit – go.Heatmap cells are not selectable points).
    scatter_x: list = []
    scatter_y: list = []
    scatter_color: list = []
    scatter_custom: list = []
    scatter_text: list = []
    for year in years:
        for mi, month in enumerate(months_in_data):
            count = int(pivot.at[year, month])
            scatter_x.append(month_labels[mi])
            scatter_y.append(str(year))
            scatter_color.append(count)
            scatter_custom.append(f"{year}-{month:02d}")
            scatter_text.append(str(count) if count > 0 else "")

    fig = go.Figure()

    # Layer 1: heatmap for colour fill and axis labels
    fig.add_trace(
        go.Heatmap(
            z=z_values,
            x=month_labels,
            y=[str(y) for y in years],
            colorscale="Blues",
            text=text_values,
            texttemplate="%{text}",
            hovertemplate="<b>%{y} – %{x}</b><br>Lakes drained: %{z}<extra></extra>",
            colorbar={"title": "n", "thickness": 10, "len": 0.8},
            xgap=2,
            ygap=2,
        )
    )

    # Layer 2: invisible scatter squares – these fire selection events on click
    fig.add_trace(
        go.Scatter(
            x=scatter_x,
            y=scatter_y,
            mode="markers",
            marker={
                "symbol": "square",
                "size": 22,
                "opacity": 0.01,  # effectively invisible but still hittable
                "color": scatter_color,
                "colorscale": "Blues",
                "showscale": False,
            },
            customdata=scatter_custom,
            text=scatter_text,
            hovertemplate="<b>%{y} – %{x}</b><br>Lakes drained: %{text}<extra></extra>",
            showlegend=False,
        )
    )

    fig.update_layout(
        xaxis={"side": "bottom", "tickfont": {"size": 10}},
        yaxis={"type": "category", "tickfont": {"size": 10}},
        height=max(200, len(years) * 28 + 80),
        margin={"l": 40, "r": 40, "t": 10, "b": 30},
        plot_bgcolor="rgba(0,0,0,0)",
        dragmode=False,
        # modebar=dict(remove=["toImage", "sendDataToCloud", "editInChartStudio", "hoverCompare", "hoverClosest", "toggleSpikelines", "autoScale2d", "resetScale2d", "zoomIn2d", "zoomOut2d", "pan2d", "select2d", "lasso2d"]),
    )

    # highlighting of month
    if selected_month:
        target_year, target_month_num = selected_month.split("-")
        if int(target_month_num) in months_in_data and int(target_year) in years:
            x_index = months_in_data.index(int(target_month_num))
            y_index = years.index(int(target_year))
            fig.add_shape(
                type="rect",
                xref="x",
                yref="y",
                # -0.5 and +0.5 offsets expand the shape from the center index to the cell boundaries
                x0=x_index - 0.5,
                x1=x_index + 0.5,
                y0=y_index - 0.5,
                y1=y_index + 0.5,
                line={"color": "orange", "width": 2},
                fillcolor="rgba(0,0,0,0)",  # Keep it fully transparent inside
            )
        else:
            logger.warning(f"Selected month {selected_month} not found in heatmap data.")

    # Key is versioned so that incrementing it remounts the widget with no selection state
    heatmap_key = f"drain_heatmap_{st.session_state.get('heatmap_version', 0)}"
    event = c.plotly_chart(
        fig, use_container_width=True, on_select="rerun", key=heatmap_key, config={"displayModeBar": False}
    )

    # Decode click – scatter overlay points carry analysis_month in customdata
    selected_analysis_month: str | None = None
    if event and getattr(event, "selection", None) and event.selection.get("points"):
        pt = event.selection["points"][0]
        # Scatter points store the analysis_month string in customdata
        raw = pt.get("customdata")
        if raw and isinstance(raw, str) and len(raw) == 7:
            selected_analysis_month = raw

    # Only raise the sync flag when the selection actually changes (the Plotly
    # on_select event persists the last clicked point on every rerun, so we must
    # compare against the previously stored value to detect genuine new clicks).
    prev_cell = st.session_state.get("heatmap_selected_cell")
    if selected_analysis_month is not None:
        st.session_state["heatmap_selected_cell"] = selected_analysis_month
        if selected_analysis_month != prev_cell:
            st.session_state["heatmap_sync_dropdown"] = True
            st.rerun()
    selected_analysis_month = st.session_state.get("heatmap_selected_cell")

    if selected_analysis_month:
        try:
            sel_year_disp = int(selected_analysis_month[:4])
            sel_month_disp = int(selected_analysis_month[5:7])
            month_name = _MONTH_NAMES[sel_month_disp - 1]
        except (ValueError, IndexError):
            sel_year_disp, sel_month_disp, month_name = None, None, selected_analysis_month

        count_row = int(
            df.query("analysis_month == @selected_analysis_month")["drained_lake_count"].sum() if not df.empty else 0
        )

        c.markdown(f"**{month_name} {sel_year_disp}** — {count_row} drained")

        if count_row > 0 and precomputed_breaks is not None:
            month_breaks = precomputed_breaks.query("analysis_month == @selected_analysis_month").copy()
            if not month_breaks.empty:
                # --------------------------------------------------------------
                # Build a *display* copy and round the two numeric columns.
                # --------------------------------------------------------------
                display_cols = [
                    col
                    for col in [
                        "id_geohash",
                        "water_residual",
                        "water_observed",
                        "water_predicted",
                        "date",
                        "water_change_ha",
                        "water_change_perc",
                    ]
                    if col in month_breaks.columns
                ]

                # Work on a copy so the original data stays unchanged.
                df_show = month_breaks[display_cols].reset_index(drop=True).copy()

                # Simple rounding – keep only two decimals.
                if "water_change_ha" in df_show.columns:
                    df_show["water_change_ha"] = df_show["water_change_ha"].round(2)
                if "water_change_perc" in df_show.columns:
                    df_show["water_change_perc"] = df_show["water_change_perc"].round(2)

                # Sort and rename for UI display.
                if "water_change_ha" in month_breaks.columns:
                    df_show = df_show.sort_values("water_change_ha", ascending=True).rename(
                        columns={
                            "water_change_ha": "Water Change [ha]",
                            "water_change_perc": "Water Change [%]",
                        }
                    )
                elif "water_residual" in month_breaks.columns:
                    df_show = df_show.sort_values("water_residual", ascending=True).rename(
                        columns={"water_residual": "Water Residual [%]"}
                    )

                # Reset index so the ranking starts at 1 (as before).
                df_show.reset_index(drop=True, inplace=True)
                df_show.index += 1

                # Show the (rounded) DataFrame.
                dataframe_selection = c.dataframe(
                    df_show.rename(columns={"id_geohash": "Lake ID"}),
                    width="content",
                    on_select="rerun",
                    selection_mode="single-row",
                )
                if dataframe_selection:
                    selection_row_index = (
                        dataframe_selection["selection"]["rows"][0]
                        if dataframe_selection["selection"]["rows"]
                        else None
                    )
                    drained_id = (
                        df_show.iloc[selection_row_index]["id_geohash"] if selection_row_index is not None else None
                    )

                    # extract the lake id and set params
                    if drained_id:
                        logger.info(f"Selected row from heatmap table: {dataframe_selection}")
                        logger.info(f"Selected Lake ID: {drained_id}. Jumping to selected lake!")
                        st.session_state.selected_geohash = drained_id
                        st.session_state.clicked_features.append(drained_id)
                        st.query_params["selected_lake"] = drained_id
                        drained_lat, drained_lon = pygeohash.decode(drained_id)
                        set_desired_view(drained_lat, drained_lon, 12)
                        st.session_state["_centered_selection"] = drained_id

        # dummy deactivate clear selection button
        if False:
            if c.button("✖ Clear selection", key="clear_heatmap_sel"):
                st.session_state.pop("heatmap_selected_cell", None)
                st.session_state.pop("heatmap_sync_dropdown", None)
                # Bump version so the chart remounts with no internal selection state
                st.session_state["heatmap_version"] = st.session_state.get("heatmap_version", 0) + 1
                st.rerun()


# Columns the dashboard reads off the monthly breaks table. The file carries 27,
# including the WKB geometry (geometry comes from the lake table, never from here)
# and nine `water_*` series the monthly tilesets bake; these five are what the
# views themselves touch. Reading five columns instead of 27 is most of the load.
NRT_BREAKS_COLUMNS: tuple[str, ...] = (
    "id_geohash",
    "date",
    "analysis_month",
    "drainage_confidence",
    "water_residual",
)


def _read_breaks_parquet(source: str | Path) -> pd.DataFrame:
    """Read the monthly breaks table, pruned to :data:`NRT_BREAKS_COLUMNS`.

    Falls back to a full read when the file does not carry one of the columns
    (an older export, or a per-month table with a different schema) -- pandas
    raises ``ValueError`` for an unknown column name.
    """
    import pyarrow.parquet as pq

    from water_timeseries.utils.io import is_remote_path

    kwargs: dict = {}
    if not is_remote_path(str(source)):
        names = pq.ParquetFile(source).schema_arrow.names
        kwargs["columns"] = [c for c in NRT_BREAKS_COLUMNS if c in names]
    try:
        return pd.read_parquet(source, **kwargs)
    except ValueError:
        return pd.read_parquet(source)


def _load_precomputed_nrt_raw(
    precomputed_nrt_dir: Path | str | None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load pre-computed NRT monthly results from *precomputed_nrt_dir*.

    Returns ``(counts_df, breaks_df)`` where either may be ``None`` if the
    corresponding file does not exist.
    """
    if precomputed_nrt_dir is None:
        return None, None

    import fsspec
    from loguru import logger

    from water_timeseries.utils.io import is_remote_path

    path_str = str(precomputed_nrt_dir)
    is_remote = is_remote_path(path_str)

    counts_df: pd.DataFrame | None = None
    breaks_df: pd.DataFrame | None = None

    if path_str.endswith(".parquet"):
        try:
            logger.info(f"Loading single pre-computed breaks file from {path_str}")
            breaks_df = _read_breaks_parquet(path_str)

            # Ensure "analysis_month" column exists if missing
            if "analysis_month" not in breaks_df.columns:
                if "date" in breaks_df.columns:
                    breaks_df["analysis_month"] = pd.to_datetime(breaks_df["date"]).dt.strftime("%Y-%m")
                elif "date_break" in breaks_df.columns:
                    breaks_df["analysis_month"] = pd.to_datetime(breaks_df["date_break"]).dt.strftime("%Y-%m")
                else:
                    breaks_df["analysis_month"] = "2026-06"  # Default fallback

            if "id_geohash" not in breaks_df.columns and breaks_df.index.name == "id_geohash":
                breaks_df = breaks_df.reset_index()

            if "analysis_month" in breaks_df.columns:
                counts_df = (
                    breaks_df.query("drainage_confidence > 0")
                    .groupby("analysis_month")
                    .size()
                    .reset_index(name="drained_lake_count")
                )

            return counts_df, breaks_df
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to load single pre-computed breaks file: {e}")
            return None, None

    # Handle directory loading (local or remote)
    if is_remote:
        # Use fsspec for remote directory paths
        try:
            counts_url = path_str.rstrip("/") + "/nrt_monthly_drain_counts.parquet"
            breaks_url = path_str.rstrip("/") + "/nrt_monthly_drain_breaks.parquet"

            fs_counts, counts_path_fs = fsspec.core.url_to_fs(counts_url)
            if fs_counts.exists(counts_path_fs):
                counts_df = pd.read_parquet(counts_url)

            fs_breaks, breaks_path_fs = fsspec.core.url_to_fs(breaks_url)
            if fs_breaks.exists(breaks_path_fs):
                breaks_df = _read_breaks_parquet(breaks_url)

            if breaks_df is None:
                # Try to list files in directory
                fs_dir, dir_path_fs = fsspec.core.url_to_fs(path_str)
                # List files matching nrt_*_drain_breaks.parquet
                all_files = fs_dir.ls(dir_path_fs)
                monthly_files = []
                for f_path in all_files:
                    name = f_path.split("/")[-1]
                    if name.startswith("nrt_") and name.endswith("_drain_breaks.parquet"):
                        # Reconstruct full URL/path
                        full_path = path_str.rstrip("/") + "/" + name
                        monthly_files.append(full_path)

                monthly_files = sorted(monthly_files)
                if monthly_files:
                    logger.info(f"Found {len(monthly_files)} remote NRT monthly files, aggregating...")
                    dfs = []
                    for file_path in monthly_files:
                        try:
                            df = _read_breaks_parquet(file_path)
                            if not df.empty:
                                dfs.append(df)
                        except (OSError, ValueError) as e:
                            logger.warning(f"Failed to read {file_path}: {e}")
                    if dfs:
                        breaks_df = pd.concat(dfs, ignore_index=True)
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to load pre-computed NRT from remote directory {path_str}: {e}")
    else:
        nrt_dir = Path(precomputed_nrt_dir)
        counts_path = nrt_dir / "nrt_monthly_drain_counts.parquet"
        breaks_path = nrt_dir / "nrt_monthly_drain_breaks.parquet"

        if counts_path.exists():
            counts_df = pd.read_parquet(counts_path)

        if breaks_path.exists():
            breaks_df = _read_breaks_parquet(breaks_path)

        if breaks_df is None:
            monthly_files = sorted(nrt_dir.glob("nrt_*_drain_breaks.parquet"))
            if monthly_files:
                logger.info(f"Found {len(monthly_files)} individual NRT monthly files, aggregating...")
                dfs = []
                for file_path in monthly_files:
                    try:
                        df = _read_breaks_parquet(file_path)
                        if not df.empty:
                            dfs.append(df)
                    except (OSError, ValueError) as e:
                        logger.warning(f"Failed to read {file_path}: {e}")
                if dfs:
                    breaks_df = pd.concat(dfs, ignore_index=True)

    if counts_df is None and breaks_df is not None and not breaks_df.empty:
        # Standardize index
        if "id_geohash" not in breaks_df.columns and breaks_df.index.name == "id_geohash":
            breaks_df = breaks_df.reset_index()

        # Ensure analysis_month exists
        if "analysis_month" not in breaks_df.columns:
            if "date" in breaks_df.columns:
                breaks_df["analysis_month"] = pd.to_datetime(breaks_df["date"]).dt.strftime("%Y-%m")
            elif "date_break" in breaks_df.columns:
                breaks_df["analysis_month"] = pd.to_datetime(breaks_df["date_break"]).dt.strftime("%Y-%m")

        if "analysis_month" in breaks_df.columns:
            counts_df = breaks_df.groupby("analysis_month").size().reset_index(name="drained_lake_count")

    return counts_df, breaks_df


@st.cache_resource(show_spinner=False, ttl=3600)
def _load_precomputed_nrt(
    precomputed_nrt_dir: Path | str | None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """The dashboard's pre-computed NRT tables, loaded once per process.

    Two savings over loading them per session:

    * ``st.cache_resource`` keeps the frames for the life of the process, so a new
      tab, a reconnect or a Streamlit session timeout does not re-read 1.6 GB.
      Deliberately not ``st.cache_data``: that returns a copy on every call, and
      copying 2.5 M rows per rerun would trade a load for a memcpy.
    * the detection filter runs here rather than in ``create_app``, so the
      ``drained_mask`` pass over those rows happens once, not once per rerun.

    ``_read_breaks_parquet`` prunes the columns as it reads; see
    :data:`NRT_BREAKS_COLUMNS`. The one-hour TTL bounds the staleness: a newly
    aggregated month appears without a restart, at the price of one 0.8 s re-read.
    """
    counts_df, breaks_df = _load_precomputed_nrt_raw(precomputed_nrt_dir)

    if breaks_df is not None and not breaks_df.empty:
        is_drained = drained_mask(breaks_df)
        if not is_drained.all():
            logger.info(f"Ignoring {(~is_drained).sum()} non-drained row(s) of {len(breaks_df)} in NRT breaks")
            breaks_df = breaks_df[is_drained]

    return counts_df, breaks_df


def create_app(
    data_path: str | Path = "tests/data/lake_polygons.parquet",
    zarr_path: str | Path = "tests/data/lakes_dw_test.zarr",
    zarr_path_jrc: str | Path = "tests/data/lakes_jrc_test.zarr",
    precomputed_nrt_dir: str | Path | None = None,
    offline_mode: bool = False,
    ee_project: str | None = None,
    dw_start_year: int = 2017,
    dw_end_year: int = 2025,
    dw_start_month: int = 6,
    dw_end_month: int = 9,
    viz_configuration_name: str | None = "drainage_year",
    pmtiles_file: str | Path | None = None,
    pmtiles_url: str | None = None,
    nrt_pmtiles_dir: str | Path | None = None,
    drained_pmtiles_file: str | Path | None = None,
    logfile: str | None = None,
    modes: list | None = None,
    active_mode: str | None = None,
):
    """Create the Streamlit app with map viewer.

    Args:
        data_path: Path to the parquet file containing lake polygons.
        zarr_path: Path to the zarr file containing Dynamic World time series data.
        zarr_path_jrc: Path to the zarr file containing JRC time series data.
        precomputed_nrt_dir: Directory containing pre-computed NRT parquet files
            (``nrt_monthly_drain_counts.parquet`` and
            ``nrt_monthly_drain_breaks.parquet``).  When provided, the dashboard
            loads these files instead of running NRT on the fly.
        offline_mode: If True, disables Google Earth Engine download functionality.
            Use when running without internet access or EE authentication.
        ee_project: Google Earth Engine project ID. Required for EE downloads.
        dw_start_year: Start year for Dynamic World time series (inclusive).
        dw_end_year: End year for Dynamic World time series (inclusive).
        dw_start_month: Start month for Dynamic World time series (1-12).
        dw_end_month: End month for Dynamic World time series (1-12).
        viz_configuration_name: Map styling preset.
        pmtiles_file: Path to a ``.pmtiles`` archive (enables fast vector-tile map).
        pmtiles_url: HTTP(S) URL to a hosted ``.pmtiles`` file (e.g. on S3).
        modes: Selectable :class:`~water_timeseries.dashboard.modes.DashboardMode`
            views (Historical / Near Real-Time). The sidebar switcher is hidden
            when fewer than two are available.
        active_mode: Key of the mode currently in effect.
        nrt_pmtiles_dir: Where the per-month NRT drainage tilesets live (local
            directory, ``http(s)://`` prefix or ``gs://`` prefix), as written by
            ``build_pmtiles_nrt_monthly``. When a tileset exists for the
            selected month, the drainage-status overlay is rendered from it
            instead of pushing per-lake values into the browser.
    """

    def _set_center_to_selected():
        """Set the map center to the selected lake's centroid if available."""
        selected_option = st.session_state.get("selected_geohash")
        clicked_lat, clicked_lon = pygeohash.decode(selected_option)
        logger.info(
            f"Setting center map to match lake id: {selected_option} at location ({clicked_lat}, {clicked_lon})"
        )
        set_desired_view(clicked_lat, clicked_lon, 12)
        st.session_state["_centered_selection"] = selected_option

    def _clear_selection():
        st.session_state.pop("selected_geohash", None)
        st.session_state.pop("_centered_selection", None)
        st.query_params.pop("selected_lake", None)
        st.rerun()

    # Disable/Enable JRC data. True to disable
    st.session_state.disable_jrc = True
    if st.session_state.disable_jrc:
        logger.warning("JRC data loading is disabled!")

    # Disable/Enable JRC data. True to disable
    st.session_state.disable_popup_plot = True
    if st.session_state.disable_popup_plot:
        logger.warning("Plot popup disabled!")

    # Force the embed color scheme before any other content renders, if requested.
    apply_theme_param()

    # Restore shared window state from URL (once per session), then adopt the
    # user's live panned/zoomed view so the map is rebuilt where they left it.
    apply_url_state_once()
    adopt_live_view()

    # check if there is a selected lake and jump to it if available
    # (only once per selection, so it doesn't fight a restored or panned view)
    if (
        st.session_state.get("selected_geohash", None)
        and st.session_state.get("_centered_selection") != st.session_state.selected_geohash
    ):
        _set_center_to_selected()

    # Store offline_mode in session state so it's accessible throughout the app
    st.session_state.offline_mode = offline_mode

    # open tutorial
    show_tutorial_popup(config_name=viz_configuration_name)

    # Setup page header
    if viz_configuration_name == "drainage_year":
        dashboard_title = "Lost Lakes: Lake Drainage Drainage Analysis: 2017-2025"
    elif viz_configuration_name == "nrt_drainage":
        dashboard_title = "Lost Lakes: Near Real-Time Lake Drainage: 2017-2025"
    else:
        dashboard_title = "Lost Lakes"
    st.set_page_config(page_title=dashboard_title, page_icon="🗺️", layout="wide")
    render_google_analytics()  # no-op unless GA_MEASUREMENT_ID is set

    st.title("💧 Lost Lakes: Arctic Lake Drainage Explorer")

    st.markdown("""
    - **Hover** over a feature to see its attributes
    - **Click** on a feature to select it and view time series & show latest imagery.
    """)

    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] {
            gap: 0.25rem;
        }
        [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(> div[data-testid="stCheckbox"])
            + [data-testid="stElementContainer"]:has(> div[data-testid="stCheckbox"]) {
            margin-top: -0.75rem;
        }
        [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(div[data-testid="stCaptionContainer"])
            + [data-testid="stElementContainer"]:has(> div[data-testid="stCheckbox"]) {
            margin-top: -0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.sidebar.divider():
        show_help_button(config_name=viz_configuration_name)

    # Copy-link button: copies a URL that restores the exact window state
    # (hidden via show_share=false, e.g. when an embedding parent has its own).
    if share_button_enabled():
        with st.sidebar:
            render_copy_link_button()

    st.sidebar.divider()

    # Switch between the Historical and Near Real-Time datasets. Reruns the app
    # with the other config (see water_timeseries.dashboard.modes).
    if modes:
        render_mode_switcher(modes, active_mode or "", container=st.sidebar)

    # Show offline mode indicator
    if offline_mode:
        st.sidebar.warning(
            "⚠️ Offline mode: Data downloads, timelapse generation, and recent satellite data views are disabled."
        )

    # A monthly tileset is a PMTiles archive too, and in NRT mode it can be the
    # only one (see MapViewer._render_pmtiles): the backend has to switch on it
    # or the month data would be drawn through the folium path.
    use_pmtiles = bool(pmtiles_file or pmtiles_url or nrt_pmtiles_dir)
    map_backend = "pmtiles" if use_pmtiles else "folium"

    # Performance settings for large datasets (defined programmatically, UI removed)
    max_features = None if use_pmtiles else 2000

    # Use function parameters for data paths
    data_path_input = str(data_path)
    zarr_path_input = str(zarr_path)
    zarr_path_jrc_input = str(zarr_path_jrc)
    id_column = "id_geohash"

    if "zoom_level" not in st.session_state:
        st.session_state.zoom_level = 10
    if "map_center" not in st.session_state:
        st.session_state.map_center = {"lat": 66.5, "lon": -164.1}

    # Sync selection from URL query parameters
    if "selected_geohash" not in st.session_state:
        st.session_state.selected_geohash = None
    if "clicked_features" not in st.session_state:
        st.session_state.clicked_features = []

    qp_selected = st.query_params.get("selected_lake")
    if qp_selected:
        selected_id = str(qp_selected)
        if selected_id != st.session_state.selected_geohash:
            st.session_state.selected_geohash = selected_id
            if selected_id not in st.session_state.clicked_features:
                st.session_state.clicked_features.append(selected_id)
            # This sync runs after the _set_center_to_selected() check above,
            # so a fresh page load with ?selected_lake= would otherwise render
            # the default viewport instead of jumping to the lake.
            try:
                qp_lat, qp_lon = pygeohash.decode(selected_id)
            except ValueError:
                logger.warning(f"selected_lake query param is not a valid geohash: {selected_id}")
            else:
                st.session_state.map_center = {"lat": qp_lat, "lon": qp_lon}
                st.session_state.zoom_level = 12

    # Initialize dataset in session state if not already.
    # The zarr handles and lake polygons are NOT loaded here: first paint only
    # needs the PMTiles map, so all data reads are deferred until a lake is
    # selected (see the `if current:` branch below).
    if "dw_dataset" not in st.session_state:
        st.session_state.dw_dataset = None
    if "dw_dataset_raw" not in st.session_state:
        st.session_state.dw_dataset_raw = None
    if "downloaded_dsdw" not in st.session_state:
        st.session_state.downloaded_dsdw = None
    if not st.session_state.disable_jrc:
        if "jrc_dataset" not in st.session_state:
            st.session_state.jrc_dataset = None
        if "jrc_dataset_raw" not in st.session_state:
            st.session_state.jrc_dataset_raw = None
        if "downloaded_dsjrc" not in st.session_state:
            st.session_state.downloaded_dsjrc = None
    if "show_ts_popup" not in st.session_state:
        st.session_state.show_ts_popup = False

    # Load pre-computed NRT results (once per session)
    precomputed_counts, precomputed_breaks = _load_precomputed_nrt(precomputed_nrt_dir)
    st.session_state.precomputed_nrt_counts = precomputed_counts
    st.session_state.precomputed_nrt_breaks = precomputed_breaks
    default_activate_historical = False
    # The breaks table carries a row per lake the month's run scored, not per lake
    # that drained; `_load_precomputed_nrt` keeps only the detections, once.

    # Monthly drainage-status overlay (NRT mode): pick a month of the most
    # recent year in the pre-computed breaks and show that month's drained
    # lakes. Served from the month's own tileset when one was built
    # (``nrt_pmtiles_dir``); otherwise recolored at runtime from the per-lake
    # dicts below via MapLibre feature-state.
    nrt_monthly_tiles_url: str | None = None
    nrt_monthly_has_scored: bool = False
    nrt_confidence_by_id: dict[str, int | None] | None = None
    nrt_tooltip_overrides: dict[str, dict] | None = None

    # Historical mode's equivalent: the ~10k lakes that have a break date, in a
    # tileset small enough to be built with no tile budget. The base archive
    # under it has 4M lakes and is sampled to fit one, which used to take
    # drained lakes off the map along with the rest when zoomed out.
    historical_drained_tiles_url: str | None = None
    if viz_configuration_name == "drainage_year" and drained_pmtiles_file:
        from water_timeseries.map_utils import resolve_pmtiles_url

        try:
            historical_drained_tiles_url = resolve_pmtiles_url(str(drained_pmtiles_file))
            logger.info(f"Historical drained-lakes tiles: {historical_drained_tiles_url}")
        except (FileNotFoundError, OSError) as exc:
            # Not fatal: without it the drained lakes come out of the base
            # archive behind a filter, exactly as they did before.
            logger.warning(f"Historical drained-lakes tileset unavailable ({exc}); using the base archive")
    if (
        viz_configuration_name == "nrt_drainage"
        and precomputed_breaks is not None
        and not precomputed_breaks.empty
        and "analysis_month" in precomputed_breaks.columns
        and "id_geohash" in precomputed_breaks.columns
    ):
        # Months come from the per-lake breaks table, NOT precomputed_counts:
        # the two can cover different month sets, and a month with counts but
        # no per-lake rows would silently color nothing.
        available_conf_months = sorted(precomputed_breaks["analysis_month"].dropna().unique().tolist())
        if available_conf_months:
            latest_year = available_conf_months[-1][:4]
            year_months = [m for m in available_conf_months if m.startswith(latest_year)]
            month_counts = high_confidence_month_counts(precomputed_breaks)

            st.sidebar.divider()
            st.sidebar.subheader(f"Drainage Status {latest_year}")
            selected_conf_month = st.sidebar.radio(
                "Month",
                year_months,
                index=len(year_months) - 1,
                key="nrt_confidence_month",
                format_func=lambda m: f"{m}  ·  {int(month_counts.get(m, 0))} drainage candidates",
                help=(
                    "Colors lakes by their drainage signal for the selected month. "
                    "The count is the month's high-confidence (3) detections."
                ),
            )

            month_rows = precomputed_breaks[precomputed_breaks["analysis_month"] == selected_conf_month]
            has_confidence = (
                "drainage_confidence" in month_rows.columns and month_rows["drainage_confidence"].notna().any()
            )

            # Preferred path: the month has its own drained-lakes tileset, with
            # confidence baked into the tile properties. Nothing per-lake needs
            # to be built or shipped to the browser, so skip the dict building
            # below entirely (it costs ~250ms/rerun at 60k lakes, and lands
            # another ~6MB in the page for streamlit-folium to serialize).
            nrt_monthly_tiles_url = resolve_nrt_monthly_tiles_url(nrt_pmtiles_dir, selected_conf_month)
            if nrt_monthly_tiles_url:
                # Read off the archive, not configured: a month built before the
                # scored layer existed, or one with no full NRT run to build it
                # from, simply does not have it and its non-drained lakes keep
                # hovering the base tiles.
                nrt_monthly_has_scored = pmtiles_has_layer(nrt_monthly_tiles_url, NRT_SCORED_LAYER)
                logger.info(
                    f"NRT monthly tiles for {selected_conf_month}: {nrt_monthly_tiles_url} "
                    f"(scored layer: {nrt_monthly_has_scored})"
                )

            if not nrt_monthly_tiles_url:
                tooltip_override_cols = [
                    c
                    for c in ("water_change_ha", "water_change_perc", "pre_break_median", "post_break_median")
                    if c in month_rows.columns
                ]
                nrt_confidence_by_id = {}
                nrt_tooltip_overrides = {}
                for row in month_rows.itertuples(index=False):
                    gid = str(row.id_geohash)
                    conf: int | None = None
                    if has_confidence:
                        raw_conf = getattr(row, "drainage_confidence", None)
                        conf = int(raw_conf) if raw_conf is not None and pd.notna(raw_conf) else None
                    nrt_confidence_by_id[gid] = conf
                    override: dict = {
                        "date": selected_conf_month,
                        "drainage_confidence": conf if conf is not None else "unknown",
                    }
                    for col in tooltip_override_cols:
                        val = getattr(row, col, None)
                        if val is not None and pd.notna(val):
                            override[col] = float(val)
                    nrt_tooltip_overrides[gid] = override

            if not has_confidence:
                st.sidebar.caption(
                    "⚠️ No drainage-confidence values are available for these months; "
                    "drained lakes are shown in grey (confidence unknown)."
                )

    hidden_nrt_categories: frozenset[str] = frozenset()
    if viz_configuration_name == "nrt_drainage":
        st.sidebar.caption("Show lake categories")
        nrt_category_checkboxes = {
            "high": st.sidebar.checkbox("High confidence", value=True, key="nrt_show_high"),
            "medium": st.sidebar.checkbox("Medium confidence", value=True, key="nrt_show_medium"),
            "low": st.sidebar.checkbox("Low confidence", value=True, key="nrt_show_low"),
            "stable": st.sidebar.checkbox("Stable", value=True, key="nrt_show_stable"),
            "no_data": st.sidebar.checkbox("No data", value=True, key="nrt_show_nodata"),
        }
        sync_flag_param("hide_high", not nrt_category_checkboxes["high"])
        sync_flag_param("hide_medium", not nrt_category_checkboxes["medium"])
        sync_flag_param("hide_low", not nrt_category_checkboxes["low"])
        sync_flag_param("hide_stable", not nrt_category_checkboxes["stable"])
        sync_flag_param("hide_nodata", not nrt_category_checkboxes["no_data"])
        hidden_nrt_categories = frozenset(cat for cat, shown in nrt_category_checkboxes.items() if not shown)

    # Historical drainage heatmap overlay. NRT mode drives its own month
    # selection (see the drainage-confidence month selector above), so the
    # historical month × year heatmap is deactivated there entirely.
    if viz_configuration_name == "nrt_drainage":
        show_drained = False
        st.session_state["show_drained_toggle"] = False
        st.query_params.pop("drained", None)
    else:
        st.sidebar.divider()
        st.sidebar.subheader("Historical Drainage")
        st.session_state.setdefault("show_drained_toggle", default_activate_historical)
        show_drained = st.sidebar.toggle(
            "Show temporal drainage statistics",
            key="show_drained_toggle",
            help="Activates visualization of number of drained lakes per month.",
        )
        sync_flag_param("drained", show_drained)
    if not show_drained:
        st.query_params.pop("month", None)
    # Jump to the drainage overview zoom only when the toggle flips on,
    # not on every rerun (would fight a restored or user-panned view).
    drained_just_enabled = show_drained and not st.session_state.get("_prev_show_drained", False)
    drained_just_disabled = not show_drained and st.session_state.get("_prev_show_drained", False)
    st.session_state["_prev_show_drained"] = show_drained
    # The drainage overlay is about the drained lakes, so hide the stable ones
    # with it, then put the toggle back where the user had it once the overlay
    # goes away. Seeded here rather than in the fragment below so each fires
    # once on the flip -- the user can still switch stable lakes back on while
    # the overlay is up.
    if drained_just_enabled:
        st.session_state["_lake_scope_before_drained"] = st.session_state.get("drainage_lake_scope", SHOW_ALL)
        st.session_state["drainage_lake_scope"] = SHOW_DRAINED
    elif drained_just_disabled:
        st.session_state["drainage_lake_scope"] = st.session_state.pop("_lake_scope_before_drained", SHOW_ALL)

    # Lake scope for historical mode. Created HERE, after the heatmap flip above
    # has written its session state: a widget key cannot be assigned once the
    # widget exists ("cannot be modified after the widget ... is instantiated"),
    # and outside the map fragment, because a fragment may not write widgets to a
    # container outside itself.
    hide_stable_lakes = False
    if viz_configuration_name == "drainage_year":
        # Same idea as the NRT category boxes: the default shows every lake, the
        # second option leaves only the lakes that carry a break date.
        lake_scope = st.sidebar.radio(
            "Lakes",
            (SHOW_ALL, SHOW_DRAINED),
            index=0,
            key="drainage_lake_scope",
            horizontal=True,
            help="Show every lake, or only the lakes with a break date.",
        )
        hide_stable_lakes = lake_scope == SHOW_DRAINED
        sync_flag_param("hide_stable", hide_stable_lakes)

    drained_breaks = None
    drained_label = None

    if show_drained:
        if precomputed_counts is None and precomputed_breaks is None:
            st.sidebar.warning(
                "No pre-computed NRT data found. Run `water-timeseries breakpoint-analysis-nrt` to generate it."
            )
        else:
            available_months = (
                sorted(precomputed_counts["analysis_month"].unique().tolist())
                if precomputed_counts is not None
                else sorted(precomputed_breaks["analysis_month"].unique().tolist())
            )
            if not available_months:
                st.sidebar.warning("Pre-computed NRT files are empty.")
            else:
                selectable_months = available_months
                # Build a counts lookup so we can annotate each month with its drain count
                counts_lookup: dict = {}
                if precomputed_counts is not None and "drained_lake_count" in precomputed_counts.columns:
                    counts_lookup = dict(
                        zip(
                            precomputed_counts["analysis_month"],
                            precomputed_counts["drained_lake_count"],
                        )
                    )

                # Build display labels that include the drain count
                def _month_label(m: str) -> str:
                    n = counts_lookup.get(m, 0)
                    return f"{m}  ·  {n} drained" if n != 1 else f"{m}  ·  1 drained"

                month_labels = [_month_label(m) for m in selectable_months]
                # Initialize session state for the selectbox so it defaults to the last month
                if "nrt_month_selector" not in st.session_state:
                    st.session_state["nrt_month_selector"] = month_labels[-1]
                if "heatmap_selected_cell" not in st.session_state:
                    st.session_state["heatmap_selected_cell"] = selectable_months[-1]

                # Heatmap in sidebar – click a cell to pre-select the month dropdown
                _render_drain_heatmap(
                    precomputed_counts,
                    precomputed_breaks,
                    container=st.sidebar,
                    selected_month=st.session_state.get("heatmap_selected_cell", None),
                )
                # Sync dropdown with heatmap click: consume the one-shot flag and write
                # directly to the selectbox session-state key so Streamlit picks it up.
                heatmap_pick = st.session_state.get("heatmap_selected_cell")
                if (
                    st.session_state.pop("heatmap_sync_dropdown", False)
                    and heatmap_pick
                    and heatmap_pick in selectable_months
                ):
                    st.session_state["nrt_month_selector"] = month_labels[selectable_months.index(heatmap_pick)]

                selected_analysis_month = heatmap_pick

                # A different month is a different question. The open lake's
                # panel belongs to the month it was clicked in, and its 12-zoom
                # close-up hides the region the new month is about -- so clear
                # the selection and pull the view back out. `set_desired_view`
                # writes the construction keys, which the map below reads.
                previous_month = st.session_state.get("_prev_drainage_month")
                if selected_analysis_month and previous_month and selected_analysis_month != previous_month:
                    logger.info(
                        f"Drainage month changed {previous_month} -> {selected_analysis_month}: "
                        "clearing the selection and zooming out"
                    )
                    st.session_state["selected_geohash"] = None
                    st.query_params.pop("selected_lake", None)
                    center = st.session_state.get("map_center") or {"lat": 66.5, "lon": -164.1}
                    set_desired_view(center["lat"], center["lon"], REGIONAL_OVERVIEW_ZOOM)
                st.session_state["_prev_drainage_month"] = selected_analysis_month

                # Keep the shareable month param in sync with the selected month
                if selected_analysis_month:
                    if st.query_params.get("month") != selected_analysis_month:
                        st.query_params["month"] = selected_analysis_month
                    if selected_analysis_month not in selectable_months:
                        st.sidebar.caption(f"Month {selected_analysis_month} from the shared link is not available.")

                if precomputed_breaks is not None and "analysis_month" in precomputed_breaks.columns:
                    month_slice = precomputed_breaks.query("analysis_month == @selected_analysis_month")
                    if not month_slice.empty:
                        logger.info(f"Clicked on month in Heatmap {selected_analysis_month}")
                        drained_breaks = (
                            month_slice.set_index("id_geohash") if "id_geohash" in month_slice.columns else month_slice
                        )
                    else:
                        pass  # caption shown via annotated label above
                else:
                    st.sidebar.caption(f"No per-lake break data available for {selected_analysis_month}")

    # Create map viewer
    logger.info(map_backend)

    # map viewer header
    tooltip_mapviewer = """
    - Hover over a feature to see its attributes
    - Click on a feature to select it and view time series & show latest imagery.
    """
    st.markdown("##### Map Viewer", unsafe_allow_html=True, width="content", help=tooltip_mapviewer)

    try:

        @st.fragment
        def map_viewer_section():
            try:
                # st.write(f"DEBUG: fragment running, hide_stable_lakes={st.session_state.get('toggle_hide_stable_lakes')}")
                if drained_just_enabled and drained_breaks is not None and st.session_state.selected_geohash is None:
                    logger.info("Setting zoom level to 6")
                    overview_center = st.session_state.map_center
                    set_desired_view(overview_center["lat"], overview_center["lon"], 6)


                viewer = MapViewer(
                    parquet_path=data_path_input,
                    id_column=id_column,
                    zoom=st.session_state.zoom_level,
                    map_center=st.session_state.map_center,
                    map_backend=map_backend,
                    max_features=max_features,
                    viz_configuration_name=viz_configuration_name,
                    pmtiles_file=pmtiles_file,
                    pmtiles_url=pmtiles_url,
                    logger=logger,
                    hide_stable_lakes=hide_stable_lakes,
                    hidden_nrt_categories=hidden_nrt_categories,
                )
                viewer.nrt_monthly_tiles_url = nrt_monthly_tiles_url
                viewer.nrt_monthly_has_scored = nrt_monthly_has_scored
                viewer.historical_drained_tiles_url = historical_drained_tiles_url
                viewer.nrt_confidence_by_id = nrt_confidence_by_id
                viewer.nrt_tooltip_overrides = nrt_tooltip_overrides

                if show_drained and drained_breaks is not None and not drained_breaks.empty:
                    drained_ids = drained_breaks.index.unique().tolist()
                    if map_backend == "pmtiles":
                        # Only the ids reach the map style, so skip building a
                        # row-dict for every drained lake just to drop the values.
                        viewer.drained_ids = drained_ids
                        viewer.drained_label = drained_label
                        viewer.show_main_layer = True
                    else:
                        drained_gdf = viewer.load_drained_gdf(drained_ids).merge(
                            drained_breaks.reset_index(),
                            on=id_column,
                            how="inner",
                        )
                        viewer.drained_gdf = drained_gdf
                        viewer.drained_label = drained_label
                        viewer.show_main_layer = True
                elif show_drained:
                    viewer.drained_gdf = None
                    viewer.drained_ids = None
                    viewer.drained_label = drained_label
                    viewer.show_main_layer = True

                # Render the map INSIDE the fragment
                selected = viewer.render()

                # Mirror the current state params to a cooperating parent page
                # (re-posts on fragment reruns, e.g. after pan/zoom)
                render_state_bridge()

                return viewer, selected
            except Exception as e:  # noqa: BLE001
                # Log the traceback: the user only sees the message, and a
                # one-line error is not enough to find where it came from.
                logger.exception("Map render failed")
                st.error(f"Error loading data: {e!s}")
                return None, None

        viewer, _selected = map_viewer_section()
        if viewer is None:
            # The fragment already showed the error; without this the caller
            # failed on the None and replaced it with an unrelated AttributeError
            # plus "check the file path", which sent readers after the data.
            return

        # Display selected features in sidebar
        st.sidebar.divider()
        st.sidebar.subheader("Previously Selected Features")

        clicked = viewer.get_clicked_features()

        _DROPDOWN_NO_SELECTION = "__no_lake_selected__"

        def _on_clicked_lake_dropdown_change():
            selected_option = st.session_state.get("clicked_lakes_dropdown")
            if (
                selected_option
                and selected_option != _DROPDOWN_NO_SELECTION
                and selected_option != st.session_state.get("selected_geohash")
            ):
                st.session_state.selected_geohash = selected_option
                st.query_params["selected_lake"] = selected_option
                clicked_lat, clicked_lon = pygeohash.decode(selected_option)
                set_desired_view(clicked_lat, clicked_lon, 12)
                st.session_state["_centered_selection"] = selected_option

        # Create a dropdown for selecting from previously clicked features
        if clicked:
            # Reverse to show latest clicked at the top
            options = list(reversed(clicked))
            current = viewer.get_selected_geohash()

            # A leading "no selection" sentinel so that after a clear, picking a
            # lake is always a real value change to the widget (and thus fires
            # on_change) even when there's only one previously-clicked lake and
            # it's the same one that was just cleared.
            display_options = [_DROPDOWN_NO_SELECTION, *options]
            target_value = current if current and current in options else _DROPDOWN_NO_SELECTION

            # Keep the dropdown's own widget state in sync with selections made
            # elsewhere (map click, clear button) since a keyed widget otherwise
            # ignores `index` after its first render.
            if st.session_state.get("clicked_lakes_dropdown") != target_value:
                st.session_state["clicked_lakes_dropdown"] = target_value

            st.sidebar.selectbox(
                "Previously clicked lakes:",
                display_options,
                label_visibility="collapsed",
                help="Select a previously clicked lake",
                format_func=lambda x: (
                    "No lake selected" if x == _DROPDOWN_NO_SELECTION else geohash_to_human_readable_name(x)
                ),
                key="clicked_lakes_dropdown",
                on_change=_on_clicked_lake_dropdown_change,
            )
        else:
            st.sidebar.info("No features clicked yet. Click on a feature to select it.")

        # Current selection
        current = viewer.get_selected_geohash()
        if current:
            st.sidebar.write(
                f"**Current selection:** {geohash_to_human_readable_name(st.session_state.get('selected_geohash'))}"
            )
            if st.sidebar.button("✖ Clear selection", key="clear_selected_lake"):
                viewer.clear_selection()
                st.rerun()

        # Time Series Plot Section
        if current:
            logger.info(f"Map click event: id_geohash={current} - Opening time series section")
            st.divider()
            st.markdown(
                f"""
                ##### 📈 Time Series Plot of Lake: {geohash_to_human_readable_name(current)} <a id="time-series-header"></a>
                """,
                help=dw_tooltip_info,
                unsafe_allow_html=True,
                width="content",
            )

            if not st.session_state.disable_popup_plot:
                # Button to open time series in popup
                if st.button("📊 Open Time Series in Popup", key="open_ts_popup"):
                    st.session_state.show_ts_popup = True
                # Show inline preview
                logger.info(f"Time series section opened for lake: {current}")
                st.caption("Preview - click button above for full view")

            # Deferred data loads: opening the zarr here only reads metadata
            # (load_xarray_dataset_cached returns a lazy handle), so first paint
            # never touches the cube.
            if st.session_state.dw_dataset_raw is None and zarr_path_input:
                st.session_state.dw_dataset_raw = load_xarray_dataset_cached(zarr_path_input)
            if not st.session_state.disable_jrc and st.session_state.jrc_dataset_raw is None and zarr_path_jrc_input:
                st.session_state.jrc_dataset_raw = load_xarray_dataset_cached(zarr_path_jrc_input)

            # Load datasets using unified helper function
            dw_dataset = st.session_state.get("dw_dataset")
            if not st.session_state.disable_jrc:
                jrc_dataset = st.session_state.get("jrc_dataset")

            id_available_dw_raw = check_dataset_availability_ds_raw(st.session_state.dw_dataset_raw, current)
            if not st.session_state.disable_jrc:
                id_available_jrc_raw = check_dataset_availability_ds_raw(st.session_state.jrc_dataset_raw, current)
            logger.info(f"Lake {current} available from Dynamic world database file: {id_available_dw_raw}")
            # Load DW dataset if needed
            if id_available_dw_raw:
                logger.info(f"Lake {current} is available from Dynamic world database file")
                # .load() materializes only the selected lake's chunk of the cube
                dw_dataset = DWDataset(st.session_state.dw_dataset_raw.sel(id_geohash=[current]).load())
                success = True
                st.session_state.dw_dataset = dw_dataset
            else:
                logger.info(f"Lake {current} is not available from the Dynamic World database file")
                # elif dw_dataset is None and st.session_state.dw_dataset_raw is None:
                dw_dataset, success = load_dataset("dw", zarr_path_input, st.session_state.downloaded_dsdw)

            if success and dw_dataset is not None:
                st.session_state.dw_dataset = dw_dataset

            # Load JRC dataset if needed
            if not st.session_state.disable_jrc:
                if id_available_jrc_raw:
                    logger.info(f"Lake {current} is available from the JRC database file")
                    jrc_dataset = JRCDataset(st.session_state.jrc_dataset_raw.sel(id_geohash=[current]).load())
                    success = True

                else:
                    logger.info(f"Lake {current} is not available from the JRC database file")
                    # elif jrc_dataset is None and st.session_state.jrc_dataset_raw is None:
                    jrc_dataset, success = load_dataset("jrc", zarr_path_jrc_input, st.session_state.downloaded_dsjrc)

                if success and jrc_dataset is not None:
                    st.session_state.jrc_dataset = jrc_dataset

            # Re-check availability after loading
            id_available_dw = check_dataset_availability(st.session_state.dw_dataset, current)
            if not st.session_state.disable_jrc:
                id_available_jrc = check_dataset_availability(st.session_state.jrc_dataset, current)
            else:
                id_available_jrc = False
            # st.caption(f"DW availability: {id_available_dw}, JRC availability: {id_available_jrc}")

            # Automatically download if not available
            if not id_available_dw or not id_available_jrc:
                if st.session_state.get("offline_mode", False):
                    logger.warning(f"Offline mode: data download disabled for lake {current}")
                    st.warning(
                        "⚠️ Offline mode enabled: Data download is disabled. "
                        "Please provide data files via --dw-dataset-file and --jrc-dataset-file, "
                        "or run without --offline-mode to enable downloads."
                    )
                    return  # Exit early to prevent download attempts

                    logger.info(f"Initiating data download for lake: {current}")
                    st.caption("Downloading...")

                # Download data for the specific geohash
                try:
                    # Create downloader with the project from environment
                    downloader = EarthEngineDownloader(ee_auth=True, ee_project=ee_project)

                    if not id_available_dw:
                        # Download data for the specific geohash
                        logger.info(f"Downloading Dynamic World data for lake: {current}")
                        st.caption("Downloading DW data ...")
                        dsdw_downloaded = downloader.download_dw_monthly(
                            vector_dataset=data_path_input,
                            name_attribute=id_column,
                            id_list=[current],
                            years=list(range(dw_start_year, dw_end_year + 1)),
                            months=list(range(dw_start_month, dw_end_month + 1)),
                            date_list=None,
                        )

                        if dsdw_downloaded is not None:
                            # Convert downloaded data to DWDataset
                            downloaded_dataset_dw = DWDataset(dsdw_downloaded)

                            # Merge with existing cached data if available
                            if st.session_state.dw_dataset is not None:
                                try:
                                    st.session_state.dw_dataset = st.session_state.dw_dataset.merge(
                                        downloaded_dataset_dw, how="id_geohash"
                                    )
                                except Exception as merge_e:  # noqa: BLE001
                                    # If merge fails, use downloaded data only
                                    logger.warning(f"Could not merge DW data for lake {current}: {merge_e}")
                                    st.sidebar.warning(f"Could not merge data: {merge_e}")
                                    st.session_state.dw_dataset = downloaded_dataset_dw
                            else:
                                st.session_state.dw_dataset = downloaded_dataset_dw

                            st.session_state.downloaded_dsdw = dsdw_downloaded
                            id_available_dw = True
                            st.rerun()
                        else:
                            st.error("Download returned no data.")
                    if not st.session_state.disable_jrc and not id_available_jrc:
                        # JRC Download
                        logger.info(f"Downloading JRC data for lake: {current}")
                        st.caption("Downloading JRC data ...")
                        dsjrc_downloaded = downloader.download_jrc_annual(
                            vector_dataset=data_path_input,
                            name_attribute=id_column,
                            id_list=[current],
                            years=range(1984, 2022),
                        )

                        # add dw dataset to session state
                        if dsjrc_downloaded is not None:
                            # Convert downloaded data to JRCDataset
                            downloaded_dataset_jrc = JRCDataset(dsjrc_downloaded)

                            # Merge with existing cached data if available
                            if st.session_state.jrc_dataset is not None:
                                try:
                                    st.session_state.jrc_dataset = st.session_state.jrc_dataset.merge(
                                        downloaded_dataset_jrc, how="id_geohash"
                                    )
                                except Exception as merge_e:  # noqa: BLE001
                                    # If merge fails, use downloaded data only
                                    logger.warning(f"Could not merge JRC data for lake {current}: {merge_e}")
                                    st.sidebar.warning(f"Could not merge data: {merge_e}")
                                    st.session_state.jrc_dataset = downloaded_dataset_jrc
                            else:
                                st.session_state.jrc_dataset = downloaded_dataset_jrc

                            st.session_state.downloaded_dsjrc = dsjrc_downloaded
                            id_available_jrc = True

                            # Also set id_available_dw = True since DW data was also downloaded
                            id_available_dw = True

                            logger.info(f"Successfully downloaded DW and JRC data for lake: {current}")
                            st.caption("Both DW and JRC data downloaded successfully!")
                            st.rerun()
                        else:
                            st.error("Download returned no data.")
                except Exception as e:  # noqa: BLE001
                    logger.error(f"Failed to download data for lake {current}: {e}")
                    st.error(f"Error downloading data: {e}")
                    st.info("Make sure you have Google Earth Engine authentication configured.")

            # scroll down to timeseries plot automatically
            st.html(
                """
                <script>
                    window.location.hash = 'time-series-header';
                </script>
                """,
                unsafe_allow_javascript=True,
            )

            # Custom markdown text block formatting the description and citation

            # Plot time series if available
            if st.session_state.dw_dataset is not None and id_available_dw:
                try:
                    logger.info(f"Plotting time series for lake: {current}")
                    local_gdf = load_lake_polygon_cached(data_path_input, current)

                    # add breakpoint to plot if applicable
                    if "date_break" in local_gdf.columns and not local_gdf.empty:
                        break_date = local_gdf.iloc[0]["date_break"]
                        # Every lake carries the column; a stable one carries NaT.
                        # Passing that on makes the plotter try to parse NaT.
                        if pd.isna(break_date):
                            break_date = None
                        logger.info(f"Adding break date to time series plot: {break_date}")
                    else:
                        break_date = None
                        logger.info(
                            f"No break date available for lake {current}. Time series plot will not include a break date."
                        )

                    # Panels: DW always, JRC when enabled.
                    panel_count = 1 + int(not st.session_state.disable_jrc)
                    if panel_count == 1:
                        # hacky way to have 2 cols with left/only 99%
                        ts_col1, ts_col2 = st.columns(spec=[0.99, 0.01])
                    else:
                        panel_columns = st.columns(panel_count)
                        ts_col1, ts_col2 = panel_columns[0], panel_columns[1]

                    # Plot Dynamic World time series in first column
                    with ts_col1:
                        # st.subheader("Dynamic World", help=dw_tooltip_info)
                        plot_time_series_data(
                            st.session_state.dw_dataset,
                            current,
                            "dw",
                            is_interactive=True,
                            show_success=True,
                            show_caption=True,
                            break_date=break_date,
                            plot_variables=["water", "vegetation", "bare"],
                        )

                    # Plot JRC time series in second column if available
                    if not st.session_state.disable_jrc:
                        if st.session_state.jrc_dataset is not None and id_available_jrc:
                            with ts_col2:
                                st.subheader("JRC")
                                plot_time_series_data(
                                    st.session_state.jrc_dataset,
                                    current,
                                    "jrc",
                                    is_interactive=True,
                                    show_success=False,
                                    show_caption=True,
                                    break_date=break_date,
                                )
                        else:
                            with ts_col2:
                                logger.info(f"JRC data not available for lake: {current}")
                                st.caption("JRC data not available for this feature")

                except Exception as e:  # noqa: BLE001
                    logger.error(f"Error plotting time series for lake {current}: {e}")
                    st.error(f"Error plotting time series: {e}")

            ###################### START Recent imagery plotter #############################
            st.divider()
            if st.session_state.get("offline_mode", False):
                logger.warning(
                    f"Offline mode enabled: Data download is disabled. Satellite image preview for {current} cannot be provided"
                )
                st.warning(
                    "⚠️ Offline mode enabled: Data download is disabled. "
                    "Please provide data files via --dw-dataset-file and --jrc-dataset-file, "
                    "or run without --offline-mode to enable downloads."
                )
            else:

                @st.fragment
                def recent_imagery_section():
                    st.markdown(
                        """
                        ##### 🛰️ Recent imagery<a id="recent-imagery-header"></a>
                        """,
                        unsafe_allow_html=True,
                    )

                    # setup today's date and one year go
                    today = datetime.now(tz=UTC).astimezone()
                    if viz_configuration_name == "drainage_year":
                        local_gdf = load_lake_polygon_cached(data_path_input, current)
                        if local_gdf.empty or pd.isna(local_gdf.iloc[0]["date_break"]):
                            logger.info(f"No break available for lake {current}!")
                            viz_dates = [datetime(2017, 7, 1, tzinfo=UTC), today]
                            spinner_text = (
                                "Pulling satellite 2017 + latest satellite image... This may take a few seconds."
                            )
                        else:
                            post_break = local_gdf.iloc[0]["date_break"].to_pydatetime() + timedelta(days=30)
                            # break date (start of month after break)
                            pre_break = post_break - timedelta(days=366)  # one year before
                            logger.info(f"Using break date for lake {current}: {local_gdf.iloc[0]['date_break']}")
                            spinner_text = "Pulling satellite image closest to the break + one year before... This may take a few seconds."
                            viz_dates = [pre_break, post_break, today]

                    else:
                        one_year_ago = today - timedelta(days=366)
                        spinner_text = (
                            "Pulling most recent satellite image + one year ago... This may take a few seconds."
                        )
                        viz_dates = [one_year_ago, today]

                    # Day-precision strings keep the Streamlit cache keys stable across
                    # reruns (raw datetime.now() values change the key on every rerun).
                    viz_date_strs = tuple(d.strftime("%Y-%m-%d") for d in viz_dates)
                    # Restrict the EE query to windows around the visualized dates.
                    # Each window reaches one year back so it always contains at least
                    # one full Jun-Sep season (the collection is summer-filtered).
                    date_windows = tuple(
                        (
                            (d - timedelta(days=366)).strftime("%Y-%m-%d"),
                            (d + timedelta(days=45)).strftime("%Y-%m-%d"),
                        )
                        for d in viz_dates
                    )

                    with st.spinner(spinner_text):
                        # pull ds via xee
                        logger.info(f"Collecting Satellite image previews for dates: {viz_date_strs}")
                        lake_gdf = load_lake_polygon_cached(data_path_input, current)
                        if lake_gdf.empty:
                            st.caption("⚠️ Lake polygon not found; cannot pull satellite imagery.")
                            return
                        try:
                            ds = cached_get_rioxarray_ds_from_lake(
                                lake_gdf,
                                id_geohash=current,
                                start_date=min(w[0] for w in date_windows),
                                end_date=max(w[1] for w in date_windows),
                                bands=None,  # load all bands
                                date_windows=date_windows,
                                grid_scale=10,  # thumbnail resolution, 4x fewer pixels than native 10 m
                            )
                            fig = cached_visualize_cube(ds, dates=viz_date_strs, style="rgb", id_geohash=current)
                        except Exception as e:  # noqa: BLE001
                            logger.error(f"Failed to load satellite preview for lake {current}: {e}")
                            st.warning(f"Could not load satellite imagery for this lake: {e}")
                            return
                        # plot figure
                        st.pyplot(fig, width="content")
                        logger.info("Loaded Satellite image previews finished")

                recent_imagery_section()

            ###################### END Recent imagery plotter ############################
            st.divider()
            ###################### START Yearly thumbnail plotter ############################

            @st.fragment
            def yearly_thumbnail_section():
                st.markdown(
                    """
                    ##### 📅 Yearly thumbnails<a id="yearly-thumbnails-header"></a>
                    """,
                    unsafe_allow_html=True,
                )

                # ── Year selection via checkboxes ─────────────────────────────
                year_range = list(range(2016, datetime.now(tz=UTC).year + 1))  # 2016..2026

                st.markdown(
                    """
                    <style>
                    div.st-key-yt_controls div[data-testid="stHorizontalBlock"] {
                        flex-wrap: wrap;
                        row-gap: 0.4rem;
                    }
                    div.st-key-yt_controls div[data-testid="stColumn"] {
                        flex: 0 0 auto;
                        width: auto !important;
                        min-width: fit-content;
                    }
                    </style>
                    """,
                    unsafe_allow_html=True,
                )

                generated_key = f"yt_generated_years_{current}"

                with st.container(key="yt_controls"):
                    # Quick actions
                    btn_cols = st.columns(3, gap="small")
                    if btn_cols[0].button("Select all", key="yt_select_all"):
                        st.session_state.update({f"yt_year_{y}": True for y in year_range})
                    if btn_cols[1].button("Clear", key="yt_clear_all"):
                        st.session_state.update({f"yt_year_{y}": False for y in year_range})

                    years_selected_now = [y for y in year_range if st.session_state.get(f"yt_year_{y}", False)]
                    generate_clicked = btn_cols[2].button(
                        "Generate thumbnails",
                        key=f"yt_generate_{current}",
                        disabled=not years_selected_now,
                    )

                    # Checkboxes reflow into as many per row as fit the width
                    cols = st.columns(len(year_range), gap="small")
                    selected_years = []
                    for i, year in enumerate(year_range):
                        with cols[i % len(cols)]:
                            if st.checkbox(str(year), value=False, key=f"yt_year_{year}"):
                                selected_years.append(year)

                if not selected_years:
                    st.caption("Select at least one year to generate thumbnails.")
                    return

                if generate_clicked:
                    st.session_state[generated_key] = sorted(selected_years)

                generated_years = st.session_state.get(generated_key)
                if generated_years is None:
                    st.caption("Select your years, then click **Generate thumbnails**.")
                    return
                if generated_years != sorted(selected_years):
                    st.caption("Selection changed — click **Generate thumbnails** to update.")
                    return

                # ── Fixed seasonal window: May 1 – Oct 31 per year ───────────
                date_windows = tuple((f"{y}-05-01", f"{y}-10-31") for y in sorted(selected_years))

                # ── Fetch + render ────────────────────────────────────────────
                fig = None
                with st.spinner(
                    f"Pulling satellite thumbnails for {len(selected_years)} year(s) "
                    "(May–Oct each)… This may take around 10 seconds per year."
                ):
                    lake_gdf = load_lake_polygon_cached(data_path_input, current)
                    if lake_gdf.empty:
                        st.caption("⚠️ Lake polygon not found; cannot pull satellite imagery.")
                        return
                    try:
                        ds = cached_get_rioxarray_ds_from_lake(
                            lake_gdf,
                            id_geohash=current,
                            start_date=min(w[0] for w in date_windows),
                            end_date=max(w[1] for w in date_windows),
                            bands=None,
                            date_windows=date_windows,
                            grid_scale=20,
                        )
                        ref_date_strs = get_unique_dates_from_xee_ds(ds)
                        fig = cached_visualize_cube(
                            ds, dates=ref_date_strs, style="rgb", id_geohash=current, exact_dates=True
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.error(f"Failed to load yearly thumbnails for lake {current}: {e}")
                        st.warning(f"Could not load satellite imagery for this lake: {e}")
                        return

                if fig is None:
                    return

                st.pyplot(fig, width="content")
                logger.info("Loaded yearly satellite thumbnails")

                # ── Save the figure as a PNG ──────────────────────────────────
                import io

                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                png_bytes = buf.getvalue()

                year_label = "_".join(str(y) for y in sorted(selected_years))
                file_name = f"lake_{current}_thumbnails_{year_label}.png"

                st.download_button(
                    "💾 Download thumbnails (PNG)",
                    data=png_bytes,
                    file_name=file_name,
                    mime="image/png",
                    key=f"yt_download_{current}",
                )

            yearly_thumbnail_section()

            ###################### END Yearly thumbnail plotter ############################

    except Exception as e:  # noqa: BLE001
        logger.exception("Dashboard section failed")
        st.error(f"Error loading data: {e!s}")
        st.info("Please check the file path and ensure the parquet file exists.")


if __name__ == "__main__":
    create_app()
