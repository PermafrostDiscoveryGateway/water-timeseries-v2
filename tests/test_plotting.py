"""Tests for plotting functionality."""

import warnings

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import pytest
import xarray as xr

from water_timeseries.breakpoint import SimpleBreakpoint
from water_timeseries.dataset import DWDataset, JRCDataset


def _renamed(dataset: xr.Dataset, new_id: str) -> xr.Dataset:
    """Return a copy of the dataset whose id dimension is renamed to `new_id`."""
    return dataset.rename({"id_geohash": new_id})


class TestDWDatasetPlotting:
    """Test DWDataset plotting functionality."""

    def test_dw_plot_timeseries_creates_figure(self, dw_test_dataset):
        """Test that plot_timeseries creates a matplotlib figure."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries(geohash)

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_dw_plot_has_water_line(self, dw_test_dataset):
        """Test that plot contains water data."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries(geohash)

        # Check that plot was created with data
        assert len(fig.axes) > 0
        ax = fig.axes[0]
        assert len(ax.lines) > 0 or len(ax.collections) > 0
        plt.close(fig)

    def test_dw_plot_with_different_geohashes(self, dw_test_dataset):
        """Test plotting with different geohash values."""
        ds = DWDataset(dw_test_dataset)
        geohashes = ds.ds.coords["id_geohash"].values

        for geohash in geohashes:
            fig = ds.plot_timeseries(geohash)
            assert fig is not None
            plt.close(fig)

    def test_dw_plot_timeseries_bp_date(self, dw_test_dataset):
        """Test that plot_timeseries creates a matplotlib figure."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries(geohash, breakpoints="2018-06-01")
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_dw_plot_timeseries_bp_datelist(self, dw_test_dataset):
        """Test that plot_timeseries creates a matplotlib figure."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries(geohash, breakpoints=["2018-06-01", "2020-09-01"])
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_timeseries_accepts_nat_break_date(self, dw_test_dataset, tmp_path):
        """A stable lake's `date_break` is NaT, and that is "no break", not an error.

        The dashboard plots every selected lake and reads its break date from the
        same table, so a lake that never broke hands the plotter NaT.
        """
        import pandas as pd

        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        for breakpoints in (pd.NaT, [pd.NaT]):
            fig = ds.plot_timeseries(geohash, breakpoints=breakpoints)
            assert fig is not None
            plt.close(fig)

    def test_plot_timeseries_still_rejects_a_non_date(self, dw_test_dataset):
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        with pytest.raises(ValueError, match="Unable to parse"):
            ds.plot_timeseries(geohash, breakpoints=42)

    def test_dw_plot_timeseries_with_breakpoint_method(self, dw_test_dataset):
        """Test that plot_timeseries works with a BreakpointMethod."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        bp = SimpleBreakpoint()
        fig = ds.plot_timeseries(geohash, breakpoints=bp)
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_dw_plot_timeseries_interactive_bp_date(self, dw_test_dataset):
        """Test that plot_timeseries creates a matplotlib figure."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries_interactive(geohash, breakpoints="2018-06-01")
        assert fig is not None
        assert isinstance(fig, go.Figure)

    def test_dw_plot_timeseries_interactive_datelist(self, dw_test_dataset):
        """Test that plot_timeseries_interactive creates a Plotly figure."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries_interactive(geohash, breakpoints=["2018-06-01", "2020-09-01"])
        assert fig is not None
        assert isinstance(fig, go.Figure)

    def test_dw_plot_timeseries_interactive_with_breakpoint_method(self, dw_test_dataset):
        """Test that plot_timeseries_interactive works with a BreakpointMethod."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        bp = SimpleBreakpoint()
        fig = ds.plot_timeseries_interactive(geohash, breakpoints=bp)
        assert fig is not None
        assert isinstance(fig, go.Figure)


class TestJRCDatasetPlotting:
    """Test JRCDataset plotting functionality."""

    def test_jrc_plot_timeseries_creates_figure(self, jrc_test_dataset):
        """Test that plot_timeseries creates a matplotlib figure."""
        ds = JRCDataset(jrc_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries(geohash)

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_jrc_plot_has_water_line(self, jrc_test_dataset):
        """Test that plot contains water data."""
        ds = JRCDataset(jrc_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries(geohash)

        # Check that plot was created with data
        assert len(fig.axes) > 0
        ax = fig.axes[0]
        assert len(ax.lines) > 0 or len(ax.collections) > 0
        plt.close(fig)

    def test_jrc_plot_multiple_time_series(self, jrc_test_dataset):
        """Test that JRC plot shows multiple water types."""
        ds = JRCDataset(jrc_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries(geohash)

        # Multiple lines/series should be plotted
        ax = fig.axes[0]
        # Should have lines for permanent, seasonal, and land
        assert len(ax.lines) >= 1 or len(ax.collections) >= 1
        plt.close(fig)

    def test_jrc_plot_timeseries_with_breakpoint_method(self, jrc_test_dataset):
        """Test that plot_timeseries works with a BreakpointMethod."""
        ds = JRCDataset(jrc_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        bp = SimpleBreakpoint()
        fig = ds.plot_timeseries(geohash, breakpoints=bp)
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_jrc_plot_timeseries_interactive_bp_date(self, jrc_test_dataset):
        """Test that plot_timeseries_interactive creates a Plotly figure."""
        ds = JRCDataset(jrc_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries_interactive(geohash, breakpoints="2018-06-01")
        assert fig is not None
        assert isinstance(fig, go.Figure)

    def test_jrc_plot_timeseries_interactive_datelist(self, jrc_test_dataset):
        """Test that plot_timeseries_interactive creates a Plotly figure."""
        ds = JRCDataset(jrc_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        fig = ds.plot_timeseries_interactive(geohash, breakpoints=["2018-06-01", "2020-09-01"])
        assert fig is not None
        assert isinstance(fig, go.Figure)

    def test_jrc_plot_timeseries_interactive_with_breakpoint_method(self, jrc_test_dataset):
        """Test that plot_timeseries_interactive works with a BreakpointMethod."""
        ds = JRCDataset(jrc_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        bp = SimpleBreakpoint()
        fig = ds.plot_timeseries_interactive(geohash, breakpoints=bp)
        assert fig is not None
        assert isinstance(fig, go.Figure)


class TestTemporalResolutionDetection:
    """Hover date format must follow the dataset's temporal resolution."""

    def _dw(self, dates, attrs=None):
        import numpy as np
        import xarray as xr

        from water_timeseries.utils.data import dw_bandnames

        data = {var: (("id_geohash", "date"), np.full((1, len(dates)), 1.0)) for var in dw_bandnames}
        ds = xr.Dataset(data, coords={"id_geohash": ["lake"], "date": pd.to_datetime(dates)})
        if attrs:
            ds.attrs.update(attrs)
        return ds

    def test_declared_attribute_wins(self):
        """The downloader's attribute is trusted over the calendar."""
        from water_timeseries.utils.data import detect_temporal_resolution

        monthly = self._dw(["2020-06-01", "2020-07-01"], {"temporal_resolution": "monthly"})
        daily = self._dw(["2020-06-05", "2020-06-11"], {"temporal_resolution": "per_acquisition"})
        assert detect_temporal_resolution(monthly) == "monthly"
        assert detect_temporal_resolution(daily) == "per_acquisition"

    def test_falls_back_to_calendar_without_attribute(self):
        from water_timeseries.utils.data import detect_temporal_resolution

        assert detect_temporal_resolution(self._dw(["2020-06-01", "2020-07-01"])) == "monthly"
        assert detect_temporal_resolution(self._dw(["2020-06-05", "2020-06-11"])) == "per_acquisition"

    def test_attribute_overrides_a_daily_calendar(self):
        """A daily series that happens to land on month starts stays per-acquisition."""
        from water_timeseries.utils.data import detect_temporal_resolution

        ds = self._dw(["2020-06-01", "2020-07-01"], {"temporal_resolution": "per_acquisition"})
        assert detect_temporal_resolution(ds) == "per_acquisition"

    def test_plot_hover_uses_full_date_for_per_acquisition(self):
        ds = DWDataset(
            self._dw(
                ["2020-06-05", "2020-06-11", "2020-07-02"],
                {"temporal_resolution": "per_acquisition"},
            )
        )
        fig = ds.plot_timeseries_interactive("lake")
        assert fig.layout.xaxis.hoverformat == "%Y-%m-%d"

    def test_plot_hover_uses_month_for_monthly(self):
        ds = DWDataset(
            self._dw(["2020-06-01", "2020-07-01", "2020-08-01"], {"temporal_resolution": "monthly"})
        )
        fig = ds.plot_timeseries_interactive("lake")
        assert fig.layout.xaxis.hoverformat == "%Y-%m"

    def test_plotter_accepts_the_format_parameter(self):
        """The plotter itself must honour the new argument, not only the dataset wrapper."""
        import pandas as pd
        import plotly.graph_objects as go

        from water_timeseries.utils.plotting_dynamic import plot_water_time_series_dw_interactive

        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2020-06-05", "2020-06-11"]),
                "variable": ["water", "water"],
                "value": [1.0, 2.0],
            }
        )
        fig = plot_water_time_series_dw_interactive(frame, hover_date_format="%d.%m.%Y")
        assert isinstance(fig, go.Figure)
        assert fig.layout.xaxis.hoverformat == "%d.%m.%Y"


class TestCustomFieldPlotting:
    """Ensure plotting works when the id column is named other than id_geohash (e.g. lake_id).

    The public entry points (``plot_timeseries`` / ``plot_timeseries_interactive``) take an
    opaque object identifier, so a dataset whose id coordinate is called ``lake_id`` must
    behave identically to one whose id coordinate is called ``id_geohash``.
    """

    def test_dw_plot_timeseries_lake_id(self, dw_test_dataset):
        """Static plot works for a dataset whose id column is ``lake_id``."""
        renamed = _renamed(dw_test_dataset, "lake_id")
        ds = DWDataset(renamed, id_field="lake_id")
        lake_id = ds.ds.coords["lake_id"].values[0]

        fig = ds.plot_timeseries(lake_id)
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_dw_plot_timeseries_interactive_lake_id(self, dw_test_dataset):
        """Interactive plot works for a dataset whose id column is ``lake_id``."""
        renamed = _renamed(dw_test_dataset, "lake_id")
        ds = DWDataset(renamed, id_field="lake_id")
        lake_id = ds.ds.coords["lake_id"].values[0]

        fig = ds.plot_timeseries_interactive(lake_id)
        assert fig is not None
        assert isinstance(fig, go.Figure)

    def test_jrc_plot_timeseries_lake_id(self, jrc_test_dataset):
        """Static plot works for a JRC dataset whose id column is ``lake_id``."""
        renamed = _renamed(jrc_test_dataset, "lake_id")
        ds = JRCDataset(renamed, id_field="lake_id")
        lake_id = ds.ds.coords["lake_id"].values[0]

        fig = ds.plot_timeseries(lake_id)
        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_jrc_plot_timeseries_interactive_lake_id(self, jrc_test_dataset):
        """Interactive plot works for a JRC dataset whose id column is ``lake_id``."""
        renamed = _renamed(jrc_test_dataset, "lake_id")
        ds = JRCDataset(renamed, id_field="lake_id")
        lake_id = ds.ds.coords["lake_id"].values[0]

        fig = ds.plot_timeseries_interactive(lake_id)
        assert fig is not None
        assert isinstance(fig, go.Figure)


class TestIdGeohashBackwardCompatibility:
    """Ensure the legacy ``id_geohash=`` keyword still works and emits a FutureWarning.

    All four plotting entry points (DW + JRC, static + interactive) must accept
    ``id_geohash=`` exactly as they did before the refactor, while also supporting
    the new ``object_id=`` keyword.
    """

    @pytest.mark.parametrize("method", ["plot_timeseries", "plot_timeseries_interactive"])
    def test_dw_id_geohash_kwarg_emits_deprecation_warning(self, dw_test_dataset, method):
        """DW static/interactive: legacy ``id_geohash=`` works but is deprecated."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        with pytest.warns(FutureWarning, match="object_id"):
            fig = getattr(ds, method)(id_geohash=geohash)
        assert fig is not None
        if method == "plot_timeseries":
            assert isinstance(fig, plt.Figure)
            plt.close(fig)
        else:
            assert isinstance(fig, go.Figure)

    @pytest.mark.parametrize("method", ["plot_timeseries", "plot_timeseries_interactive"])
    def test_dw_object_id_kwarg_no_warning(self, dw_test_dataset, method):
        """DW static/interactive: new ``object_id=`` works without warning."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)  # promote to error
            fig = getattr(ds, method)(object_id=geohash)
        assert fig is not None
        if method == "plot_timeseries":
            assert isinstance(fig, plt.Figure)
            plt.close(fig)
        else:
            assert isinstance(fig, go.Figure)

    def test_dw_both_kwargs_raises_type_error(self, dw_test_dataset):
        """Providing both ``object_id=`` and ``id_geohash=`` is an error."""
        ds = DWDataset(dw_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        with pytest.raises(TypeError, match="exactly one"):
            ds.plot_timeseries(object_id=geohash, id_geohash=geohash)

    def test_dw_neither_kwarg_raises_value_error(self, dw_test_dataset):
        """Providing neither ``object_id=`` nor ``id_geohash=`` is an error."""
        ds = DWDataset(dw_test_dataset)

        with pytest.raises(ValueError, match="At least one"):
            ds.plot_timeseries()

    @pytest.mark.parametrize("method", ["plot_timeseries", "plot_timeseries_interactive"])
    def test_jrc_id_geohash_kwarg_emits_deprecation_warning(self, jrc_test_dataset, method):
        """JRC static/interactive: legacy ``id_geohash=`` works but is deprecated."""
        ds = JRCDataset(jrc_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        with pytest.warns(FutureWarning, match="object_id"):
            fig = getattr(ds, method)(id_geohash=geohash)
        assert fig is not None
        if method == "plot_timeseries":
            assert isinstance(fig, plt.Figure)
            plt.close(fig)
        else:
            assert isinstance(fig, go.Figure)

    @pytest.mark.parametrize("method", ["plot_timeseries", "plot_timeseries_interactive"])
    def test_jrc_object_id_kwarg_no_warning(self, jrc_test_dataset, method):
        """JRC static/interactive: new ``object_id=`` works without warning."""
        ds = JRCDataset(jrc_test_dataset)
        geohash = ds.ds.coords["id_geohash"].values[0]

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)  # promote to error
            fig = getattr(ds, method)(object_id=geohash)
        assert fig is not None
        if method == "plot_timeseries":
            assert isinstance(fig, plt.Figure)
            plt.close(fig)
        else:
            assert isinstance(fig, go.Figure)


class TestSentinel2CubeStretch:
    """The RGB/cir stretches in the Sentinel-2 cube viewers (earthengine.py)."""

    @staticmethod
    def _cube(value: float) -> xr.Dataset:
        """One 5x6 acquisition where every band carries the same DN."""
        import numpy as np

        bands = ("B2", "B3", "B4", "B8")
        # non-square spatial dims so xarray does not mistake a spatial axis for RGB
        return xr.Dataset(
            {b: (("time", "y", "x"), np.full((1, 5, 6), value, dtype="float32")) for b in bands},
            coords={"time": [np.datetime64("2024-07-01")], "y": np.arange(5.0), "x": np.arange(6.0)},
        )

    def test_cir_divides_by_4000(self):
        from water_timeseries.utils.earthengine import visualize_s2_xee_cube

        fig = visualize_s2_xee_cube(self._cube(2000.0), ["2024-07-01"], style="cir")
        image = fig.axes[0].images[0].get_array()
        # matplotlib returns RGBA; the alpha channel is 1.0, so look at the colour channels
        # 2000 DN / 4000 = 0.5 — at the old /3000 it would read 0.667
        assert image[..., :3].max() == pytest.approx(0.5, abs=1e-3)
        plt.close(fig)

    def test_rgb_divides_by_1000(self):
        from water_timeseries.utils.earthengine import visualize_s2_xee_cube

        fig = visualize_s2_xee_cube(self._cube(500.0), ["2024-07-01"], style="rgb")
        image = fig.axes[0].images[0].get_array()
        assert image[..., :3].max() == pytest.approx(0.5, abs=1e-3)
        plt.close(fig)

    def test_first_and_last_viewer_matches(self):
        import numpy as np

        from water_timeseries.utils.earthengine import visualize_s2_first_and_last

        ds = self._cube(2000.0)
        ds = xr.concat([ds, ds.assign_coords(time=[np.datetime64("2024-08-01")])], dim="time")
        fig = visualize_s2_first_and_last(ds, style="cir")
        assert fig.axes[0].images[0].get_array()[..., :3].max() == pytest.approx(0.5, abs=1e-3)
        plt.close(fig)
