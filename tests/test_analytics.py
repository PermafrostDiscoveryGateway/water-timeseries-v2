"""Tests for the optional Google Analytics injection."""

from unittest.mock import patch

import pytest

from water_timeseries.dashboard import analytics


@pytest.mark.parametrize("value", [None, "", "   "])
def test_unset_id_disables_analytics(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(analytics.GA_ENV, raising=False)
    else:
        monkeypatch.setenv(analytics.GA_ENV, value)
    assert analytics.ga_measurement_id() is None
    with patch.object(analytics.st, "html") as html:
        analytics.render_google_analytics()
    html.assert_not_called()


@pytest.mark.parametrize("value", ["UA-12345-1", "G-abc", "G-ABC');alert(1);//", "G-"])
def test_malformed_id_is_rejected(monkeypatch, value):
    monkeypatch.setenv(analytics.GA_ENV, value)
    assert analytics.ga_measurement_id() is None


def test_valid_id_injects_gtag(monkeypatch):
    monkeypatch.setenv(analytics.GA_ENV, " G-ABC123XYZ ")
    with patch.object(analytics.st, "html") as html, patch.object(analytics.st, "container"):
        analytics.render_google_analytics()
    script_call = html.call_args_list[0]
    body = script_call.args[0]
    assert script_call.kwargs == {"unsafe_allow_javascript": True}
    assert "https://www.googletagmanager.com/gtag/js?id=G-ABC123XYZ" in body
    assert 'gtag("config", "G-ABC123XYZ")' in body
    assert "window.__wtGaLoaded" in body
