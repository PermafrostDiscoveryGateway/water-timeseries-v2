"""Optional Google Analytics (GA4) for the dashboard, configured at deploy time.

Set ``GA_MEASUREMENT_ID`` (e.g. ``G-ABC123XYZ``) in the dashboard's environment to
enable tracking; leave it unset and nothing is injected. The Helm chart exposes it
as ``dashboard.gaMeasurementId``.

Streamlit gives apps no hook into the page ``<head>``, so the gtag loader is added
from an ``st.html`` block with JavaScript enabled. That block runs in the main
document (not a sandboxed iframe like ``st.iframe``/``components.html``), so gtag
sees the real page URL and title. A window-level guard keeps Streamlit reruns from
loading gtag or counting the page view more than once.
"""

import json
import os
import re

import streamlit as st
from loguru import logger

GA_ENV = "GA_MEASUREMENT_ID"
_CONTAINER_KEY = "wt_google_analytics"

# GA4 measurement IDs look like G-XXXXXXXXXX. The value is interpolated into a
# script, so anything else is rejected rather than escaped.
_GA_ID_RE = re.compile(r"^G-[A-Z0-9]{4,20}$")


def ga_measurement_id() -> str | None:
    """Return the configured GA4 measurement ID, or None if unset or malformed."""
    raw = os.environ.get(GA_ENV, "").strip()
    if not raw:
        return None
    if not _GA_ID_RE.match(raw):
        logger.warning(f"Ignoring {GA_ENV}={raw!r}: expected a GA4 measurement ID like G-ABC123XYZ")
        return None
    return raw


def ga_snippet(measurement_id: str) -> str:
    """Build the idempotent gtag loader script for ``measurement_id``."""
    id_json = json.dumps(measurement_id)
    src_json = json.dumps(f"https://www.googletagmanager.com/gtag/js?id={measurement_id}")
    return f"""
<script>
(function() {{
    if (window.__wtGaLoaded) return;
    window.__wtGaLoaded = true;
    window.dataLayer = window.dataLayer || [];
    window.gtag = window.gtag || function() {{ window.dataLayer.push(arguments); }};
    var s = document.createElement("script");
    s.async = true;
    s.src = {src_json};
    document.head.appendChild(s);
    window.gtag("js", new Date());
    window.gtag("config", {id_json});
}})();
</script>
"""


def render_google_analytics() -> None:
    """Inject GA4 tracking if ``GA_MEASUREMENT_ID`` is configured; otherwise no-op."""
    measurement_id = ga_measurement_id()
    if measurement_id is None:
        return
    # A script-only st.html still occupies a slot in the main layout and adds a
    # flex gap above the page. Hide its keyed container and that container's layout
    # wrapper (the wrapper is what holds the gap); a style-only st.html goes
    # to Streamlit's event container, so it takes no space itself.
    with st.container(key=_CONTAINER_KEY):
        st.html(ga_snippet(measurement_id), unsafe_allow_javascript=True)
    st.html(
        f"<style>[data-testid='stLayoutWrapper']:has(> .st-key-{_CONTAINER_KEY}),"
        f" .st-key-{_CONTAINER_KEY} {{ display: none; }}</style>"
    )
