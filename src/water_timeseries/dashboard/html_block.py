"""Render raw HTML in a sandboxed frame, without the deprecated API.

``st.components.v1.html`` is deprecated in favour of ``st.iframe`` (the warning
says it goes away after 2026-06-01), but the floor in ``pyproject.toml`` is
Streamlit 1.40, where ``st.iframe`` does not exist yet. Everything that needs to
render an HTML document in its own frame goes through here, so there is one
place to delete once the floor moves past the version that added ``st.iframe``.
"""

from __future__ import annotations

import streamlit as st


def render_html(html: str, *, height: int) -> None:
    """Show ``html`` in a frame ``height`` pixels tall.

    Args:
        html: A complete HTML document (styles and scripts run inside the frame).
        height: Frame height in pixels; ``0`` is the usual choice for an
            invisible bridge that only runs a script.
    """
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
        return

    import streamlit.components.v1 as components

    components.html(html, height=height)
