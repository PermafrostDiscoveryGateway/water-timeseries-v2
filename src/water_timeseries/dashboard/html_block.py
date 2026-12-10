"""Render raw HTML in a sandboxed frame, without the deprecated API.

``st.components.v1.html`` is deprecated in favour of ``st.iframe`` (the warning
says it goes away after 2026-06-01), but the floor in ``pyproject.toml`` is
Streamlit 1.40, where ``st.iframe`` does not exist yet. Everything that needs to
render an HTML document in its own frame goes through here, so there is one
place to delete once the floor moves past the version that added ``st.iframe``.
"""

from __future__ import annotations

import streamlit as st


def inject_css(css: str) -> None:
    """Add a stylesheet to the page without occupying layout space.

    ``st.html`` hoists a ``<style>`` block into the document head, so the styled
    page looks unchanged; the ``st.markdown`` fallback is for older Streamlit,
    where the style element stays in the body (invisible, but it does add an
    empty element).
    """
    style = f"<style>{css}</style>"
    if hasattr(st, "html"):
        st.html(style)
        return
    st.markdown(style, unsafe_allow_html=True)


def set_loading_stage(stage: str) -> None:
    """Say what the running pill is doing, for the rest of this script run.

    The pill's text comes from CSS (``::before``), so a stage is one more rule for
    the same pseudo-element: same specificity, later in the document, so it wins.
    Streamlit streams elements as a run produces them, so the label changes while
    the work happens rather than only at the end.

    A stage is a courtesy, not a contract: a run that never reaches one keeps the
    generic "⏳ Loading…" from ``LOADING_CSS``.

    Args:
        stage: Short phrase without punctuation, e.g. ``"Loading time series"``;
            an ellipsis is appended.
    """
    import json

    label = f"\u23f3 {stage}\u2026"
    # ensure_ascii=False: CSS does not understand JSON's \uXXXX escapes, and the
    # label carries an emoji.
    quoted = json.dumps(label, ensure_ascii=False)
    inject_css(f'div[data-testid="stStatusWidget"]::before {{ content: {quoted}; }}')


def reset_loading_stage() -> None:
    """Put the generic label back at the start of a run.

    Stage rules are appended to the document head and outlive the run that added
    them, so a rule from the previous rerun would otherwise win whenever the next
    run skips that stage (the breaks table and the zarr are cached in session
    state after the first load -- exactly the "it always says Updating map" case).
    Injecting the generic label first makes every run start clean; the stages it
    actually reaches then override it.
    """
    import json

    label = "⏳ Loading…"
    quoted = json.dumps(label, ensure_ascii=False)
    inject_css(f'div[data-testid="stStatusWidget"]::before {{ content: {quoted}; }}')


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
