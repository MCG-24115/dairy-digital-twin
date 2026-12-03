"""Render the Live city viewer: template + vendored libraries + viewer code + payload, all inlined.

    html = build_html(payload)          # one self-contained HTML document (no network)
    render_live(payload, height=920)    # inside Streamlit: components.html(...)
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
VENDOR_JS = ["maplibre-gl-4.7.1.js", "deck.gl-9.1.12.min.js"]
VENDOR_CSS = ["maplibre-gl-4.7.1.css"]


def _script_safe(s: str) -> str:
    # an inline <script> ends at the first "</script"; "<\/" means the same inside JS strings and regexes
    return s.replace("</script", "<\\/script").replace("</SCRIPT", "<\\/SCRIPT")


@lru_cache(maxsize=1)
def vendor_bundle() -> dict:
    """Vendored JS/CSS, read once per process (the app also wraps this in st.cache_resource)."""
    js = "\n".join(f'<script id="vendor-{i}" data-vendor="{n}">{_script_safe((VENDOR / n).read_text(encoding="utf-8"))}</script>'
                   for i, n in enumerate(VENDOR_JS))
    css = "\n".join((VENDOR / n).read_text(encoding="utf-8") for n in VENDOR_CSS)
    return dict(js=js, css=css)


def build_html(payload: dict, vendor: dict | None = None) -> str:
    vendor = vendor or vendor_bundle()
    t = (HERE / "template.html").read_text(encoding="utf-8")
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    viewer = _script_safe((HERE / "viewer.js").read_text(encoding="utf-8"))
    css = (HERE / "viewer.css").read_text(encoding="utf-8")
    # replace the payload last: it is the largest string and contains no placeholders
    return (t.replace("/*__VENDOR_CSS__*/", vendor["css"]).replace("/*__VIEWER_CSS__*/", css)
             .replace("<!--__VENDOR_JS__-->", vendor["js"]).replace("/*__VIEWER_JS__*/", viewer)
             .replace("__PAYLOAD__", data))


def render_live(payload: dict, height: int = 920, vendor: dict | None = None):
    import streamlit.components.v1 as components
    components.html(build_html(payload, vendor), height=height, scrolling=False)
