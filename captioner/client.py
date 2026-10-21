"""Client metadata attached to request metrics as labels."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import streamlit as st

from captioner import metrics


@dataclass(frozen=True)
class ClientInfo:
    session_id: str
    client_ip: str
    browser: str


def _browser_family(user_agent: str) -> str:
    """Collapse a User-Agent string to a few values so label cardinality stays low."""
    ua = user_agent.lower()
    if "edg/" in ua:
        name = "edge"
    elif "opr/" in ua or "opera" in ua:
        name = "opera"
    elif "firefox/" in ua or "fxios/" in ua:
        name = "firefox"
    elif "chrome/" in ua or "crios/" in ua:
        name = "chrome"
    elif "safari/" in ua:
        name = "safari"
    else:
        name = "other"
    device = "mobile" if "mobi" in ua or "android" in ua else "desktop"
    return f"{name}_{device}"


def _client_ip() -> str:
    ip = st.context.ip_address  # None when the browser connects through localhost
    if not ip:
        return "localhost"
    return ip.removeprefix("::ffff:")  # IPv4-mapped IPv6 -> plain IPv4


def get_client() -> ClientInfo:
    """Return this browser session's metadata, registering the session on first use."""
    client = st.session_state.get("client")
    if client is None:
        client = ClientInfo(
            session_id=uuid.uuid4().hex[:8],
            client_ip=_client_ip(),
            browser=_browser_family(st.context.headers.get("User-Agent", "")),
        )
        st.session_state["client"] = client
        metrics.SESSIONS_STARTED.labels(client.client_ip, client.browser).inc()
    metrics.touch_session(client.session_id)
    return client
