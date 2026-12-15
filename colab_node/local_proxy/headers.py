"""Hop-by-hop aware header rewriting for HTTP proxying to the upstream Gateway."""

# 1. Standard Library
from typing import Any
from urllib.parse import urlsplit, urlunsplit

# 2. Third-Party Libraries
import httpx

# 3. Local Application / Library
from colab_node.local_proxy.constants import HOP_BY_HOP_HEADERS


def filter_proxy_request_headers(
    headers: Any,
    upstream_host_port: str,
    upstream_api_key: str,
) -> dict[str, str]:
    """Rewrite Host/Origin/Referer and inject upstream Bearer token."""
    filtered: dict[str, str] = {}
    for key, value in headers.items():
        lower = key.lower()
        if lower in HOP_BY_HOP_HEADERS or lower in {
            "host",
            "authorization",
            "content-length",
        }:
            continue
        if lower == "origin":
            filtered["Origin"] = f"http://{upstream_host_port}"
            continue
        if lower == "referer":
            try:
                parsed = urlsplit(value)
            except ValueError:
                continue
            if not parsed.scheme or not parsed.netloc:
                continue
            filtered["Referer"] = urlunsplit(
                ("http", upstream_host_port, parsed.path, parsed.query, "")
            )
            continue
        filtered[key] = value
    filtered["Host"] = upstream_host_port
    if upstream_api_key:
        filtered["Authorization"] = f"Bearer {upstream_api_key}"
    return filtered


def filter_proxy_response_headers(headers: httpx.Headers) -> dict[str, str]:
    """Strip hop-by-hop headers from upstream HTTP responses."""
    filtered: dict[str, str] = {}
    for key, value in headers.items():
        if key.lower() in HOP_BY_HOP_HEADERS:
            continue
        filtered[key] = value
    return filtered
