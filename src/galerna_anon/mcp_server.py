"""Stdio MCP server (`galerna-anon mcp`): explicit document tools, vault inspection, and status.

Masking can miss sensitive information. Review outputs before sharing.
Talks to the local `galerna-anon` daemon on 127.0.0.1:8742.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP
from .local_access import local_headers

DEFAULT_DAEMON_URL = os.environ.get("GALERNA_ANON_DAEMON_URL", "http://127.0.0.1:8742").rstrip("/")

mcp = FastMCP("galerna-anon")


def _daemon_url() -> str:
    return os.environ.get("GALERNA_ANON_DAEMON_URL", DEFAULT_DAEMON_URL).rstrip("/")


def _post_daemon(endpoint: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    url = f"{_daemon_url()}{endpoint}"
    try:
        with httpx.Client(trust_env=False, headers=local_headers(_daemon_url()), timeout=timeout) as client:
            resp = client.post(url, json=payload)
    except Exception as exc:
        raise RuntimeError(
            "Could not contact the local daemon. "
            "Start it with `galerna-anon serve`."
        ) from exc
    data = resp.json()
    if resp.status_code >= 400:
        raise RuntimeError(data.get("error") or f"Daemon returned HTTP {resp.status_code}")
    return data


def _get_daemon(endpoint: str, params: dict[str, Any] | None = None, timeout: float = 10.0) -> dict[str, Any]:
    url = f"{_daemon_url()}{endpoint}"
    with httpx.Client(trust_env=False, headers=local_headers(_daemon_url()), timeout=timeout) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        return resp.json()


@mcp.tool()
def anonymize_file(path: str, write_shadow: bool = True) -> dict[str, Any]:
    """Anonymize a local file by path and return masked text (or shadow path if large),
    entity counts by type, and guard status. Never accepts raw text."""
    return _post_daemon(
        "/api/anonymize/file",
        {"path": path, "cwd": os.getcwd(), "write_shadow": write_shadow},
    )


@mcp.tool()
def restore_file(src: str, dest: str) -> dict[str, Any]:
    """Write a restored copy of a placeholder draft ``src`` to ``dest`` (must be inside the project).
    Returns dest path, count restored, and any unknown placeholders. Never returns real values."""
    return _post_daemon(
        "/api/restore/file",
        {"src": src, "dest": dest, "cwd": os.getcwd()},
    )


@mcp.tool()
def vault_entities(types: list[str] | None = None) -> list[dict[str, Any]]:
    """List masked vault entities (placeholder, type, gender, number, mentions) for grammatical agreement.
    Never returns real PII values."""
    data = _post_daemon(
        "/api/vault/entities",
        {"cwd": os.getcwd(), "types": types},
        timeout=30.0,
    )
    return data.get("entities", [])


@mcp.tool()
def status() -> dict[str, Any]:
    """Check daemon status, backend mode, policy and entity count."""
    try:
        info = _get_daemon("/api/status", params={"cwd": os.getcwd()}, timeout=5.0)
        return {k: info[k] for k in ("ok", "version", "proxy_active", "mode", "policy",
                                    "entity_count") if k in info}
    except Exception:
        return {
            "ok": False,
            "proxy_active": False,
            "error": "Could not query the local daemon.",
        }


@mcp.resource("galerna-anon://vault/entities")
def vault_entities_resource() -> str:
    """JSON list of vault entities (metadata only, no real values)."""
    return json.dumps(vault_entities(), ensure_ascii=False, indent=2)


@mcp.prompt()
def doc(path: str) -> str:
    """Return a user message containing the masked contents of a local document."""
    res = anonymize_file(path=path, write_shadow=True)
    if res.get("truncated"):
        return f"Masked document saved to {res['shadow_path']} (counts: {res.get('counts')})."
    return str(res.get("masked_text", ""))


def run_mcp_server() -> None:
    # HTTPX info logs include project paths in the status query.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    mcp.run(transport="stdio")
