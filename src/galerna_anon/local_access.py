"""Loopback transport checks and per-user access to local filesystem operations."""
from __future__ import annotations

import os
import secrets
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import JSONResponse

from .config import default_config_dir
from .vault import _restrict_file_permissions

LOCAL = {"127.0.0.1", "localhost", "::1"}
HEADER = "x-galerna-local-key"


def check_url(url: str) -> str:
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in LOCAL
            or parsed.username is not None or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment or not parsed.port):
        raise ValueError("The daemon must use a loopback HTTP address and port.")
    return url.rstrip("/")


def _key(*, create: bool = False) -> str:
    path = default_config_dir() / "local.key"
    if create:
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w", encoding="ascii") as f:
                f.write(secrets.token_hex(32))
            _restrict_file_permissions(path, 0o600)
    if path.is_symlink() or (os.name == "posix" and
            (path.stat().st_mode & 0o077 or path.stat().st_uid != os.getuid())):
        raise PermissionError("Keep the daemon key private to the current account.")
    value = path.read_text(encoding="ascii").strip()
    if len(value) != 64 or not all(c in "0123456789abcdef" for c in value):
        raise ValueError("Invalid daemon key")
    return value


def local_headers(base: str) -> dict[str, str]:
    check_url(base)
    return {HEADER: _key()}


class LocalAccess:
    """Reject browser requests. Never send local credentials to a provider."""

    def __init__(self, app):
        self.app = app
        self.key = _key(create=True).encode("ascii")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            request = Request(scope)
            headers = request.headers
            protected = scope["path"].startswith("/api/")
            supplied = headers.get(HEADER, "").encode("latin-1")
            if ("origin" in headers or "sec-fetch-site" in headers or
                    (protected and not secrets.compare_digest(supplied, self.key)) or
                    (not protected and HEADER in headers)):
                await JSONResponse({"error": "Local request refused"}, status_code=403)(
                    scope, receive, send
                )
                return
        await self.app(scope, receive, send)
