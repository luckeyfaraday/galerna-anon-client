"""Galerna Anon local daemon: owns model client, vault, guard, restore, and HTTP proxies."""
from __future__ import annotations

import logging
import os
import tempfile

from starlette.middleware.trustedhost import TrustedHostMiddleware
from .local_access import LocalAccess
from collections import Counter
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from . import __version__
from .anthropic_proxy import handle_anthropic_proxy
from .config import DaemonConfig, find_project_root
from .openai_proxy import handle_openai_proxy
from .pipeline import MaskingError, MaskingPipeline
from .proxy_bridge import PLACEHOLDER_RE
from .restore import restore_text
from .vault import VaultManager

logger = logging.getLogger(__name__)

_SUPPORTED_TEXT_EXTS = frozenset({
    ".txt", ".md", ".markdown", ".eml", ".csv", ".tsv", ".json", ".yaml", ".yml",
    ".toml", ".xml", ".html", ".htm", ".py", ".js", ".ts", ".rs", ".go", ".java",
    ".c", ".cpp", ".h", ".sh", ".sql", ".log", ".tex", ".rst", ".ini", ".cfg",
})


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _private_copy(path: Path, text: str, *, replace: bool = False) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not replace:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        return
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def _read_document_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _SUPPORTED_TEXT_EXTS or not ext:
        return path.read_text(encoding="utf-8", errors="replace")
    if ext == ".pdf":
        from .extract import extract_pdf_bytes

        return extract_pdf_bytes(path.read_bytes())
    if ext == ".docx":
        try:
            import zipfile
            import xml.etree.ElementTree as ET

            with zipfile.ZipFile(path) as zf:
                xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paras = []
            for p in root.findall(".//w:p", ns):
                texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
                if texts:
                    paras.append("".join(texts))
            return "\n".join(paras)
        except Exception as exc:
            raise MaskingError(f"Cannot extract text from DOCX {path.name}: {exc}") from exc
    return path.read_text(encoding="utf-8", errors="replace")


def create_app(
    config: DaemonConfig | None = None,
    *,
    pipeline: MaskingPipeline | None = None,
    vaults: VaultManager | None = None,
) -> FastAPI:
    cfg = config or DaemonConfig()
    if cfg.host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"galerna-anon daemon must bind to localhost only, got {cfg.host!r}")

    vault_mgr = vaults or VaultManager(cfg.data_dir)
    mask_pipe = pipeline or MaskingPipeline(cfg)

    app = FastAPI(title="Galerna Anon Daemon", version=__version__)
    app.add_middleware(LocalAccess)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])
    app.state.config = cfg
    app.state.vaults = vault_mgr
    app.state.pipeline = mask_pipe

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "mode": cfg.effective_mode, "policy": cfg.policy}

    @app.get("/api/status")
    async def api_status(cwd: str | None = None, session_id: str | None = None) -> dict[str, Any]:
        vault = vault_mgr.resolve_vault(session_id=session_id, cwd=cwd)
        return {
            "ok": True,
            "version": __version__,
            "proxy_active": True,
            "listen": f"http://{cfg.host}:{cfg.port}",
            "mode": cfg.effective_mode,
            "policy": cfg.policy,
            "model_url": cfg.model_url,
            "model_name": cfg.model_name if cfg.model_url else None,
            "gliner_model": cfg.gliner_model if cfg.enable_gliner else None,
            "project_id": vault.project_id,
            "project_root": vault.project_root or (str(find_project_root(cwd)) if cwd else ""),
            "entity_count": len(vault.entities),
        }

    @app.post("/api/sessions/register")
    async def register_session(request: Request) -> JSONResponse:
        data = await request.json()
        session_id = str(data.get("session_id", "")).strip()
        cwd = str(data.get("cwd", "")).strip()
        if not session_id or not cwd:
            return JSONResponse({"error": "session_id and cwd are required"}, status_code=400)
        info = vault_mgr.register_session(session_id, cwd)
        return JSONResponse({"ok": True, **info})

    @app.post("/api/projects/register")
    async def register_project(request: Request) -> JSONResponse:
        data = await request.json()
        cwd = str(data.get("cwd", "")).strip()
        if not cwd:
            return JSONResponse({"error": "cwd is required"}, status_code=400)
        vault = vault_mgr.register_project(cwd)
        return JSONResponse({"ok": True, "project_id": vault.project_id})

    @app.post("/api/vault/entities")
    async def vault_entities(request: Request) -> JSONResponse:
        data = await request.json()
        cwd = data.get("cwd")
        project_id = data.get("project_id")
        types = data.get("types")
        vault = vault_mgr.resolve_vault(project_id=project_id, cwd=cwd)
        return JSONResponse({
            "project_id": vault.project_id,
            "entities": vault.list_public_entities(types=types),
        })

    @app.post("/api/anonymize/file")
    async def anonymize_file(request: Request) -> JSONResponse:
        data = await request.json()
        raw_path = str(data.get("path", "")).strip()
        cwd = data.get("cwd")
        write_shadow = bool(data.get("write_shadow", True))
        if not cwd or not raw_path:
            return JSONResponse({"error": "path is required"}, status_code=400)
        target = Path(raw_path).expanduser()
        if not target.is_absolute() and cwd:
            target = (Path(cwd) / target).resolve()
        else:
            target = target.resolve()
        root = find_project_root(cwd)
        if not _is_within(target, root):
            return JSONResponse({"error": "File outside project root"}, status_code=403)
        if not target.is_file():
            return JSONResponse({"error": "File not found"}, status_code=404)

        vault = vault_mgr.get_vault_for_path(root)
        try:
            text = _read_document_text(target)
            res = mask_pipe.mask_block(text, vault, kind="document")
        except MaskingError:
            return JSONResponse({"error": "Masking blocked"}, status_code=422)

        counts = Counter(m.group(1) for m in PLACEHOLDER_RE.finditer(res.masked_text))
        shadow_path: str | None = None
        if write_shadow:
            shadow = root / ".galerna-anon" / "shadow" / target.relative_to(root)
            if (not _is_within(shadow, root) or shadow.resolve() != shadow
                    or shadow == target or ".galerna-anon" in target.relative_to(root).parts):
                return JSONResponse({"error": "Unsafe shadow destination"}, status_code=403)
            _private_copy(shadow, res.masked_text, replace=True)
            shadow_path = str(shadow.relative_to(root))

        # If text is huge (> ~80k chars / ~20k tokens), return shadow path instead of full inline text
        if len(res.masked_text) > 80_000 and shadow_path:
            return JSONResponse({
                "shadow_path": shadow_path,
                "truncated": True,
                "counts": dict(counts),
                "tier_used": res.tier_used,
                "from_cache": res.from_cache,
                "guard_status": "clean",
            })

        return JSONResponse({
            "masked_text": res.masked_text,
            "shadow_path": shadow_path,
            "truncated": False,
            "counts": dict(counts),
            "tier_used": res.tier_used,
            "from_cache": res.from_cache,
            "guard_status": "clean",
        })

    @app.post("/api/restore/file")
    async def restore_file(request: Request) -> JSONResponse:
        data = await request.json()
        src_raw = str(data.get("src", "")).strip()
        dest_raw = str(data.get("dest", "")).strip()
        cwd = data.get("cwd")
        if not cwd or not src_raw or not dest_raw:
            return JSONResponse({"error": "src and dest are required"}, status_code=400)

        root = find_project_root(cwd)
        src = Path(src_raw).expanduser()
        dest = Path(dest_raw).expanduser()
        if not src.is_absolute() and cwd:
            src = (Path(cwd) / src).resolve()
        else:
            src = src.resolve()
        if not dest.is_absolute() and cwd:
            dest = (Path(cwd) / dest).resolve()
        else:
            dest = dest.resolve()

        if not _is_within(src, root) or not _is_within(dest, root):
            return JSONResponse(
                {"error": "File outside project root"},
                status_code=403,
            )
        if not src.is_file():
            return JSONResponse({"error": "Source file not found"}, status_code=404)

        vault = vault_mgr.get_vault_for_path(root)
        draft = src.read_text(encoding="utf-8")
        res = restore_text(draft, vault.entities)
        try:
            _private_copy(dest, res.text)
        except FileExistsError:
            return JSONResponse({"error": "Choose a new destination file"}, status_code=409)
        return JSONResponse({
            "dest": str(dest.relative_to(root)),
            "restored_count": res.replaced_count,
            "unknown_placeholders": res.unmapped_placeholders,
            "stray_placeholders": res.stray_placeholders,
        })

    # --- Anthropic Messages Proxy Routes ---
    @app.api_route("/anthropic/{path:path}", methods=["GET", "POST", "HEAD"])
    async def anthropic_route(request: Request, path: str) -> Response:
        return await handle_anthropic_proxy(
            request, path, project_id=None, config=cfg, vaults=vault_mgr, pipeline=mask_pipe
        )

    @app.api_route("/p/{project_id}/anthropic/{path:path}", methods=["GET", "POST", "HEAD"])
    async def anthropic_project_route(request: Request, project_id: str, path: str) -> Response:
        return await handle_anthropic_proxy(
            request, path, project_id=project_id, config=cfg, vaults=vault_mgr, pipeline=mask_pipe
        )

    # --- Codex ChatGPT-login Responses Proxy Routes (must end in /backend-api/codex) ---
    @app.api_route("/codex/backend-api/codex/{path:path}", methods=["GET", "POST", "HEAD"])
    async def codex_chatgpt_route(request: Request, path: str) -> Response:
        return await handle_openai_proxy(
            request,
            path,
            upstream_base=cfg.codex_upstream,
            provider_label="codex",
            project_id=None,
            config=cfg,
            vaults=vault_mgr,
            pipeline=mask_pipe,
        )

    @app.api_route("/p/{project_id}/codex/backend-api/codex/{path:path}", methods=["GET", "POST", "HEAD"])
    async def codex_chatgpt_project_route(request: Request, project_id: str, path: str) -> Response:
        return await handle_openai_proxy(
            request,
            path,
            upstream_base=cfg.codex_upstream,
            provider_label="codex",
            project_id=project_id,
            config=cfg,
            vaults=vault_mgr,
            pipeline=mask_pipe,
        )

    # --- OpenAI API-key Responses Proxy Routes ---
    @app.api_route("/openai/v1/{path:path}", methods=["GET", "POST", "HEAD"])
    async def openai_v1_route(request: Request, path: str) -> Response:
        return await handle_openai_proxy(
            request,
            path,
            upstream_base=cfg.openai_upstream,
            provider_label="openai",
            project_id=None,
            config=cfg,
            vaults=vault_mgr,
            pipeline=mask_pipe,
        )

    @app.api_route("/p/{project_id}/openai/v1/{path:path}", methods=["GET", "POST", "HEAD"])
    async def openai_v1_project_route(request: Request, project_id: str, path: str) -> Response:
        return await handle_openai_proxy(
            request,
            path,
            upstream_base=cfg.openai_upstream,
            provider_label="openai",
            project_id=project_id,
            config=cfg,
            vaults=vault_mgr,
            pipeline=mask_pipe,
        )

    return app
