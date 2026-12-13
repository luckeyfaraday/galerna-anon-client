"""Cross-platform configuration for the Galerna Anon daemon and CLI."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def default_config_dir() -> Path:
    """Platform-appropriate user config directory (Windows APPDATA, macOS App Support, Linux XDG)."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Roaming") / "galerna-anon"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "galerna-anon"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "galerna-anon"


def default_data_dir() -> Path:
    """Platform-appropriate user data directory for vaults, caches, and local models."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "galerna-anon"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "galerna-anon"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "galerna-anon"


def default_config_path() -> Path:
    return default_config_dir() / "config.json"


def load_user_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or default_config_path()
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_user_config(data: dict[str, Any], path: Path | None = None) -> Path:
    cfg_path = path or default_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def find_project_root(cwd: str | Path | None = None) -> Path:
    """Resolve the git root for ``cwd``, or fall back to the resolved directory itself."""
    path = Path(cwd or os.getcwd()).expanduser().resolve()
    if path.is_file():
        path = path.parent
    try:
        res = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip()).resolve()
    except Exception:
        pass
    return path


def project_id_for_path(path: str | Path) -> str:
    root = find_project_root(path)
    digest = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:12]
    return f"prj_{digest}"


def _cfg_or_env(env_key: str, cfg_key: str, default: Any = None) -> Any:
    val = os.environ.get(env_key)
    if val is not None and val != "":
        return val
    user_cfg = load_user_config()
    if cfg_key in user_cfg and user_cfg[cfg_key] not in (None, ""):
        return user_cfg[cfg_key]
    return default


@dataclass
class DaemonConfig:
    host: str = "127.0.0.1"
    port: int = 8742
    data_dir: Path = field(default_factory=default_data_dir)
    # Model backend (OpenAI-compatible, e.g. Ollama or llama-server)
    model_url: str | None = field(
        default_factory=lambda: _cfg_or_env("GALERNA_ANON_MODEL_URL", "model_url", None)
    )
    model_name: str = field(
        default_factory=lambda: str(_cfg_or_env("GALERNA_ANON_MODEL_NAME", "model_name", "galerna-anon-1.0-8b"))
    )
    model_api_key: str = field(
        default_factory=lambda: str(_cfg_or_env("GALERNA_ANON_MODEL_API_KEY", "model_api_key", "local"))
    )
    model_timeout_sec: float = field(
        default_factory=lambda: float(_cfg_or_env("GALERNA_ANON_MODEL_TIMEOUT", "model_timeout_sec", "600"))
    )
    # Mode: "auto" (model if model_url set, else gliner), "model", "gliner"
    mode: str = field(
        default_factory=lambda: str(_cfg_or_env("GALERNA_ANON_MODE", "mode", "auto"))
    )
    # Policy: "documents" (default: fast tiers for code/tool output, 8B for prompts/docs/flagged)
    #         "strict" (8B on every new text block when model_url is configured)
    policy: str = field(
        default_factory=lambda: str(_cfg_or_env("GALERNA_ANON_POLICY", "policy", "documents"))
    )
    # GLiNER settings
    gliner_model: str = field(
        default_factory=lambda: str(_cfg_or_env("GALERNA_ANON_GLINER_MODEL", "gliner_model", "urchade/gliner_multi_pii-v1"))
    )
    gliner_threshold: float = field(
        default_factory=lambda: float(_cfg_or_env("GALERNA_ANON_GLINER_THRESHOLD", "gliner_threshold", "0.45"))
    )
    enable_gliner: bool = field(
        default_factory=lambda: os.environ.get("GALERNA_ANON_ENABLE_GLINER", "1") != "0"
    )
    # Upstream endpoints
    anthropic_upstream: str = field(
        default_factory=lambda: os.environ.get("GALERNA_ANON_ANTHROPIC_UPSTREAM", "https://api.anthropic.com")
    )
    codex_upstream: str = field(
        default_factory=lambda: os.environ.get("GALERNA_ANON_CODEX_UPSTREAM", "https://chatgpt.com/backend-api/codex")
    )
    openai_upstream: str = field(
        default_factory=lambda: os.environ.get("GALERNA_ANON_OPENAI_UPSTREAM", "https://api.openai.com/v1")
    )
    # Optional JSONL capture of outbound upstream request bodies (for leak audits)
    capture_log: Path | None = field(
        default_factory=lambda: (
            Path(os.environ["GALERNA_ANON_CAPTURE_LOG"]).expanduser()
            if os.environ.get("GALERNA_ANON_CAPTURE_LOG")
            else None
        )
    )

    @property
    def vaults_dir(self) -> Path:
        return self.data_dir / "vaults"

    @property
    def caches_dir(self) -> Path:
        return self.data_dir / "caches"

    @property
    def effective_mode(self) -> str:
        if self.mode == "auto":
            return "model" if self.model_url else "gliner"
        return self.mode
