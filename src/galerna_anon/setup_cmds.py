"""Setup, client installers (`install-claude`, `install-codex`), and `doctor` diagnostics."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from .config import (
    DaemonConfig,
    default_config_path,
    default_data_dir,
    load_user_config,
    save_user_config,
)
from .proxy_bridge import (
    DEFAULT_GLINER_MODEL,
    PRIVACY_PROXY_SYSTEM_PROMPT,
    _resolve_local_snapshot,
)

GGUF_HF_REPO = "galerna/galerna-anon-1.0-8b-GGUF"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
DEFAULT_MODEL_NAME = "galerna-anon-1.0-8b"

QUANT_FILES: dict[str, str] = {
    "Q8_0": "galerna-anon-1.0-8b-Q8_0.gguf",
    "Q5_K_M": "galerna-anon-1.0-8b-Q5_K_M.gguf",
    "Q4_K_M": "galerna-anon-1.0-8b-Q4_K_M.gguf",
}


def detect_nvidia_vram_mb() -> tuple[int, int] | None:
    """Return ``(total_mb, free_mb)`` of the largest NVIDIA GPU via ``nvidia-smi``, or None."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None
    try:
        res = subprocess.run(
            [nvsmi, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return None
        best: tuple[int, int] | None = None
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                pair = (int(parts[0]), int(parts[1]))
                if best is None or pair[0] > best[0]:
                    best = pair
        return best
    except Exception:
        return None


def detect_system_ram_gb() -> float:
    """Cross-platform total system RAM in GiB."""
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return stat.ullTotalPhys / (1024 ** 3)
        except Exception:
            return 16.0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024 ** 3)
    except Exception:
        pass
    return 16.0


def pick_gguf_quant(
    vram_mb: tuple[int, int] | None,
    ram_gb: float,
) -> tuple[str, str, str]:
    """Select ``(quant, filename, reason)`` based on NVIDIA VRAM first, else system RAM.

    VRAM rules (per GGUF eval: Q5_K_M matches Q8_0 at 94.5% clean / 99.5% round-trip and is ~37% faster):
    - >= 12 GB (12288 MiB): Q5_K_M
    - 8-11 GB (8192..12287 MiB): Q4_K_M
    - < 8 GB: Q4_K_M
    Fallback (no NVIDIA GPU):
    - < 16 GB RAM: Q4_K_M
    - >= 16 GB RAM: Q5_K_M
    """
    if vram_mb is not None:
        total_mb, free_mb = vram_mb
        total_gb = total_mb / 1024.0
        free_gb = free_mb / 1024.0
        if total_mb >= 12288:
            return ("Q5_K_M", QUANT_FILES["Q5_K_M"], f"NVIDIA GPU {total_gb:.1f} GB VRAM (>= 12 GB)")
        if total_mb >= 8192:
            return ("Q4_K_M", QUANT_FILES["Q4_K_M"], f"NVIDIA GPU {total_gb:.1f} GB VRAM ({free_gb:.1f} GB free, 8-11 GB tier)")
        return ("Q4_K_M", QUANT_FILES["Q4_K_M"], f"NVIDIA GPU {total_gb:.1f} GB VRAM (< 8 GB)")

    if ram_gb < 16.0:
        return ("Q4_K_M", QUANT_FILES["Q4_K_M"], f"No NVIDIA GPU detected; {ram_gb:.1f} GB RAM (< 16 GB)")
    return ("Q5_K_M", QUANT_FILES["Q5_K_M"], f"No NVIDIA GPU detected; {ram_gb:.1f} GB RAM (>= 16 GB)")


def render_modelfile(gguf_path: Path) -> str:
    """Render the Ollama Modelfile with full GPU offload (num_gpu 999) and exact system prompt."""
    # Use POSIX-style forward slashes or quoted path so Ollama on Windows parses spaces cleanly
    from_path = str(gguf_path.resolve()).replace("\\", "/")
    return (
        "# Ollama Modelfile for Galerna Anon 1.0 8B (text-only GGUF)\n"
        "# Requires Ollama >= 0.13.1 (ministral-3 support).\n\n"
        f'FROM "{from_path}"\n\n'
        "PARAMETER num_gpu 999\n"
        "PARAMETER num_ctx 8192\n"
        "PARAMETER temperature 0\n"
        "PARAMETER top_p 0.95\n\n"
        f'SYSTEM """{PRIVACY_PROXY_SYSTEM_PROMPT}"""\n'
    )


# Tokenizer/config files of the GLiNER backbone (no weights: GLiNER's own checkpoint holds them).
_GLINER_BACKBONE_PATTERNS = ["*.json", "*.model", "*.txt"]


def _gliner_backbone(snapshot: str) -> str | None:
    """Backbone repo named in a GLiNER snapshot's ``gliner_config.json`` (e.g. microsoft/mdeberta-v3-base)."""
    try:
        cfg = json.loads((Path(snapshot) / "gliner_config.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    name = cfg.get("model_name") if isinstance(cfg, dict) else None
    return name if isinstance(name, str) and name else None


def _hf_snapshot(repo_id: str, **kwargs: Any) -> str:
    """``snapshot_download`` of a public repo, retrying anonymously if a stored token is rejected."""
    from huggingface_hub import snapshot_download  # type: ignore

    try:
        return snapshot_download(repo_id=repo_id, **kwargs)
    except Exception as exc:
        if _hf_http_status(exc) not in (401, 403):
            raise
    return snapshot_download(repo_id=repo_id, token=False, **kwargs)


def _ensure_gliner_cached(model_name: str = DEFAULT_GLINER_MODEL) -> tuple[bool, str]:
    """Ensure GLiNER and its backbone's tokenizer/config are in the local Hugging Face cache.

    The daemon loads GLiNER with HF_HUB_OFFLINE=1, so the backbone tokenizer must be cached too.
    Downloads only what is missing.
    """
    try:
        local = _resolve_local_snapshot(model_name)
        if local is None:
            local = _hf_snapshot(model_name)
            msg = f"downloaded to {local}"
        else:
            msg = f"already cached at {local}"
        backbone = _gliner_backbone(local)
        if backbone and _resolve_local_snapshot(backbone) is None:
            _hf_snapshot(backbone, allow_patterns=_GLINER_BACKBONE_PATTERNS)
            msg += f" (+ {backbone} tokenizer/config)"
        return True, msg
    except Exception as exc:
        return False, f"failed to download {model_name}: {exc}"


def _hf_http_status(exc: BaseException) -> int | None:
    """HTTP status code carried by a huggingface_hub error, if any."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def resolve_gguf_access(
    filename: str,
    token: str | None,
    repo_id: str = GGUF_HF_REPO,
) -> tuple[str | bool, int | None]:
    """Check that ``repo_id/filename`` is downloadable with a HEAD request (nothing is downloaded).

    Tries the user's Hugging Face token first when one exists, then anonymous access, so setup works
    without any token once the repo is public. Returns ``(token_to_use, size_bytes)``, where
    ``token_to_use`` is the token string or ``False`` (anonymous). Raises ``RuntimeError`` with a
    readable message when neither works.
    """
    from huggingface_hub import get_hf_file_metadata, hf_hub_url  # type: ignore

    url = hf_hub_url(repo_id=repo_id, filename=filename)
    attempts: list[str | bool] = [token] if token else []
    attempts.append(False)
    last_exc: BaseException | None = None
    for attempt in attempts:
        try:
            meta = get_hf_file_metadata(url, token=attempt)
            return attempt, meta.size
        except Exception as exc:
            last_exc = exc
            if attempt is not False:
                print(
                    f"[WARN] Access to {repo_id} with your Hugging Face token failed "
                    f"({_hf_http_status(exc) or type(exc).__name__}); retrying without a token."
                )
    status = _hf_http_status(last_exc) if last_exc else None
    if status in (401, 403, 404):
        raise RuntimeError(
            f"{repo_id}/{filename} is not publicly downloadable (HTTP {status}). If you were given "
            "early access, set HF_TOKEN or run `hf auth login` and re-run setup."
        )
    raise RuntimeError(f"could not reach Hugging Face for {repo_id}/{filename}: {last_exc}")


def _get_hf_token() -> str | None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(key)
        if val and val.strip():
            return val.strip()
    try:
        from huggingface_hub import get_token  # type: ignore

        tok = get_token()
        if tok:
            return tok
    except Exception:
        pass
    return None


def cmd_setup(args: argparse.Namespace) -> int:
    """One-time setup: cache GLiNER, optionally download 8B GGUF + create Ollama model, write config."""
    cfg_path = Path(args.config_path).expanduser() if getattr(args, "config_path", None) else default_config_path()
    data_dir = Path(args.data_dir).expanduser() if getattr(args, "data_dir", None) else default_data_dir()
    user_cfg = load_user_config(cfg_path)

    print("== Galerna Anon setup ==")
    # 1. GLiNER fast tier
    ok_gliner, gliner_msg = _ensure_gliner_cached(DEFAULT_GLINER_MODEL)
    status_tag = "OK" if ok_gliner else "FAIL"
    print(f"[{status_tag}] GLiNER ({DEFAULT_GLINER_MODEL}): {gliner_msg}")
    if not ok_gliner:
        return 1

    user_cfg.setdefault("mode", "auto")
    user_cfg.setdefault("policy", "documents")
    user_cfg.setdefault("gliner_model", DEFAULT_GLINER_MODEL)

    # 2. Optional 8B GGUF via Ollama
    if getattr(args, "model", False):
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            print("[FAIL] Ollama not found in PATH. Install Ollama >= 0.13.1 first: https://ollama.com/download")
            return 1
        vram = detect_nvidia_vram_mb()
        ram_gb = detect_system_ram_gb()
        if getattr(args, "quant", None):
            quant = args.quant
            filename = QUANT_FILES[quant]
            reason = "requested via --quant"
        else:
            quant, filename, reason = pick_gguf_quant(vram, ram_gb)

        print(f"[INFO] Selected quant {quant} ({filename}) — {reason}")
        models_dir = data_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        gguf_path = models_dir / filename

        if gguf_path.is_file():
            print(f"[OK] GGUF already present: {gguf_path}")
        else:
            try:
                hf_token, size = resolve_gguf_access(filename, _get_hf_token())
            except Exception as exc:
                print(f"[FAIL] {exc}")
                return 1
            size_str = f" ({size / 1e9:.1f} GB)" if size else ""
            auth_str = "with your Hugging Face token" if hf_token else "anonymously"
            print(f"[INFO] Downloading {GGUF_HF_REPO}/{filename}{size_str} {auth_str} ...")
            try:
                from huggingface_hub import hf_hub_download  # type: ignore

                downloaded = hf_hub_download(
                    repo_id=GGUF_HF_REPO,
                    filename=filename,
                    local_dir=str(models_dir),
                    token=hf_token,
                )
                gguf_path = Path(downloaded)
                print(f"[OK] Downloaded GGUF to {gguf_path}")
            except Exception as exc:
                print(f"[FAIL] GGUF download failed: {exc}")
                return 1

        modelfile_path = models_dir / "Modelfile"
        modelfile_path.write_text(render_modelfile(gguf_path), encoding="utf-8")
        model_name = getattr(args, "model_name", None) or DEFAULT_MODEL_NAME
        print(f"[INFO] Creating Ollama model `{model_name}` (GPU offload enabled: num_gpu=999)...")
        res = subprocess.run(
            [ollama_bin, "create", model_name, "-f", str(modelfile_path)],
            check=False,
        )
        if res.returncode != 0:
            print(f"[FAIL] `ollama create {model_name}` exited with code {res.returncode}")
            return res.returncode
        print(f"[OK] Created Ollama model `{model_name}`")

        user_cfg["model_url"] = DEFAULT_OLLAMA_URL
        user_cfg["model_name"] = model_name
        user_cfg["mode"] = "auto"

    saved = save_user_config(user_cfg, cfg_path)
    print(f"[OK] Saved config to {saved}")
    print("\nSummary:")
    print(f"  Config file : {saved}")
    print(f"  Data dir    : {data_dir}")
    print(f"  Mode        : {user_cfg.get('mode', 'auto')} (effective: {'model' if user_cfg.get('model_url') else 'gliner'})")
    print(f"  Model URL   : {user_cfg.get('model_url') or '(none — GLiNER + guard fast tier)'}")
    print(f"  Model name  : {user_cfg.get('model_name') or '(none)'}")
    print("\nNext steps:")
    print("  1. Install Claude Code plugin:  galerna-anon install-claude")
    print("  2. Start the local daemon:      galerna-anon serve")
    print("  3. Verify setup:                galerna-anon doctor")
    print("  4. Run Claude Code:             galerna-anon run claude")
    return 0


def _read_settings(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Refusing to overwrite invalid settings in {path.name}")
    return data


def _merge_hooks_json(path: Path) -> None:
    """Idempotently add SessionStart and UserPromptSubmit galerna-anon hooks to a JSON file."""
    data = _read_settings(path)

    hooks = data.get("hooks", {})
    if not isinstance(hooks, dict):
        raise ValueError("Invalid existing hooks configuration")

    desired = {
        "SessionStart": "galerna-anon hook session-start",
        "UserPromptSubmit": "galerna-anon hook user-prompt-submit",
    }
    for event_name, cmd_str in desired.items():
        entries = hooks.get(event_name, [])
        if not isinstance(entries, list):
            raise ValueError("Invalid existing hook entries")
        already = any(
            isinstance(e, dict)
            and any(
                isinstance(h, dict) and h.get("command") == cmd_str
                for h in (e.get("hooks") or [])
            )
            for e in entries
        )
        if not already:
            entries.append({"hooks": [{"type": "command", "command": cmd_str}]})
        hooks[event_name] = entries

    data["hooks"] = hooks
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_claude_plugin_files(plugin_dir: Path) -> None:
    (plugin_dir / ".claude-plugin").mkdir(parents=True, exist_ok=True)
    (plugin_dir / "hooks").mkdir(parents=True, exist_ok=True)
    (plugin_dir / "skills" / "galerna-anon").mkdir(parents=True, exist_ok=True)

    (plugin_dir / ".claude-plugin" / "plugin.json").write_text(
        json.dumps(
            {
                "name": "galerna-anon",
                "version": "0.1.1",
                "description": (
                    "Galerna Anon local privacy proxy glue: MCP server, SessionStart registration, "
                    "UserPromptSubmit seatbelt, and placeholder-handling skill."
                ),
                "author": {"name": "Galerna"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (plugin_dir / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "galerna-anon": {
                        "command": "galerna-anon",
                        "args": ["mcp"],
                        "timeout": 900000,
                    }
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (plugin_dir / "hooks" / "hooks.json").write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [{"hooks": [{"type": "command", "command": "galerna-anon hook session-start"}]}],
                    "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "galerna-anon hook user-prompt-submit"}]}],
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (plugin_dir / "skills" / "galerna-anon" / "SKILL.md").write_text(
        "---\n"
        "name: galerna-anon\n"
        "description: Rules for working with Galerna Anon placeholders ([PERSON_1], [TAX_ID_1], etc.) when the local privacy proxy is active.\n"
        "---\n\n"
        "# Galerna Anon Placeholders\n\n"
        "You are running behind the local **Galerna Anon** privacy proxy. Personal and client-identifying data is replaced with typed placeholders "
        "such as `[PERSON_1]`, `[COMPANY_1]`, `[TAX_ID_1]`, `[IBAN_1]`, `[PHONE_1]`, `[EMAIL_1]` before reaching you, and restored deterministically "
        "before the user sees your reply or before files are written.\n\n"
        "Follow these rules:\n"
        "1. **Keep placeholders verbatim.** Never alter casing, spacing, or brackets.\n"
        "2. **Write naturally as if they were the real names/values** and never comment on masking or placeholders.\n"
        "3. **Use `vault_entities`** (via the `galerna-anon` MCP server) if you need grammatical gender/number.\n"
        "4. **Use `anonymize_file` / `restore_file` / `status`** for explicit document workflows when needed.\n",
        encoding="utf-8",
    )


def cmd_install_claude(args: argparse.Namespace) -> int:
    """Install the Galerna Anon Claude Code plugin (MCP server + SessionStart/UserPromptSubmit hooks).

    Keeps `galerna-anon run claude` as the opt-in per-launch proxy entrypoint (does not set a global
    ANTHROPIC_BASE_URL in ~/.claude/settings.json).
    """
    home = Path.home()
    plugin_dir = default_data_dir() / "claude-plugin"
    _write_claude_plugin_files(plugin_dir)
    print(f"[OK] Wrote plugin bundle to {plugin_dir}")

    # 1. Register MCP server in ~/.claude.json (works cross-platform even if claude isn't running)
    claude_json = home / ".claude.json"
    cj_data = _read_settings(claude_json)
    mcp_servers = cj_data.get("mcpServers", {})
    if not isinstance(mcp_servers, dict):
        raise ValueError("Invalid existing MCP configuration")
    mcp_servers["galerna-anon"] = {
        "type": "stdio",
        "command": "galerna-anon",
        "args": ["mcp"],
    }
    cj_data["mcpServers"] = mcp_servers
    claude_json.write_text(json.dumps(cj_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Registered `galerna-anon` MCP server in {claude_json}")

    # 2. Merge SessionStart & UserPromptSubmit seatbelt hooks into ~/.claude/settings.json
    settings_json = home / ".claude" / "settings.json"
    _merge_hooks_json(settings_json)
    print(f"[OK] Installed SessionStart + UserPromptSubmit seatbelt hooks in {settings_json}")
    print("\nLaunch Claude Code through the local proxy with:")
    print("  galerna-anon run claude")
    return 0


def cmd_install_codex(args: argparse.Namespace) -> int:
    """Install Galerna Anon hooks for Codex (`~/.codex/hooks.json`) and print optional MCP/provider snippet."""
    hooks_json = Path.home() / ".codex" / "hooks.json"
    _merge_hooks_json(hooks_json)
    print(f"[OK] Installed SessionStart + UserPromptSubmit seatbelt hooks in {hooks_json}")
    print("\nLaunch Codex through the local proxy with:")
    print("  galerna-anon run codex            # ChatGPT sign-in")
    print("  galerna-anon run codex --api-key  # OpenAI API key")
    return 0


def _check_claude_installed() -> tuple[bool, str]:
    home = Path.home()
    plugin_ok = (default_data_dir() / "claude-plugin" / ".claude-plugin" / "plugin.json").is_file()
    mcp_ok = False
    claude_json = home / ".claude.json"
    if claude_json.is_file():
        try:
            cj = json.loads(claude_json.read_text(encoding="utf-8"))
            mcp_ok = isinstance(cj, dict) and "galerna-anon" in (cj.get("mcpServers") or {})
        except Exception:
            pass
    hooks_ok = False
    settings_json = home / ".claude" / "settings.json"
    if settings_json.is_file():
        try:
            txt = settings_json.read_text(encoding="utf-8")
            hooks_ok = "galerna-anon hook user-prompt-submit" in txt
        except Exception:
            pass
    if mcp_ok and hooks_ok:
        return True, f"MCP + seatbelt hooks installed (plugin dir: {default_data_dir() / 'claude-plugin'})"
    missing = []
    if not plugin_ok:
        missing.append("plugin dir")
    if not mcp_ok:
        missing.append("MCP server (~/.claude.json)")
    if not hooks_ok:
        missing.append("hooks (~/.claude/settings.json)")
    return False, f"missing {', '.join(missing)} — run `galerna-anon install-claude`"


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check Ollama, GPU offload, GLiNER, local proxy daemon, and Claude Code plugin."""
    cfg = DaemonConfig(host=args.host, port=args.port)
    cfg_path = default_config_path()
    any_fail = False

    def _row(status: str, name: str, detail: str) -> None:
        nonlocal any_fail
        if status == "FAIL":
            any_fail = True
        print(f"[{status:4s}] {name:<22s} {detail}")

    print("== Galerna Anon doctor ==")

    # 1. Config
    if cfg_path.is_file():
        _row("PASS", "Config", f"{cfg_path} (mode={cfg.effective_mode}, policy={cfg.policy})")
    else:
        _row("WARN", "Config", f"not found at {cfg_path} (using defaults; run `galerna-anon setup`)")

    # 2. GLiNER local cache
    gliner_snap = _resolve_local_snapshot(cfg.gliner_model)
    backbone = _gliner_backbone(gliner_snap) if gliner_snap else None
    if gliner_snap and backbone and _resolve_local_snapshot(backbone) is None:
        _row("FAIL", "GLiNER fast tier", f"{backbone} tokenizer not cached — run `galerna-anon setup`")
    elif gliner_snap:
        _row("PASS", "GLiNER fast tier", f"{cfg.gliner_model} cached locally")
    else:
        _row("FAIL", "GLiNER fast tier", f"{cfg.gliner_model} not cached — run `galerna-anon setup`")

    # 3. Ollama reachable + model present
    ollama_base = DEFAULT_OLLAMA_BASE
    if cfg.model_url and "11434" in cfg.model_url:
        ollama_base = cfg.model_url.split("/v1")[0].rstrip("/")
    ollama_ok = False
    model_present = False
    try:
        with httpx.Client(timeout=3.0) as client:
            r = client.get(f"{ollama_base}/api/tags")
            if r.status_code == 200:
                ollama_ok = True
                models = [m.get("name", "") for m in (r.json().get("models") or [])]
                model_present = any(
                    m == cfg.model_name or m.startswith(f"{cfg.model_name}:")
                    for m in models
                )
    except Exception:
        ollama_ok = False

    if ollama_ok and model_present:
        _row("PASS", "Ollama + 8B model", f"reachable at {ollama_base}, model `{cfg.model_name}` installed")
    elif ollama_ok:
        sev = "FAIL" if cfg.effective_mode == "model" else "WARN"
        _row(sev, "Ollama + 8B model", f"reachable at {ollama_base}, but `{cfg.model_name}` not found (run `galerna-anon setup --model`)")
    else:
        sev = "FAIL" if cfg.effective_mode == "model" else "WARN"
        _row(sev, "Ollama + 8B model", f"not reachable at {ollama_base} (GLiNER fallback active)" if sev == "WARN" else f"not reachable at {ollama_base}")

    # 4. GPU offload + effective context window check (nvidia-smi + Ollama /api/ps + /api/show)
    vram = detect_nvidia_vram_mb()
    vram_str = f"NVIDIA {vram[0]/1024:.1f} GB VRAM ({vram[1]/1024:.1f} GB free)" if vram else "no NVIDIA GPU detected"
    effective_ctx: int | None = None
    if ollama_ok:
        try:
            with httpx.Client(timeout=3.0) as client:
                ps = client.get(f"{ollama_base}/api/ps")
                running = ps.json().get("models") or [] if ps.status_code == 200 else []
            matched = [
                m for m in running
                if m.get("name", "") == cfg.model_name or m.get("name", "").startswith(f"{cfg.model_name}:")
            ]
            if matched:
                m = matched[0]
                size = int(m.get("size") or 0)
                vram_used = int(m.get("size_vram") or 0)
                if m.get("context_length"):
                    effective_ctx = int(m["context_length"])
                pct = int(round(100 * vram_used / size)) if size > 0 else 0
                if pct >= 99:
                    _row("PASS", "GPU offload", f"{pct}% GPU in Ollama ({vram_str})")
                else:
                    _row("WARN", "GPU offload", f"only {pct}% GPU in Ollama ({vram_str}) — consider a smaller quant (Q4_K_M)")
            else:
                _row("WARN", "GPU offload", f"model not currently loaded in Ollama ({vram_str}); check `ollama ps` after first request")

            if effective_ctx is None and model_present:
                with httpx.Client(timeout=3.0) as client:
                    sh = client.post(f"{ollama_base}/api/show", json={"name": cfg.model_name})
                if sh.status_code == 200:
                    params = str(sh.json().get("parameters") or "")
                    for line in params.splitlines():
                        parts = line.split()
                        if len(parts) >= 2 and parts[0] == "num_ctx" and parts[1].isdigit():
                            effective_ctx = int(parts[1])
                            break
            if effective_ctx is not None:
                if effective_ctx >= 8192:
                    _row("PASS", "Context window", f"{effective_ctx} tokens (>= 8192)")
                else:
                    _row(
                        "WARN",
                        "Context window",
                        f"Ollama model reports {effective_ctx} (< 8192); galerna-anon also sends num_ctx=8192 per request — re-run `galerna-anon setup --model` to update Modelfile",
                    )
            elif model_present:
                _row(
                    "WARN",
                    "Context window",
                    "Modelfile has no explicit num_ctx (Ollama defaults to 4096); galerna-anon sends num_ctx=8192 per request",
                )
        except Exception as exc:
            _row("WARN", "GPU offload", f"could not query {ollama_base}/api/ps ({exc}); {vram_str}")
    else:
        _row("WARN", "GPU offload", f"Ollama not running ({vram_str})")

    # 5. Proxy daemon up
    proxy_url = f"http://{cfg.host}:{cfg.port}"
    try:
        with httpx.Client(timeout=2.0) as client:
            h = client.get(f"{proxy_url}/health")
            if h.status_code == 200:
                info = h.json()
                _row("PASS", "Proxy daemon", f"running at {proxy_url} (mode={info.get('mode')}, policy={info.get('policy')})")
            else:
                _row("FAIL", "Proxy daemon", f"unexpected HTTP {h.status_code} at {proxy_url}")
    except Exception:
        _row("FAIL", "Proxy daemon", f"not running at {proxy_url} — start with `galerna-anon serve`")

    # 6. Claude Code plugin installed
    cc_ok, cc_msg = _check_claude_installed()
    _row("PASS" if cc_ok else "FAIL", "Claude Code plugin", cc_msg)

    return 1 if any_fail else 0
