"""CLI entrypoint for `galerna-anon`: serve, mcp, status, run (claude/codex), hook, forget."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from .config import DaemonConfig, default_data_dir, find_project_root, project_id_for_path
from .daemon import create_app
from .local_access import check_url, local_headers
from .setup_cmds import cmd_doctor, cmd_install_claude, cmd_install_codex, cmd_setup
from .vault import VaultManager


def _daemon_url(host: str = "127.0.0.1", port: int = 8742) -> str:
    if host != "127.0.0.1" or port != 8742:
        return check_url(f"http://{host}:{port}")
    return check_url(os.environ.get("GALERNA_ANON_DAEMON_URL", f"http://{host}:{port}"))


def _check_daemon_alive(base_url: str, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            r = client.get(f"{base_url}/health")
            if r.status_code == 200:
                return r.json()
    except Exception:
        pass
    return None


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = DaemonConfig(
        host=args.host,
        port=args.port,
        data_dir=Path(args.data_dir).expanduser() if args.data_dir else default_data_dir(),
        enable_gliner=not args.no_gliner,
    )
    if args.model_url:
        cfg.model_url = args.model_url
    if args.model_name:
        cfg.model_name = args.model_name
    if args.mode:
        cfg.mode = args.mode
    if args.policy:
        cfg.policy = args.policy
    if args.capture_log:
        cfg.capture_log = Path(args.capture_log).expanduser()
    if args.anthropic_upstream:
        cfg.anthropic_upstream = args.anthropic_upstream
    if args.codex_upstream:
        cfg.codex_upstream = args.codex_upstream
    if args.openai_upstream:
        cfg.openai_upstream = args.openai_upstream

    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level=args.log_level, access_log=False)
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    base = _daemon_url(args.host, args.port)
    try:
        with httpx.Client(trust_env=False, timeout=3.0) as client:
            r = client.get(f"{base}/api/status", headers=local_headers(base), params={"cwd": os.getcwd()})
            r.raise_for_status()
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))
            return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "proxy_active": False, "daemon_url": base, "error": str(exc)}, indent=2))
        return 1


def _launch_client(binary: str, cmd_args: list[str], env: dict[str, str]) -> int:
    """Exec on POSIX; subprocess.run on Windows (handles .cmd/.exe shims and exit codes cleanly)."""
    if sys.platform == "win32":
        return int(subprocess.run([binary, *cmd_args], env=env, check=False).returncode)
    os.execvpe(binary, [binary, *cmd_args], env)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    base = _daemon_url(args.host, args.port)
    health = _check_daemon_alive(base)
    if health is None:
        print(
            f"ERROR: galerna-anon daemon is not running at {base}.\n"
            "Start it first with: galerna-anon serve",
            file=sys.stderr,
        )
        return 2

    root = find_project_root(os.getcwd())
    pid = project_id_for_path(root)
    # Let the daemon mask the project folder name (often the client's name) from the first request.
    try:
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            client.post(f"{base}/api/projects/register", headers=local_headers(base), json={"cwd": os.getcwd()}).raise_for_status()
    except Exception as exc:
        print(
            f"ERROR: could not register this project with the galerna-anon daemon at {base} ({exc}).\n"
            "Restart the daemon (`galerna-anon serve`) so it matches this galerna-anon version.",
            file=sys.stderr,
        )
        return 2
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]

    if args.client == "claude":
        binary = shutil.which("claude")
        if not binary:
            print("ERROR: `claude` CLI not found in PATH.", file=sys.stderr)
            return 127
        env = dict(os.environ)
        env["ANTHROPIC_BASE_URL"] = f"{base}/p/{pid}/anthropic"
        # DESIGN §2.2: required when proxy rewrites system prompt
        env["CLAUDE_CODE_ATTRIBUTION_HEADER"] = "0"
        env["GALERNA_ANON_DAEMON_URL"] = base
        return _launch_client(binary, extra, env)

    if args.client == "codex":
        binary = shutil.which("codex")
        if not binary:
            print("ERROR: `codex` CLI not found in PATH.", file=sys.stderr)
            return 127
        env = dict(os.environ)
        env["GALERNA_ANON_DAEMON_URL"] = base
        if args.api_key:
            # OpenAI API-key flavour (DESIGN §5)
            codex_args = [
                "-c",
                f'openai_base_url="{base}/p/{pid}/openai/v1"',
                *extra,
            ]
        else:
            # ChatGPT sign-in flavour (DESIGN §5: URL must end in /backend-api/codex)
            codex_args = [
                "-c", 'model_provider="galerna-anon"',
                "-c", 'model_providers.galerna-anon.name="Galerna Anon (local)"',
                "-c", f'model_providers.galerna-anon.base_url="{base}/p/{pid}/codex/backend-api/codex"',
                "-c", 'model_providers.galerna-anon.wire_api="responses"',
                "-c", "model_providers.galerna-anon.requires_openai_auth=true",
                *extra,
            ]
        return _launch_client(binary, codex_args, env)

    print(f"ERROR: unsupported client {args.client!r}", file=sys.stderr)
    return 2


def _cmd_hook(args: argparse.Namespace) -> int:
    """Shared SessionStart and UserPromptSubmit seatbelt hook for Claude Code and Codex."""
    raw = sys.stdin.read()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except Exception:
        data = {}

    base = _daemon_url(args.host, args.port)
    event = args.event

    if event == "session-start":
        session_id = str(data.get("session_id") or data.get("sessionId") or "").strip()
        cwd = str(data.get("cwd") or os.getcwd())
        health = _check_daemon_alive(base)
        if health is None:
            msg = (
                f"WARNING: Galerna Anon daemon is NOT running at {base}. "
                "Prompts will be blocked by the seatbelt hook until you start `galerna-anon serve`."
            )
            print(json.dumps({
                "hookSpecificOutput": {
                    "hookEventName": "SessionStart",
                    "additionalContext": msg,
                }
            }))
            return 0
        if session_id:
            try:
                with httpx.Client(trust_env=False, timeout=2.0) as client:
                    client.post(
                        f"{base}/api/sessions/register", headers=local_headers(base),
                        json={"session_id": session_id, "cwd": cwd},
                    )
            except Exception:
                pass
        return 0

    if event == "user-prompt-submit":
        health = _check_daemon_alive(base)
        if health is None:
            # Seatbelt: block the prompt when the proxy daemon is off!
            reason = (
                f"Galerna Anon seatbelt: local privacy proxy daemon at {base} is not running. "
                "Start `galerna-anon serve` before sending prompts."
            )
            print(json.dumps({"decision": "block", "reason": reason}))
            return 0
        # Also verify ANTHROPIC_BASE_URL when running inside Claude Code (if env indicates CC)
        if os.environ.get("CLAUDECODE") == "1":
            anth = os.environ.get("ANTHROPIC_BASE_URL", "")
            if not anth.startswith(base + "/"):
                reason = (
                    f"Galerna Anon seatbelt: ANTHROPIC_BASE_URL is not pointed at {base} "
                    "(launch with `galerna-anon run claude` or set ANTHROPIC_BASE_URL)."
                )
                print(json.dumps({"decision": "block", "reason": reason}))
                return 0
        return 0

    return 0


def _cmd_mcp(_args: argparse.Namespace) -> int:
    # Imported lazily: creating the FastMCP server sets root logging to INFO, which would make
    # every other command (setup, doctor, run, ...) print each HTTP request.
    from .mcp_server import run_mcp_server

    run_mcp_server()
    return 0


def _cmd_forget(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else default_data_dir()
    mgr = VaultManager(data_dir)
    removed = mgr.forget(args.project, forget_all=args.all)
    print(json.dumps({"removed": removed}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="galerna-anon", description="Galerna Anon local privacy proxy")
    sub = p.add_subparsers(dest="command", required=True)

    # serve / daemon
    for name in ("serve", "daemon"):
        sp = sub.add_parser(name, help="Run the local Galerna Anon proxy daemon (127.0.0.1:8742)")
        sp.add_argument("--host", default="127.0.0.1")
        sp.add_argument("--port", type=int, default=8742)
        sp.add_argument("--data-dir", default=None)
        sp.add_argument("--model-url", default=None, help="OpenAI-compatible 8B model server URL")
        sp.add_argument("--model-name", default=None)
        sp.add_argument("--mode", choices=["auto", "model", "gliner"], default=None)
        sp.add_argument("--policy", choices=["documents", "strict"], default=None)
        sp.add_argument("--no-gliner", action="store_true", help="Disable GLiNER tier")
        sp.add_argument("--capture-log", default=None, help="Append masked upstream requests to JSONL file")
        sp.add_argument("--anthropic-upstream", default=None)
        sp.add_argument("--codex-upstream", default=None)
        sp.add_argument("--openai-upstream", default=None)
        sp.add_argument("--log-level", default="info")
        sp.set_defaults(func=_cmd_serve)

    # mcp
    sp_mcp = sub.add_parser("mcp", help="Run the stdio MCP server")
    sp_mcp.set_defaults(func=_cmd_mcp)

    # status
    sp_st = sub.add_parser("status", help="Query daemon status")
    sp_st.add_argument("--host", default="127.0.0.1")
    sp_st.add_argument("--port", type=int, default=8742)
    sp_st.set_defaults(func=_cmd_status)

    # run
    sp_run = sub.add_parser("run", help="Launch claude or codex through the local proxy (opt-in per launch)")
    sp_run.add_argument("client", choices=["claude", "codex"])
    sp_run.add_argument("--host", default="127.0.0.1")
    sp_run.add_argument("--port", type=int, default=8742)
    sp_run.add_argument("--api-key", action="store_true", help="For codex: use OpenAI API-key route (/openai/v1) instead of ChatGPT sign-in")
    sp_run.add_argument("extra", nargs="*", help="Arguments forwarded to the client CLI (use -- before flags)")
    sp_run.set_defaults(func=_cmd_run)

    # hook
    sp_hk = sub.add_parser("hook", help="Claude Code / Codex hook entrypoint")
    sp_hk.add_argument("event", choices=["session-start", "user-prompt-submit"])
    sp_hk.add_argument("--host", default="127.0.0.1")
    sp_hk.add_argument("--port", type=int, default=8742)
    sp_hk.set_defaults(func=_cmd_hook)

    # setup
    sp_setup = sub.add_parser("setup", help="One-time setup: cache GLiNER and optionally download 8B GGUF into Ollama")
    sp_setup.add_argument("--model", action="store_true", help="Download Galerna Anon 1.0 8B GGUF (picked by VRAM) and create Ollama model")
    sp_setup.add_argument("--quant", choices=["Q8_0", "Q5_K_M", "Q4_K_M"], default=None, help="Override automatic VRAM/RAM quant selection")
    sp_setup.add_argument("--model-name", default=None, help="Ollama model name (default: galerna-anon-1.0-8b)")
    sp_setup.add_argument("--data-dir", default=None)
    sp_setup.add_argument("--config-path", default=None)
    sp_setup.set_defaults(func=cmd_setup)

    # install-claude
    sp_ic = sub.add_parser("install-claude", help="Install Claude Code MCP server and seatbelt hooks (opt-in launch via `run claude`)")
    sp_ic.set_defaults(func=cmd_install_claude)

    # install-codex
    sp_ix = sub.add_parser("install-codex", help="Install Codex seatbelt hooks (opt-in launch via `run codex`)")
    sp_ix.set_defaults(func=cmd_install_codex)

    # doctor
    sp_doc = sub.add_parser("doctor", help="Check Ollama, GPU offload, GLiNER, proxy daemon, and Claude Code plugin")
    sp_doc.add_argument("--host", default="127.0.0.1")
    sp_doc.add_argument("--port", type=int, default=8742)
    sp_doc.set_defaults(func=cmd_doctor)

    # forget
    sp_fg = sub.add_parser("forget", help="Delete a project vault or all vaults")
    sp_fg.add_argument("--project", default=None)
    sp_fg.add_argument("--all", action="store_true")
    sp_fg.add_argument("--data-dir", default=None)
    sp_fg.set_defaults(func=_cmd_forget)

    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    extra_after_dash: list[str] = []
    if "--" in raw_argv:
        idx = raw_argv.index("--")
        extra_after_dash = raw_argv[idx + 1 :]
        raw_argv = raw_argv[:idx]

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if getattr(args, "command", None) == "run" and extra_after_dash:
        args.extra = list(args.extra) + extra_after_dash
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
