"""Unit tests for VRAM/RAM quant selection, Modelfile rendering, setup, install-claude, and doctor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import huggingface_hub
import pytest

from galerna_anon import setup_cmds
from galerna_anon.setup_cmds import (
    cmd_doctor,
    cmd_install_claude,
    cmd_install_codex,
    cmd_setup,
    pick_gguf_quant,
    render_modelfile,
    resolve_gguf_access,
)


class _HfHttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.response = SimpleNamespace(status_code=status)


def _fake_metadata(
    monkeypatch: pytest.MonkeyPatch, allowed: Callable[[Any], bool]
) -> list[Any]:
    """Patch the HEAD metadata call; ``allowed(token)`` decides success. Returns the tokens tried."""
    calls: list[Any] = []

    def fake(url: str, token: Any = None, **_kw: Any) -> SimpleNamespace:
        calls.append(token)
        if allowed(token):
            return SimpleNamespace(size=123)
        raise _HfHttpError(401)

    monkeypatch.setattr(huggingface_hub, "get_hf_file_metadata", fake)
    return calls


def test_gguf_access_public_repo_needs_no_token(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_metadata(monkeypatch, lambda tok: True)
    assert resolve_gguf_access("x.gguf", None) == (False, 123)
    assert calls == [False]  # explicitly anonymous, never a stale cached token


def test_gguf_access_uses_token_then_falls_back_to_anonymous(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_metadata(monkeypatch, lambda tok: tok == "hf_good")
    assert resolve_gguf_access("x.gguf", "hf_good") == ("hf_good", 123)
    assert calls == ["hf_good"]

    # Rejected/expired token on a public repo -> anonymous retry succeeds
    calls = _fake_metadata(monkeypatch, lambda tok: tok is False)
    assert resolve_gguf_access("x.gguf", "hf_expired") == (False, 123)
    assert calls == ["hf_expired", False]


def test_gguf_access_private_repo_without_token_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_metadata(monkeypatch, lambda tok: False)
    with pytest.raises(RuntimeError, match="not publicly downloadable.*HF_TOKEN"):
        resolve_gguf_access("x.gguf", None)


def test_setup_model_without_token_downloads_anonymously(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(setup_cmds, "_get_hf_token", lambda: None)
    monkeypatch.setattr(setup_cmds, "_ensure_gliner_cached", lambda *_a: (True, "stub"))
    monkeypatch.setattr(setup_cmds.shutil, "which", lambda name: "/fake/ollama" if name == "ollama" else None)
    monkeypatch.setattr(setup_cmds.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=0))
    _fake_metadata(monkeypatch, lambda tok: tok is False)
    downloads: list[Any] = []

    def fake_download(repo_id: str, filename: str, local_dir: str, token: Any = None, **_kw: Any) -> str:
        downloads.append(token)
        out = Path(local_dir) / filename
        out.write_bytes(b"GGUF")
        return str(out)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    cfg_path = tmp_path / "config.json"
    args = argparse.Namespace(
        model=True, quant="Q4_K_M", model_name=None,
        data_dir=str(tmp_path / "data"), config_path=str(cfg_path),
    )
    assert cmd_setup(args) == 0
    assert downloads == [False]
    assert "anonymously" in capsys.readouterr().out
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model_url"] == "http://127.0.0.1:11434/v1"
    assert cfg["model_name"] == "galerna-anon-1.0-8b"


def test_pick_gguf_quant_by_vram_and_ram() -> None:
    # >= 12 GB VRAM (e.g. RTX 3080 Laptop 16 GB) -> Q5_K_M
    q, fn, _ = pick_gguf_quant((16384, 15000), 32.0)
    assert q == "Q5_K_M" and fn == "galerna-anon-1.0-8b-Q5_K_M.gguf"

    q12, _, _ = pick_gguf_quant((12288, 11000), 16.0)
    assert q12 == "Q5_K_M"

    # 8-11 GB VRAM (e.g. RTX 3080 Laptop 8 GB) -> Q4_K_M
    q10, fn10, _ = pick_gguf_quant((10240, 9000), 16.0)
    assert q10 == "Q4_K_M" and fn10 == "galerna-anon-1.0-8b-Q4_K_M.gguf"

    q8, fn8, _ = pick_gguf_quant((8192, 6500), 16.0)
    assert q8 == "Q4_K_M" and fn8 == "galerna-anon-1.0-8b-Q4_K_M.gguf"

    # < 8 GB VRAM -> Q4_K_M
    q6, _, _ = pick_gguf_quant((6144, 5800), 32.0)
    assert q6 == "Q4_K_M"

    # No NVIDIA GPU fallback to RAM
    assert pick_gguf_quant(None, 8.0)[0] == "Q4_K_M"
    assert pick_gguf_quant(None, 32.0)[0] == "Q5_K_M"


def test_render_modelfile_forces_gpu_and_exact_system_prompt(tmp_path: Path) -> None:
    gguf = tmp_path / "galerna-anon-1.0-8b-Q5_K_M.gguf"
    mf = render_modelfile(gguf)
    assert "PARAMETER num_gpu 999" in mf
    assert "PARAMETER num_ctx 8192" in mf
    assert "PARAMETER temperature 0" in mf
    assert "<anonymized>" in mf
    assert "<vault>" in mf


def test_install_claude_codex_and_doctor_in_temp_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / ".local" / "share"))

    # Install Claude Code plugin (MCP + hooks, no global ANTHROPIC_BASE_URL)
    rc = cmd_install_claude(argparse.Namespace())
    assert rc == 0
    cj = json.loads((tmp_path / ".claude.json").read_text(encoding="utf-8"))
    assert "galerna-anon" in cj["mcpServers"]
    settings = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert "SessionStart" in settings["hooks"]
    assert "UserPromptSubmit" in settings["hooks"]
    assert "ANTHROPIC_BASE_URL" not in json.dumps(settings)

    # Idempotent second call should not duplicate hooks
    assert cmd_install_claude(argparse.Namespace()) == 0
    settings2 = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert len(settings2["hooks"]["UserPromptSubmit"]) == 1

    # Install Codex hooks
    assert cmd_install_codex(argparse.Namespace()) == 0
    codex_hooks = json.loads((tmp_path / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    assert "UserPromptSubmit" in codex_hooks["hooks"]

    # Doctor runs cleanly and reports Claude Code plugin as PASS
    capsys.readouterr()
    cmd_doctor(argparse.Namespace(host="127.0.0.1", port=18799))
    out = capsys.readouterr().out
    assert "[PASS] Claude Code plugin" in out
    assert "[FAIL] Proxy daemon" in out


def test_setup_caches_gliner_backbone_tokenizer_for_offline_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The daemon loads GLiNER offline, so setup must also cache the backbone tokenizer/config."""
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    calls: list[tuple[str, Any]] = []

    def fake_snapshot(repo_id: str, allow_patterns: Any = None, **_kw: Any) -> str:
        calls.append((repo_id, allow_patterns))
        snap = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "rev1"
        snap.mkdir(parents=True, exist_ok=True)
        if repo_id == "urchade/gliner_multi_pii-v1":
            (snap / "gliner_config.json").write_text('{"model_name": "org/backbone"}', encoding="utf-8")
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)

    # Doctor flags a GLiNER snapshot whose backbone tokenizer is missing
    fake_snapshot("urchade/gliner_multi_pii-v1")
    calls.clear()
    capsys.readouterr()
    cmd_doctor(argparse.Namespace(host="127.0.0.1", port=18799))
    assert "[FAIL] GLiNER fast tier       org/backbone tokenizer not cached" in capsys.readouterr().out

    ok, msg = setup_cmds._ensure_gliner_cached("urchade/gliner_multi_pii-v1")
    assert ok, msg
    assert calls == [("org/backbone", ["*.json", "*.model", "*.txt"])]  # tokenizer/config only, no weights

    calls.clear()
    assert setup_cmds._ensure_gliner_cached("urchade/gliner_multi_pii-v1")[0]
    assert calls == []  # everything cached: no network
    cmd_doctor(argparse.Namespace(host="127.0.0.1", port=18799))
    assert "[PASS] GLiNER fast tier" in capsys.readouterr().out
