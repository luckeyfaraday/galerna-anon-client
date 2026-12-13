"""Tests for MCP server tools (anonymize_file, restore_file, vault_entities, status) and seatbelt hooks."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from galerna_anon import mcp_server
from galerna_anon.config import DaemonConfig
from galerna_anon.daemon import create_app
from galerna_anon.pipeline import MaskingPipeline
from galerna_anon.vault import VaultManager


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stub_gliner(text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
    hits = []
    if "person" in labels:
        for name in ("Elena Navarro Gil",):
            idx = text.find(name)
            if idx != -1:
                hits.append({"start": idx, "end": idx + len(name), "text": name, "label": "person", "score": 0.99})
    return hits


def test_mcp_tools_and_seatbelt_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = tmp_path / "matter"
    proj.mkdir()
    doc = proj / "contrato.txt"
    doc.write_text("Firmante: Elena Navarro Gil, DNI 12345678Z, tel +34 600 111 222.\n", encoding="utf-8")

    port = _free_port()
    base = f"http://127.0.0.1:{port}"

    # 1. Hook seatbelt MUST block when daemon is OFF
    env_off = dict(os.environ, GALERNA_ANON_DAEMON_URL=base)
    proc_off = subprocess.run(
        [sys.executable, "-m", "galerna_anon.cli", "hook", "user-prompt-submit", "--port", str(port)],
        input=json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": "hola"}),
        text=True,
        capture_output=True,
        env=env_off,
        check=False,
    )
    assert proc_off.returncode == 0
    out_off = json.loads(proc_off.stdout)
    assert out_off["decision"] == "block"

    # 2. Start daemon
    cfg = DaemonConfig(port=port, data_dir=tmp_path / "data", mode="gliner")
    app = create_app(cfg, pipeline=MaskingPipeline(cfg, gliner_predictor=_stub_gliner), vaults=VaultManager(cfg.data_dir))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        for _ in range(40):
            try:
                if httpx.get(f"{base}/health", timeout=0.5).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

        monkeypatch.setenv("GALERNA_ANON_DAEMON_URL", base)
        monkeypatch.chdir(proj)

        # status
        st = mcp_server.status()
        assert st["ok"] is True
        assert st["proxy_active"] is True

        # anonymize_file
        anon = mcp_server.anonymize_file(str(doc))
        assert "Elena Navarro Gil" not in anon["masked_text"]
        assert "12345678Z" not in anon["masked_text"]
        assert "[PERSON_1]" in anon["masked_text"]
        assert "[TAX_ID_1]" in anon["masked_text"]
        assert Path(anon["shadow_path"]).is_file()

        # vault_entities: metadata only, never real values
        ents = mcp_server.vault_entities()
        assert len(ents) >= 3
        blob = json.dumps(ents)
        assert "Elena Navarro Gil" not in blob
        assert "12345678Z" not in blob

        # restore_file: restores inside project, refuses outside project
        draft = proj / "borrador.txt"
        draft.write_text("Estimada [PERSON_1], confirmamos su DNI [TAX_ID_1].\n", encoding="utf-8")
        restored_dest = proj / "final.txt"
        res = mcp_server.restore_file(str(draft), str(restored_dest))
        assert res["restored_count"] == 2
        assert res["unknown_placeholders"] == []
        assert restored_dest.read_text(encoding="utf-8") == "Estimada Elena Navarro Gil, confirmamos su DNI 12345678Z.\n"

        # Outside project must be refused
        outside = tmp_path / "escape.txt"
        try:
            mcp_server.restore_file(str(draft), str(outside))
            assert False, "Expected RuntimeError for dest outside project"
        except RuntimeError as exc:
            assert "outside project root" in str(exc)

        # Hook seatbelt allows when daemon is ON
        proc_on = subprocess.run(
            [sys.executable, "-m", "galerna_anon.cli", "hook", "user-prompt-submit", "--port", str(port)],
            input=json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": "hola"}),
            text=True,
            capture_output=True,
            env={k: v for k, v in env_off.items() if k != "CLAUDECODE"},
            check=False,
        )
        assert proc_on.returncode == 0
        assert proc_on.stdout.strip() == ""
    finally:
        server.should_exit = True
        t.join(timeout=5)
