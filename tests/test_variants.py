"""Regression tests: slug/case/accent/separator variants of known entities never leak upstream.

Live case from the launch video: a client folder ``clientes/talleres-mirasierra`` while the documents
name "Talleres Mirasierra S.L."; the slug went upstream inside file paths (system prompt cwd, Glob
results, tool inputs) because the vault only matched the entity's exact forms.
"""
from __future__ import annotations

import json
import re
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from galerna_anon.local_access import local_headers
from galerna_anon.config import DaemonConfig, project_id_for_path
from galerna_anon.pipeline import MaskingPipeline
from galerna_anon.restore import restore_canonical_only
from galerna_anon.vault import VaultManager

import test_proxies_and_leak as harness
from test_proxies_and_leak import _free_port, _make_mock_anthropic_handler

COMPANY = "Talleres Mirasierra S.L."
WORKER = "Marta Ibáñez Robledo"


def _stub_gliner(text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
    hits = []
    for value, label in ((WORKER, "person"), (COMPANY, "organization")):
        if label in labels:
            for m in re.finditer(re.escape(value), text):
                hits.append({"start": m.start(), "end": m.end(), "text": value, "label": label, "score": 0.99})
    return hits


def _pipeline(tmp_path: Path) -> tuple[MaskingPipeline, VaultManager]:
    cfg = DaemonConfig(data_dir=tmp_path / "data", mode="gliner")
    return MaskingPipeline(cfg, gliner_predictor=_stub_gliner), VaultManager(cfg.data_dir)


def _assert_clean(masked: str) -> None:
    low = masked.lower()
    for raw in ("mirasierra", "ibanez", "ibáñez", "robledo", "marta"):
        assert raw not in low, f"LEAK {raw!r} in: {masked!r}"


CONTRACT = (
    f"Empresa: {COMPANY} (CIF B84613926)\n"
    f"Trabajadora: {WORKER}, DNI 53127846P\n"
    "Puesto: oficial de primera, taller de mecánica\n"
)


def test_client_folder_slug_never_leaks_in_paths(tmp_path: Path) -> None:
    pipe, vaults = _pipeline(tmp_path)
    folder = tmp_path / "clientes" / "talleres-mirasierra"
    folder.mkdir(parents=True)
    # `galerna-anon run` registers the project root: its name is known before any document is read
    vault = vaults.register_project(folder)

    system = (
        f"Primary working directory: {folder}\n"
        f"Memory: ~/.claude/projects/{str(folder).replace('/', '-')}/memory/MEMORY.md"
    )
    glob = "\n".join(
        f"{folder}/{name}"
        for name in ("contrato-trabajo.md", "Contrato_Talleres_Mirasierra.pdf", "TalleresMirasierra-nomina.txt")
    )
    # Masked before the vault knows the company: only the folder name is known
    early = [pipe.mask_block(t, vault, kind=k).masked_text for t, k in ((system, "system"), (glob, "tool_result"))]
    for masked in early:
        _assert_clean(masked)

    # Reading the contract teaches the vault the company and the worker
    _assert_clean(pipe.mask_block(CONTRACT, vault, kind="tool_result").masked_text)

    variants = "cd talleres_mirasierra && ls TalleresMirasierra/ ; echo 'TallerES MiraSierra' > ibanez.txt"
    masked_variants = pipe.mask_block(variants, vault, kind="tool_result").masked_text
    _assert_clean(masked_variants)
    company_tok = next(t for t, e in vault.entities.items() if e.get("type") == "COMPANY")
    assert f"'{company_tok}'" in masked_variants  # prose-like form links to the company placeholder

    # Cached blocks are re-swept once the vault learned more, and stay clean
    for (text, kind), masked in zip(((system, "system"), (glob, "tool_result")), early):
        again = pipe.mask_block(text, vault, kind=kind)
        assert again.from_cache
        _assert_clean(again.masked_text)

    # Tool inputs restore to the exact path, not to the company's canonical name
    for raw_path in (f"{folder}/carta-despido.md", f"{folder}/Contrato_Talleres_Mirasierra.pdf", "talleres_mirasierra/ibanez.txt"):
        masked_path = pipe.mask_block(raw_path, vault, kind="tool_result").masked_text
        _assert_clean(masked_path)
        assert restore_canonical_only(masked_path, vault.entities) == raw_path


def test_cached_block_is_reswept_after_vault_learns_entity(tmp_path: Path) -> None:
    """Without folder registration the first sight of a path can't be caught; once the vault learns
    the company, the cached copy of that block must not be resent unmasked."""
    pipe, vaults = _pipeline(tmp_path)
    vault = vaults.get_vault_by_id("prj_unregistered")
    listing = "/srv/clientes/talleres-mirasierra/contrato.md\n/srv/clientes/talleres-mirasierra/nomina.txt"
    first = pipe.mask_block(listing, vault, kind="tool_result").masked_text
    assert "talleres-mirasierra" in first  # nothing known yet

    pipe.mask_block(CONTRACT, vault, kind="tool_result")
    again = pipe.mask_block(listing, vault, kind="tool_result")
    assert again.from_cache
    _assert_clean(again.masked_text)
    assert restore_canonical_only(again.masked_text, vault.entities) == listing


def test_variant_sweep_avoids_short_generic_and_common_words(tmp_path: Path) -> None:
    pipe, vaults = _pipeline(tmp_path)
    vault = vaults.get_vault_by_id("prj_fp")
    pipe.mask_block(CONTRACT, vault, kind="tool_result")
    text = (
        "El taller de mecánica y los talleres del barrio abren el lunes. "
        "La sierra de Madrid; Mira el informe. Plaza Mayor S.L. no es cliente."
    )
    masked = pipe.mask_block(text, vault, kind="tool_result").masked_text
    assert masked == text

    # A lowercase distinctive word could be an ordinary word: masked, but restored exactly as written
    vault2 = vaults.get_vault_by_id("prj_fp2")
    vault2.register_entity("COMPANY", "Industrias Levante S.L.", ["Industrias Levante S.L."])
    prose = "Sopla viento de levante en la costa."
    masked2 = pipe.mask_block(prose, vault2, kind="tool_result").masked_text
    company_tok = next(iter(vault2.entities))
    assert company_tok not in masked2
    assert restore_canonical_only(masked2, vault2.entities) == prose


def test_surname_after_known_person_is_masked(tmp_path: Path) -> None:
    pipe, vaults = _pipeline(tmp_path)
    vault = vaults.get_vault_by_id("prj_surname")
    tok = vault.register_entity("PERSON", "Marta Ibáñez", ["Marta Ibáñez"])
    masked = pipe.mask_block("Carta para Marta Ibáñez Robledo, DNI 53127846P.", vault, kind="tool_result").masked_text
    assert "Robledo" not in masked
    assert tok in masked
    # Not a surname: a following ID label or a company name
    masked2 = pipe.mask_block("Marta Ibáñez DNI 53127846P. Marta Ibáñez Consultores S.L.", vault, kind="tool_result").masked_text
    assert "DNI" in masked2 and "Consultores" in masked2


def test_proxy_folder_registration_and_capture_has_zero_raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the Anthropic proxy: register the project like `galerna-anon run`, then send the
    system prompt (cwd), a Glob result and the contract in one request; nothing raw goes upstream."""
    folder = tmp_path / "clientes" / "talleres-mirasierra"
    folder.mkdir(parents=True)
    mock_port = _free_port()
    mock_log = tmp_path / "requests.jsonl"
    mock_httpd = ThreadingHTTPServer(("127.0.0.1", mock_port), _make_mock_anthropic_handler(mock_log))
    threading.Thread(target=mock_httpd.serve_forever, daemon=True).start()
    cfg = DaemonConfig(
        port=_free_port(),
        data_dir=tmp_path / "data",
        mode="gliner",
        anthropic_upstream=f"http://127.0.0.1:{mock_port}",
    )
    monkeypatch.setattr(harness, "_stub_gliner", _stub_gliner)
    server, thread, base = harness._start_daemon_thread(cfg)
    try:
        assert httpx.post(f"{base}/api/projects/register", headers=local_headers(base), json={}).status_code == 400
        r = httpx.post(f"{base}/api/projects/register", headers=local_headers(base), json={"cwd": str(folder)})
        assert r.status_code == 200
        pid = r.json()["project_id"]
        assert pid == project_id_for_path(folder)

        body = {
            "model": "claude-opus-4-5",
            "max_tokens": 64,
            "stream": True,
            "system": [{"type": "text", "text": f"Primary working directory: {folder}"}],
            "messages": [
                {"role": "user", "content": "Lee los documentos de esta carpeta."},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Glob", "input": {"pattern": f"{folder}/*"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": f"{folder}/contrato.md\n{folder}/talleres_mirasierra-nomina.txt\n/srv/backup/mirasierra-2026.zip"}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": f"{folder}/contrato.md"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": CONTRACT}]},
            ],
        }
        resp = httpx.post(f"{base}/p/{pid}/anthropic/v1/messages", json=body, timeout=15.0)
        assert resp.status_code == 200
        logged = mock_log.read_text(encoding="utf-8")
        sent = json.loads(logged.splitlines()[-1])["body"]
        _assert_clean(json.dumps(sent, ensure_ascii=False))
        for raw in ("B84613926", "53127846P"):
            assert raw not in logged
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        mock_httpd.shutdown()
