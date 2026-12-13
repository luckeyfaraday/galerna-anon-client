"""Unit tests for the tiered masking pipeline, mock 8B backend, and fail-closed guarantees."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from galerna_anon.config import DaemonConfig
from galerna_anon.pipeline import MaskingError, MaskingPipeline
from galerna_anon.vault import VaultManager


def _stub_gliner(text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
    hits = []
    if "person" in labels:
        for name in ("Carlos Mendoza Ruiz", "Laura Ibáñez Soto", "Juan García López"):
            idx = text.find(name)
            if idx != -1:
                hits.append({"start": idx, "end": idx + len(name), "text": name, "label": "person", "score": 0.99})
    if "organization" in labels:
        for org in ("Industrias Levante S.L.",):
            idx = text.find(org)
            if idx != -1:
                hits.append({"start": idx, "end": idx + len(org), "text": org, "label": "organization", "score": 0.98})
    return hits


def test_gliner_mode_masks_synthetic_pii_and_caches(tmp_path: Path) -> None:
    cfg = DaemonConfig(data_dir=tmp_path / "data", mode="gliner")
    vaults = VaultManager(cfg.data_dir)
    pipe = MaskingPipeline(cfg, gliner_predictor=_stub_gliner)
    vault = vaults.get_vault_by_id("prj_test")

    raw = (
        "El cliente Carlos Mendoza Ruiz (DNI 12345678Z, IBAN ES91 2100 0418 4502 0005 1332, "
        "tel +34 612 345 678, correo carlos@levante-synth.es) trabaja en Industrias Levante S.L."
    )
    res1 = pipe.mask_block(raw, vault, kind="prompt")
    assert not res1.from_cache
    for secret in (
        "Carlos Mendoza Ruiz",
        "12345678Z",
        "ES91 2100 0418 4502 0005 1332",
        "+34 612 345 678",
        "carlos@levante-synth.es",
        "Industrias Levante S.L.",
    ):
        assert secret not in res1.masked_text

    # Second call hits block cache identically
    res2 = pipe.mask_block(raw, vault, kind="prompt")
    assert res2.from_cache
    assert res2.masked_text == res1.masked_text


def test_model_mode_calls_openai_endpoint_and_runs_guard(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        # Verify PRIVACY_PROXY_SYSTEM_PROMPT is sent at temperature 0
        assert body["temperature"] == 0.0
        assert body["messages"][0]["role"] == "system"
        assert "<anonymized>" in body["messages"][0]["content"]
        # Simulate 8B model missing a DNI so outbound_guard catches it
        model_out = (
            "<anonymized>\n"
            "El cliente [PERSON_1] tiene DNI 12345678Z.\n"
            "</anonymized>\n"
            "<vault>\n"
            '{"[PERSON_1]": {"canonical": "Carlos Mendoza Ruiz", "aliases": ["Carlos Mendoza Ruiz"], "type": "PERSON", "gender": "M", "number": "SG"}}\n'
            "</vault>"
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": model_out}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = DaemonConfig(data_dir=tmp_path / "data", mode="model", model_url="http://mock-llm:8080/v1")
    vaults = VaultManager(cfg.data_dir)
    pipe = MaskingPipeline(cfg, gliner_predictor=_stub_gliner, http_client=client)
    vault = vaults.get_vault_by_id("prj_model")

    res = pipe.mask_block("El cliente Carlos Mendoza Ruiz tiene DNI 12345678Z.", vault, kind="prompt")
    assert len(calls) == 1
    assert "Carlos Mendoza Ruiz" not in res.masked_text
    assert "12345678Z" not in res.masked_text
    assert "[PERSON_1]" in res.masked_text
    assert "[TAX_ID_1]" in res.masked_text


def test_model_mode_skips_8b_for_code_and_pii_free_text(tmp_path: Path) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, text="should not be called")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = DaemonConfig(
        data_dir=tmp_path / "data",
        mode="model",
        policy="documents",
        model_url="http://mock-llm:8080/v1",
    )
    vaults = VaultManager(cfg.data_dir)
    pipe = MaskingPipeline(cfg, gliner_predictor=_stub_gliner, http_client=client)
    vault = vaults.get_vault_by_id("prj_skip")

    # PII-free prompt skips 8B
    r1 = pipe.mask_block("Explain how Python asyncio event loops work.", vault, kind="prompt")
    assert r1.masked_text == "Explain how Python asyncio event loops work."
    assert len(calls) == 0

    # Code tool_result skips 8B
    code = "import os\ndef hello():\n    return os.getcwd()\n"
    r2 = pipe.mask_block(code, vault, kind="tool_result")
    assert r2.masked_text == code
    assert len(calls) == 0


def test_fail_closed_on_backend_down_and_unparseable_output(tmp_path: Path) -> None:
    # 1. Backend down -> MaskingError
    def down_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    cfg = DaemonConfig(data_dir=tmp_path / "data1", mode="model", policy="strict", model_url="http://127.0.0.1:1/v1")
    pipe = MaskingPipeline(cfg, gliner_predictor=_stub_gliner, http_client=httpx.Client(transport=httpx.MockTransport(down_handler)))
    vault = VaultManager(cfg.data_dir).get_vault_by_id("prj_down")
    with pytest.raises(MaskingError):
        pipe.mask_block("Carlos Mendoza Ruiz", vault, kind="prompt")

    # 2. Unparseable output -> guard blocks -> MaskingError
    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "not xml at all"}}]})

    cfg2 = DaemonConfig(data_dir=tmp_path / "data2", mode="model", policy="strict", model_url="http://mock-llm/v1")
    pipe2 = MaskingPipeline(cfg2, gliner_predictor=_stub_gliner, http_client=httpx.Client(transport=httpx.MockTransport(bad_handler)))
    vault2 = VaultManager(cfg2.data_dir).get_vault_by_id("prj_bad")
    with pytest.raises(MaskingError):
        pipe2.mask_block("Carlos Mendoza Ruiz", vault2, kind="prompt")


def test_ollama_backend_enforces_num_ctx_8192(tmp_path: Path) -> None:
    from galerna_anon.proxy_bridge import format_proxy_output

    seen_requests: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_requests.append((str(request.url), body))
        out = format_proxy_output("Hola [PERSON_1].", {
            "[PERSON_1]": {"type": "PERSON", "canonical": "Carlos Mendoza Ruiz", "aliases": ["Carlos Mendoza Ruiz"]},
        })
        return httpx.Response(200, json={"message": {"role": "assistant", "content": out}})

    cfg = DaemonConfig(
        data_dir=tmp_path / "data",
        mode="model",
        policy="strict",
        enable_gliner=False,
        model_url="http://127.0.0.1:11434/v1",
        model_name="galerna-anon-1.0-8b",
    )
    pipe = MaskingPipeline(cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    vault = VaultManager(cfg.data_dir).get_vault_by_id("prj_ollama")
    res = pipe.mask_block("Hola Carlos Mendoza Ruiz.", vault, kind="prompt")
    assert "Carlos Mendoza Ruiz" not in res.masked_text
    assert len(seen_requests) == 1
    url, payload = seen_requests[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert payload["stream"] is False
    assert payload["options"]["num_ctx"] == 8192
    assert payload["options"]["temperature"] == 0.0


@pytest.mark.parametrize("second_valid", [True, False])
def test_retry_incomplete_model_response_at_paragraph_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second_valid: bool
) -> None:
    from galerna_anon.proxy_bridge import format_proxy_output

    cfg = DaemonConfig(data_dir=tmp_path, mode="model", policy="strict", enable_gliner=False)
    pipe = MaskingPipeline(cfg)
    vault = VaultManager(tmp_path).get_vault_by_id("prj_retry")
    names = ["Rosa Varela", "Luis Salgado"]
    lines = [f"Firma de {name}." for name in names]
    source = "\r\n \r\n".join(lines)
    calls: list[str] = []

    def generate(text: str) -> str:
        calls.append(text)
        if text == source or (text == lines[1] and not second_valid):
            return "<anonymized>incomplete"
        name = names[lines.index(text)]
        return format_proxy_output("Firma de [PERSON_1].", {
            "[PERSON_1]": {"type": "PERSON", "canonical": name, "aliases": [name]},
        })

    monkeypatch.setattr(pipe, "_call_8b_model", generate)
    if second_valid:
        result = pipe.mask_block(source, vault)
        assert result.masked_text == "Firma de [PERSON_1].\r\n \r\nFirma de [PERSON_2]."
        assert [vault.entities[t]["canonical"] for t in ("[PERSON_1]", "[PERSON_2]")] == names
    else:
        with pytest.raises(MaskingError, match="unparseable_output"):
            pipe.mask_block(source, vault)
        assert vault.get_cached_block(source) is None
        assert not vault.entities
    assert calls == [source, *lines]


def test_tier0_distinctive_name_tokens_garbled_ambiguous_and_stoplist(tmp_path: Path) -> None:
    cfg = DaemonConfig(data_dir=tmp_path / "data", mode="gliner", enable_gliner=False)
    vaults = VaultManager(cfg.data_dir)
    pipe = MaskingPipeline(cfg)

    # 1. Single person in vault: distinctive tokens masked case/accent-insensitively even when garbled/split
    v1 = vaults.get_vault_by_id("prj_tok1")
    tok_mj = v1.register_entity("PERSON", "María José Ferrer", ["María José Ferrer"])
    tok_laura = v1.register_entity("PERSON", "Laura Ibáñez Soto", ["Laura Ibáñez Soto"])

    raw_dump = (
        "stream\n"
        "(Confirmaci\nn firmada por M\n Jos\n Ferrer para el IBAN)\n"
        "FERRER, ferrer. IBANEZ y maria.\n"
    )
    res1 = pipe.mask_block(raw_dump, v1, kind="tool_result")
    for leaked in ("Ferrer", "FERRER", "ferrer", "IBANEZ", "maria"):
        assert leaked not in res1.masked_text, f"Leaked {leaked!r} in: {res1.masked_text!r}"
    assert tok_mj in res1.masked_text
    assert tok_laura in res1.masked_text

    # 2. Ambiguous token shared by two vault people -> neutral [PERSON] mask, never leaked
    v2 = vaults.get_vault_by_id("prj_tok2")
    t_a = v2.register_entity("PERSON", "María José Ferrer", ["María José Ferrer"])
    t_b = v2.register_entity("PERSON", "Antonio Ferrer Gómez", ["Antonio Ferrer Gómez"])
    assert t_a != t_b
    res2 = pipe.mask_block("Llamar a Ferrer y FERRER mañana.", v2, kind="tool_result")
    assert "Ferrer" not in res2.masked_text
    assert "FERRER" not in res2.masked_text
    assert "[PERSON]" in res2.masked_text

    # 3. Stoplisted common words ("Rey", "León", "Mayo") skipped standalone, masked when capitalized next to name
    v3 = vaults.get_vault_by_id("prj_tok3")
    t_rey = v3.register_entity("PERSON", "Esteban Rey León", ["Esteban Rey León"])
    res3 = pipe.mask_block("En mayo el rey viajó a León. Firmado: Esteban Rey.", v3, kind="tool_result")
    assert "En mayo el rey viajó a León." in res3.masked_text
    assert "Esteban" not in res3.masked_text
    assert f"Firmado: {t_rey}." in res3.masked_text


def test_email_with_reserved_domain_masks_local_part(tmp_path):
    """Template domains may still have real personal names before the @ sign."""
    cfg = DaemonConfig(data_dir=tmp_path, enable_gliner=False)
    pipe = MaskingPipeline(cfg)
    vault = VaultManager(cfg.data_dir).get_vault_by_id("prj_example")
    text = "Contact fictional.person@example.org."
    result = pipe.mask_block(text, vault, kind="document")
    assert result.masked_text == "Contact [EMAIL_1]."
