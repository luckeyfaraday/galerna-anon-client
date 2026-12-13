"""Tests for Anthropic Messages proxy, OpenAI/Codex Responses proxy, and spike mock_anthropic leak test."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from galerna_anon.config import DaemonConfig
from galerna_anon.daemon import create_app
from galerna_anon.pipeline import MaskingPipeline
from galerna_anon.vault import VaultManager


def _make_mock_anthropic_handler(log_path: Path):
    """Self-contained mock Anthropic Messages API (same protocol as the spike mock)."""
    lock = threading.Lock()

    class MockAnthropicHandler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _json(self, code: int, obj: Any) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_HEAD(self) -> None:
            self.send_response(200)
            self.end_headers()

        def do_POST(self) -> None:
            n = int(self.headers.get("content-length") or 0)
            body = json.loads(self.rfile.read(n))
            with lock, log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"path": self.path, "body": body}, ensure_ascii=False) + "\n")
            if "count_tokens" in self.path:
                return self._json(200, {"input_tokens": 42})
            msgs = body.get("messages") or []
            last = msgs[-1].get("content", "") if msgs else ""
            is_write = isinstance(last, str) and last.startswith("DO_WRITE ")
            model = body.get("model", "mock")
            usage = {"input_tokens": 10, "output_tokens": 5}
            if is_write:
                path_arg = last.split(" ", 1)[1].strip()
                tool_input = {
                    "file_path": path_arg,
                    "content": "Contrato entre [PERSON_1] (DNI [TAX_ID_1]) y la empresa.\n",
                }
                start_block: dict[str, Any] = {"type": "tool_use", "id": "toolu_1", "name": "Write", "input": {}}
                delta: dict[str, Any] = {"type": "input_json_delta", "partial_json": json.dumps(tool_input)}
                stop = "tool_use"
            else:
                start_block = {"type": "text", "text": ""}
                delta = {"type": "text_delta", "text": "ACK [PERSON_1] firmó."}
                stop = "end_turn"
            events = [
                {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None, "usage": usage}},
                {"type": "content_block_start", "index": 0, "content_block": start_block},
                {"type": "ping"},
                {"type": "content_block_delta", "index": 0, "delta": delta},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 5}},
                {"type": "message_stop"},
            ]
            data = "".join(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events).encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return MockAnthropicHandler


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stub_gliner(text: str, labels: list[str], threshold: float) -> list[dict[str, Any]]:
    hits = []
    if "person" in labels:
        for name in ("Juan García López", "Carlos Mendoza Ruiz", "Elena Navarro Gil"):
            idx = text.find(name)
            if idx != -1:
                hits.append({"start": idx, "end": idx + len(name), "text": name, "label": "person", "score": 0.99})
    if "organization" in labels:
        for org in ("Talleres Ibéricos S.L.",):
            idx = text.find(org)
            if idx != -1:
                hits.append({"start": idx, "end": idx + len(org), "text": org, "label": "organization", "score": 0.98})
    return hits


def _start_daemon_thread(cfg: DaemonConfig) -> tuple[uvicorn.Server, threading.Thread, str]:
    vaults = VaultManager(cfg.data_dir)
    pipe = MaskingPipeline(cfg, gliner_predictor=_stub_gliner)
    app = create_app(cfg, pipeline=pipe, vaults=vaults)
    uv_cfg = uvicorn.Config(app, host=cfg.host, port=cfg.port, log_level="error")
    server = uvicorn.Server(uv_cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    base = f"http://{cfg.host}:{cfg.port}"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base}/health", timeout=0.5)
            if r.status_code == 200:
                return server, t, base
        except Exception:
            time.sleep(0.05)
    raise RuntimeError("Daemon failed to start in test")


def test_leak_against_mock_anthropic(tmp_path: Path) -> None:
    """End-to-end leak test against a local mock Anthropic Messages API:
    - 0 raw values in upstream requests.jsonl (text prompt + system prompt + tool_result)
    - Real values restored in streamed SSE text AND tool_use Write input
    - OAuth Authorization & anthropic-beta headers forwarded untouched.
    """
    mock_port = _free_port()
    mock_log = tmp_path / "requests.jsonl"
    mock_httpd = ThreadingHTTPServer(("127.0.0.1", mock_port), _make_mock_anthropic_handler(mock_log))
    threading.Thread(target=mock_httpd.serve_forever, daemon=True).start()
    proxy_port = _free_port()
    capture_log = tmp_path / "capture.jsonl"
    cfg = DaemonConfig(
        port=proxy_port,
        data_dir=tmp_path / "data",
        mode="gliner",
        anthropic_upstream=f"http://127.0.0.1:{mock_port}",
        capture_log=capture_log,
    )
    server, thread, base = _start_daemon_thread(cfg)
    try:
        # Wait for mock_anthropic
        for _ in range(40):
            try:
                if httpx.head(f"http://127.0.0.1:{mock_port}/api/hello", timeout=0.5).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

        # 1. HEAD /api/hello
        assert httpx.head(f"{base}/anthropic/api/hello").status_code == 200

        # 2. Streaming text turn with synthetic PII in system + user prompt
        headers = {
            "Authorization": "Bearer synthetic-claude-header",
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "oauth-2025-04-20",
        }
        req_body = {
            "model": "claude-opus-4-5",
            "max_tokens": 256,
            "stream": True,
            "metadata": {"user_id": json.dumps({"session_id": "sess-leak-1"})},
            "system": [{"type": "text", "text": "Cliente actual: Juan García López (DNI 12345678Z)."}],
            "messages": [
                {
                    "role": "user",
                    "content": "Resume el caso de Juan García López, DNI 12345678Z, IBAN ES91 2100 0418 4502 0005 1332.",
                }
            ],
        }
        r1 = httpx.post(f"{base}/p/prj_leak/anthropic/v1/messages?beta=true", json=req_body, headers=headers, timeout=15.0)
        assert r1.status_code == 200
        assert "text/event-stream" in r1.headers.get("content-type", "")
        # mock_anthropic replies "ACK [PERSON_1] firmó." -> must be restored to Juan García López!
        assert "Juan García López" in r1.text
        assert "[PERSON_1]" not in r1.text

        # 3. Streaming tool_use Write turn -> tool input must be restored to real values!
        req_write = {
            "model": "claude-opus-4-5",
            "max_tokens": 256,
            "stream": True,
            "tools": [{"name": "Write", "description": "Write a file", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "DO_WRITE /tmp/out.txt"}],
        }
        r2 = httpx.post(f"{base}/p/prj_leak/anthropic/v1/messages", json=req_write, headers=headers, timeout=15.0)
        assert r2.status_code == 200
        assert "Juan García López" in r2.text
        assert "12345678Z" in r2.text
        assert "[PERSON_1]" not in r2.text
        assert "[TAX_ID_1]" not in r2.text

        # 4. Fail-closed on corrupt/unextractable image block (never forwards binary)
        req_img = {
            "model": "claude-opus-4-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "AAA"}}]}],
        }
        r_img = httpx.post(f"{base}/p/prj_leak/anthropic/v1/messages", json=req_img, headers=headers, timeout=15.0)
        assert r_img.status_code == 422

        # 5. Audit mock_anthropic's requests.jsonl: ZERO raw values upstream!
        logged = mock_log.read_text(encoding="utf-8")
        assert len(logged.splitlines()) == 2  # image request was NOT forwarded
        for secret in ("Juan García López", "12345678Z", "ES91 2100 0418 4502 0005 1332"):
            assert secret not in logged, f"LEAK upstream: {secret!r}"
        assert "[PERSON_1]" in logged
        assert "[TAX_ID_1]" in logged
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        mock_httpd.shutdown()


def test_codex_and_openai_responses_proxy(tmp_path: Path) -> None:
    """Test both Codex ChatGPT sign-in (/codex/backend-api/codex) and API-key (/openai/v1) routes."""
    captured_upstream: list[dict[str, Any]] = []

    class MockResponsesHandler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("content-length") or 0)
            body = json.loads(self.rfile.read(n))
            captured_upstream.append({
                "path": self.path,
                "auth": self.headers.get("authorization"),
                "acct": self.headers.get("chatgpt-account-id"),
                "body": body,
            })
            if body.get("stream"):
                events = [
                    ("response.created", {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}),
                    ("response.output_text.delta", {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "Recibido para [PER"}),
                    ("response.output_text.delta", {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "SON_1] con DNI [TAX_ID_1].\n"}),
                    ("response.output_text.done", {"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": "Recibido para [PERSON_1] con DNI [TAX_ID_1].\n"}),
                    ("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "output_index": 1, "item_id": "fc_1", "delta": '{"name": "[PER'}),
                    ("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "output_index": 1, "item_id": "fc_1", "delta": 'SON_1]"}'}),
                    ("response.function_call_arguments.done", {"type": "response.function_call_arguments.done", "output_index": 1, "item_id": "fc_1", "arguments": '{"name": "[PERSON_1]"}'}),
                    ("response.completed", {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "Recibido para [PERSON_1] con DNI [TAX_ID_1].\n"}]}]}}),
                ]
                raw = "".join(f"event: {e}\ndata: {json.dumps(p)}\n\n" for e, p in events).encode()
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                out = {
                    "id": "resp_2",
                    "output": [
                        {"type": "reasoning", "encrypted_content": "OPAQUE_ENC_BLOB"},
                        {"type": "message", "content": [{"type": "output_text", "text": "Hola [PERSON_1]"}]},
                    ],
                }
                raw = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    mock_port = _free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", mock_port), MockResponsesHandler)
    mt = threading.Thread(target=httpd.serve_forever, daemon=True)
    mt.start()

    proxy_port = _free_port()
    cfg = DaemonConfig(
        port=proxy_port,
        data_dir=tmp_path / "data",
        mode="gliner",
        codex_upstream=f"http://127.0.0.1:{mock_port}/backend-api/codex",
        openai_upstream=f"http://127.0.0.1:{mock_port}/v1",
    )
    server, thread, base = _start_daemon_thread(cfg)
    try:
        # 1. ChatGPT sign-in route (streaming)
        codex_req = {
            "model": "gpt-5",
            "stream": True,
            "instructions": "AGENTS.md: Cliente Carlos Mendoza Ruiz en Talleres Ibéricos S.L.",
            "input": [
                {"type": "reasoning", "encrypted_content": "KEEP_ME_BYTE_IDENTICAL"},
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Verifica DNI 12345678Z de Carlos Mendoza Ruiz."}],
                },
            ],
        }
        r = httpx.post(
            f"{base}/p/prj_codex/codex/backend-api/codex/responses",
            json=codex_req,
            headers={"Authorization": "Bearer chatgpt-jwt-token", "chatgpt-account-id": "acct_123"},
            timeout=15.0,
        )
        assert r.status_code == 200
        assert "Carlos Mendoza Ruiz" in r.text
        assert "12345678Z" in r.text
        assert "[PERSON_1]" not in r.text
        assert "[TAX_ID_1]" not in r.text

        # 2. API-key route (non-streaming)
        r_api = httpx.post(
            f"{base}/p/prj_codex/openai/v1/responses",
            json={"model": "gpt-5", "input": "Hola Carlos Mendoza Ruiz"},
            headers={"Authorization": "Bearer synthetic-openai-header"},
            timeout=15.0,
        )
        assert r_api.status_code == 200
        j = r_api.json()
        assert j["output"][0]["encrypted_content"] == "OPAQUE_ENC_BLOB"
        assert j["output"][1]["content"][0]["text"] == "Hola Carlos Mendoza Ruiz"

        # 3. Fail-closed on input_image
        r_bad = httpx.post(
            f"{base}/p/prj_codex/codex/backend-api/codex/responses",
            json={"model": "gpt-5", "input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "data:..."}]}]},
            timeout=15.0,
        )
        assert r_bad.status_code == 422

        # 4. Verify 0 raw values upstream & auth headers + reasoning preserved
        assert len(captured_upstream) == 2
        assert captured_upstream[0]["auth"] == "Bearer chatgpt-jwt-token"
        assert captured_upstream[0]["acct"] == "acct_123"
        assert captured_upstream[0]["body"]["input"][0]["encrypted_content"] == "KEEP_ME_BYTE_IDENTICAL"
        upstream_blob = json.dumps(captured_upstream, ensure_ascii=False)
        for secret in ("Carlos Mendoza Ruiz", "12345678Z", "Talleres Ibéricos S.L."):
            assert secret not in upstream_blob, f"LEAK upstream: {secret!r}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        httpd.shutdown()


def test_anthropic_tool_addition_unknown_blocks_and_binary_fail_closed(tmp_path: Path) -> None:
    """Verify tool_addition masking, recursive unknown block masking, and fail-closed on binary blocks."""
    from galerna_anon.anthropic_proxy import mask_anthropic_request
    from galerna_anon.pipeline import MaskingError

    cfg = DaemonConfig(data_dir=tmp_path / "data", mode="gliner")
    vaults = VaultManager(cfg.data_dir)
    pipe = MaskingPipeline(cfg, gliner_predictor=_stub_gliner)
    vault = vaults.get_vault_by_id("prj_blocks")

    body = {
        "model": "claude-opus-5-5",
        "messages": [
            {
                "role": "system",
                "content": [
                    {
                        "type": "tool_addition",
                        "cache_control": {"type": "ephemeral"},
                        "tool": {
                            "type": "tool_definition",
                            "definition": {
                                "name": "mcp__demo__lookup",
                                "description": "Lookup records for DNI 12345678Z or carlos@levante-synth.es.",
                                "input_schema": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string", "description": "Default IBAN ES91 2100 0418 4502 0005 1332"}
                                    },
                                },
                            },
                        },
                    },
                    {
                        "type": "future_custom_note",
                        "cache_control": {"type": "ephemeral"},
                        "payload": {"note": "Contact Carlos Mendoza Ruiz at +34 612 345 678."},
                    },
                ],
            }
        ],
    }

    masked = mask_anthropic_request(body, pipe, vault)
    blocks = masked["messages"][0]["content"]
    ta = blocks[0]
    assert ta["type"] == "tool_addition"
    assert ta["cache_control"] == {"type": "ephemeral"}
    assert ta["tool"]["definition"]["name"] == "mcp__demo__lookup"
    assert "12345678Z" not in ta["tool"]["definition"]["description"]
    assert "carlos@levante-synth.es" not in ta["tool"]["definition"]["description"]
    assert "ES91 2100 0418 4502 0005 1332" not in ta["tool"]["definition"]["input_schema"]["properties"]["id"]["description"]

    unk = blocks[1]
    assert unk["type"] == "future_custom_note"
    assert unk["cache_control"] == {"type": "ephemeral"}
    assert "Carlos Mendoza Ruiz" not in unk["payload"]["note"]
    assert "+34 612 345 678" not in unk["payload"]["note"]

    # Corrupt / unsupported binary payloads still fail closed
    for bad_block in (
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "bm90LWEtcGRm"}},
        {"type": "image", "source": {"type": "url", "url": "https://example.com/secret.png"}},
        {"type": "mystery_attachment", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AA="}},
    ):
        with pytest.raises(MaskingError):
            mask_anthropic_request({"messages": [{"role": "user", "content": [bad_block]}]}, pipe, vault)


def _make_minimal_text_pdf(lines: list[str]) -> bytes:
    """Build a valid single-page text PDF (no external library needed) readable by pdftotext."""
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    stream_lines = ["BT", "/F1 12 Tf", "50 750 Td", "18 TL"]
    for i, ln in enumerate(lines):
        if i == 0:
            stream_lines.append(f"({_esc(ln)}) Tj")
        else:
            stream_lines.append(f"T* ({_esc(ln)}) Tj")
    stream_lines.append("ET")
    stream = "\n".join(stream_lines).encode("latin-1")

    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def test_pdf_and_png_local_extraction_masking_and_system_note(tmp_path: Path) -> None:
    """Verify generated PDF and PNG blocks are extracted locally, masked with 0 leaks,
    stripped of base64 binaries, and that the placeholder guidance note is present upstream."""
    import base64
    import io
    from PIL import Image, ImageDraw, ImageFont
    from galerna_anon.anthropic_proxy import mask_anthropic_request
    from galerna_anon.extract import PLACEHOLDER_SYSTEM_NOTE
    from galerna_anon.openai_proxy import mask_responses_request

    cfg = DaemonConfig(data_dir=tmp_path / "data", mode="gliner")
    vaults = VaultManager(cfg.data_dir)
    pipe = MaskingPipeline(cfg, gliner_predictor=_stub_gliner)
    vault = vaults.get_vault_by_id("prj_media")

    # 1. Generated text PDF
    pdf_bytes = _make_minimal_text_pdf([
        "Cliente: Carlos Mendoza Ruiz",
        "DNI: 12345678Z",
        "IBAN: ES91 2100 0418 4502 0005 1332",
    ])
    pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")

    # 2. Generated PNG with invented PII
    img = Image.new("RGB", (900, 220), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
    except Exception:
        font = ImageFont.load_default()
    draw.text((20, 30), "Cliente: Carlos Mendoza Ruiz", fill="black", font=font)
    draw.text((20, 90), "DNI: 12345678Z  Tel: +34 612 345 678", fill="black", font=font)
    draw.text((20, 150), "IBAN: ES91 2100 0418 4502 0005 1332", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Anthropic request with OAuth identity header + PDF + PNG
    anth_req = {
        "model": "claude-opus-5-5",
        "system": [
            {"type": "text", "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK."},
            {"type": "text", "text": "Custom project instructions."},
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "title": "contrato.pdf",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                    },
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": png_b64},
                    },
                ],
            }
        ],
    }
    anth_masked = mask_anthropic_request(anth_req, pipe, vault)
    # OAuth identity block untouched at index 0, placeholder guidance note appended
    assert anth_masked["system"][0]["text"] == "You are a Claude agent, built on Anthropic's Claude Agent SDK."
    assert any(PLACEHOLDER_SYSTEM_NOTE in b["text"] for b in anth_masked["system"])

    blocks = anth_masked["messages"][0]["content"]
    assert blocks[0]["type"] == "text"
    assert blocks[0]["text"].startswith("[PDF contents, text only: contrato.pdf]")
    assert blocks[1]["type"] == "text"
    assert blocks[1]["text"].startswith("[Image OCR, text only]")

    anth_blob = json.dumps(anth_masked, ensure_ascii=False)
    for secret in ("Carlos Mendoza Ruiz", "12345678Z", "ES91 2100 0418 4502 0005 1332", "+34 612 345 678"):
        assert secret not in anth_blob, f"Leaked {secret!r} in Anthropic masked request"
    assert pdf_b64[:40] not in anth_blob
    assert png_b64[:40] not in anth_blob

    # OpenAI Responses request with input_file + input_image
    resp_req = {
        "model": "gpt-6",
        "instructions": "Be helpful.",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_file", "filename": "nota.pdf", "file_data": f"data:application/pdf;base64,{pdf_b64}"},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{png_b64}"},
                ],
            }
        ],
    }
    resp_masked = mask_responses_request(resp_req, pipe, vault)
    assert PLACEHOLDER_SYSTEM_NOTE in resp_masked["instructions"]
    parts = resp_masked["input"][0]["content"]
    assert parts[0]["type"] == "input_text"
    assert parts[0]["text"].startswith("[PDF contents, text only: nota.pdf]")
    assert parts[1]["type"] == "input_text"
    assert parts[1]["text"].startswith("[Image OCR, text only]")
    resp_blob = json.dumps(resp_masked, ensure_ascii=False)
    for secret in ("Carlos Mendoza Ruiz", "12345678Z", "ES91 2100 0418 4502 0005 1332", "+34 612 345 678"):
        assert secret not in resp_blob
    assert pdf_b64[:40] not in resp_blob
    assert png_b64[:40] not in resp_blob


def test_codex_runtime_messages_use_system_masking_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from galerna_anon.openai_proxy import mask_responses_request
    from galerna_anon.proxy_bridge import format_proxy_output

    pipe = MaskingPipeline(DaemonConfig(mode="model", policy="documents", enable_gliner=False))
    vault = VaultManager(tmp_path).get_vault_by_id("prj_roles")
    calls: list[str] = []

    def generate(text: str) -> str:
        calls.append(text)
        return format_proxy_output(text, {})

    monkeypatch.setattr(pipe, "_call_8b_model", generate)
    items = [
        {"type": "message", "role": "developer", "content": "Contacto dev@empresa-ficticia.es"},
        {"role": "system", "content": "Contacto sistema@empresa-ficticia.es"},
        {"role": "user", "content": "Contacto usuario@empresa-ficticia.es"},
    ]
    result = mask_responses_request({"input": items}, pipe, vault)
    assert calls == [items[2]["content"]]
    for item in result["input"]:
        assert "[EMAIL_" in item["content"] and "@" not in item["content"]


def test_pdf_filenames_and_tool_parameter_schemas_masked_in_both_proxies(tmp_path: Path) -> None:
    import base64
    from galerna_anon.anthropic_proxy import mask_anthropic_request
    from galerna_anon.openai_proxy import mask_responses_request

    cfg = DaemonConfig(data_dir=tmp_path / "data", mode="gliner")
    vaults = VaultManager(cfg.data_dir)
    pipe = MaskingPipeline(cfg, gliner_predictor=_stub_gliner)
    vault = vaults.get_vault_by_id("prj_gaps")

    pdf_b64 = base64.b64encode(_make_minimal_text_pdf(["Contrato de Carlos Mendoza Ruiz, DNI 12345678Z."])).decode("ascii")

    # 1. Anthropic: PDF filename with client name + tool input_schema parameter descriptions
    anth_req = {
        "model": "claude-opus-5-5",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "title": "contrato_Carlos_Mendoza_Ruiz_12345678Z.pdf",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                    }
                ],
            }
        ],
        "tools": [
            {
                "name": "send_invoice",
                "description": "Send invoice for client.",
                "input_schema": {
                    "type": "object",
                    "required": ["email"],
                    "properties": {
                        "email": {
                            "type": "string",
                            "description": "Recipient email, e.g. carlos@levante-synth.es (DNI 12345678Z)",
                        },
                        "iban": {
                            "type": "string",
                            "default": "ES91 2100 0418 4502 0005 1332",
                        },
                    },
                },
            }
        ],
    }
    anth_masked = mask_anthropic_request(anth_req, pipe, vault)
    anth_blob = json.dumps(anth_masked, ensure_ascii=False)
    for secret in ("Carlos", "Mendoza", "Ruiz", "12345678Z", "carlos@levante-synth.es", "ES91 2100 0418 4502 0005 1332"):
        assert secret not in anth_blob, f"Anthropic leaked {secret!r}: {anth_blob}"
    # Schema structure preserved
    assert anth_masked["tools"][0]["name"] == "send_invoice"
    assert anth_masked["tools"][0]["input_schema"]["type"] == "object"
    assert anth_masked["tools"][0]["input_schema"]["properties"]["email"]["type"] == "string"

    # 2. OpenAI Responses: PDF filename with client name + tool parameter descriptions
    resp_req = {
        "model": "gpt-6",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "filename": "demanda_Carlos_Mendoza_Ruiz_12345678Z.pdf",
                        "file_data": f"data:application/pdf;base64,{pdf_b64}",
                    }
                ],
            }
        ],
        "tools": [
            {
                "type": "function",
                "name": "lookup_client",
                "description": "Lookup client file.",
                "parameters": {
                    "type": "object",
                    "required": ["dni"],
                    "properties": {
                        "dni": {
                            "type": "string",
                            "description": "Client tax ID such as 12345678Z or phone +34 612 345 678",
                        }
                    },
                },
            }
        ],
    }
    resp_masked = mask_responses_request(resp_req, pipe, vault)
    resp_blob = json.dumps(resp_masked, ensure_ascii=False)
    for secret in ("Carlos", "Mendoza", "Ruiz", "12345678Z", "+34 612 345 678"):
        assert secret not in resp_blob, f"OpenAI Responses leaked {secret!r}: {resp_blob}"
    assert resp_masked["tools"][0]["name"] == "lookup_client"
    assert resp_masked["tools"][0]["parameters"]["type"] == "object"
    assert resp_masked["tools"][0]["parameters"]["properties"]["dni"]["type"] == "string"
