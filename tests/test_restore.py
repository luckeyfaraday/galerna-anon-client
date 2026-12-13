"""Unit tests for streaming SSE holdback restoration and canonical tool-input restoration."""
from __future__ import annotations

import json

from galerna_anon.restore import (
    StreamingTextRestorer,
    restore_canonical_only,
    restore_tool_json_string,
)

SAMPLE_VAULT = {
    "[PERSON_1]": {
        "canonical": "Juan García López",
        "aliases": ["Juan García López", "Sr. García"],
        "type": "PERSON",
        "gender": "M",
        "number": "SG",
    },
    "[TAX_ID_1]": {
        "canonical": "12345678Z",
        "aliases": ["12345678Z"],
        "type": "TAX_ID",
    },
}


def test_streaming_restorer_handles_split_placeholders_across_chunks() -> None:
    chunks = ["Hola, ", "[PER", "SON_", "1] firmó ", "con DNI [TAX", "_ID_1].\nSegunda ", "línea con Sr. [PER", "SON_1]."]
    restorer = StreamingTextRestorer(SAMPLE_VAULT)
    out = []
    for c in chunks:
        emitted = restorer.feed(c)
        if emitted:
            out.append(emitted)
    rem = restorer.flush()
    if rem:
        out.append(rem)
    full = "".join(out)
    assert full == "Hola, Juan García López firmó con DNI 12345678Z.\nSegunda línea con Sr. García."
    assert "[PERSON_1]" not in full
    assert "[TAX_ID_1]" not in full


def test_streaming_restorer_long_single_line_holdback() -> None:
    # Single line > max_line_buffer with a placeholder right at the cut boundary
    prefix = "palabra " * 20
    restorer = StreamingTextRestorer(SAMPLE_VAULT, max_line_buffer=64)
    out = [restorer.feed(prefix + "[PER"), restorer.feed("SON_1] fin"), restorer.flush()]
    full = "".join(out)
    assert "Juan García López fin" in full
    assert "[PERSON_1]" not in full


def test_tool_json_canonical_only_restore() -> None:
    raw_json = json.dumps({
        "file_path": "/tmp/contrato.txt",
        "content": "Contrato de [PERSON_1] con DNI [TAX_ID_1].\n",
    })
    restored_str = restore_tool_json_string(raw_json, SAMPLE_VAULT)
    parsed = json.loads(restored_str)
    assert parsed["content"] == "Contrato de Juan García López con DNI 12345678Z.\n"
    # Canonical-only must not apply prose grammar transforms inside code
    assert restore_canonical_only("user = '[PERSON_1]'", SAMPLE_VAULT) == "user = 'Juan García López'"
