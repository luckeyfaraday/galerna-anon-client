"""Deterministic restoration: line-buffered SSE streaming with holdback + canonical tool-input restore."""
from __future__ import annotations

import json
import re
from typing import Any

from .proxy_bridge import ANY_PLACEHOLDER_RE, DeanonymizeResult, deanonymize

# Longest valid placeholder is [BANKACCOUNT_999] (17 chars). Hold back slightly more.
MAX_PLACEHOLDER_LEN = 24
_PARTIAL_PLACEHOLDER_TAIL_RE = re.compile(r"\[[A-Z0-9_]{0,22}$")


def restore_text(text: str, vault: dict[str, dict[str, Any]]) -> DeanonymizeResult:
    """Grammar-aware prose restoration using the shipped deanonymizer."""
    return deanonymize(text, vault)


def restore_canonical_only(text: str, vault: dict[str, dict[str, Any]]) -> str:
    """Exact canonical substitution only (no grammar cleanup) for code, commands, and tool inputs."""
    if not text or not vault or "[" not in text:
        return text

    def _sub(match: re.Match[str]) -> str:
        tok = match.group(0)
        entry = vault.get(tok)
        if isinstance(entry, dict):
            canon = entry.get("canonical")
            if isinstance(canon, str) and canon:
                return canon
        return tok

    return ANY_PLACEHOLDER_RE.sub(_sub, text)


def restore_json_leaves(obj: Any, vault: dict[str, dict[str, Any]]) -> Any:
    """Recursively restore all string leaves in a parsed JSON value using canonical substitution."""
    if isinstance(obj, str):
        return restore_canonical_only(obj, vault)
    if isinstance(obj, list):
        return [restore_json_leaves(item, vault) for item in obj]
    if isinstance(obj, dict):
        return {k: restore_json_leaves(v, vault) for k, v in obj.items()}
    return obj


def restore_tool_json_string(raw_json: str, vault: dict[str, dict[str, Any]]) -> str:
    """Restore a serialized tool-call JSON argument string safely.

    Parses JSON and restores string leaves so quotes/newlines in canonical values are properly
    JSON-escaped. Falls back to canonical string substitution if not valid JSON.
    """
    if not raw_json or not vault or "[" not in raw_json:
        return raw_json
    try:
        parsed = json.loads(raw_json)
    except Exception:
        return restore_canonical_only(raw_json, vault)
    restored = restore_json_leaves(parsed, vault)
    return json.dumps(restored, ensure_ascii=False)


class StreamingTextRestorer:
    """Line-buffered SSE text restorer with placeholder holdback.

    - Buffers until a newline so `deanonymize` has full line context for Spanish agreement
      cleanup ("de el [PERSON_1]" -> "del ...").
    - Never splits a placeholder across emitted chunks: holds back from any trailing `[` that
      could begin a `[TYPE_N]` placeholder.
    - Tracks full masked and restored text so the vault can record `restored -> masked`.
    """

    def __init__(self, vault: dict[str, dict[str, Any]], *, max_line_buffer: int = 512) -> None:
        self._vault = vault
        self._max_line_buffer = max_line_buffer
        self._buf = ""
        self.masked_parts: list[str] = []
        self.restored_parts: list[str] = []

    def feed(self, delta: str) -> str:
        """Accept a streamed text delta and return any text ready to emit."""
        if not delta:
            return ""
        self.masked_parts.append(delta)
        self._buf += delta

        emitted: list[str] = []

        # Emit all completed lines first
        nl = self._buf.rfind("\n")
        if nl != -1:
            ready = self._buf[: nl + 1]
            self._buf = self._buf[nl + 1 :]
            restored = restore_text(ready, self._vault).text if self._vault else ready
            emitted.append(restored)

        # If a single line without newlines gets very long, emit up to a safe boundary
        # while holding back any potential partial placeholder at the tail.
        if len(self._buf) >= self._max_line_buffer:
            cut = self._safe_cut_index(self._buf)
            if cut > 0:
                ready = self._buf[:cut]
                self._buf = self._buf[cut:]
                restored = restore_text(ready, self._vault).text if self._vault else ready
                emitted.append(restored)

        out = "".join(emitted)
        if out:
            self.restored_parts.append(out)
        return out

    def flush(self) -> str:
        """Flush any remaining buffered text at end of block/stream."""
        if not self._buf:
            return ""
        ready = self._buf
        self._buf = ""
        restored = restore_text(ready, self._vault).text if self._vault else ready
        if restored:
            self.restored_parts.append(restored)
        return restored

    @property
    def full_masked(self) -> str:
        return "".join(self.masked_parts)

    @property
    def full_restored(self) -> str:
        return "".join(self.restored_parts)

    @staticmethod
    def _safe_cut_index(buf: str) -> int:
        # Hold back from any trailing '[' that could start a placeholder
        m = _PARTIAL_PLACEHOLDER_TAIL_RE.search(buf)
        limit = m.start() if m else len(buf)
        # Also keep a small tail for Spanish prepositions ("de ", "a ") before a placeholder
        if limit <= 8:
            return 0
        ws = buf.rfind(" ", 0, limit - 4)
        return ws + 1 if ws > 0 else 0
