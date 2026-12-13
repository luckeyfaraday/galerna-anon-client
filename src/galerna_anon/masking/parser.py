"""Strict XML+JSON parser, validator, and formatter for proxy outputs.

Expected model output structure:
    <anonymized>
    ... text with [TYPE_N] placeholders ...
    </anonymized>
    <vault>
    {
      "[PERSON_1]": {"canonical": "...", "aliases": ["..."], "type": "PERSON", ...}
    }
    </vault>

Security hardening:
- Restricts placeholder types to ``ENTITY_TYPES`` and indices to small sequential
  integers ``1..999`` (blocking smuggling like ``[NIE_6573144]`` or ``[BENALI_1]``).
- Rejects duplicate JSON keys in ``<vault>`` via ``object_pairs_hook``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .prompts import ENTITY_TYPES, TAX_ID_TYPES, normalize_entity_type

VALID_ENTITY_TYPES: frozenset[str] = frozenset(ENTITY_TYPES)

# Strict placeholder: known canonical type prefix + 1..3 digit positive index without leading zero.
PLACEHOLDER_RE = re.compile(
    r"\[(" + "|".join(sorted(VALID_ENTITY_TYPES, key=len, reverse=True)) + r")_([1-9]\d{0,2})\]"
)

# Broad bracket-token pattern used to catch smuggled / invalid placeholders (e.g. [NIE_6573144], [BENALI_1]).
ANY_PLACEHOLDER_RE = re.compile(r"\[([A-Z][A-Z0-9_]*?)_(\d+)\]")

_ANON_RE = re.compile(r"<anonymized>(.*?)</anonymized>", re.DOTALL)
_VAULT_RE = re.compile(r"<vault>(.*?)</vault>", re.DOTALL)

VALID_GENDERS = frozenset({"M", "F", "N"})
VALID_NUMBERS = frozenset({"SG", "PL"})


def is_valid_placeholder(token: str) -> bool:
    """Return True iff ``token`` is a strictly valid ``[ENTITY_TYPE_N]`` placeholder."""
    return bool(PLACEHOLDER_RE.fullmatch(token))


def extract_placeholders(text: str) -> list[str]:
    """Return unique strictly valid placeholders in order of first appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for m in PLACEHOLDER_RE.finditer(text):
        tok = m.group(0)
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered


def extract_invalid_placeholders(text: str) -> list[str]:
    """Return bracket tokens matching ``[WORD_DIGITS]`` that fail strict placeholder rules."""
    seen: set[str] = set()
    bad: list[str] = []
    for m in ANY_PLACEHOLDER_RE.finditer(text):
        tok = m.group(0)
        if not is_valid_placeholder(tok) and tok not in seen:
            seen.add(tok)
            bad.append(tok)
    return bad


def _strip_edge_newlines(body: str) -> str:
    """Trim at most one formatting newline right after opening and before closing tags."""
    if body.startswith("\r\n"):
        body = body[2:]
    elif body.startswith("\n"):
        body = body[1:]
    if body.endswith("\r\n"):
        body = body[:-2]
    elif body.endswith("\n"):
        body = body[:-1]
    return body


def _json_loads_no_duplicates(raw: str) -> Any:
    """Parse JSON while rejecting duplicate keys at any object level."""

    def _check_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key: {k!r}")
            obj[k] = v
        return obj

    return json.loads(raw, object_pairs_hook=_check_pairs)


def validate_vault_schema(vault: Any) -> list[str]:
    """Validate that vault is a dict mapping strict ``[TYPE_N]`` -> structured entity dict."""
    errors: list[str] = []
    if not isinstance(vault, dict):
        return ["vault JSON root must be an object"]

    for key, entry in vault.items():
        if not isinstance(key, str) or not is_valid_placeholder(key):
            errors.append(f"invalid vault placeholder key: {key!r}")
            continue
        if not isinstance(entry, dict):
            errors.append(f"vault entry for {key} must be an object")
            continue

        canonical = entry.get("canonical")
        if not isinstance(canonical, str) or not canonical.strip():
            errors.append(f"vault entry for {key} missing non-empty string 'canonical'")

        ent_type = entry.get("type")
        if not isinstance(ent_type, str) or not ent_type.strip():
            errors.append(f"vault entry for {key} missing non-empty string 'type'")
        else:
            norm_ent = ent_type.strip().upper()
            if norm_ent not in VALID_ENTITY_TYPES:
                errors.append(f"vault entry for {key} has unknown entity type {ent_type!r}")
            m = PLACEHOLDER_RE.fullmatch(key)
            if m and m.group(1) != norm_ent:
                errors.append(
                    f"vault key {key} type prefix {m.group(1)!r} disagrees with entry type {ent_type!r}"
                )

        if "aliases" in entry:
            aliases = entry["aliases"]
            if not isinstance(aliases, list) or not all(isinstance(a, str) and a.strip() for a in aliases):
                errors.append(f"vault entry for {key} has invalid 'aliases' (must be list of non-empty strings)")

        if "gender" in entry and entry["gender"] is not None:
            if entry["gender"] not in VALID_GENDERS:
                errors.append(f"vault entry for {key} has invalid 'gender': {entry['gender']!r}")

        if "number" in entry and entry["number"] is not None:
            if entry["number"] not in VALID_NUMBERS:
                errors.append(f"vault entry for {key} has invalid 'number': {entry['number']!r}")

    return errors


@dataclass
class ParsedProxyOutput:
    anonymized: str = ""
    vault: dict[str, dict[str, Any]] = field(default_factory=dict)
    raw_vault: str = ""
    valid_xml: bool = False
    valid_json: bool = False
    schema_errors: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    placeholders_in_text: list[str] = field(default_factory=list)
    invalid_placeholders_in_text: list[str] = field(default_factory=list)
    vault_keys: list[str] = field(default_factory=list)
    missing_in_vault: list[str] = field(default_factory=list)
    unused_in_text: list[str] = field(default_factory=list)

    @property
    def is_bijection(self) -> bool:
        return (
            self.valid_xml
            and self.valid_json
            and not self.missing_in_vault
            and not self.unused_in_text
            and not self.invalid_placeholders_in_text
        )

    @property
    def is_valid(self) -> bool:
        return (
            self.valid_xml
            and self.valid_json
            and not self.schema_errors
            and not self.errors
            and not self.invalid_placeholders_in_text
            and self.is_bijection
        )


def parse_proxy_output(raw_text: str) -> ParsedProxyOutput:
    """Strictly parse `<anonymized>...</anonymized>` and `<vault>...</vault>` blocks."""
    result = ParsedProxyOutput()
    if not isinstance(raw_text, str) or not raw_text.strip():
        result.errors.append("empty model output")
        return result

    anon_matches = _ANON_RE.findall(raw_text)
    vault_matches = _VAULT_RE.findall(raw_text)

    if len(anon_matches) != 1:
        result.errors.append(f"expected exactly 1 <anonymized> block, found {len(anon_matches)}")
    if len(vault_matches) != 1:
        result.errors.append(f"expected exactly 1 <vault> block, found {len(vault_matches)}")

    if len(anon_matches) != 1 or len(vault_matches) != 1:
        return result

    # Reject significant trailing/leading commentary outside XML blocks.
    remainder = _VAULT_RE.sub("", _ANON_RE.sub("", raw_text, count=1), count=1).strip()
    if remainder:
        result.errors.append(f"unexpected text outside XML tags: {remainder[:80]!r}")

    result.valid_xml = True
    result.anonymized = _strip_edge_newlines(anon_matches[0])
    result.raw_vault = vault_matches[0].strip()
    result.placeholders_in_text = extract_placeholders(result.anonymized)
    result.invalid_placeholders_in_text = extract_invalid_placeholders(result.anonymized)

    try:
        parsed_json = _json_loads_no_duplicates(result.raw_vault)
    except json.JSONDecodeError as exc:
        result.errors.append(f"invalid vault JSON: {exc.msg} (line {exc.lineno}, col {exc.colno})")
        return result
    except ValueError as exc:
        result.errors.append(str(exc))
        return result

    if not isinstance(parsed_json, dict):
        result.errors.append("vault JSON root must be an object")
        return result

    result.valid_json = True
    result.vault = parsed_json
    result.vault_keys = list(parsed_json.keys())
    result.schema_errors = validate_vault_schema(parsed_json)
    if result.invalid_placeholders_in_text:
        result.schema_errors.append(
            f"invalid placeholders in anonymized text: {result.invalid_placeholders_in_text}"
        )

    all_text_tokens = list(dict.fromkeys(result.placeholders_in_text + result.invalid_placeholders_in_text))
    in_text_set = set(all_text_tokens)
    in_vault_set = set(result.vault_keys)
    result.missing_in_vault = [p for p in all_text_tokens if p not in in_vault_set]
    result.unused_in_text = [k for k in result.vault_keys if k not in in_text_set]

    return result


def format_proxy_output(
    anonymized: str,
    vault: dict[str, dict[str, Any]],
    *,
    compact_vault: bool = False,
) -> str:
    """Format anonymized text and vault dict into the canonical XML+JSON string.

    When ``compact_vault=True``, omits redundant ``aliases`` equal to ``[canonical]``
    and serializes without whitespace indentation (~35-45% fewer output tokens).
    """
    if compact_vault:
        slim: dict[str, dict[str, Any]] = {}
        for k, entry in vault.items():
            e = dict(entry)
            if e.get("aliases") == [e.get("canonical")]:
                e.pop("aliases", None)
            slim[k] = e
        vault_json = json.dumps(slim, ensure_ascii=False, separators=(",", ":"))
    else:
        vault_json = json.dumps(vault, ensure_ascii=False, indent=2)
    return f"<anonymized>\n{anonymized}\n</anonymized>\n<vault>\n{vault_json}\n</vault>"


def _with_key_tax_type(key: str, entry: Any) -> Any:
    """Return ``entry`` typed as its key's prefix when both name a tax-ID subtype."""
    match = PLACEHOLDER_RE.fullmatch(key)
    ent_type = entry.get("type") if isinstance(entry, dict) else None
    if (
        match and match.group(1) in TAX_ID_TYPES
        and isinstance(ent_type, str) and normalize_entity_type(ent_type) in TAX_ID_TYPES
    ):
        return {**entry, "type": match.group(1)}
    return entry


def normalize_tax_id_output(raw_text: str) -> str:
    """Reindex valid tax-ID placeholders by their exact vault values.

    A tax-ID entry whose key prefix and ``type`` name different tax subtypes
    (``[TAX_ID_1]`` typed ``NIF``) is relabeled; any other error returns
    ``raw_text`` unchanged.
    """
    parsed = parse_proxy_output(raw_text)
    if parsed.valid_json and parsed.schema_errors and not parsed.errors:
        relabeled = {key: _with_key_tax_type(key, entry) for key, entry in parsed.vault.items()}
        if relabeled != parsed.vault:
            parsed = parse_proxy_output(format_proxy_output(parsed.anonymized, relabeled))
    if not parsed.is_valid:
        return raw_text

    tax_tokens = [
        token for token in parsed.placeholders_in_text
        if token[1:-1].rsplit("_", 1)[0] in TAX_ID_TYPES
    ]
    if not tax_tokens:
        return raw_text

    by_value: dict[str, str] = {}
    replacements: dict[str, str] = {}
    vault = parsed.vault.copy()
    tax_entries = {token: vault.pop(token) for token in tax_tokens}
    for token, entry in tax_entries.items():
        value = entry["canonical"]
        if value not in by_value:
            index = len(by_value) + 1
            if index > 999:
                return raw_text
            by_value[value] = f"[TAX_ID_{index}]"
            vault[by_value[value]] = {**entry, "type": "TAX_ID"}
        replacements[token] = by_value[value]

    anonymized = PLACEHOLDER_RE.sub(
        lambda match: replacements.get(match.group(0), match.group(0)), parsed.anonymized
    )
    return format_proxy_output(anonymized, vault)
