"""Verify that every value the vault would restore occurs in the original document."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from difflib import SequenceMatcher

from .parser import format_proxy_output, normalize_tax_id_output, parse_proxy_output, validate_vault_schema
from .prompts import is_crlf_document
from .validators import compact

# A literal escape (backslash-n, -r, -t) is its own token, so a name written right after one still aligns.
_TOKEN = re.compile(r"\[[A-Z][A-Z0-9_]*_[1-9]\d{0,2}\]|\\[nrt]|\w+|[^\w\s]")
_TITLED_NAME = re.compile(
    r"(?:(?:el|la)\s+)?(?:Mr|Mrs|Ms|Mx|Dr|Sr|Sra|Srta|Dra|Prof)\.? "
    r"[^\W\d_]+(?:[-'’ ][^\W\d_]+){0,4}",
    re.IGNORECASE,
)
_SPACING = re.compile(r"(?:\s|\\[nrt])+")


def _source_form(value: str, source: str) -> str | None:
    match = re.search(rf"(?:(?<!\w)|(?<=\\[nrt])){re.escape(value)}(?!\w)", source, re.IGNORECASE)
    return match.group() if match else None


def _spaced(text: str) -> str:
    return _SPACING.sub(" ", text).strip().casefold()


def build_source_check(source: str) -> Callable[[str], bool]:
    """Return whether ``source`` holds a value, up to case, spacing, literal escapes and ID separators."""
    spaced, packed = _spaced(source), compact(source)

    def holds(value: str) -> bool:
        words, ident = _spaced(value), compact(value)
        return bool(words and words in spaced or ident and ident in packed)

    return holds


def _ground_values(source: str, vault: dict) -> dict:
    """Keep each restorable value only if the source holds it (``build_source_check``).

    A canonical missing from the source is replaced by its first alias found there; an entry
    with neither is dropped, so its placeholder stays unrestored. Well-formed person entries
    are left to the name grounding.
    """
    found = build_source_check(source)
    grounded = {}
    for token, entry in vault.items():
        person = token.startswith("[PERSON_") and not validate_vault_schema({token: entry})
        if person or not isinstance(entry, dict) or not isinstance(entry.get("canonical"), str):
            grounded[token] = entry
            continue
        listed = entry.get("aliases")
        aliases = [alias for alias in listed if isinstance(alias, str) and found(alias)] if isinstance(listed, list) else []
        canonical = entry["canonical"] if found(entry["canonical"]) else next(iter(aliases), None)
        if canonical is None:
            continue
        grounded[token] = {**entry, "canonical": canonical, **({"aliases": aliases} if isinstance(listed, list) else {})}
    return grounded


def _aligned_person_spans(source: str, masked: str) -> dict[str, set[str]]:
    """Find source spans with a single person placeholder between matching anchors."""
    original = list(_TOKEN.finditer(source))
    redacted = list(_TOKEN.finditer(masked))
    matcher = SequenceMatcher(
        None, [m.group() for m in original], [m.group() for m in redacted], autojunk=False
    )
    spans: dict[str, set[str]] = defaultdict(set)
    for tag, start, end, masked_start, masked_end in matcher.get_opcodes():
        if tag != "replace" or masked_end - masked_start != 1:
            continue
        token = redacted[masked_start].group()
        if token.startswith("[PERSON_"):
            spans[token].add(source[original[start].start():original[end - 1].end()])
    return spans


def _crlf(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\n", "\r\n")


def _with_source_line_endings(source: str, output: str) -> str:
    """Write CRLF breaks back into the masked text and vault of an all-CRLF source."""
    if not is_crlf_document(source):
        return output
    parsed = parse_proxy_output(output)
    if not (parsed.valid_xml and parsed.valid_json):
        return output
    vault = {}
    for token, entry in parsed.vault.items():
        if isinstance(entry, dict):
            entry = {**entry}
            if isinstance(entry.get("canonical"), str):
                entry["canonical"] = _crlf(entry["canonical"])
            if isinstance(entry.get("aliases"), list):
                entry["aliases"] = [_crlf(a) if isinstance(a, str) else a for a in entry["aliases"]]
        vault[token] = entry
    anonymized = _crlf(parsed.anonymized)
    if anonymized == parsed.anonymized and vault == parsed.vault:
        return output
    return format_proxy_output(anonymized, vault)


def prepare_proxy_output(source: str, output: str) -> str:
    """Canonicalize IDs, restore the source's CRLF breaks and ground every vault value in the source.

    Runs on any output whose XML and vault JSON parse, so a broken placeholder mapping
    elsewhere cannot carry an invented value through. An unresolved person or value
    remains masked with no vault entry; vault validation and restoration then report
    the unresolved placeholder. A bare
    surname whose single masked span is a titled name ("la Sra. Urquijo") is
    restored as that span.
    """
    output = _with_source_line_endings(source, normalize_tax_id_output(output))
    parsed = parse_proxy_output(output)
    if not parsed.valid_json or parsed.errors:
        return output

    vault = _ground_values(source, parsed.vault)
    people = {
        token: entry for token, entry in parsed.vault.items()
        if token.startswith("[PERSON_") and not validate_vault_schema({token: entry})
    }
    spans = _aligned_person_spans(source, parsed.anonymized) if people else {}
    canonicals = {
        token: _source_form(entry["canonical"].strip(), source)
        for token, entry in people.items()
    }
    owners: dict[str, set[str]] = defaultdict(set)
    for token, name in canonicals.items():
        if name:
            owners[name.casefold()].add(token)

    for token, entry in people.items():
        canonical = entry["canonical"].strip()
        verified = canonicals[token]
        candidates = spans.get(token, set())
        if any(owners.get(candidate.casefold(), set()) - {token} for candidate in candidates):
            del vault[token]
            continue

        aliases = [
            form for alias in entry.get("aliases", [])
            if (form := _source_form(alias.strip(), source)) is not None
            and not (owners.get(form.casefold(), set()) - {token})
        ]
        if verified is None:
            # Accept a verified alias only at this placeholder's source span.
            # A titled surname can also be recovered from that span without
            # trusting the model's expansion to a full name.
            name_parts = set(canonical.casefold().split())
            grounded = {
                candidate for candidate in candidates
                if candidate in aliases
                or (_TITLED_NAME.fullmatch(candidate)
                    and candidate.split()[-1].casefold() in name_parts)
            }
            if len(grounded) == 1 and len(candidates) == 1:
                verified = grounded.pop()
                aliases = []
            else:
                del vault[token]
                continue
        updated = {**entry, "canonical": verified}
        if len(candidates) == 1:
            span = next(iter(candidates))
            if span != verified and _TITLED_NAME.fullmatch(span) and span.casefold().endswith(verified.casefold()):
                updated["canonical"], aliases = span, [span]
                updated.setdefault("aliases", [])
        if "aliases" in updated:
            updated["aliases"] = list(dict.fromkeys(aliases))
        if "surnames" in updated:
            surname_values = updated["surnames"]
            updated["surnames"] = [
                value for value in surname_values
                if isinstance(value, str) and value.strip()
                and any(_source_form(value.strip(), name) for name in [verified, *aliases])
            ] if isinstance(surname_values, list) else []
        vault[token] = updated

    if vault == parsed.vault:
        return output
    return format_proxy_output(parsed.anonymized, vault)
