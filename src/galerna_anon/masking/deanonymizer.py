"""Deterministic + Spanish/English agreement-aware de-anonymizer.

Restores real entities from a JSON vault into a frontier model's reply (or an
anonymized document) with zero extra LLM calls:
- Substitutes every ``[TYPE_N]`` placeholder using ``vault[token]["canonical"]``
  (or a context-appropriate surname alias when preceded by an honorific such as
  ``Sr. [PERSON_1]`` -> ``Sr. García``, ``Mr. [PERSON_1]`` -> ``Mr. Smith``,
  correctly handling English middle names and Spanish compound given names).
- Applies lightweight Spanish/English surface-agreement cleanup strictly around
  restored entity boundaries (preserving untouched prose like ``"la la la"``).
- Audits the restored output for any unmapped, stray, OR mangled placeholders
  (e.g. ``PERSON_1``, ``[Person_1]``, ``[PERSON 1]``, ``{PERSON_1}``).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .parser import ANY_PLACEHOLDER_RE, PLACEHOLDER_RE, extract_placeholders
from .prompts import ENTITY_TYPES, normalize_entity_type

# Honorifics that naturally take a surname.
_EN_SURNAME_HONORIFICS = ("Mr.", "Mrs.", "Ms.", "Mx.", "Mr", "Mrs", "Ms")
_ES_SURNAME_HONORIFICS = ("Sr.", "Sra.", "Srta.", "Dr.", "Dra.", "Prof.", "Prof.ª", "Sr", "Sra", "Dr")
_SURNAME_HONORIFICS = _ES_SURNAME_HONORIFICS + _EN_SURNAME_HONORIFICS

# Honorifics that naturally take a full name in Spanish ("D. Juan García López", "Doña María Ruiz").
_FULLNAME_HONORIFICS = ("D.", "Dña.", "D.ª", "Don", "Doña", "Sr. D.", "Sra. Dña.")

_ALL_HONORIFICS = sorted(_SURNAME_HONORIFICS + _FULLNAME_HONORIFICS, key=len, reverse=True)
_HONORIFIC_BEFORE_RE = re.compile(
    r"(?:^|[\s(\"'«¡¿])(" + "|".join(re.escape(h) for h in _ALL_HONORIFICS) + r")\s*$",
    re.IGNORECASE,
)
_LEADING_HONORIFIC_RE = re.compile(
    r"^(?:(?:el|la)\s+)?(?:" + "|".join(re.escape(h) for h in _ALL_HONORIFICS) + r")\s+",
    re.IGNORECASE,
)
_LEADING_ARTICLE_RE = re.compile(r"^(el|la|los|las)\s+", re.IGNORECASE)

# Spanish surname particles that stay attached to the surname.
_SURNAME_PARTICLES = frozenset({"de", "del", "la", "las", "los", "y", "van", "von", "da", "do", "dos", "el", "al"})

# Common Spanish compound given names (folded lowercase) so "José Antonio García" -> "García",
# "Ana Belén Ruiz" -> "Ruiz" instead of mistaking the second given name for a surname.
_ES_COMPOUND_GIVEN: frozenset[str] = frozenset({
    "jose antonio", "jose luis", "jose maria", "jose manuel", "jose carlos", "jose miguel",
    "jose javier", "jose ramon", "jose ignacio", "jose angel", "jose alberto", "jose francisco",
    "juan carlos", "juan jose", "juan antonio", "juan manuel", "juan luis", "juan francisco",
    "juan miguel", "juan david", "juan pablo", "francisco javier", "francisco jose",
    "miguel angel", "luis miguel", "luis fernando", "luis alberto", "carlos andres",
    "carlos alberto", "andres felipe", "pedro jose", "pedro luis", "angel luis",
    "maria carmen", "maria del carmen", "maria pilar", "maria dolores", "maria teresa",
    "maria angeles", "maria jose", "maria del mar", "maria isabel", "maria luisa",
    "maria jesus", "maria elena", "maria rosa", "maria mercedes", "maria victoria",
    "ana maria", "ana belen", "ana isabel", "rosa maria", "luisa fernanda", "carmen maria",
})

# Mangled placeholder patterns frontier LLMs sometimes emit (e.g. [Person_1], [PERSON 1], {PERSON_1}, PERSON_1).
_TYPE_ALT = "|".join(sorted(ENTITY_TYPES, key=len, reverse=True))
_MANGLED_PLACEHOLDER_RE = re.compile(
    rf"(?:"
    rf"\[(?:{_TYPE_ALT})[\s\-_]+\d+\]"
    rf"|\{{(?:{_TYPE_ALT})[\s\-_]+\d+\}}"
    rf"|(?<![A-Za-z0-9_\[])(?:{_TYPE_ALT})_\d+(?![A-Za-z0-9_\]])"
    rf")",
    re.IGNORECASE,
)

# Private-use Unicode marker delimiting restored spans so cleanup operates only at boundaries.
_MARK_START = "\ue000"
_MARK_END = "\ue001"


def _fold(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


@dataclass
class DeanonymizeResult:
    text: str
    replaced_count: int = 0
    unmapped_placeholders: list[str] = field(default_factory=list)
    stray_placeholders: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.unmapped_placeholders and not self.stray_placeholders


def _strip_leading_honorific(name: str) -> str:
    """Remove leading Spanish/English honorific/article like 'el Sr. ' from an alias."""
    return _LEADING_HONORIFIC_RE.sub("", name.strip()).strip()


def _first_surname_from_tokens(tokens: list[str]) -> str:
    i = 0
    out: list[str] = []
    while i < len(tokens) and tokens[i].lower() in _SURNAME_PARTICLES:
        out.append(tokens[i])
        i += 1
    if i < len(tokens):
        out.append(tokens[i])
    return " ".join(out) if out else tokens[0]


def _extract_surname(
    canonical: str,
    aliases: list[str],
    *,
    is_english_honorific: bool = False,
    explicit_surnames: list[str] | None = None,
) -> str:
    """Choose the best surname form for an honorific like 'Sr. [PERSON_1]' or 'Mr. [PERSON_1]'."""
    if explicit_surnames:
        return explicit_surnames[0]

    # Check if an alias already contains a short honorific + surname form (e.g. "el Sr. García").
    for alias in aliases:
        stripped = _strip_leading_honorific(alias)
        if stripped and stripped != alias.strip() and stripped.lower() != canonical.strip().lower():
            return stripped

    clean = _strip_leading_honorific(canonical)
    if "," in clean:
        surnames_part = clean.split(",", 1)[0].strip()
        tokens = surnames_part.split()
        if tokens:
            return _first_surname_from_tokens(tokens)

    tokens = clean.split()
    if len(tokens) <= 1:
        return clean
    if len(tokens) == 2:
        return tokens[1]

    # English honorifics ("Mr. John Michael Smith" -> "Smith", or "Mr. Jan van Dijk" -> "van Dijk")
    if is_english_honorific:
        start = len(tokens) - 1
        while start > 1 and tokens[start - 1].lower() in _SURNAME_PARTICLES:
            start -= 1
        return " ".join(tokens[start:])

    # Spanish compound given names (2-word or 3-word like "María del Carmen", "José Antonio", "Ana Belén")
    if len(tokens) >= 4 and _fold(" ".join(tokens[:3])) in _ES_COMPOUND_GIVEN:
        return _first_surname_from_tokens(tokens[3:])
    if len(tokens) >= 3 and _fold(" ".join(tokens[:2])) in _ES_COMPOUND_GIVEN:
        return _first_surname_from_tokens(tokens[2:])

    # Standard 3-token Spanish name ("Juan García López" -> "García", "Juan de León" -> "de León")
    if len(tokens) == 3:
        if tokens[1].lower() in _SURNAME_PARTICLES:
            return f"{tokens[1]} {tokens[2]}"
        return tokens[1]

    # 4+ tokens:
    # - "Juan de la Torre" -> "de la Torre"
    # - "María de la Torre Pérez" -> "de la Torre"
    # - "María Carmen García López" -> "García"
    if tokens[-2].lower() in _SURNAME_PARTICLES:
        start = len(tokens) - 2
        while start > 1 and tokens[start - 1].lower() in _SURNAME_PARTICLES:
            start -= 1
        return " ".join(tokens[start:])
    if tokens[-3].lower() in _SURNAME_PARTICLES:
        start = len(tokens) - 2
        while start > 1 and tokens[start - 1].lower() in _SURNAME_PARTICLES:
            start -= 1
        return " ".join(tokens[start : len(tokens) - 1])
    return tokens[-2]


def _choose_surface_form(
    entry: dict[str, Any],
    preceding_text: str,
) -> str:
    """Pick canonical or context-appropriate alias based on preceding context."""
    canonical = str(entry.get("canonical", "")).strip()
    ent_type = str(entry.get("type", "")).strip().upper()
    aliases = [str(a).strip() for a in entry.get("aliases", []) if isinstance(a, str) and a.strip()]

    if ent_type != "PERSON":
        return canonical

    m = _HONORIFIC_BEFORE_RE.search(preceding_text)
    if not m:
        return canonical

    honorific = m.group(1)
    hon_lower = honorific.lower()
    is_fullname_hon = any(hon_lower == h.lower() for h in _FULLNAME_HONORIFICS)
    if is_fullname_hon:
        return _strip_leading_honorific(canonical) or canonical

    is_en_hon = any(hon_lower == h.lower() for h in _EN_SURNAME_HONORIFICS)
    raw_surnames = entry.get("surnames")
    explicit_surnames = [str(s).strip() for s in raw_surnames if str(s).strip()] if isinstance(raw_surnames, list) else None
    return _extract_surname(
        canonical,
        aliases,
        is_english_honorific=is_en_hon,
        explicit_surnames=explicit_surnames,
    )


def _apply_surface_cleanup(marked_text: str, restored_person_names: set[str]) -> str:
    """Apply Spanish/English contractions, article/honorific dedup scoped to restored boundaries."""
    # 1. Deduplicate identical consecutive honorifics immediately before/across a restored boundary
    hon_pat = "|".join(re.escape(h) for h in _ALL_HONORIFICS)
    marked_text = re.sub(
        rf"(?<!\w)({hon_pat})\s+{_MARK_START}?\1(?!\w)",
        rf"{_MARK_START}\1",
        marked_text,
        flags=re.IGNORECASE,
    )
    # Also collapse consecutive identical honorifics right before a restored token ("Sr. Sr. <MARK>García")
    marked_text = re.sub(
        rf"(?<!\w)({hon_pat})\s+\1(\s+{_MARK_START})",
        r"\1\2",
        marked_text,
        flags=re.IGNORECASE,
    )

    # 2. Deduplicate double articles only when adjacent to a restored entity boundary
    marked_text = re.sub(
        rf"\b(el|la|los|las)\s+{_MARK_START}?\1(\s+(?:{_MARK_START}|(?:{hon_pat})))",
        r"\1\2",
        marked_text,
        flags=re.IGNORECASE,
    )
    marked_text = re.sub(
        rf"\b(el|la|los|las)\s+{_MARK_START}\1\b",
        rf"{_MARK_START}\1",
        marked_text,
        flags=re.IGNORECASE,
    )

    # 3. Remove bare definite article immediately before a restored full person name
    for name in sorted(restored_person_names, key=len, reverse=True):
        if not name or _LEADING_ARTICLE_RE.match(name) or _LEADING_HONORIFIC_RE.match(name):
            continue
        escaped = re.escape(name)
        marked_text = re.sub(rf"\b([Dd])el\s+{_MARK_START}({escaped}){_MARK_END}", r"\1e \2", marked_text)
        marked_text = re.sub(rf"\b([Aa])l\s+{_MARK_START}({escaped}){_MARK_END}", r"\1 \2", marked_text)
        marked_text = re.sub(rf"(?<!\w)(?:el|la)\s+{_MARK_START}({escaped}){_MARK_END}", r"\1", marked_text)

    # 4. Spanish contractions ("de el" -> "del", "a el" -> "al") strictly when lowercase "el"
    #    borders a restored entity or sits right before a restored entity.
    marked_text = re.sub(rf"\bde\s+{_MARK_START}?el\b", "del", marked_text)
    marked_text = re.sub(rf"\bDe\s+{_MARK_START}?el\b", "Del", marked_text)
    marked_text = re.sub(rf"\ba\s+{_MARK_START}?el\b", "al", marked_text)
    marked_text = re.sub(rf"\bA\s+{_MARK_START}?el\b", "Al", marked_text)

    # Strip internal boundary markers.
    return marked_text.replace(_MARK_START, "").replace(_MARK_END, "")


_SENTENCE_START_RE = re.compile(r"(?:^|[.!?]\s+|\n)$")

# Entity types whose exact casing must never be mutated at sentence/string start.
_NO_SENTENCE_CAP_TYPES: frozenset[str] = frozenset({
    "EMAIL",
    "URL",
    "IP",
    "TAX_ID",
    "NIF",
    "NIE",
    "CIF",
    "NSS",
    "SSN",
    "IBAN",
    "BANKACCOUNT",
    "BIC",
    "CARD",
    "PASSPORT",
    "PHONE",
    "ZIPCODE",
    "PLATE",
    "DOB",
})


def _should_skip_sentence_cap(token: str, entry: dict[str, Any], surface: str) -> bool:
    """Return True if `surface` is an email, URL, IP, or structured ID/code that must keep exact casing."""
    ent_type = normalize_entity_type(str(entry.get("type", "")))
    if not ent_type:
        tm = ANY_PLACEHOLDER_RE.fullmatch(token)
        if tm:
            ent_type = normalize_entity_type(tm.group(1))
    if ent_type in _NO_SENTENCE_CAP_TYPES:
        return True
    if ("@" in surface and not any(ch.isspace() for ch in surface)) or "://" in surface:
        return True
    return False


def _find_stray_and_mangled_placeholders(text: str) -> list[str]:
    """Detect any remaining strict, broad, or mangled placeholders (e.g. PERSON_1, [Person_1])."""
    seen: set[str] = set()
    found: list[str] = []
    for rx in (PLACEHOLDER_RE, ANY_PLACEHOLDER_RE, _MANGLED_PLACEHOLDER_RE):
        for m in rx.finditer(text):
            tok = m.group(0)
            if tok not in seen:
                seen.add(tok)
                found.append(tok)
    return found


def deanonymize(text: str, vault: dict[str, dict[str, Any]]) -> DeanonymizeResult:
    """Restore placeholders in ``text`` using ``vault`` deterministically.

    Any placeholder not found in ``vault`` is left untouched and recorded in
    ``unmapped_placeholders`` and ``stray_placeholders``. Mangled placeholders
    such as ``PERSON_1``, ``[Person_1]``, ``[PERSON 1]``, or ``{PERSON_1}`` are
    also flagged in ``stray_placeholders`` so ``clean`` is False.
    """
    if not text:
        return DeanonymizeResult(text=text)

    out_parts: list[str] = []
    plain_preceding_parts: list[str] = []
    last_idx = 0
    replaced_count = 0
    unmapped: list[str] = []
    restored_person_names: set[str] = set()

    for m in ANY_PLACEHOLDER_RE.finditer(text):
        token = m.group(0)
        chunk = text[last_idx : m.start()]
        out_parts.append(chunk)
        plain_preceding_parts.append(chunk)

        entry = vault.get(token)
        if not isinstance(entry, dict) or not str(entry.get("canonical", "")).strip():
            out_parts.append(token)
            plain_preceding_parts.append(token)
            if token not in unmapped:
                unmapped.append(token)
        else:
            preceding = "".join(plain_preceding_parts)
            surface = _choose_surface_form(entry, preceding)
            # If preceding already ends with the same article that surface starts with, strip duplicate
            art_m = _LEADING_ARTICLE_RE.match(surface)
            if art_m:
                art = art_m.group(1)
                if re.search(rf"\b{re.escape(art)}\s+$", preceding, flags=re.IGNORECASE):
                    surface = surface[len(art_m.group(0)) :]
            # Capitalize restored lowercase prose/name form at real sentence start
            # (never after honorifics like "Sra. de la Torre", and never for emails/URLs/structured IDs).
            if (
                surface
                and surface[0].islower()
                and not _should_skip_sentence_cap(token, entry, surface)
                and _SENTENCE_START_RE.search(preceding)
                and not _HONORIFIC_BEFORE_RE.search(preceding)
            ):
                surface = surface[0].upper() + surface[1:]

            out_parts.append(f"{_MARK_START}{surface}{_MARK_END}")
            plain_preceding_parts.append(surface)
            replaced_count += 1
            if str(entry.get("type", "")).upper() == "PERSON":
                if not _HONORIFIC_BEFORE_RE.search(preceding):
                    restored_person_names.add(surface)
        last_idx = m.end()

    tail = text[last_idx:]
    out_parts.append(tail)
    marked = "".join(out_parts)
    restored = _apply_surface_cleanup(marked, restored_person_names)

    stray = _find_stray_and_mangled_placeholders(restored)
    return DeanonymizeResult(
        text=restored,
        replaced_count=replaced_count,
        unmapped_placeholders=unmapped,
        stray_placeholders=stray,
    )
