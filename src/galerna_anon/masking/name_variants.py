"""Extended Spanish/co-official name-variant matching (enabled by default via ``enable_name_variants=True``).

Extends the proxy's nickname linking with three deterministic passes:
1. Cross-lingual ES <-> CAT/VAL/EU/GL given-name equivalents and additional diminutives
   (e.g. ``Empar`` <-> ``Amparo``, ``Vicent`` <-> ``Vicente``, ``Josep`` <-> ``José/Pepe``,
   ``Iñaki`` <-> ``Ignacio``).
2. Spanish given-name abbreviations (``Mª``, ``M.ª``, ``Fco.``, ``Fca.``, ``Ant.``, ``Fdo.``)
   both in vault canonicals and in outgoing text (e.g. ``Mª Carmen Soler``).
3. Vault person initials: undotted 3-5 letter ALL-CAPS initials (e.g. ``LRC`` for
   ``Lucía Romero Castellanos``), dotted initials (``L.R.C.`` / ``J. G. L.``),
   and initial + vault surname (``M. Soler``), guarded against common acronyms.
"""
from __future__ import annotations

import re
from typing import Any

from .names import (
    COMMON_LOWERCASE_AMBIGUOUS,
    PERSON_STOPWORDS,
    extract_given_names,
    fold,
    is_productive_diminutive,
    name_words,
    person_nicknames,
)

# Cross-lingual (Catalan/Valencian/Basque/Galician <-> Spanish) given-name equivalents
# and extra diminutives not present in the base GIVEN_TO_NICKNAMES table.
# All keys and values are ASCII-folded lowercase.
CROSS_LINGUAL_GIVEN_VARIANTS: dict[str, tuple[str, ...]] = {
    "empar": ("amparo", "amparin", "amparito", "emparet"),
    "amparo": ("amparin", "amparito", "empar", "emparet"),
    "vicent": ("vicente", "vicentet", "vico", "chento"),
    "vicente": ("vicent", "vicentet", "vico", "chento"),
    "josep": ("jose", "pepe", "pep", "pepet", "pepito"),
    "joan": ("juan", "jan", "joanet", "juanito"),
    "jordi": ("jorge", "jordiet"),
    "miquel": ("miguel", "miquelet", "miki", "migue"),
    "carles": ("carlos", "carlet", "carlitos"),
    "francesc": ("francisco", "cesc", "xesco", "paco", "fran", "xisco"),
    "jaume": ("jaime", "jaumet"),
    "pere": ("pedro", "peret"),
    "pau": ("pablo", "pauet"),
    "ferran": ("fernando", "fer", "nando"),
    "guillem": ("guillermo", "guille"),
    "ignasi": ("ignacio", "nacho"),
    "lluis": ("luis", "lluiset"),
    "marti": ("martin", "martinet"),
    "sergi": ("sergio",),
    "xavier": ("javier", "xavi", "javi"),
    "xabier": ("javier", "xabi", "javi"),
    "miren": ("maria", "mari"),
    "josu": ("jesus", "chucho", "suso"),
    "koldo": ("luis",),
    "inaki": ("ignacio", "nacho"),
    "jon": ("juan",),
    "mikel": ("miguel", "miki"),
    "ander": ("andres",),
    "begona": ("bego", "begonita"),
    "visitacion": ("visi", "visita"),
    "salvador": ("salva", "salvita"),
    "antoni": ("antonio", "toni", "tono", "tonin"),
    "ricard": ("ricardo", "riki"),
    "enric": ("enrique", "quique", "kike"),
    "albert": ("alberto", "berto"),
    "robert": ("roberto", "rober"),
    "marina": ("mari", "marinita"),
    "nuria": ("nuri", "nurita"),
    "dolors": ("dolores", "lola", "loli"),
    "carme": ("carmen", "carmeta", "mamen"),
    "meritxell": ("meri", "txell"),
    "montserrat": ("montse", "monse", "montsita"),
}

# Abbreviations of Spanish given names that appear in legal/administrative documents.
_ABBREV_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bM\.?\s*[ªa]\.?(?=\s+[A-ZÁÉÍÓÚÜÑ])"), "María"),
    (re.compile(r"\bFco\.(?=\s+[A-ZÁÉÍÓÚÜÑ])"), "Francisco"),
    (re.compile(r"\bFca\.(?=\s+[A-ZÁÉÍÓÚÜÑ])"), "Francisca"),
    (re.compile(r"\bAnt\.(?=\s+[A-ZÁÉÍÓÚÜÑ])"), "Antonio"),
    (re.compile(r"\bFdo\.(?=\s+[A-ZÁÉÍÓÚÜÑ])"), "Fernando"),
    (re.compile(r"\bGmo\.(?=\s+[A-ZÁÉÍÓÚÜÑ])"), "Guillermo"),
)

# Standalone abbreviated Spanish person name in outgoing text:
# e.g. "Mª Carmen Soler", "M.ª del Carmen López", "Fco. Javier Ruiz".
# Deliberately requires the unambiguous ordinal/dotted prefix (Mª, M.ª, Fco., Fca.)
# followed by 1 to 3 capitalized name words so plain words are never matched.
_ABBREV_PERSON_RE = re.compile(
    r"\b(?:M\.?ª|Fco\.|Fca\.)\s+"
    r"(?:(?:del|de\s+la|de\s+los|de\s+las)\s+)?"
    r"[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+"
    r"(?:\s+(?:(?:de|del|de\s+la|de\s+los|de\s+las|y|i)\s+)?[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+){0,3}\b"
)

# Dotted initials (3 to 5 letters), e.g. "L.R.C." or "J. G. L."
_DOTTED_INITIALS_RE = re.compile(
    r"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])([A-ZÁÉÍÓÚÜÑ])(?:\.\s*([A-ZÁÉÍÓÚÜÑ])){2,4}\."
)

# Single-letter initial + capitalized surname, e.g. "J. García" or "M. Soler"
_INITIAL_SURNAME_RE = re.compile(
    r"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])([A-ZÁÉÍÓÚÜÑ])\.\s+([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,})\b"
)

# ALL-CAPS 3-5 letter token (e.g. "LRC", "JGL")
_ALLCAPS_INITIALS_RE = re.compile(r"(?<![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])([A-Z]{3,5})(?![A-Za-zÁÉÍÓÚÜÑáéíóúüñ])")

# Non-person prefixes immediately before an abbreviated name (streets, saints, institutions).
_NON_PERSON_PREFIX_RE = re.compile(
    r"(?:^|[\s(\[«\"'])(?:Calle|C/|Avda\.?|Avenida|Plaza|Pl\.|Paseo|Ronda|Hospital|Cl[ií]nica|"
    r"Colegio|Instituto|Universidad|Iglesia|Parroquia|Virgen|Santa|San|Teatro|Museo|Hotel|"
    r"Edificio|Torre|Barrio|Estaci[oó]n)\s+(?:de(?:l|\s+la)?\s+)?$",
    re.IGNORECASE,
)

# Common Spanish/English acronyms that must never be mistaken for person initials.
_COMMON_ACRONYMS: frozenset[str] = frozenset({
    "DNI", "NIE", "NIF", "CIF", "NSS", "SSN", "CCC", "IBAN", "BIC", "CSV", "PIN", "CVV",
    "PDF", "DOC", "DOCX", "XLS", "XLSX", "TXT", "ZIP", "RAR", "JPG", "PNG", "XML", "JSON",
    "HTML", "HTTP", "HTTPS", "URL", "URI", "API", "SDK", "CLI", "GUI", "SQL", "SSH", "TLS",
    "SSL", "DNS", "TCP", "UDP", "VPN", "CPU", "GPU", "RAM", "SSD", "USB", "ERP", "CRM",
    "AEAT", "TGSS", "SEPE", "SMAC", "CEIP", "HMRC", "RGPD", "GDPR", "LSSI", "LOPD", "LOPDGDD",
    "IVA", "IRPF", "BOE", "BOP", "IPC", "SMI", "ETT", "SLP", "SLU", "SAU", "SLL", "UTE",
    "CCOO", "UGT", "ONU", "USA", "EUR", "USD", "GBP", "JPT", "DGT", "INSS", "FOGASA", "IMSERSO",
    "ICAM", "ICAB", "ICA", "CEO", "CFO", "CTO", "COO", "RRHH", "PYME", "PYMES",
    "VAT", "LLC", "INC", "LTD", "PLC", "GMBH", "SAS", "SARL", "SPA", "SRL", "KFT", "ZRT", "SRO",
    "UTC", "CET", "CEST", "GMT", "EST", "PST", "ISO", "UNE", "CEN", "KPI", "ROI", "SLA", "NDA",
    "POA", "DOB", "EIN", "TIN", "ATM", "POS", "ACH", "SWIFT", "SEPA", "B2B", "B2C", "SAAS",
    "REF", "NUM", "TEL", "FAX", "EXT", "DIR", "CP", "POB", "PROV", "OBS", "ATT", "CC", "CCO",
    "IES", "ONG", "OIT", "OMS", "BCE", "FMI", "OCDE",
    "NOT", "REG", "ESC", "TOM", "FOL", "HOJ", "INS", "SEC", "ART", "LEY", "RDL", "STS", "STC",
    "SAP", "SJS", "AJD", "ITP", "IBI", "IAE", "IVTM", "IIVTNU", "RETA", "CCC", "NAF", "NASS",
})

_COMPANY_SUFFIX_RE = re.compile(
    r"^\s*(?:,\s*)?(?:S\.?\s*L\.?(?:\s*U\.?|\s*P\.?)?|S\.?\s*A\.?(?:\s*U\.?)?|S\.?\s*C\.?|"
    r"C\.?\s*B\.?|Ltd\.?|LLC|Inc\.?|Corp\.?|GmbH)\b",
    re.IGNORECASE,
)


def expand_given_abbreviations(text: str) -> str:
    """Expand common Spanish given-name abbreviations (``Mª``, ``Fco.``, etc.) for matching."""
    out = text
    for pat, repl in _ABBREV_EXPANSIONS:
        out = pat.sub(repl, out)
    return out


def extended_person_nicknames(canonical: str) -> frozenset[str]:
    """Return base nicknames plus cross-lingual ES/CAT/VAL/EU/GL variants and abbreviation expansions."""
    expanded = expand_given_abbreviations(canonical)
    result = set(person_nicknames(expanded))
    given_forms = extract_given_names(expanded)
    for form in given_forms:
        if " " not in form and len(form) >= 2 and form not in PERSON_STOPWORDS:
            result.add(form)
        for variant in CROSS_LINGUAL_GIVEN_VARIANTS.get(form, ()):
            if len(variant) >= 2 and variant not in PERSON_STOPWORDS:
                result.add(variant)
    return frozenset(result)


def person_initials(canonical: str) -> str | None:
    """Return 3-5 letter uppercase folded initials for a multi-word person canonical, or None."""
    expanded = expand_given_abbreviations(canonical)
    words = name_words(expanded, "PERSON")
    if len(words) < 3 or len(words) > 5:
        return None
    initials = "".join(w[0].upper() for w in words)
    if initials in _COMMON_ACRONYMS:
        return None
    return initials


def find_abbreviated_person_hits(
    anonymized: str,
    persons: dict[str, dict[str, Any]],
    protected_spans: set[tuple[int, int]],
) -> tuple[list[tuple[int, int, str, str]], list[tuple[int, int, str, str]]]:
    """Find unmasked abbreviated Spanish person names (e.g. ``Mª Carmen Soler``).

    Returns ``(linked_hits, new_hits)`` where ``linked_hits`` are ``(start, end, token, raw)``
    matched to a unique vault person and ``new_hits`` are ``(start, end, 'PERSON', raw)``
    for unlinked abbreviated person names.
    """
    person_word_sets: dict[str, set[str]] = {}
    for tok, entry in persons.items():
        expanded = expand_given_abbreviations(entry["canonical"].strip())
        person_word_sets[tok] = set(name_words(expanded, "PERSON"))

    linked: list[tuple[int, int, str, str]] = []
    unlinked: list[tuple[int, int, str, str]] = []

    for match in _ABBREV_PERSON_RE.finditer(anonymized):
        start, end = match.span()
        if any(not (end <= ps or start >= pe) for ps, pe in protected_spans):
            continue
        prefix_window = anonymized[max(0, start - 40) : start]
        if _NON_PERSON_PREFIX_RE.search(prefix_window):
            continue
        if _COMPANY_SUFFIX_RE.match(anonymized[end:]):
            continue

        raw = match.group(0)
        cand_words = set(name_words(expand_given_abbreviations(raw), "PERSON"))
        if not cand_words:
            continue

        # Link to a unique vault person only if at least 2 name words overlap (e.g. given + surname).
        matches = [
            tok for tok, pwords in person_word_sets.items()
            if len(cand_words & pwords) >= 2
        ]
        if len(matches) == 1:
            linked.append((start, end, matches[0], raw))
        else:
            unlinked.append((start, end, "PERSON", raw))

    return linked, unlinked


def find_person_initial_hits(
    anonymized: str,
    persons: dict[str, dict[str, Any]],
    protected_spans: set[tuple[int, int]],
    existing_spans: list[tuple[int, int]],
) -> tuple[list[tuple[int, int, str, str]], list[tuple[int, int, str, str]]]:
    """Find unmasked initials of vault persons (ALL-CAPS 3-5 letters, dotted initials, or ``J. Surname``)."""
    initials_map: dict[str, set[str]] = {}
    first_letter_surname_map: dict[tuple[str, str], set[str]] = {}

    for tok, entry in persons.items():
        canon = entry["canonical"].strip()
        expanded = expand_given_abbreviations(canon)
        inits = person_initials(expanded)
        if inits:
            initials_map.setdefault(inits, set()).add(tok)
        words = name_words(expanded, "PERSON")
        if len(words) >= 2:
            givens = extract_given_names(expanded)
            first_letters = {g[0] for g in givens if g and " " not in g}
            surnames = [w for w in words[1:] if len(w) >= 3 and w not in COMMON_LOWERCASE_AMBIGUOUS]
            for fl in first_letters:
                for sn in surnames:
                    first_letter_surname_map.setdefault((fl, sn), set()).add(tok)

    if not initials_map and not first_letter_surname_map:
        return [], []

    occupied = list(existing_spans)
    linked: list[tuple[int, int, str, str]] = []
    ambiguous: list[tuple[int, int, str, str]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied) or any(
            not (e <= ps or s >= pe) for ps, pe in protected_spans
        )

    # 1. Dotted initials (e.g. L.R.C., J. G. L.)
    for match in _DOTTED_INITIALS_RE.finditer(anonymized):
        start, end = match.span()
        if _overlaps(start, end):
            continue
        raw = match.group(0)
        letters = "".join(c for c in fold(raw).upper() if "A" <= c <= "Z")
        toks = initials_map.get(letters)
        if not toks:
            continue
        occupied.append((start, end))
        if len(toks) == 1:
            linked.append((start, end, next(iter(toks)), raw))
        else:
            ambiguous.append((start, end, "PERSON", raw))

    # 2. Undotted ALL-CAPS 3-5 letter initials (e.g. LRC)
    for match in _ALLCAPS_INITIALS_RE.finditer(anonymized):
        start, end = match.span()
        if _overlaps(start, end):
            continue
        raw = match.group(1)
        if raw in _COMMON_ACRONYMS:
            continue
        toks = initials_map.get(raw)
        if not toks:
            continue
        occupied.append((start, end))
        if len(toks) == 1:
            linked.append((start, end, next(iter(toks)), raw))
        else:
            ambiguous.append((start, end, "PERSON", raw))

    # 3. Single-initial + surname (e.g. "J. García")
    for match in _INITIAL_SURNAME_RE.finditer(anonymized):
        start, end = match.span()
        if _overlaps(start, end):
            continue
        fl = fold(match.group(1))
        sn = fold(match.group(2))
        toks = first_letter_surname_map.get((fl, sn))
        if not toks:
            continue
        raw = match.group(0)
        occupied.append((start, end))
        if len(toks) == 1:
            linked.append((start, end, next(iter(toks)), raw))
        else:
            ambiguous.append((start, end, "PERSON", raw))

    return linked, ambiguous


def cross_lingual_diminutive_matches(
    folded_word: str,
    person_given: dict[str, tuple[str, ...]],
) -> set[str]:
    """Check productive diminutives against both direct given names and cross-lingual equivalents."""
    matches: set[str] = set()
    for tok, givens in person_given.items():
        for g in givens:
            for equiv in CROSS_LINGUAL_GIVEN_VARIANTS.get(g, ()):
                if folded_word == equiv or is_productive_diminutive(folded_word, equiv):
                    matches.add(tok)
                    break
    return matches
