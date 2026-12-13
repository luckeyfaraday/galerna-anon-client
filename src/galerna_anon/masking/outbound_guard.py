"""Final deterministic check on the masked text before it leaves the machine.

Runs after ``prepare_proxy_output`` and does not trust the model: identifiers and words of
a vault person or company name left in clear are masked with new vault entries, and a masked
text that dropped much of the source's non-PII content, or that cannot be parsed or fully
masked, is blocked.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .anti_merge import split_merged_persons
from .gliner_guard import (
    DEFAULT_GLINER_MODEL,
    DEFAULT_GLINER_THRESHOLD,
    GlinerPredictor,
    find_gliner_person_hits,
)
from .name_variants import (
    cross_lingual_diminutive_matches,
    expand_given_abbreviations,
    find_abbreviated_person_hits,
    find_person_initial_hits,
)
from .names import (
    COMMON_LOWERCASE_AMBIGUOUS,
    PERSON_STOPWORDS,
    extract_given_names,
    fold,
    is_productive_diminutive,
    name_words,
    person_nicknames,
)
from .parser import PLACEHOLDER_RE, format_proxy_output, parse_proxy_output
from .prompts import canonical_proxy_type
from .validators import EMAIL_RE, PHONE_RE, compact, scan_structured_ids

# Share of the source's non-PII words the masked text must keep.
MIN_CONTENT_RETENTION = 0.8
# Below this many non-PII source words the retention share is too noisy to block on.
MIN_CONTENT_WORDS = 20

_WORD = re.compile(r"\w+")
_NAME_SPAN = re.compile(r"[^\W_]+")
_LITERAL_ESCAPE = re.compile(r"\\[nrt]")
_EDGE_SEPARATORS = " \t.-"
# Contexts where a word that is also a Spanish/English given name or nickname refers to a
# non-person thing (car brand, city, landmark, architectural column, medical pain, verb, day,
# month, street/institution name, etc.). Group 1 is always the protected word span.
_NON_PERSON_CONTEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Mercedes as car make / model
    re.compile(
        r"\b(Mercedes)\s*(?:-\s*Benz\b|\s+(?:Benz|Clase|AMG|Vito|Sprinter|Citan|EQ[A-Z]|GL[A-Z]|CL[A-Z]|SL[A-Z]?|ML|[A-E]\s*\d{3})\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:el|un|este|ese|aquel|del|al|mi|tu|su|nuestro|coche\s*:?|veh[ií]culo\s*:?|marca\s*:?|modelo\s*:?|turismo\s*:?|furgoneta\s*:?)\s+(Mercedes)\b",
        re.IGNORECASE,
    ),
    # Rosario as city / religious rosary
    re.compile(
        r"\b(?:ciudad|puerto|municipio|localidad|barrio|provincia|regi[oó]n|calle|plaza|avenida|iglesia|parroquia|virgen|nuestra\s+se[ñn]ora)\s+(?:de(?:l)?\s+)?(Rosario)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(Rosario)\s*(?:,|\()\s*(?:Argentina|Santa\s+Fe|Uruguay|Sinaloa|M[eé]xico|Espa[ñn]a|Tenerife|Fuerteventura|Las\s+Palmas)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:el|un|este|ese|rezar\s+el|rezo\s+del|misterios\s+del|cuentas\s+del)\s+(Rosario)\b",
        re.IGNORECASE,
    ),
    # Pilar as column / pillar / basilica
    re.compile(
        r"\b(?:el|un|este|ese|aquel|cada|primer|segundo|tercer|principal|gran|nuevo|buen|otro|dicho|su)\s+(Pilar)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(Pilar)\s+(?:fundamental|b[aá]sico|esencial|central|clave|principal|estructural|de\s+(?:carga|hormig[oó]n|acero|piedra|madera|apoyo|la\s+(?:estructura|econom[ií]a|empresa|reforma|estrategia|sociedad|familia|ley)))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:Bas[ií]lica|Virgen|Fiestas|Plaza|Puente|Calle|Avenida|Paseo|Iglesia|Catedral|Nuestra\s+Se[ñn]ora)\s+del\s+(Pilar)\b",
        re.IGNORECASE,
    ),
    # Dolores as medical pain / aches
    re.compile(
        r"\b(Dolores)\s+(?:de\s+(?:cabeza|espalda|pecho|est[oó]mago|garganta|muelas|o[ií]do|rodilla|cuello|hombro|abdomen|barriga|tripa|huesos|articulaciones|parto)|musculares|articulares|lumbares|cervicales|abdominales|cr[oó]nicos|agudos|intensos|fuertes|leves|persistentes|recurrentes|constantes|frecuentes|nocturnos|postoperatorios|menstruales|neurop[aá]ticos|f[ií]sicos)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:los|unos|estos|esos|sus|mis|tus|fuertes|intensos|graves|leves|peque[ñn]os|grandes|frecuentes|constantes|m[uú]ltiples|s[ií]ntomas\s+de|cuadro\s+de|episodios\s+de|crisis\s+de|aliviar\s+los|calmar\s+los|tratamiento\s+de)\s+(Dolores)\b",
        re.IGNORECASE,
    ),
    # General street / saint / landmark / institution prefix before a capitalized word
    re.compile(
        r"(?:(?<!\w)(?:San|Santa|Santo|Sant|Saint|St\.|Calle|C/|Avda\.?|Avenida|Plaza|Pl\.|Paseo|Ronda|Camino|Carretera|Ctra\.?|Traves[ií]a|Glorieta|Parque|Puente|Puerto|Barrio|Pol[ií]gono|Urbanizaci[oó]n|Urb\.|Edificio|Torre|Palacio|Hospital|Cl[ií]nica|Colegio|Instituto|Universidad|Iglesia|Bas[ií]lica|Catedral|Ermita|Parroquia|Monasterio|Convento|Teatro|Museo|Estaci[oó]n|Aeropuerto|Hotel|Restaurante|Farmacia|Virgen\s+del?|Nuestra\s+Se[ñn]ora\s+del?|Ntra\.\s*Sra\.\s+del?))\s+(?:de(?:l|\s+la|\s+los|\s+las)?\s+)?([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+)\b"
    ),
    # Ambiguous Spanish/English words in clearly non-person syntax
    re.compile(
        r"\b(Leo)\s+(?:que|en|el|la|los|las|tu|su|este|esta|eso|esto|lo|un|una|mucho|poco|bien|mal|todos|todas)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(Vale)(?:\s*[,!.?]|\s+(?:la\s+pena|por|para|como|con|pero|pues|entonces|perfecto|gracias|ok|genial|claro))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:el|un|este|ese|al|del|mi|tu|su|buen|mal|mucho|poco|tanto|m[aá]s|sin)\s+(Curro)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:Playa|Bah[ií]a|Paseo|Avenida)\s+de\s+la\s+(Concha)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(Concha)\s+(?:marina|ac[uú]stica|n[aá]car|de\s+(?:mar|ostra|vieira|tortuga|caracol))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:el|este|ese|pr[oó]ximo|pasado|cada|todos\s+los|del|al|s[aá]bado\s+y)\s+(Domingo)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(Domingo)\s+(?:\d{1,2}\b|por\s+la\s+(?:ma[ñn]ana|tarde|noche)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:\d{1,2}\s+de|mes\s+de|finales\s+de|principios\s+de|mediados\s+de|en|desde|hasta|durante)\s+(Julio)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(Julio)\s+(?:de|del)\s+\d{2,4}\b", re.IGNORECASE),
    re.compile(r"\b(?:al|el|del|hasta\s+el|antes\s+del)\s+(Alba)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:el|la|los|las|del|de\s+la|de\s+los|de\s+las)\s+(Sol|Mar|Luz|Paz|Flor|Cruz|Reyes|Santos)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(Will)\s+(?:you|the|be|not|have|we|they|it|this|that)\b", re.IGNORECASE),
    re.compile(r"(?:\d{1,2}\s+|\bin\s+|\bof\s+)(May)\b", re.IGNORECASE),
    re.compile(r"\b(May)\s+(?:\d{1,2}\b|I\b|we\b|be\b|have\b|not\b)"),
    re.compile(r"\b(?:the|a|this|that|our|your|utility|phone|electric|water|tax)\s+(Bill)\b", re.IGNORECASE),
    re.compile(r"\b(?:the|a|question|trade|check)\s+(Mark)\b", re.IGNORECASE),
    re.compile(r"\b(Max)(?:\.|:\s*\d|\s+\d)", re.IGNORECASE),
    re.compile(
        r"\b(Dan)\s+(?:el|la|los|las|un|una|su|sus|por|como|cuenta|fe|lugar|paso|pie|vista)\b",
        re.IGNORECASE,
    ),
)

# Explicit nickname-introduction cues immediately following a [PERSON_N] placeholder.
_NICKNAME_INTRO_RE = re.compile(
    r"(\[PERSON_[1-9]\d{0,2}\])"
    r"[^\[\]\n]{0,60}?"
    r"(?:(?:todo\s+el\s+mundo\s+)?(?:le|la|lo)\s+(?:dicen?|llaman?)"
    r"|(?:al\s+que|a\s+la\s+que|a\s+quien)\s+(?:todos\s+)?(?:llamamos|llaman|dicen|conocen\s+como)"
    r"|\b(?:conocid[oa]\s+como|alias|apodad[oa]))"
    r"\s+[\"'«]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,15})[\"'»]?(?!\w)",
    re.IGNORECASE,
)

# A capitalized word right after a candidate first name suggests a different person's full name
# (e.g. "Antonio Machado" when vault holds "Antonio García") or a proper-noun phrase ("Rosario Central").
_NEXT_TITLE_WORD_RE = re.compile(r" +([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]+)\b")
_NEXT_COMPANY_SUFFIX_RE = re.compile(r"\s+(?:S\.?\s*L\.?(?:\s*U\.?)?|S\.?\s*A\.?|Ltd\.?|Inc\.?|GmbH)\b", re.IGNORECASE)
_BENIGN_NEXT_CAPS = frozenset({"dni", "nie", "nif", "cif", "iban", "tel", "tfno", "cp", "sl", "sa", "i"})

# Labelled / contextual dates of birth (ES & EN, numeric, month-name, and written-out Spanish).
_ES_MONTHS = r"(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre)"
_EN_MONTHS = r"(?:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"
_ES_DAY_WORDS = (
    r"(?:primero|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince|"
    r"diecis[eé]is|diecisiete|dieciocho|diecinueve|veinte|veintiuno|veintid[oó]s|veintitr[eé]s|"
    r"veinticuatro|veinticinco|veintis[eé]is|veintisiete|veintiocho|veintinueve|treinta(?:\s+y\s+uno)?)"
)
_ES_YEAR_WORDS = r"(?:mil\s+novecientos|dos\s+mil)(?:\s+(?:y\s+)?[a-záéíóúñ]+){0,5}"
_DOB_DATE_VALUE = (
    rf"(?:\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}"
    rf"|\d{{1,2}}[-/.]\d{{1,2}}[-/.](?:\d{{4}}|\d{{2}})"
    rf"|\d{{1,2}}\s+de\s+{_ES_MONTHS}\s+(?:de|del)\s+(?:\d{{4}}|\d{{2}})"
    rf"|{_ES_DAY_WORDS}\s+de\s+{_ES_MONTHS}\s+(?:de|del)\s+{_ES_YEAR_WORDS}"
    rf"|{_EN_MONTHS}\s+\d{{1,2}},?\s+\d{{4}}"
    rf"|\d{{1,2}}\s+{_EN_MONTHS}\s+\d{{4}})"
)
_DOB_LABEL = (
    r"(?:fecha\s+(?:de\s+)?nac(?:imiento|\.?)|f\.\s*nac\.?|d\.?o\.?b\.?|date\s+of\s+birth|birth\s*date|birthdate|"
    r"born(?:\s+on)?|nacid[oa](?:\s+en\s+[^\n,;:]{2,45})?\s+(?:el(?:\s+d[ií]a)?|on)|nacid[oa]\s+el(?:\s+d[ií]a)?|"
    r"naci[oó]\s+el(?:\s+d[ií]a)?|nac[ií]\s+el(?:\s+d[ií]a)?)"
)
_DOB_RE = re.compile(rf"(?i)\b{_DOB_LABEL}\s*[:=]?\s*({_DOB_DATE_VALUE})")
_DOB_CONTEXT_RE = re.compile(
    r"(?i)(?:tiene\s+\d{1,2}(?:\s+a[nñ]os)?\s*\(|,\s*del\s+)(\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2}))"
)

# Digit sequences spelled out in Spanish or English words (5+ consecutive number words).
_SPELLED_NUM = (
    r"(?:cero|uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince|"
    r"diecis[eé]is|diecisiete|dieciocho|diecinueve|veinte|veintiuno|veintid[oó]s|veintitr[eé]s|"
    r"veinticuatro|veinticinco|veintis[eé]is|veintisiete|veintiocho|veintinueve|"
    r"(?:treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa)(?:\s+y\s+(?:uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve))?|"
    r"zero|one|two|three|four|five|six|seven|eight|nine)"
)
_SPELLED_DIGITS_RE = re.compile(rf"(?i)\b({_SPELLED_NUM}(?:[\s,]+{_SPELLED_NUM}){{4,}})\b")

# Unlabelled ID patterns: official case/expediente numbers, colegiado numbers, registry refs,
# Social Security CCCs, bank account numbers, 17-char VINs, @usernames, passwords.
_CASE_NUMBER_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:etj|monitorio|atestado|sentencia|diligencias(?:\s+previas)?|autos|procedimiento(?:\s+[^\n\d]{1,35})?|recurso)\s*(?:n[º°]\.?|n[uú]m\.?)?\s*(\d{2,6}/\d{2,4})"
    r"|nig\s*:?\s*(\d{15,22})"
    r"|(?:expediente|expte\.?)\s*(?:n[º°]\.?\s*)?:?\s*(\d{8,20}|\d{2,4}[-./]\d{2,4}[-./]\d{3,6}(?:[-./]\d{1,3})?|\d{2,6}/\d{2,4})"
    r")\b"
)
_COLEGIADO_RE = re.compile(
    r"(?i)\b(?:colegiad[oa]|col\.?)\s*(?:n[º°]\.?|n[uú]m\.?)?\s*(\d[\d./-]{1,12}\d|\d{3,6})\b"
)
_REGISTRY_REF_RE = re.compile(
    r"(?i)\b(tomo\s+\d[\d.]*(?:\s*,\s*(?:libro|secci[oó]n|folio|hoja|finca|inscripci[oó]n)\s*(?:n[º°]\.?)?\s*[A-Z0-9.-]+){1,5})"
)
_SS_CCC_RE = re.compile(
    r"(?i)(?:\b(?:c[oó]d\.?\s*(?:cta\.?|cuenta)\s*cotizaci[oó]n|ccc)\s*:?\s*(\d{4}\s+\d{2}\s+\d{7}\s+\d{2}|\d{2}[/\s-]\d{7}[/\s-]\d{2})"
    r"|\b(01\d{2}\s+\d{2}\s+\d{7}\s+\d{2})\b)"
)
_BANK_ACCOUNT_RE = re.compile(
    r"(?i)\b(?:cuenta(?:\s+bancaria)?|pr[eé]stamo|n[º°]\s*(?:de\s+)?cuenta|account(?:\s+no\.?|\s+number)?)\s*(?:n[º°]\.?\s*)?:?\s*(\d{4}[-.\s]\d{4}[-.\s]\d{2}[-.\s]\d{6,10})\b"
)
_VIN_RE = re.compile(r"(?<![A-Z0-9])([A-HJ-NPR-Z0-9]{17})(?![A-Z0-9])")
_AT_USERNAME_RE = re.compile(r"(?<![\w.])(@[A-Za-z0-9_][A-Za-z0-9_.]{2,30})\b")
_PASSWORD_RE = re.compile(
    r"(?i)\b(?:contrase[ñn]a|password)\s*(?:es|:|=|is)\s*[\"'«]?([^\s\"'»(),;]{4,64})[\"'»]?"
)


def _is_plausible_vin(value: str) -> bool:
    """ISO 3779 17-char VIN: uppercase alnum without I/O/Q, mixing at least 3 letters and 4 digits."""
    if len(value) != 17 or any(c in value for c in "IOQ"):
        return False
    letters = sum(c.isalpha() for c in value)
    digits = sum(c.isdigit() for c in value)
    return letters >= 3 and digits >= 4


def _non_person_context_spans(text: str) -> set[tuple[int, int]]:
    """Character spans of words used in non-person contexts (car brands, cities, columns, pain, etc.)."""
    spans: set[tuple[int, int]] = set()
    for pattern in _NON_PERSON_CONTEXT_PATTERNS:
        for match in pattern.finditer(text):
            spans.add(match.span(1))
    return spans


@dataclass(frozen=True)
class OutboundDecision:
    """``output`` is what may be sent when ``blocked`` is false; ``masked`` lists ``TYPE:value`` the guard masked."""

    output: str
    blocked: bool
    reasons: tuple[str, ...] = ()
    masked: tuple[str, ...] = ()
    content_retention: float = 1.0


def _is_dummy_phone(value: str) -> bool:
    """A Spanish number written as a template filler: 600 000 000, 666 666 666 or 123 456 789."""
    digits = re.sub(r"\D", "", value)
    national = digits[2:] if len(digits) == 11 and digits.startswith("34") else digits
    return len(national) == 9 and (set(national[1:]) == {"0"} or len(set(national)) == 1 or national == "123456789")


def _first_group_span(match: re.Match[str]) -> tuple[int, int]:
    """Return ``(start, end)`` of the first non-None capturing group, or the full match."""
    for idx in range(1, (match.re.groups or 0) + 1):
        if match.group(idx) is not None:
            return match.span(idx)
    return match.span()


def _cleartext_identifiers(text: str) -> list[tuple[int, int, str, str]]:
    """Return ``(start, end, placeholder type, value)`` for every identifier, email, phone, DOB and unlabelled ID in clear."""
    hits = [(h.start, h.end, canonical_proxy_type(h.id_type), h.value) for h in scan_structured_ids(text)]
    blanked = PLACEHOLDER_RE.sub(lambda m: " " * len(m.group()), text)

    def _add(start: int, end: int, kind: str) -> None:
        value = text[start:end]
        stripped = value.strip(_EDGE_SEPARATORS)
        if not stripped:
            return
        start += value.index(stripped)
        end = start + len(stripped)
        if not any(start < other_end and other_start < end for other_start, other_end, _, _ in hits):
            hits.append((start, end, kind, stripped))

    for pattern, kind in ((EMAIL_RE, "EMAIL"), (PHONE_RE, "PHONE")):
        for match in pattern.finditer(blanked):
            start, end = _first_group_span(match)
            stripped = text[start:end].strip(_EDGE_SEPARATORS)
            if kind == "PHONE" and _is_dummy_phone(stripped):
                continue
            _add(start, end, kind)

    extra_patterns = (
        (_DOB_RE, "DOB"),
        (_DOB_CONTEXT_RE, "DOB"),
        (_SS_CCC_RE, "NSS"),
        (_BANK_ACCOUNT_RE, "BANKACCOUNT"),
        (_REGISTRY_REF_RE, "OTHER_ID"),
        (_CASE_NUMBER_RE, "OTHER_ID"),
        (_COLEGIADO_RE, "OTHER_ID"),
        (_PASSWORD_RE, "OTHER_ID"),
        (_AT_USERNAME_RE, "OTHER_ID"),
        (_SPELLED_DIGITS_RE, "OTHER_ID"),
    )
    for pattern, kind in extra_patterns:
        for match in pattern.finditer(blanked):
            start, end = _first_group_span(match)
            _add(start, end, kind)

    for match in _VIN_RE.finditer(blanked):
        start, end = match.span(1)
        if _is_plausible_vin(text[start:end]):
            _add(start, end, "OTHER_ID")

    return sorted(hits)


def _mask(
    anonymized: str, vault: dict[str, Any], hits: list[tuple[int, int, str, str]]
) -> tuple[str, dict[str, Any], tuple[str, ...]] | None:
    """Replace each hit with the placeholder already holding its value, or a new one; ``None`` past index 999."""
    vault = dict(vault)
    by_value = {
        compact(entry["canonical"]): token for token, entry in vault.items()
        if isinstance(entry, dict) and isinstance(entry.get("canonical"), str)
    }
    used = Counter()
    for match in PLACEHOLDER_RE.finditer(anonymized + " " + " ".join(vault)):
        used[match.group(1)] = max(used[match.group(1)], int(match.group(2)))
    tokens = []
    for _, _, kind, value in hits:
        token = by_value.get(compact(value))
        if token is None:
            used[kind] += 1
            if used[kind] > 999:
                return None
            token = f"[{kind}_{used[kind]}]"
            vault[token] = {"canonical": value, "type": kind}
            by_value[compact(value)] = token
        tokens.append(token)
    for (start, end, _, _), token in sorted(zip(hits, tokens, strict=True), reverse=True):
        anonymized = anonymized[:start] + token + anonymized[end:]
    return anonymized, vault, tuple(f"{kind}:{value}" for _, _, kind, value in hits)


def _vault_values(vault: dict[str, Any], types: tuple[str, ...] | None = None) -> list[str]:
    return sorted({
        value for entry in vault.values()
        if isinstance(entry, dict) and (types is None or canonical_proxy_type(str(entry.get("type", ""))) in types)
        for value in (entry.get("canonical"), *(entry.get("aliases") or ()))
        if isinstance(value, str) and value.strip()
    }, key=len, reverse=True)


def _without_escapes(text: str) -> str:
    """Blank literal ``\\n``-style escapes (same length), so a word written right after one stays a word."""
    return _LITERAL_ESCAPE.sub("  ", text)


def _non_pii_source(source: str, vault: dict[str, Any]) -> str:
    """The source, escapes blanked, with every vault value (whole-word, case-insensitive) blanked out.

    A lowercase occurrence is kept unless it is itself a vault value, so the name "Blanco" does
    not consume the common word in "en blanco".
    """
    text = _without_escapes(source)
    values = sorted({_without_escapes(value) for value in _vault_values(vault)}, key=len, reverse=True)
    if not values:
        return text
    exact = set(values)
    protected = _non_person_context_spans(text)
    pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, values)) + r")(?!\w)"
    return re.sub(
        pattern,
        lambda m: m.group()
        if (m.span() in protected or (m.group()[0].islower() and m.group() not in exact))
        else " ",
        text,
        flags=re.IGNORECASE,
    )


def _name_spans(text: str) -> list[tuple[int, int, str]]:
    """``(start, end, folded word)`` for each word outside placeholders and literal escapes."""
    blanked = _without_escapes(PLACEHOLDER_RE.sub(lambda m: " " * len(m.group()), text))
    return [(m.start(), m.end(), fold(m.group())) for m in _NAME_SPAN.finditer(blanked)]


def _append_alias(entry: dict[str, Any], alias: str) -> dict[str, Any]:
    """Return a copy of ``entry`` with ``alias`` recorded in ``aliases`` if not already present."""
    existing = [a for a in (entry.get("aliases") or ()) if isinstance(a, str) and a.strip()]
    canonical = entry.get("canonical")
    if isinstance(canonical, str) and canonical.strip() and not existing:
        existing = [canonical.strip()]
    if alias not in existing:
        existing.append(alias)
    return {**entry, "aliases": existing}


def _merge_split_person_vault(
    anonymized: str, vault: dict[str, Any]
) -> tuple[str, dict[str, Any], bool]:
    """Merge a single-word nickname/diminutive ``[PERSON_k]`` into a unique multi-word ``[PERSON_j]``.

    Only merges when ``[PERSON_k]`` has a single-word canonical with no conflicting multi-word
    alias and matches exactly one multi-word vault person by dictionary nickname or productive
    diminutive. Leaves ambiguous cases untouched to avoid coreference collisions.
    """
    persons = {
        tok: entry
        for tok, entry in vault.items()
        if tok.startswith("[PERSON_")
        and isinstance(entry, dict)
        and isinstance(entry.get("canonical"), str)
        and entry["canonical"].strip()
    }
    multis = {tok: entry for tok, entry in persons.items() if len(entry["canonical"].strip().split()) >= 2}
    singles = {tok: entry for tok, entry in persons.items() if len(entry["canonical"].strip().split()) == 1}
    if not multis or not singles:
        return anonymized, vault, False

    multi_nicks = {tok: person_nicknames(entry["canonical"]) for tok, entry in multis.items()}
    multi_given = {
        tok: tuple(g for g in extract_given_names(entry["canonical"]) if " " not in g)
        for tok, entry in multis.items()
    }

    merges: dict[str, str] = {}
    for stok, sentry in singles.items():
        canon = sentry["canonical"].strip()
        aliases = [a.strip() for a in (sentry.get("aliases") or ()) if isinstance(a, str) and a.strip()]
        if any(len(a.split()) > 1 for a in aliases):
            continue
        s_folded = fold(canon)
        if not s_folded or s_folded in PERSON_STOPWORDS:
            continue
        matches = [
            mtok
            for mtok in multis
            if s_folded in multi_nicks[mtok]
            or any(is_productive_diminutive(s_folded, g) for g in multi_given[mtok])
        ]
        if len(matches) == 1:
            merges[stok] = matches[0]

    if not merges:
        return anonymized, vault, False

    new_vault = dict(vault)
    for stok, mtok in merges.items():
        sentry = new_vault.pop(stok)
        target = new_vault[mtok]
        for form in (sentry["canonical"].strip(), *(sentry.get("aliases") or ())):
            if isinstance(form, str) and form.strip():
                target = _append_alias(target, form.strip())
        new_vault[mtok] = target
    new_anon = PLACEHOLDER_RE.sub(lambda m: merges.get(m.group(0), m.group(0)), anonymized)
    return new_anon, new_vault, True


def _introduced_nicknames(anonymized: str, vault: dict[str, Any]) -> dict[str, set[str]]:
    """Extract explicit nickname introductions like ``[PERSON_1], al que todos llamamos Teo``."""
    intro: dict[str, set[str]] = {}
    for match in _NICKNAME_INTRO_RE.finditer(anonymized):
        token, nick = match.group(1), match.group(2)
        entry = vault.get(token)
        if not isinstance(entry, dict) or not isinstance(entry.get("canonical"), str):
            continue
        folded = fold(nick)
        if not folded or folded in PERSON_STOPWORDS:
            continue
        if nick[0].islower():
            if not entry["canonical"].strip()[0].islower() or folded in COMMON_LOWERCASE_AMBIGUOUS:
                continue
        intro.setdefault(folded, set()).add(token)
    return intro


def _is_adjacent_to_own_placeholder(anonymized: str, start: int, end: int, tokens: set[str]) -> bool:
    """True when a span sits right beside one of its own placeholders (e.g. ``[PERSON_1], Consuelo``)."""
    before = anonymized[max(0, start - 20) : start].rstrip(" ,\t")
    after = anonymized[end : min(len(anonymized), end + 20)].lstrip(" ,\t")
    return any(before.endswith(tok) or after.startswith(tok) for tok in tokens)


def _link_person_mentions(
    anonymized: str,
    vault: dict[str, Any],
    *,
    enable_name_variants: bool = True,
) -> tuple[str, dict[str, Any], tuple[str, ...], bool] | None:
    """Link first-name-only and nickname/diminutive mentions in ``anonymized`` to vault persons.

    - Merges split single-word nickname vault entries when unambiguous.
    - Replaces each unmasked first-name or nickname mention with the matching vault person's
      placeholder (recording the form in ``aliases``) when exactly one vault person fits.
    - When several vault persons fit without a local disambiguating cue, masks the mention with
      a new ``[PERSON_N]`` placeholder so there is neither a PII leak nor a coreference collision.
    - Skips non-person contexts (car brands, cities, columns, medical pain, streets, verbs, etc.).
    - When ``enable_name_variants=True``, also applies cross-lingual ES/CAT/VAL/EU/GL given-name
      variants, Spanish given-name abbreviations (``Mª Carmen Soler``), and vault initials.
    """
    anonymized, vault, merged = _merge_split_person_vault(anonymized, vault)

    persons = {
        tok: entry
        for tok, entry in vault.items()
        if tok.startswith("[PERSON_")
        and isinstance(entry, dict)
        and isinstance(entry.get("canonical"), str)
        and entry["canonical"].strip()
    }
    if not persons and not enable_name_variants:
        return anonymized, vault, (), merged

    candidate_map: dict[str, set[str]] = {}
    person_given: dict[str, tuple[str, ...]] = {}
    person_words: dict[str, set[str]] = {}
    lowercase_persons: set[str] = set()

    for tok, entry in persons.items():
        canon = entry["canonical"].strip()
        if canon[0].islower():
            lowercase_persons.add(tok)
        effective_canon = expand_given_abbreviations(canon) if enable_name_variants else canon
        person_given[tok] = tuple(g for g in extract_given_names(effective_canon) if " " not in g)
        person_words[tok] = set(name_words(effective_canon, "PERSON"))
        for form in person_nicknames(effective_canon):
            candidate_map.setdefault(form, set()).add(tok)

    intro_map = _introduced_nicknames(anonymized, vault)
    for nick, toks in intro_map.items():
        candidate_map.setdefault(nick, set()).update(toks)

    protected = _non_person_context_spans(anonymized)
    linked_hits: list[tuple[int, int, str, str]] = []
    ambiguous_hits: list[tuple[int, int, str, str]] = []
    occupied_spans: list[tuple[int, int]] = []

    if enable_name_variants:
        abbr_linked, abbr_new = find_abbreviated_person_hits(anonymized, persons, protected)
        linked_hits.extend(abbr_linked)
        ambiguous_hits.extend(abbr_new)
        occupied_spans.extend((s, e) for s, e, _, _ in abbr_linked)
        occupied_spans.extend((s, e) for s, e, _, _ in abbr_new)

    for start, end, folded in _name_spans(anonymized):
        if (start, end) in protected or not folded or folded in PERSON_STOPWORDS:
            continue
        if occupied_spans and any(not (end <= os or start >= oe) for os, oe in occupied_spans):
            continue
        raw = anonymized[start:end]
        matches = set(candidate_map.get(folded, ()))
        cross_lingual_only = False
        if not matches:
            for tok, givens in person_given.items():
                if any(is_productive_diminutive(folded, g) for g in givens):
                    matches.add(tok)
        if not matches and enable_name_variants:
            matches = cross_lingual_diminutive_matches(folded, person_given)
            if matches:
                cross_lingual_only = True
        if not matches:
            continue

        # Require capitalization unless a matching vault person's canonical is lowercase
        # and the word is not a common prose word.
        if raw[0].islower():
            if not (matches & lowercase_persons) or folded in COMMON_LOWERCASE_AMBIGUOUS:
                continue

        # Leave partial masks directly beside their own placeholder to _visible_name_words.
        if _is_adjacent_to_own_placeholder(anonymized, start, end, matches):
            continue

        # Do not link into a company name or a different person's multi-word name
        # (e.g. "Antonio Machado" when the vault holds "Antonio García").
        tail = anonymized[end:]
        if _NEXT_COMPANY_SUFFIX_RE.match(tail):
            continue
        next_cap = _NEXT_TITLE_WORD_RE.match(tail)
        surname_matches = False
        if next_cap:
            next_folded = fold(next_cap.group(1))
            surname_matches = any(next_folded in person_words[tok] for tok in matches)
            if next_folded not in _BENIGN_NEXT_CAPS and not surname_matches:
                continue

        if len(matches) > 1 and folded in intro_map:
            narrowed = matches & intro_map[folded]
            if len(narrowed) == 1:
                matches = narrowed

        occupied_spans.append((start, end))
        # A cross-lingual variant/diminutive without a matching surname or local introduction
        # is masked as a new, separate placeholder rather than merged into an existing person.
        if cross_lingual_only and not surname_matches and folded not in intro_map:
            ambiguous_hits.append((start, end, "PERSON", raw))
        elif len(matches) == 1:
            linked_hits.append((start, end, next(iter(matches)), raw))
        else:
            ambiguous_hits.append((start, end, "PERSON", raw))

    if enable_name_variants and persons:
        init_linked, init_ambig = find_person_initial_hits(anonymized, persons, protected, occupied_spans)
        linked_hits.extend(init_linked)
        ambiguous_hits.extend(init_ambig)

    if not linked_hits and not ambiguous_hits:
        return anonymized, vault, (), merged

    new_vault = dict(vault)
    masked_records: list[tuple[int, str]] = []

    # Allocate new placeholders for ambiguous hits without mutating existing person entries.
    ambig_tokens: list[tuple[int, int, str, str]] = []
    if ambiguous_hits:
        used = Counter()
        for m in PLACEHOLDER_RE.finditer(anonymized + " " + " ".join(new_vault)):
            used[m.group(1)] = max(used[m.group(1)], int(m.group(2)))
        by_val: dict[str, str] = {}
        for start, end, kind, raw in ambiguous_hits:
            key = compact(raw)
            tok = by_val.get(key)
            if tok is None:
                used[kind] += 1
                if used[kind] > 999:
                    return None
                tok = f"[{kind}_{used[kind]}]"
                new_vault[tok] = {"canonical": raw, "type": kind}
                by_val[key] = tok
            ambig_tokens.append((start, end, tok, raw))

    all_edits = linked_hits + ambig_tokens
    for start, end, tok, raw in sorted(all_edits, key=lambda item: item[0], reverse=True):
        anonymized = anonymized[:start] + tok + anonymized[end:]
        if tok in persons:
            new_vault[tok] = _append_alias(new_vault[tok], raw)
        masked_records.append((start, f"PERSON:{raw}"))

    masked_records.sort(key=lambda item: item[0])
    return anonymized, new_vault, tuple(label for _, label in masked_records), True


def _visible_name_words(source: str, anonymized: str, vault: dict[str, Any]) -> list[tuple[int, int, str, str]]:
    """Return ``(start, end, type, word)`` for the occurrences to mask of each vault person or company
    name word that the masked text shows more often than the source's non-PII text does."""
    kinds: dict[str, str] = {}
    for kind in ("COMPANY", "PERSON"):
        for value in _vault_values(vault, (kind,)):
            # Only capitalized words name someone: an alias like "su administrador" keeps its role words.
            capitalized = " ".join(word for word in _NAME_SPAN.findall(value) if word[0].isupper())
            kinds.update(dict.fromkeys(name_words(capitalized, kind), kind))
    if not kinds:
        return []
    protected = _non_person_context_spans(anonymized)
    spans = [(s, e, w) for s, e, w in _name_spans(anonymized) if (s, e) not in protected]
    shown = Counter(word for _, _, word in spans if word in kinds)
    non_pii = _non_pii_source(source, vault)
    non_pii_protected = _non_person_context_spans(non_pii)
    allowed_spans = [(s, e, w) for s, e, w in _name_spans(non_pii) if (s, e) not in non_pii_protected]
    allowed = Counter(word for _, _, word in allowed_spans if word in kinds)
    hits = []
    for word, count in shown.items():
        if count > allowed[word]:
            occurrences = [(start, end) for start, end, folded in spans if folded == word]
            # A surname that is also a common word ("Blanco", "en blanco"): mask the capitalized uses when they cover the excess.
            capitalized = [(start, end) for start, end in occurrences if anonymized[start].isupper()]
            chosen = capitalized if len(capitalized) >= count - allowed[word] else occurrences
            hits += [(start, end, kinds[word], anonymized[start:end]) for start, end in chosen]
    return sorted(hits)


def content_retention(source: str, anonymized: str, vault: dict[str, Any]) -> tuple[float, int]:
    """Return the share of the source's non-PII words kept in ``anonymized`` and how many there were.

    Non-PII words are the source's words outside every vault value; the masked text's
    words exclude its placeholders. Counts are multisets, so a dropped paragraph shows
    even when its words occur elsewhere.
    """
    source_words = Counter(_WORD.findall(_non_pii_source(source, vault).casefold()))
    kept_words = Counter(_WORD.findall(_without_escapes(PLACEHOLDER_RE.sub(" ", anonymized)).casefold()))
    total = sum(source_words.values())
    kept = sum(min(count, kept_words[word]) for word, count in source_words.items())
    return (kept / total if total else 1.0), total


def guard_outbound(
    source: str,
    output: str,
    *,
    enable_name_variants: bool = True,
    enable_anti_merge: bool = True,
    enable_gliner_guard: bool = False,
    gliner_threshold: float = DEFAULT_GLINER_THRESHOLD,
    gliner_model: str = DEFAULT_GLINER_MODEL,
    gliner_predictor: GlinerPredictor | None = None,
) -> OutboundDecision:
    """Mask identifiers and vault name words left in clear in a prepared proxy output, or block it.

    Links unmasked first-name-only and nickname/diminutive mentions to existing vault persons
    (creating a new placeholder only when several vault persons fit ambiguously). A remaining
    name word is left in clear when the masked text shows it more often than the source's
    non-PII text; every occurrence is masked. Blocks an output with no parseable masked text
    and vault, one whose identifiers cannot all be masked, and one keeping under
    ``MIN_CONTENT_RETENTION`` of the source's non-PII words.

    Configurable passes:
    - ``enable_name_variants`` (default ``True``): cross-lingual ES/CAT/VAL/EU/GL given-name
      variants, Spanish given-name abbreviations (``Mª Carmen``), and vault person initials.
    - ``enable_anti_merge`` (default ``True``): splits any ``[PERSON_N]`` placeholder whose
      source occurrences clearly name different people into separate placeholders with their
      own vault entries.
    - ``enable_gliner_guard`` (default ``False``): runs GLiNER over the outgoing masked text
      and masks any confident ``person`` span that slipped through.
    """
    parsed = parse_proxy_output(output)
    if not (parsed.valid_xml and parsed.valid_json):
        return OutboundDecision(output, True, ("unparseable_output",), content_retention=0.0)
    anonymized, vault, masked, changed = parsed.anonymized, parsed.vault, (), False

    if enable_anti_merge:
        anonymized, vault, split_records, split_changed = split_merged_persons(source, anonymized, vault)
        if split_changed:
            masked = masked + split_records
            changed = True

    id_hits = _cleartext_identifiers(anonymized)
    if id_hits:
        result = _mask(anonymized, vault, id_hits)
        if result is None or _cleartext_identifiers(result[0]):
            return OutboundDecision(output, True, ("identifier_cannot_be_masked",), masked)
        anonymized, vault, masked, changed = result[0], result[1], masked + result[2], True

    linked = _link_person_mentions(anonymized, vault, enable_name_variants=enable_name_variants)
    if linked is None:
        return OutboundDecision(output, True, ("identifier_cannot_be_masked",), masked)
    anonymized, vault, link_masked, link_changed = linked
    if link_masked or link_changed:
        masked = masked + link_masked
        changed = True

    name_hits = _visible_name_words(source, anonymized, vault)
    if name_hits:
        result = _mask(anonymized, vault, name_hits)
        if result is None or _visible_name_words(source, result[0], result[1]):
            return OutboundDecision(output, True, ("identifier_cannot_be_masked",), masked)
        anonymized, vault, masked, changed = result[0], result[1], masked + result[2], True

    if enable_gliner_guard:
        protected = _non_person_context_spans(anonymized)
        gliner_hits = find_gliner_person_hits(
            anonymized,
            protected_spans=protected,
            threshold=gliner_threshold,
            model_name=gliner_model,
            predictor=gliner_predictor,
        )
        if gliner_hits:
            result = _mask(anonymized, vault, gliner_hits)
            if result is None:
                return OutboundDecision(output, True, ("identifier_cannot_be_masked",), masked)
            anonymized, vault, masked, changed = result[0], result[1], masked + result[2], True

    retention, words = content_retention(source, anonymized, vault)
    if words >= MIN_CONTENT_WORDS and retention < MIN_CONTENT_RETENTION:
        return OutboundDecision(output, True, ("content_lost",), masked, retention)
    return OutboundDecision(format_proxy_output(anonymized, vault) if changed else output, False, (), masked, retention)
