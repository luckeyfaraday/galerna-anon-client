"""Check-digit validators and structured-ID scanners for Spanish and international PII.

Ported and extended from the Galerna Spanish PII validator suite for the Halo
Local Round-Trip Privacy Proxy entry. Every validator accepts formatted input
(spaces, dots, dashes, slashes) and verifies both structure and check digits.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .prompts import ENTITY_TYPES

_SEPARATORS = re.compile(r"[\s.\-/]")

DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"
NIE_PREFIX = {"X": "0", "Y": "1", "Z": "2"}

CIF_LETTERS = "ABCDEFGHJNPQRSUVW"
CIF_CONTROL_LETTER_ONLY = set("NPQRSW")
CIF_CONTROL_DIGIT_ONLY = set("ABEH")
CIF_CONTROL_LETTERS = "JABCDEFGHI"

# ISO 13616 IBAN lengths per country (SWIFT IBAN registry).
IBAN_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16, "BG": 22,
    "BH": 22, "BI": 27, "BR": 29, "BY": 28, "CH": 21, "CR": 22, "CY": 28, "CZ": 24,
    "DE": 22, "DJ": 27, "DK": 18, "DO": 28, "EE": 20, "EG": 29, "ES": 24, "FI": 18,
    "FK": 18, "FO": 18, "FR": 27, "GB": 22, "GE": 22, "GI": 23, "GL": 18, "GR": 27,
    "GT": 28, "HN": 28, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IQ": 23, "IS": 26,
    "IT": 27, "JO": 30, "KW": 30, "KZ": 20, "LB": 28, "LC": 32, "LI": 21, "LT": 20,
    "LU": 20, "LV": 21, "LY": 25, "MC": 27, "MD": 24, "ME": 22, "MK": 19, "MN": 20,
    "MR": 27, "MT": 31, "MU": 30, "NI": 28, "NL": 18, "NO": 15, "OM": 23, "PK": 24,
    "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "RU": 33, "SA": 24,
    "SC": 31, "SD": 18, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "SO": 23, "ST": 25,
    "SV": 28, "TL": 23, "TN": 24, "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20,
    "YE": 30,
}

ISO_COUNTRIES: frozenset[str] = frozenset(
    """AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL
    BM BN BO BQ BR BS BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW
    CX CY CZ DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK FM FO FR GA GB GD GE GF
    GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK HM HN HR HT HU ID IE IL IM IN IO IQ
    IR IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR LS LT LU
    LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ NA NC
    NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE
    RO RS RU RW SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD
    TF TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA UG UM US UY UZ VA VC VE VG VI VN VU
    WF WS XK YE YT ZA ZM ZW""".split()
)


def compact(value: str) -> str:
    """Upper-case and drop spaces, dots, dashes and slashes."""
    return _SEPARATORS.sub("", value).upper()


def _ocr_digits(s: str) -> str:
    """Normalize common OCR digit confusions (l/I->1, O->0, S->5) inside numeric segments."""
    return s.translate(str.maketrans({"l": "1", "I": "1", "i": "1", "O": "0", "o": "0"}))


# --- NIF (DNI) / NIE ------------------------------------------------------

def dni_letter(number: int) -> str:
    return DNI_LETTERS[number % 23]


def is_valid_dni(value: str) -> bool:
    """DNI-style NIF: 8 digits + control letter (mod 23), or K/L/M + 7 digits + letter."""
    v = compact(value)
    m = re.fullmatch(r"(\d{7,8})([A-Z])", v)
    if m:
        return dni_letter(int(m.group(1))) == m.group(2)
    m = re.fullmatch(r"([KLM])(\d{7})([A-Z])", v)
    if m:
        return dni_letter(int(m.group(2))) == m.group(3)
    return False


def is_valid_nie(value: str) -> bool:
    """NIE: X/Y/Z + 7 digits + control letter (prefix mapped to 0/1/2, mod 23)."""
    v = compact(value)
    m = re.fullmatch(r"([XYZ])(\d{7})([A-Z])", v)
    if not m:
        return False
    return dni_letter(int(NIE_PREFIX[m.group(1)] + m.group(2))) == m.group(3)


def make_dni(number: int) -> str:
    return f"{number:08d}{dni_letter(number)}"


def make_nie(prefix: str, number: int) -> str:
    return f"{prefix}{number:07d}{dni_letter(int(NIE_PREFIX[prefix] + f'{number:07d}'))}"


# --- CIF ------------------------------------------------------------------

def cif_control_digit(digits7: str) -> int:
    total = 0
    for i, ch in enumerate(digits7):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            total += d // 10 + d % 10
        else:
            total += d
    return (10 - total % 10) % 10


def is_valid_cif(value: str) -> bool:
    """CIF: entity letter + 7 digits + control digit/letter (also accepts ES + CIF)."""
    v = compact(value)
    if v.startswith("ES") and len(v) == 11:
        v = v[2:]
    m = re.fullmatch(r"([A-Z])(\d{7})([0-9A-J])", v)
    if not m or m.group(1) not in CIF_LETTERS:
        return False
    kind, digits, control = m.groups()
    expected_digit = cif_control_digit(digits)
    expected_letter = CIF_CONTROL_LETTERS[expected_digit]
    letter_only = kind in CIF_CONTROL_LETTER_ONLY or digits.startswith("00")
    if letter_only:
        return control == expected_letter
    if kind in CIF_CONTROL_DIGIT_ONLY:
        return control == str(expected_digit)
    return control in (str(expected_digit), expected_letter)


def make_cif(kind: str, digits7: str) -> str:
    d = cif_control_digit(digits7)
    if kind in CIF_CONTROL_LETTER_ONLY or digits7.startswith("00"):
        return f"{kind}{digits7}{CIF_CONTROL_LETTERS[d]}"
    return f"{kind}{digits7}{d}"


def is_valid_nif(value: str) -> bool:
    """Any Spanish tax id: DNI-style NIF, NIE, or CIF."""
    return is_valid_dni(value) or is_valid_nie(value) or is_valid_cif(value)


# --- Seguridad Social (NSS) -----------------------------------------------

def nss_control(province: int, number: int) -> int:
    base = province * 10_000_000 + number if number < 10_000_000 else int(f"{province:02d}{number:08d}")
    return base % 97


def is_valid_nss(value: str) -> bool:
    """Spanish Social Security number: 2-digit province (01-53) + 8 digits + 2 mod-97 digits."""
    v = compact(value)
    if not re.fullmatch(r"\d{12}", v):
        return False
    province, number, control = int(v[:2]), int(v[2:10]), int(v[10:])
    if not 1 <= province <= 53:
        return False
    return nss_control(province, number) == control


def make_nss(province: int, number: int) -> str:
    return f"{province:02d}{number:08d}{nss_control(province, number):02d}"


# --- IBAN / CCC / BIC -----------------------------------------------------

def _iban_mod97(iban: str) -> int:
    rearranged = iban[4:] + iban[:4]
    digits = "".join(str(int(c, 36)) for c in rearranged)
    return int(digits) % 97


def is_valid_iban(value: str) -> bool:
    """ISO 13616: known country, exact country length, mod 97 == 1."""
    v = compact(value)
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", v):
        return False
    length = IBAN_LENGTHS.get(v[:2])
    if length is None or len(v) != length:
        return False
    return _iban_mod97(v) == 1


def make_iban(country: str, bban: str) -> str:
    check = 98 - _iban_mod97(f"{country}00{bban}")
    return f"{country}{check:02d}{bban}"


def spanish_ccc_check(bank: str, branch: str, account: str) -> str:
    """Compute the two internal control digits of a 20-digit Spanish CCC."""
    weights = [1, 2, 4, 8, 5, 10, 9, 7, 3, 6]

    def dc(digits: str) -> str:
        r = 11 - sum(int(d) * w for d, w in zip(digits.zfill(10), weights)) % 11
        return "0" if r == 11 else "1" if r == 10 else str(r)

    return dc("00" + bank + branch) + dc(account)


def is_valid_ccc(value: str) -> bool:
    """Validate a 20-digit Spanish Código Cuenta Cliente (CCC)."""
    v = compact(value)
    if not re.fullmatch(r"\d{20}", v):
        return False
    return spanish_ccc_check(v[:4], v[4:8], v[10:]) == v[8:10]


def is_valid_bic(value: str) -> bool:
    """BIC/SWIFT (ISO 9362): 4-letter institution, ISO country, 2-char location, optional 3-char branch."""
    v = value.strip().upper()
    m = re.fullmatch(r"[A-Z]{4}([A-Z]{2})[A-Z0-9]{2}(?:[A-Z0-9]{3})?", v)
    return bool(m) and m.group(1) in ISO_COUNTRIES


def format_grouped(value: str, size: int = 4) -> str:
    return " ".join(value[i:i + size] for i in range(0, len(value), size))


# --- International structured IDs (SSN, Credit Cards) ---------------------

def is_valid_us_ssn(value: str) -> bool:
    """Validate a US SSN (AAA-GG-SSSS or AAA GG SSSS) excluding SSA-disallowed ranges."""
    v = value.strip()
    m = re.fullmatch(r"(\d{3})[-\s](\d{2})[-\s](\d{4})", v)
    if not m:
        return False
    area, group, serial = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if area in (0, 666) or area >= 900:
        return False
    if group == 0 or serial == 0:
        return False
    return True


def is_valid_luhn(value: str) -> bool:
    """Luhn check for payment card numbers (13-19 digits, common major card IIN prefixes)."""
    v = re.sub(r"[\s\-]", "", value)
    if not re.fullmatch(r"\d{13,19}", v):
        return False
    # Guard against random 13-digit EAN/SKU barcodes: require standard payment card prefix.
    if not (
        v.startswith("4")  # Visa
        or (len(v) == 16 and (51 <= int(v[:2]) <= 55 or 2221 <= int(v[:4]) <= 2720))  # Mastercard
        or (len(v) == 15 and v[:2] in ("34", "37"))  # Amex
        or (len(v) == 16 and v.startswith(("6011", "65")))  # Discover
    ):
        return False
    total = 0
    parity = len(v) % 2
    for i, ch in enumerate(v):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# --- Structured-ID Scanner (for zero-leak hard gate) ----------------------

@dataclass(frozen=True)
class StructuredIDHit:
    id_type: str
    value: str
    start: int
    end: int


# IBAN prefix: allows OCR l/I/O confusions in the two check-digit slots (e.g. ES9l ...).
_IBAN_PREFIX_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{2})([\dIlOo]{2})(?=[ \t.\-A-Z0-9])")

# DNI: supports 12345678Z, 12.345.678-Z, 12 345 678 Z, 1234 5678 Z, 12345678 - Z
_DNI_CANDIDATE_RE = re.compile(
    r"(?<![A-Z0-9])((?:\d{2}[ .\-]?\d{3}[ .\-]?\d{3}|\d{4}[ .\-]\d{4})\s*[\-]?\s*[A-Z])(?![A-Z0-9])",
    re.IGNORECASE,
)
# K/L/M special NIFs: K1234567X, K-1234567-X, K 123 4567 X
_KLM_NIF_CANDIDATE_RE = re.compile(
    r"(?<![A-Z0-9])([KLM][ .\-]?\d{3}[ .\-]?\d{4}\s*[\-]?\s*[A-Z])(?![A-Z0-9])",
    re.IGNORECASE,
)
# NIE: X1234567L, X-1234567-L, X 123 4567 L, X 1234567 L
_NIE_CANDIDATE_RE = re.compile(
    r"(?<![A-Z0-9])([XYZ][ .\-]?\d{3}[ .\-]?\d{4}\s*[\-]?\s*[A-Z])(?![A-Z0-9])",
    re.IGNORECASE,
)
# CIF: B2812345X, ES-B2812345X, B-28.123.456
_CIF_CANDIDATE_RE = re.compile(
    r"(?<![A-Z0-9])((?:ES[ \-]?)?[ABCDEFGHJNPQRSUVW][ .\-]?\d{2}[ .\-]?\d{3}[ .\-]?\d{2}\s*[\-]?\s*[0-9A-J])(?![A-Z0-9])",
    re.IGNORECASE,
)
_NSS_CANDIDATE_RE = re.compile(
    r"(?<!\d)(\d{2}[ /\-]?\d{8}[ /\-]?\d{2})(?!\d)"
)
_CCC_CANDIDATE_RE = re.compile(
    r"(?<!\d)(\d{4}[ .\-/]?\d{4}[ .\-/]?\d{2}[ .\-/]?\d{10})(?!\d)"
)
# US SSN: 123-45-6789 or 123 45 6789
_SSN_CANDIDATE_RE = re.compile(
    r"(?<!\d)(\d{3}[\- ]\d{2}[\- ]\d{4})(?!\d)"
)
# Payment cards: Visa/Mastercard/Discover (4-4-4-4 or contiguous 16) + Amex (4-6-5 or 4-4-4-3 or contiguous 15)
_CARD_CANDIDATE_RE = re.compile(
    r"(?<!\d)("
    r"(?:4\d{3}|5[1-5]\d{2}|2[2-7]\d{2}|6011|65\d{2})(?:[ \-]?\d{4}){3}"
    r"|3[47]\d{2}[ \-]?\d{6}[ \-]?\d{5}"
    r"|3[47]\d{2}(?:[ \-]?\d{4}){2}[ \-]?\d{3}"
    r")(?!\d)"
)

# Contact-channel patterns (shared across eval baselines and generator anti-leak checks)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\d)("
    r"(?:\(\+34\)|\+34)?[\s.\-]?(?:[6789]\d{2}[\s.\-]?\d{3}[\s.\-]?\d{3}|[6789]\d{2}[\s.\-]?\d{2}[\s.\-]?\d{2}[\s.\-]?\d{2}|[89]\d[\s.\-]?\d{3}[\s.\-]?\d{2}[\s.\-]?\d{2})"
    r"|(?:\+44[\s.\-]?\d{2,4}[\s.\-]?\d{3,4}[\s.\-]?\d{3,4})"
    r"|(?:\+1[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}"
    r")(?!\d)"
)

# Only mask strictly valid placeholders ([KNOWN_TYPE_1..999]) so smuggled tokens like [NIE_6573144] are NOT masked!
_STRICT_PLACEHOLDER_MASK_RE = re.compile(
    r"\[(?:" + "|".join(sorted(ENTITY_TYPES, key=len, reverse=True)) + r")_[1-9]\d{0,2}\]"
)


def _is_valid_iban_ocr_tolerant(raw: str) -> bool:
    """Check IBAN validity directly or after fixing OCR l/I/O digit confusions."""
    if is_valid_iban(raw):
        return True
    # Preserve case before OCR normalization so lowercase 'l' -> '1' is not lost to .upper().
    stripped = _SEPARATORS.sub("", raw)
    if len(stripped) < 15:
        return False
    cc = stripped[:2].upper()
    expected_len = IBAN_LENGTHS.get(cc)
    if expected_len is None or len(stripped) != expected_len:
        return False
    fixed_head = cc + _ocr_digits(stripped[2:4])
    fixed_bban = (
        _ocr_digits(stripped[4:])
        if cc in ("ES", "DE", "BE", "PT", "AT", "CH", "PL", "SE", "DK", "FI", "NO")
        else stripped[4:].upper()
    )
    candidate = fixed_head + fixed_bban
    return is_valid_iban(candidate)


def scan_structured_ids(text: str) -> list[StructuredIDHit]:
    """Scan text for any check-digit-valid structured IDs (ignoring valid placeholders).

    Returns non-overlapping hits sorted by start offset.
    """
    # Mask strictly valid placeholders with spaces of equal length so offsets stay exact.
    masked = _STRICT_PLACEHOLDER_MASK_RE.sub(lambda m: " " * len(m.group(0)), text)
    hits: list[StructuredIDHit] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    def _add(id_type: str, start: int, end: int, val: str) -> None:
        if not _overlaps(start, end):
            hits.append(StructuredIDHit(id_type=id_type, value=val, start=start, end=end))
            occupied.append((start, end))

    # Order from longest/most specific to shortest so IBAN suppresses embedded CCC/NSS matches.
    for m in _IBAN_PREFIX_RE.finditer(masked):
        cc = m.group(1).upper()
        expected_len = IBAN_LENGTHS.get(cc)
        if expected_len is None:
            continue
        tail_re = re.compile(
            rf"(?:[ \t.\-]{{0,2}}[A-Z0-9]){{{expected_len - 4}}}(?![A-Z0-9])",
            re.IGNORECASE,
        )
        tail_m = tail_re.match(masked, m.end())
        if tail_m:
            raw = masked[m.start() : tail_m.end()].strip()
            if _is_valid_iban_ocr_tolerant(raw):
                _add("IBAN", m.start(), tail_m.end(), raw)

    for m in _CCC_CANDIDATE_RE.finditer(masked):
        raw = m.group(1).strip()
        if is_valid_ccc(raw):
            _add("BANKACCOUNT", m.start(1), m.end(1), raw)

    for m in _CARD_CANDIDATE_RE.finditer(masked):
        raw = m.group(1).strip()
        digits_only = re.sub(r"[\s\-]", "", raw)
        if len(digits_only) in (15, 16) and is_valid_luhn(raw):
            _add("CARD", m.start(1), m.end(1), raw)

    for m in _NSS_CANDIDATE_RE.finditer(masked):
        raw = m.group(1).strip()
        if is_valid_nss(raw):
            _add("NSS", m.start(1), m.end(1), raw)

    for m in _NIE_CANDIDATE_RE.finditer(masked):
        raw = m.group(1).strip()
        if is_valid_nie(raw):
            _add("NIE", m.start(1), m.end(1), raw)

    for m in _KLM_NIF_CANDIDATE_RE.finditer(masked):
        raw = m.group(1).strip()
        if is_valid_dni(raw):
            _add("NIF", m.start(1), m.end(1), raw)

    for m in _DNI_CANDIDATE_RE.finditer(masked):
        raw = m.group(1).strip()
        if is_valid_dni(raw):
            _add("NIF", m.start(1), m.end(1), raw)

    for m in _CIF_CANDIDATE_RE.finditer(masked):
        raw = m.group(1).strip()
        if is_valid_cif(raw):
            _add("CIF", m.start(1), m.end(1), raw)

    for m in _SSN_CANDIDATE_RE.finditer(masked):
        raw = m.group(1).strip()
        if is_valid_us_ssn(raw):
            _add("SSN", m.start(1), m.end(1), raw)

    hits.sort(key=lambda h: h.start)
    return hits
