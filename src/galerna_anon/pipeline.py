"""Masking pipeline: block cache, Tier 0 (vault), Tier 1 (structured IDs), GLiNER fast tier,
Tier 2 (OpenAI-compatible 8B model + prepare_proxy_output + guard_outbound), fail-closed."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal

import httpx

from .config import DaemonConfig
from .proxy_bridge import (
    COMMON_LOWERCASE_AMBIGUOUS,
    EMAIL_RE,
    PERSON_STOPWORDS,
    PHONE_RE,
    PLACEHOLDER_RE,
    ParsedProxyOutput,
    _non_person_context_spans,
    build_messages,
    canonical_proxy_type,
    expand_given_abbreviations,
    find_abbreviated_person_hits,
    find_gliner_person_hits,
    find_person_initial_hits,
    fold,
    format_proxy_output,
    guard_outbound,
    load_gliner_model,
    name_words,
    parse_proxy_output,
    prepare_proxy_output,
    scan_structured_ids,
)
from .vault import ProjectVault, _is_full_person_name

logger = logging.getLogger(__name__)

BlockKind = Literal["prompt", "document", "system", "tool_result", "tool_input", "tool_description"]

# Honorific prefix for bare-surname Tier 0 matching
_HONORIFIC_PREFIX_RE = (
    r"(?:(?:el|la)\s+)?(?:Sr\.?\s+D\.?|Sra\.?\s+D[nñ]a\.?|Sr\.?|Sra\.?|Srta\.?|"
    r"D\.?|D[nñ]a\.?|D\.ª|Don|Do[nñ]a|Dr\.?|Dra\.?|Prof\.?ª?|Mr\.?|Mrs\.?|Ms\.?|Mx\.?)\s+"
)

# Public tech / tool / institution names that GLiNER should never redact in agent prompts/system text
_GLINER_ALLOWLIST = frozenset({
    "anthropic", "claude", "claude code", "claude agent sdk", "openai", "codex", "chatgpt", "gpt",
    "google", "gemini", "github", "gitlab", "linux", "ubuntu", "macos", "windows",
    "python", "javascript", "typescript", "rust", "docker", "kubernetes",
    "bash", "git", "http", "https", "json", "yaml", "toml", "sql", "html", "css",
    "mcp", "galerna", "galerna anon", "galerna-anon",
    "aeat", "tgss", "sepe", "fogasa", "hmrc", "irs", "boe", "rgpd", "gdpr",
    "agencia tributaria", "seguridad social", "hacienda", "ministerio",
    "ayuntamiento", "juzgado", "tribunal", "audiencia", "fiscalia",
    "bbva", "santander", "caixabank", "sabadell", "bankinter",
})

# Common prose words that are also Spanish/English given names or surnames.
# Skipped as standalone tokens unless capitalized next to another name token / [PERSON_*] placeholder.
_COMMON_WORD_NAME_TOKENS = frozenset({
    "rey", "leon", "mayo", "abril", "julio", "marzo", "agosto",
    "blanco", "negro", "rojo", "rosa", "sol", "luz", "paz", "cruz",
    "campo", "campos", "torre", "torres", "puente", "fuentes", "rios",
    "pilar", "dolores", "mercedes", "rosario", "guerra", "cortes", "delgado",
    "marco", "marcos", "franco", "casa", "casas", "villa", "castillo", "corona",
    "vale", "leo", "curro", "vega", "vera",
    "king", "may", "march", "brown", "green", "white", "black", "stone", "wood",
    "park", "hill", "cook", "baker", "grant", "grace", "hope", "joy", "mark",
    "bill", "will", "dean", "ray", "art", "max",
})

_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+")

# Words that name a sector or legal form: part of a company slug ("talleres-mirasierra-sl") but
# never enough on their own to identify the company.
_GENERIC_COMPANY_WORDS = frozenset({
    "taller", "talleres", "construcciones", "construccion", "constructora", "promociones",
    "inmobiliaria", "inversiones", "industrias", "industrial", "comercial", "distribuciones",
    "distribuidora", "transportes", "logistica", "asesores", "asesoria", "abogados", "consultores",
    "gestion", "gestoria", "hermanos", "global", "iberica", "internacional", "espana", "europa",
    "digital", "tecnologia", "tecnologias", "sistemas", "ingenieria", "obras", "reformas",
    "limpiezas", "seguridad", "hosteleria", "restaurante", "hotel", "clinica", "farmacia",
    "academia", "centro", "estudio", "agencia", "proyectos", "desarrollos", "energia",
    "renovables", "alimentacion", "textil", "motor", "automocion", "mecanica", "electricidad",
    "fontaneria", "carpinteria", "metal", "metalicas", "ediciones", "editorial", "partners",
    "capital", "holding", "holdings", "trading", "import", "export", "systems", "solutions",
    "services", "technologies", "international", "consulting", "management", "limited",
})
# Separators allowed between the words of one name inside a run ("talleres-mirasierra", "Marta Ibáñez").
_RUN_JOINER_RE = re.compile(r"[ \t\-_.]{0,3}")
# Punctuation that may wrap a word in prose without making it part of a path or identifier.
_PROSE_EDGE_PUNCT = "([{\"'«¿¡`*)]}»!?.,;:"
_IDENTIFIER_CHARS = frozenset("-_./\\@")
# A further capitalized surname right after a known full name ("Marta Ibáñez" + " Robledo").
_NAME_CONTINUATION_RE = re.compile(r"[ \t]([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,})(?![^\W\d_])")
_NOT_A_SURNAME = frozenset({"dni", "nie", "nif", "cif", "iban", "tel", "tfno", "email", "correo", "telefono"})
# Legal-form pieces ("S.L.", "SLU"): their dots and spaces do not make a company name an identifier.
_LEGAL_FORM_WORDS = frozenset({
    "s", "l", "a", "u", "p", "c", "b", "sl", "sa", "slu", "sau", "slp", "sll", "cb", "sc",
    "coop", "ltd", "llc", "inc", "corp", "gmbh", "plc",
})
_ORG_GLINER_LABELS = ["organization"]
_ORG_WINDOW_CHARS = 800
_ORG_WINDOW_OVERLAP = 120
_MAX_CHUNK_CHARS = 9000
_PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*")
_LINE_BREAK = re.compile(r"\r?\n")
DEFAULT_MODEL_NUM_CTX = 8192

# Structural JSON Schema / tool protocol keys whose string values are keywords/identifiers, not prose.
_SCHEMA_STRUCTURAL_KEYS = frozenset({
    "type", "$schema", "$ref", "$id", "format", "required", "additionalProperties",
    "name", "strict", "pattern", "const", "enum", "propertyNames", "discriminator",
})


class MaskingError(RuntimeError):
    """Raised whenever masking cannot safely complete (fail-closed)."""


@dataclass
class MaskResult:
    masked_text: str
    tier_used: str
    from_cache: bool = False
    guard_masked_count: int = 0


def _placeholder_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in PLACEHOLDER_RE.finditer(text)]


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(not (end <= s or start >= e) for s, e in spans)


def _is_embedded(text: str, start: int, end: int) -> bool:
    """True if ``text[start:end]`` sits inside a larger non-whitespace token: a path, slug, URL,
    file name or identifier rather than a word in prose."""
    left = start
    while left > 0 and not text[left - 1].isspace():
        left -= 1
    right = end
    while right < len(text) and not text[right].isspace():
        right += 1
    return bool(text[left:start].strip(_PROSE_EDGE_PUNCT) or text[end:right].strip(_PROSE_EDGE_PUNCT))


def _apply_replacements(text: str, replacements: list[tuple[int, int, str]]) -> str:
    """Apply non-overlapping ``(start, end, replacement)`` edits from right to left."""
    if not replacements:
        return text
    ordered = sorted(replacements, key=lambda x: (x[0], -(x[1] - x[0])))
    filtered: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, rep in ordered:
        if start < last_end or end <= start:
            continue
        filtered.append((start, end, rep))
        last_end = end
    out = text
    for start, end, rep in reversed(filtered):
        out = out[:start] + rep + out[end:]
    return out


def _looks_like_code(text: str) -> bool:
    """Heuristic: detect source code / stack traces / JSON / shell output."""
    if not text:
        return False
    lines = text.splitlines()
    if not lines:
        return False
    code_markers = (
        "def ", "class ", "import ", "from ", "return ", "function ", "const ", "let ",
        "```", "Traceback (most recent call last):", "File \"", "diff --git", "@@ ",
    )
    hits = sum(1 for ln in lines[:40] if any(m in ln for m in code_markers))
    stripped = text.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        return True
    return hits >= 3


def _chunk_text(text: str, max_chars: int = _MAX_CHUNK_CHARS) -> list[str]:
    """Split long text on paragraph boundaries into chunks <= max_chars."""
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    parts = re.split(r"(\n\n+)", text)
    cur = ""
    for part in parts:
        if len(cur) + len(part) <= max_chars:
            cur += part
        else:
            if cur:
                chunks.append(cur)
                cur = ""
            if len(part) <= max_chars:
                cur = part
            else:
                # Hard-split oversized paragraph on newlines or spaces
                pos = 0
                while pos < len(part):
                    end = min(len(part), pos + max_chars)
                    if end < len(part):
                        cut = part.rfind("\n", pos + max_chars // 2, end)
                        if cut == -1:
                            cut = part.rfind(" ", pos + max_chars // 2, end)
                        if cut > pos:
                            end = cut + 1
                    chunks.append(part[pos:end])
                    pos = end
    if cur:
        chunks.append(cur)
    return chunks


class MaskingPipeline:
    """Executes the tiered masking pipeline and fails closed on any error."""

    def __init__(
        self,
        config: DaemonConfig,
        *,
        gliner_predictor: Callable[[str, list[str], float], list[dict[str, Any]]] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._gliner_predictor = gliner_predictor
        self._variant_index_cache: tuple[tuple[str, int, int], Any] | None = None
        self._gliner_loaded = gliner_predictor is not None
        self._http_client = http_client

    def _get_gliner_predictor(self) -> Callable[[str, list[str], float], list[dict[str, Any]]]:
        if self._gliner_predictor is not None:
            return self._gliner_predictor
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        model = load_gliner_model(self.config.gliner_model)

        def _predict(chunk: str, labels: list[str], thr: float) -> list[dict[str, Any]]:
            return model.predict_entities(chunk, labels, threshold=thr)

        self._gliner_predictor = _predict
        self._gliner_loaded = True
        return self._gliner_predictor

    def _tier0_known_values(self, text: str, vault: ProjectVault) -> str:
        """Replace known vault canonicals and aliases (longest first, word boundaries)."""
        entities = vault.entities
        if not entities:
            return text

        # Build (surface, token, require_honorific) list, longest surface first
        candidates: list[tuple[str, str, bool]] = []
        canonical_of = {tok: str(entry.get("canonical", "")) for tok, entry in entities.items()}
        for tok, entry in entities.items():
            if "variant_of" in entry:
                continue  # exact-text variants are swept by _mask_vault_variants
            ptype = canonical_proxy_type(str(entry.get("type", "")))
            canon = str(entry.get("canonical", "")).strip()
            aliases = [a for a in (entry.get("aliases") or []) if isinstance(a, str) and a.strip()]
            surfaces = [canon] + [a for a in aliases if a != canon]
            for s in surfaces:
                if len(s) < 3:
                    continue
                # Bare single-word person surnames only match inside a titled span
                req_hon = ptype == "PERSON" and not _is_full_person_name(s)
                candidates.append((s, tok, req_hon))

        # Also add unique surname words of vault PERSONs for honorific+surname matching (e.g. "Sr. Mendoza")
        surname_to_toks: dict[str, set[str]] = {}
        for tok, entry in entities.items():
            if canonical_proxy_type(str(entry.get("type", ""))) != "PERSON":
                continue
            canon = str(entry.get("canonical", "")).strip()
            words = name_words(expand_given_abbreviations(canon), "PERSON")
            for w in words[1:]:
                if len(w) >= 3:
                    surname_to_toks.setdefault(w, set()).add(tok)
        existing_surfaces = {(s.lower(), tok) for s, tok, _ in candidates}
        for w, toks in surname_to_toks.items():
            if len(toks) == 1:
                tok = next(iter(toks))
                if (w, tok) not in existing_surfaces:
                    candidates.append((w, tok, True))

        candidates.sort(key=lambda x: len(x[0]), reverse=True)
        out = text
        for surface, tok, req_hon in candidates:
            ph_spans = _placeholder_spans(out)
            escaped = re.escape(surface)
            if req_hon:
                pat = re.compile(rf"(?<!\w)({_HONORIFIC_PREFIX_RE})({escaped})(?!\w)", re.IGNORECASE)
                edits: list[tuple[int, int, str]] = []
                for m in pat.finditer(out):
                    s, e = m.start(2), m.end(2)
                    if not _overlaps(s, e, ph_spans):
                        edits.append((s, e, tok))
                out = _apply_replacements(out, edits)
            else:
                flags = re.IGNORECASE if surface.isalpha() else 0
                pat = re.compile(rf"(?<!\w){escaped}(?!\w)", flags)
                edits = []
                for m in pat.finditer(out):
                    s, e = m.span()
                    if not _overlaps(s, e, ph_spans):
                        rep_tok = tok
                        cont = _NAME_CONTINUATION_RE.match(out, e) if tok.startswith("[PERSON_") else None
                        if cont and self._is_surname_continuation(cont.group(1), out, cont.end()):
                            # Known "Marta Ibáñez" followed by an unknown second surname: mask the full name
                            longer = out[s:cont.end()]
                            if vault.register_entity("PERSON", longer, [longer]) == tok:
                                e = cont.end()
                        # Inside a path, a form other than the canonical must restore to itself
                        if out[s:e] != canonical_of.get(tok) and _is_embedded(out, s, e):
                            rep_tok = vault.register_variant(out[s:e], tok)
                        edits.append((s, e, rep_tok))
                out = _apply_replacements(out, edits)

        # Also link abbreviated Spanish person names (e.g. "Mª José Ferrer") and vault initials
        out = self._link_name_variants_against_vault(out, vault)
        return self._mask_vault_variants(out, vault)

    @staticmethod
    def _is_surname_continuation(word: str, text: str, end: int) -> bool:
        folded = fold(word)
        if (
            folded in PERSON_STOPWORDS
            or folded in COMMON_LOWERCASE_AMBIGUOUS
            or folded in _COMMON_WORD_NAME_TOKENS
            or folded in _NOT_A_SURNAME
            or folded in _LEGAL_FORM_WORDS
        ):
            return False
        # Not the first word of a company name ("Marta Ibáñez Consultores S.L.")
        return not re.match(r"[ \t]+(?:[A-ZÁÉÍÓÚÜÑ]\w*[ \t]+)?(?:S\.?\s*[LA]\.?|SLU?|SAU?)\b", text[end:])

    def _variant_index(self, vault: ProjectVault) -> tuple[dict[str, dict[str, bool]], dict[str, set[str]], dict[str, str]]:
        """Folded name words of vault persons/companies: ``word -> {placeholder: distinctive}``,
        concatenated forms (``talleresmirasierra``) and each placeholder's type."""
        key = (vault.project_id, id(vault), vault.generation)
        if self._variant_index_cache is not None and self._variant_index_cache[0] == key:
            return self._variant_index_cache[1]
        words: dict[str, dict[str, bool]] = {}
        compounds: dict[str, set[str]] = {}
        types: dict[str, str] = {}
        for tok, entry in vault.entities.items():
            ptype = canonical_proxy_type(str(entry.get("type", "")))
            if "variant_of" in entry or ptype not in ("PERSON", "COMPANY"):
                continue
            types[tok] = ptype
            forms = [str(entry.get("canonical", ""))] + [a for a in (entry.get("aliases") or []) if isinstance(a, str)]
            for form in forms:
                if ptype == "PERSON":
                    form = expand_given_abbreviations(form)
                    min_len = 3
                else:
                    min_len = 5
                seq = _WORD_TOKEN_RE.findall(fold(form))
                distinctive = {
                    w for w in name_words(form, ptype)
                    if len(w) >= min_len
                    and w not in PERSON_STOPWORDS
                    and w not in _COMMON_WORD_NAME_TOKENS
                    and w not in COMMON_LOWERCASE_AMBIGUOUS
                    and w not in _GENERIC_COMPANY_WORDS
                }
                for w in seq:
                    owners = words.setdefault(w, {})
                    owners[tok] = owners.get(tok, False) or w in distinctive
                for i in range(len(seq)):
                    for j in range(i + 2, len(seq) + 1):
                        if any(w in distinctive for w in seq[i:j]):
                            compounds.setdefault("".join(seq[i:j]), set()).add(tok)
        index = (words, compounds, types)
        self._variant_index_cache = (key, index)
        return index

    def _mask_vault_variants(self, text: str, vault: ProjectVault) -> str:
        """Mask forms of known persons/companies that differ in case, accents or separators.

        ``talleres-mirasierra``, ``talleres_mirasierra``, ``TalleresMirasierra`` or ``ibanez`` (for
        Ibáñez). Inside paths, slugs and identifiers the form gets its own exact-restoring placeholder
        (``vault.register_variant``) so tool inputs keep working; in prose a multi-word form links to
        the entity's placeholder. Sector and legal words ("talleres", "S.L.") and common words never
        match on their own, only next to a distinctive word of the same entity.
        """
        if not text or not vault.entities:
            return text
        out = text
        # 1. Runs of name words of one vault person/company (emails are left whole for Tier 1)
        words, compounds, types = self._variant_index(vault)
        skip = _placeholder_spans(out) + [m.span() for m in EMAIL_RE.finditer(out)]
        toks = [
            (m.start(), m.end(), fold(m.group()))
            for m in _WORD_TOKEN_RE.finditer(out)
            if not _overlaps(m.start(), m.end(), skip)
        ]

        def lookup(i: int) -> dict[str, bool]:
            folded = toks[i][2]
            if folded in compounds:
                return {t: True for t in compounds[folded]}
            return words.get(folded, {})

        protected = _non_person_context_spans(out)
        edits: list[tuple[int, int, str]] = []
        i = 0
        while i < len(toks):
            info = lookup(i)
            if not info:
                i += 1
                continue
            owners, members = set(info), [i]
            k = i + 1
            while k < len(toks) and _RUN_JOINER_RE.fullmatch(out[toks[k - 1][1]:toks[k][0]]):
                nxt = set(lookup(k)) & owners
                if not nxt:
                    break
                owners, members = nxt, members + [k]
                k += 1
            named = {o for o in owners if any(lookup(m).get(o) for m in members)}
            # Drop function words ("de", "la") left dangling at either end of the run
            while len(members) > 1 and toks[members[0]][2] in PERSON_STOPWORDS:
                members.pop(0)
            while len(members) > 1 and toks[members[-1]][2] in PERSON_STOPWORDS:
                members.pop()
            if not named:
                i += 1
                continue
            i = k
            s, e = toks[members[0]][0], toks[members[-1]][1]
            raw = out[s:e]
            identifier = (
                any(
                    out[toks[a][1]:toks[b][0]].strip(" \t")
                    for a, b in zip(members, members[1:])
                    if toks[a][2] not in _LEGAL_FORM_WORDS and toks[b][2] not in _LEGAL_FORM_WORDS
                )
                or any(toks[m][2] in compounds for m in members)
                or _is_embedded(out, s, e)
            )
            parent = next(iter(named)) if len(named) == 1 else ""
            if identifier:
                edits.append((s, e, vault.register_variant(raw, parent)))
            elif len(members) >= 2:
                edits.append((s, e, parent or vault.register_variant(raw)))
            elif any(types[o] == "PERSON" for o in named):
                pass  # a lone person word in prose is left to _mask_vault_person_tokens
            elif (s, e) not in protected:
                # A lone distinctive company word in prose: link it when capitalized; a lowercase use
                # may be an ordinary word, so it gets an exact-restoring placeholder instead.
                linked = parent and raw[0].isupper()
                edits.append((s, e, parent if linked else vault.register_variant(raw, parent)))
        out = _apply_replacements(out, edits)

        # 2. Known exact variants (e.g. the project folder name) wherever they sit inside a path/identifier
        for tok, entry in sorted(vault.variants().items(), key=lambda kv: -len(str(kv[1].get("canonical", "")))):
            value = str(entry.get("canonical", ""))
            if len(value) < 3:
                continue
            skip = _placeholder_spans(out) + [m.span() for m in EMAIL_RE.finditer(out)]
            edits = [
                (m.start(), m.end(), tok)
                for m in re.finditer(rf"(?<![^\W_]){re.escape(value)}(?![^\W_])", out)
                if not _overlaps(m.start(), m.end(), skip)
                and (_is_embedded(out, m.start(), m.end()) or any(c in _IDENTIFIER_CHARS for c in value))
            ]
            out = _apply_replacements(out, edits)

        # 3. Case/separator forms of a multi-word project folder name ("talleres_mirasierra",
        #    "TalleresMirasierra") inside paths and identifiers, even before the vault knows the entity
        for entry in vault.variants().values():
            seq = _WORD_TOKEN_RE.findall(fold(str(entry.get("canonical", ""))))
            if entry.get("variant_of") != "project_folder" or len(seq) < 2:
                continue
            skip = _placeholder_spans(out) + [m.span() for m in EMAIL_RE.finditer(out)]
            toks = [
                (m.start(), m.end(), fold(m.group()))
                for m in _WORD_TOKEN_RE.finditer(out)
                if not _overlaps(m.start(), m.end(), skip)
            ]
            edits, i = [], 0
            while i < len(toks):
                n = 1 if toks[i][2] == "".join(seq) else len(seq)
                if n > 1 and not (
                    i + n <= len(toks)
                    and all(toks[i + j][2] == seq[j] for j in range(n))
                    and all(re.fullmatch(r"[ \-_.]?", out[toks[i + j - 1][1]:toks[i + j][0]]) for j in range(1, n))
                ):
                    i += 1
                    continue
                s, e = toks[i][0], toks[i + n - 1][1]
                if " " not in out[s:e] or _is_embedded(out, s, e):
                    edits.append((s, e, vault.register_variant(out[s:e], "project_folder")))
                i += n
            out = _apply_replacements(out, edits)

        return out

    def _mask_vault_person_tokens(self, text: str, vault: ProjectVault) -> str:
        """Deterministically mask every distinctive name token of vault persons wherever it appears
        as a whole word (case- and accent-insensitive), even when garbled or split across lines.

        - Maps unambiguously to that person's `[PERSON_N]` when only one vault person owns the token.
        - Uses a neutral `[PERSON]` mask when two or more vault people share the token.
        - Skips common prose words (stoplist) unless capitalized adjacent to another name token
          or `[PERSON_N]` placeholder.

        Runs ``_mask_vault_variants`` first, so name words inside paths get exact-restoring placeholders.
        """
        text = self._mask_vault_variants(text, vault)
        entities = vault.entities
        token_to_persons: dict[str, set[str]] = {}
        for tok, entry in entities.items():
            if canonical_proxy_type(str(entry.get("type", ""))) != "PERSON":
                continue
            canon = str(entry.get("canonical", "")).strip()
            if not canon:
                continue
            forms = [canon] + [a for a in (entry.get("aliases") or []) if isinstance(a, str) and a.strip()]
            for form in forms:
                for w in name_words(expand_given_abbreviations(form), "PERSON"):
                    if len(w) >= 3 and w not in PERSON_STOPWORDS:
                        token_to_persons.setdefault(w, set()).add(tok)

        if not token_to_persons:
            return text

        ph_spans = _placeholder_spans(text)
        protected = _non_person_context_spans(text)
        word_matches = list(_WORD_TOKEN_RE.finditer(text))
        if not word_matches:
            return text

        # Precompute folded form and whether each word is a vault person token
        folded_words = [fold(m.group(0)) for m in word_matches]
        edits: list[tuple[int, int, str]] = []

        for idx, m in enumerate(word_matches):
            s, e = m.span()
            if _overlaps(s, e, ph_spans) or (s, e) in protected:
                continue
            raw = m.group(0)
            fw = folded_words[idx]
            toks = token_to_persons.get(fw)
            if not toks:
                continue

            is_common = fw in _COMMON_WORD_NAME_TOKENS or fw in COMMON_LOWERCASE_AMBIGUOUS
            if is_common:
                if not raw[0].isupper():
                    continue
                # Allow common-word name token ONLY if capitalized right next to another name token
                # of a matching person or a [PERSON_*] placeholder.
                adjacent_person = False
                if idx > 0:
                    prev_m = word_matches[idx - 1]
                    gap = text[prev_m.end():s]
                    if len(gap) <= 4 and not any(ch in gap for ch in ".!?;:"):
                        prev_toks = token_to_persons.get(folded_words[idx - 1])
                        if prev_toks and (prev_toks & toks):
                            adjacent_person = True
                if not adjacent_person and idx + 1 < len(word_matches):
                    next_m = word_matches[idx + 1]
                    gap = text[e:next_m.start()]
                    if len(gap) <= 4 and not any(ch in gap for ch in ".!?;:"):
                        next_toks = token_to_persons.get(folded_words[idx + 1])
                        if next_toks and (next_toks & toks):
                            adjacent_person = True
                if not adjacent_person:
                    before = text[max(0, s - 16):s].rstrip(" ,")
                    after = text[e:min(len(text), e + 16)].lstrip(" ,")
                    if re.search(r"\[PERSON_\d+\]$", before) or re.match(r"^\[PERSON_\d+\]", after):
                        adjacent_person = True
                if not adjacent_person:
                    continue

            replacement = next(iter(toks)) if len(toks) == 1 else "[PERSON]"
            edits.append((s, e, replacement))

        if not edits:
            return text
        # Merge adjacent edits with the same placeholder separated only by spaces/tabs
        merged: list[tuple[int, int, str]] = [edits[0]]
        for s, e, rep in edits[1:]:
            ps, pe, prep = merged[-1]
            if rep == prep and text[pe:s].strip(" \t") == "" and "\n" not in text[pe:s]:
                merged[-1] = (ps, e, rep)
            else:
                merged.append((s, e, rep))
        return _apply_replacements(text, merged)

    def _link_name_variants_against_vault(self, text: str, vault: ProjectVault) -> str:
        """Apply shipped name_variants (abbreviated names + initials) against the full project vault."""
        persons = {
            tok: entry
            for tok, entry in vault.entities.items()
            if tok.startswith("[PERSON_")
            and isinstance(entry, dict)
            and isinstance(entry.get("canonical"), str)
            and entry["canonical"].strip()
        }
        protected = _non_person_context_spans(text)
        ph_spans = _placeholder_spans(text)
        edits: list[tuple[int, int, str]] = []
        occupied = list(ph_spans)

        abbr_linked, abbr_new = find_abbreviated_person_hits(text, persons, protected)
        for s, e, tok, raw in abbr_linked:
            if not _overlaps(s, e, occupied):
                vault.register_entity("PERSON", raw, [raw])
                edits.append((s, e, tok))
                occupied.append((s, e))
        for s, e, ptype, raw in abbr_new:
            if not _overlaps(s, e, occupied):
                tok = vault.register_entity(ptype, raw, [raw])
                edits.append((s, e, tok))
                occupied.append((s, e))

        if persons:
            init_linked, init_ambig = find_person_initial_hits(text, persons, protected, occupied)
            for s, e, tok, raw in init_linked:
                if not _overlaps(s, e, occupied):
                    vault.register_entity("PERSON", raw, [raw])
                    edits.append((s, e, tok))
                    occupied.append((s, e))
            for s, e, ptype, raw in init_ambig:
                if not _overlaps(s, e, occupied):
                    tok = vault.register_entity(ptype, raw, [raw])
                    edits.append((s, e, tok))
                    occupied.append((s, e))

        return _apply_replacements(text, edits) if edits else text

    def _tier1_structured_ids(self, text: str, vault: ProjectVault) -> tuple[str, int]:
        """Mask structured IDs (DNI/NIE/CIF/NSS/IBAN/card/etc.), emails, and phone numbers."""
        ph_spans = _placeholder_spans(text)
        hits: list[tuple[int, int, str, str]] = []

        for h in scan_structured_ids(text):
            if _overlaps(h.start, h.end, ph_spans):
                continue
            ptype = canonical_proxy_type(h.id_type)
            hits.append((h.start, h.end, ptype, h.value))

        for m in EMAIL_RE.finditer(text):
            s, e = m.span()
            val = m.group(0)
            if _overlaps(s, e, ph_spans):
                continue
            hits.append((s, e, "EMAIL", val))

        for m in PHONE_RE.finditer(text):
            s, e = m.span()
            val = m.group(0).strip()
            if not val or _overlaps(s, e, ph_spans):
                continue
            # Adjust start/end to stripped span
            offset = m.group(0).find(val)
            s += offset
            e = s + len(val)
            if any(not (e <= hs or s >= he) for hs, he, _, _ in hits):
                continue
            hits.append((s, e, "PHONE", val))

        if not hits:
            return text, 0

        # Deduplicate overlapping hits, preferring longer spans
        hits.sort(key=lambda x: (x[0], -(x[1] - x[0])))
        edits: list[tuple[int, int, str]] = []
        last_end = -1
        for s, e, ptype, val in hits:
            if s < last_end:
                continue
            tok = vault.register_entity(ptype, val, [val])
            edits.append((s, e, tok))
            last_end = e

        return _apply_replacements(text, edits), len(edits)

    def _find_gliner_org_hits(self, text: str) -> list[tuple[int, int, str, str]]:
        """Run GLiNER for private organization/company names, filtering public/tech names."""
        if not text.strip():
            return []
        predictor = self._get_gliner_predictor()
        ph_spans = _placeholder_spans(text)
        n = len(text)
        windows: list[tuple[int, int]] = []
        if n <= _ORG_WINDOW_CHARS:
            windows.append((0, n))
        else:
            start = 0
            while start < n:
                end = min(n, start + _ORG_WINDOW_CHARS)
                windows.append((start, end))
                if end >= n:
                    break
                start = max(start + 1, end - _ORG_WINDOW_OVERLAP)

        raw_hits: list[tuple[int, int, float]] = []
        for ws, we in windows:
            chunk = text[ws:we]
            if not chunk.strip():
                continue
            for ent in predictor(chunk, _ORG_GLINER_LABELS, max(self.config.gliner_threshold, 0.55)):
                s = int(ent["start"]) + ws
                e = int(ent["end"]) + ws
                score = float(ent.get("score", 1.0))
                if score >= max(self.config.gliner_threshold, 0.55) and 0 <= s < e <= n:
                    raw_hits.append((s, e, score))

        hits: list[tuple[int, int, str, str]] = []
        for s, e, _ in sorted(raw_hits, key=lambda x: (-x[2], x[0])):
            raw = text[s:e].strip(" \t\r\n,;:.!?()[]{}\"'«»-")
            if len(raw) < 3 or "[" in raw or "]" in raw:
                continue
            offset = text[s:e].find(raw)
            s += offset
            e = s + len(raw)
            if _overlaps(s, e, ph_spans):
                continue
            if raw.lower() in _GLINER_ALLOWLIST:
                continue
            if not any(c.isupper() for c in raw):
                continue
            # Require either a legal suffix or >=2 capitalized words for orgs to avoid false positives
            has_suffix = bool(re.search(
                r"\b(?:S\.?\s*L\.?(?:U\.?|P\.?)?|S\.?\s*A\.?(?:U\.?)?|C\.?\s*B\.?|Ltd\.?|LLC|Inc\.?|Corp\.?|GmbH)\b",
                raw,
                re.IGNORECASE,
            ))
            cap_words = [w for w in re.findall(r"[^\W\d_]+", raw) if w[0].isupper()]
            if not has_suffix and len(cap_words) < 2:
                continue
            if any(not (e <= hs or s >= he) for hs, he, _, _ in hits):
                continue
            hits.append((s, e, "COMPANY", raw))
        return sorted(hits)

    def _gliner_detect_and_mask(self, text: str, vault: ProjectVault) -> tuple[str, int]:
        """Run GLiNER person + company detection and mask hits into the vault."""
        if not self.config.enable_gliner or not text.strip():
            return text, 0
        try:
            predictor = self._get_gliner_predictor()
        except Exception as exc:
            raise MaskingError(f"GLiNER backend unavailable: {exc}") from exc

        protected = _non_person_context_spans(text)
        person_hits = find_gliner_person_hits(
            text,
            protected_spans=protected,
            threshold=self.config.gliner_threshold,
            model_name=self.config.gliner_model,
            predictor=predictor,
        )
        # Filter allowlisted tech/tool names from person hits too
        person_hits = [
            h for h in person_hits
            if h[3].strip().lower() not in _GLINER_ALLOWLIST
        ]
        org_hits = self._find_gliner_org_hits(text)

        all_hits = sorted(person_hits + org_hits, key=lambda x: (x[0], -(x[1] - x[0])))
        if not all_hits:
            return text, 0

        edits: list[tuple[int, int, str]] = []
        last_end = -1
        for s, e, ptype, raw in all_hits:
            if s < last_end:
                continue
            tok = vault.register_entity(ptype, raw, [raw])
            edits.append((s, e, tok))
            last_end = e
        return _apply_replacements(text, edits), len(edits)

    def _is_ollama_url(self, url: str) -> bool:
        low = url.lower()
        return ":11434" in low or "/api/chat" in low

    def _call_8b_model(self, chunk: str) -> str:
        """Call OpenAI-compatible or Ollama chat endpoint with PRIVACY_PROXY_SYSTEM_PROMPT at temp=0
        and explicit 8192 context window (so Ollama never falls back to its 4096 default)."""
        if not self.config.model_url:
            raise MaskingError("No model_url configured for 8B model tier.")
        raw_url = self.config.model_url.rstrip("/")
        messages = build_messages(chunk)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.model_api_key}",
        }

        def _post(target_url: str, body: dict[str, Any]) -> httpx.Response:
            if self._http_client is not None:
                return self._http_client.post(
                    target_url, json=body, headers=headers, timeout=self.config.model_timeout_sec
                )
            with httpx.Client(trust_env=False, timeout=self.config.model_timeout_sec) as client:
                return client.post(target_url, json=body, headers=headers)

        # For Ollama, use native /api/chat so `options.num_ctx = 8192` is always enforced per request
        # (Ollama's /v1/chat/completions compat layer can ignore Modelfile/options and default to 4096).
        if self._is_ollama_url(raw_url):
            base = raw_url.split("/v1")[0].rstrip("/")
            ollama_url = raw_url if raw_url.endswith("/api/chat") else f"{base}/api/chat"
            ollama_payload = {
                "model": self.config.model_name,
                "messages": messages,
                "stream": False,
                "options": {
                    "num_ctx": DEFAULT_MODEL_NUM_CTX,
                    "temperature": 0.0,
                    "num_predict": 4096,
                },
            }
            try:
                resp = _post(ollama_url, ollama_payload)
                if resp.status_code != 404:
                    resp.raise_for_status()
                    data = resp.json()
                    content = (data.get("message") or {}).get("content")
                    if not isinstance(content, str) or not content.strip():
                        raise MaskingError("Ollama backend returned empty content.")
                    return content
            except MaskingError:
                raise
            except Exception as exc:
                raise MaskingError(f"Ollama backend request failed: {exc}") from exc

        # OpenAI-compatible /v1/chat/completions (llama-server, vLLM, etc.)
        url = raw_url
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"

        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 4096,
            "options": {"num_ctx": DEFAULT_MODEL_NUM_CTX},
        }
        try:
            resp = _post(url, payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise MaskingError("Model backend returned empty choices.")
            content = choices[0].get("message", {}).get("content")
            if not isinstance(content, str) or not content.strip():
                raise MaskingError("Model backend returned empty content.")
            return content
        except MaskingError:
            raise
        except Exception as exc:
            raise MaskingError(f"Model backend request failed: {exc}") from exc

    def _find_split_separator(self, chunk: str) -> re.Match[str] | None:
        start = len(chunk) - len(chunk.lstrip())
        end = len(chunk.rstrip())
        if end <= start:
            return None
        sep = min(
            _PARAGRAPH_BREAK.finditer(chunk, start, end),
            key=lambda m: abs(m.start() + m.end() - len(chunk)),
            default=None,
        )
        if sep is not None:
            return sep
        # Fallback to single-newline split for long single-paragraph blocks
        if len(chunk) > 1000:
            return min(
                _LINE_BREAK.finditer(chunk, start, end),
                key=lambda m: abs(m.start() + m.end() - len(chunk)),
                default=None,
            )
        return None

    def _validated_model_sections(
        self, chunk: str, remaining_splits: int, prefix: str = "",
    ) -> list[tuple[str, ParsedProxyOutput, int]]:
        """Validate every section before merging any model-generated vault entries (fail-closed)."""
        raw_out = self._call_8b_model(chunk)
        prepared = prepare_proxy_output(chunk, raw_out)
        decision = guard_outbound(
            chunk,
            prepared,
            enable_name_variants=True,
            enable_anti_merge=True,
            enable_gliner_guard=False,
        )
        if decision.blocked:
            if remaining_splits and decision.reasons == ("unparseable_output",):
                separator = self._find_split_separator(chunk)
                if separator is not None:
                    left = self._validated_model_sections(
                        chunk[:separator.start()], remaining_splits - 1, prefix,
                    )
                    right = self._validated_model_sections(
                        chunk[separator.end():], remaining_splits - 1, separator.group(),
                    )
                    return left + right
            raise MaskingError(f"Outbound guard blocked output: {', '.join(decision.reasons)}")
        parsed = parse_proxy_output(decision.output)
        if not (parsed.valid_xml and parsed.valid_json):
            raise MaskingError("Outbound guard returned unparseable output.")
        return [(prefix, parsed, len(decision.masked))]

    def _run_model_on_chunk(self, chunk: str, vault: ProjectVault) -> tuple[str, int]:
        """Run 8B model + prepare_proxy_output + guard_outbound, with validated chunked retry."""
        sections = self._validated_model_sections(chunk, remaining_splits=2)
        parts: list[str] = []
        count = 0
        for separator, parsed, masked_count in sections:
            text, _ = vault.merge_local_vault(parsed.anonymized, parsed.vault)
            parts.extend((separator, text))
            count += masked_count
        masked = "".join(parts)
        if len(sections) > 1:
            masked, extra = self._run_deterministic_guard(chunk, masked, vault)
            count += extra
        return masked, count

    def _run_deterministic_guard(self, source: str, masked: str, vault: ProjectVault) -> tuple[str, int]:
        """Run shipped guard_outbound on fast-tier output so name variants and leaked IDs are caught."""
        # Build local vault containing only placeholders actually referenced in masked
        used = {m.group(0) for m in PLACEHOLDER_RE.finditer(masked)}
        all_entities = vault.entities
        local_vault = {tok: all_entities[tok] for tok in used if tok in all_entities}
        wrapped = format_proxy_output(masked, local_vault)
        decision = guard_outbound(
            source,
            wrapped,
            enable_name_variants=True,
            enable_anti_merge=True,
            enable_gliner_guard=False,
        )
        if decision.blocked:
            raise MaskingError(f"Outbound guard blocked fast-tier output: {', '.join(decision.reasons)}")
        parsed = parse_proxy_output(decision.output)
        if not (parsed.valid_xml and parsed.valid_json):
            raise MaskingError("Outbound guard returned unparseable output.")
        merged_text, _ = vault.merge_local_vault(parsed.anonymized, parsed.vault)
        return merged_text, len(decision.masked)

    def _mask_single_chunk(self, chunk: str, vault: ProjectVault, kind: BlockKind) -> MaskResult:
        # Tool descriptions: tiers 0 and 1 only (DESIGN §3.3)
        if kind == "tool_description":
            t0 = self._tier0_known_values(chunk, vault)
            t1, _ = self._tier1_structured_ids(t0, vault)
            t1 = self._mask_vault_person_tokens(t1, vault)
            return MaskResult(masked_text=t1, tier_used="tier0+1")

        # Always run Tier 0 (known vault values) + Tier 1 (structured IDs) first
        after_t0 = self._tier0_known_values(chunk, vault)
        after_t1, t1_count = self._tier1_structured_ids(after_t0, vault)

        mode = self.config.effective_mode
        is_code = _looks_like_code(chunk)

        if mode == "model":
            # Policy check:
            # - strict: every block goes to 8B model
            # - documents: prompts & documents go to 8B if they have PII candidates (or aren't code);
            #   code and tool output run fast tiers (regex + GLiNER) and skip 8B unless strict.
            use_8b = False
            if self.config.policy == "strict":
                use_8b = True
            elif kind in ("prompt", "document") and not is_code:
                # Check if there are PII candidates (Tier 1 hits or GLiNER hits)
                if t1_count > 0 or after_t0 != chunk:
                    use_8b = True
                elif self.config.enable_gliner:
                    # Probe with GLiNER: skip 8B if text has no PII candidates at all
                    _, g_count = self._gliner_detect_and_mask(after_t1, vault)
                    if g_count > 0:
                        use_8b = True
                    else:
                        guarded, g_masked = self._run_deterministic_guard(chunk, after_t1, vault)
                        guarded = self._mask_vault_person_tokens(guarded, vault)
                        return MaskResult(masked_text=guarded, tier_used="tier0+1+gliner(clean)", guard_masked_count=g_masked)
                else:
                    use_8b = True

            if use_8b:
                # Run 8B on the original chunk (model expects raw text for coreference),
                # then merge into project vault, then Tier 0+1+GLiNER cross-check for any misses
                m_text, guard_cnt = self._run_model_on_chunk(chunk, vault)
                # Ensure any previously known vault values / structured IDs / GLiNER misses are caught
                m_text = self._tier0_known_values(m_text, vault)
                m_text, _ = self._tier1_structured_ids(m_text, vault)
                if self.config.enable_gliner:
                    m_text, _ = self._gliner_detect_and_mask(m_text, vault)
                m_text = self._mask_vault_person_tokens(m_text, vault)
                return MaskResult(masked_text=m_text, tier_used="model+guard", guard_masked_count=guard_cnt)

            # Fast path for code / tool output / system prompt under documents policy
            after_gliner, g_cnt = self._gliner_detect_and_mask(after_t1, vault)
            if g_cnt > 0:
                after_gliner = self._tier0_known_values(after_gliner, vault)
            guarded, g_masked = self._run_deterministic_guard(chunk, after_gliner, vault)
            guarded = self._mask_vault_person_tokens(guarded, vault)
            return MaskResult(masked_text=guarded, tier_used="tier0+1+gliner", guard_masked_count=g_masked)

        # GLiNER / lite mode (no 8B server configured)
        after_gliner, g_cnt = self._gliner_detect_and_mask(after_t1, vault)
        if g_cnt > 0:
            after_gliner = self._tier0_known_values(after_gliner, vault)
        guarded, g_masked = self._run_deterministic_guard(chunk, after_gliner, vault)
        guarded = self._mask_vault_person_tokens(guarded, vault)
        return MaskResult(masked_text=guarded, tier_used="tier0+1+gliner", guard_masked_count=g_masked)

    def mask_block(self, text: str, vault: ProjectVault, *, kind: BlockKind = "prompt") -> MaskResult:
        """Mask a single text block with content-hash caching and chunking."""
        if not text or not text.strip():
            return MaskResult(masked_text=text, tier_used="empty", from_cache=True)

        cached = vault.get_cached_block(text)
        if cached is not None:
            if vault.cached_block_needs_sweep(text):
                # The vault learned values after this block was cached (e.g. the client's name from a
                # document read later): mask them in the cached text too before it is resent.
                swept = self._mask_vault_person_tokens(self._tier0_known_values(cached, vault), vault)
                vault.update_cached_block(text, swept)
                cached = swept
            return MaskResult(masked_text=cached, tier_used="cache", from_cache=True)

        chunks = _chunk_text(text)
        masked_parts: list[str] = []
        tiers: list[str] = []
        total_guard = 0
        for ch in chunks:
            res = self._mask_single_chunk(ch, vault, kind)
            masked_parts.append(res.masked_text)
            tiers.append(res.tier_used)
            total_guard += res.guard_masked_count

        final_masked = "".join(masked_parts)
        vault.put_cached_block(text, final_masked)
        return MaskResult(
            masked_text=final_masked,
            tier_used=tiers[-1] if tiers else "empty",
            from_cache=False,
            guard_masked_count=total_guard,
        )

    def mask_filename(self, filename: str, vault: ProjectVault) -> str:
        """Mask PII inside a filename (handles underscore/hyphen-separated names like Carlos_Mendoza.pdf)."""
        if not filename or not filename.strip():
            return filename
        # Preserve extension, temporarily normalize _/- to spaces so name/ID detectors match cleanly
        stem, dot, ext = filename.rpartition(".")
        if not dot or not stem:
            stem, dot, ext = filename, "", ""
        spaced = re.sub(r"[_]+", " ", stem)
        masked_stem = self.mask_block(spaced, vault, kind="prompt").masked_text
        if "_" in stem and " " not in stem:
            masked_stem = re.sub(r"\s+", "_", masked_stem)
        return f"{masked_stem}{dot}{ext}"

    def mask_tool_schema(self, obj: Any, vault: ProjectVault) -> Any:
        """Recursively mask every prose string leaf in a tool definition / JSON schema,
        preserving dict keys and structural JSON Schema keywords."""
        if isinstance(obj, str):
            return self.mask_block(obj, vault, kind="tool_description").masked_text
        if isinstance(obj, list):
            return [self.mask_tool_schema(item, vault) for item in obj]
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if k in _SCHEMA_STRUCTURAL_KEYS:
                    out[k] = v
                else:
                    out[k] = self.mask_tool_schema(v, vault)
            return out
        return obj
