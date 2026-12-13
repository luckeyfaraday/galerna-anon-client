"""Anti-merge safety check for PERSON placeholders.

Recovers the original source text behind each ``[PERSON_N]`` occurrence by anchoring the
surrounding literal text against ``source``, and splits any occurrence whose surface name
clearly does not match the placeholder's canonical person (different given names that are
not known variants/nicknames/diminutives of each other, conflicting surnames, or non-name
tokens such as passwords or social handles) into a new, separate ``[PERSON_M]`` placeholder
with its own vault entry so restoration never attributes one person's actions to another.
"""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

from .name_variants import (
    CROSS_LINGUAL_GIVEN_VARIANTS,
    expand_given_abbreviations,
    extended_person_nicknames,
    person_initials,
)
from .names import (
    GIVEN_TO_NICKNAMES,
    PERSON_STOPWORDS,
    extract_given_names,
    fold,
    is_productive_diminutive,
    name_words,
    person_nicknames,
)
from .parser import PLACEHOLDER_RE

_LEADING_HONORIFIC_RE = re.compile(
    r"^(?:(?:el|la|los|las)\s+)?(?:sr\.?\s+d\.?|sra\.?\s+d[nñ]a\.?|sres\.?|sr\.?|sra\.?|srta\.?|"
    r"d\.?|d[nñ]a\.?|d\.ª|don|do[nñ]a|dr\.?|dra\.?|prof\.?ª?|mr\.?|mrs\.?|ms\.?|mx\.?|"
    r"lcdo\.?|lcda\.?|lda\.?|ldo\.?)\s+",
    re.IGNORECASE,
)

# Generic role / kinship / pronoun phrases that can legitimately alias a person without
# naming them (e.g. "su administrador", "el trabajador", "la demandante").
_ROLE_PREFIX_RE = re.compile(
    r"^(?:el|la|los|las|un|una|mi|tu|su|nuestro|nuestra|dicho|dicha|este|esta|"
    r"the|my|your|his|her|our|this|that)\s+[a-záéíóúüñ]",
)

# Non-person tokens accidentally absorbed into a PERSON placeholder (handles, passwords, IDs).
_NON_NAME_TOKEN_RE = re.compile(r"[@#$%^&*!=+]|\d")

_INITIAL_PREFIX_RE = re.compile(r"^([a-z])\.\s+(.+)$")

# Known single-word given names and nicknames from the shared ES/EN/CAT/EU/GL dictionaries.
# A single-token surface form with no surname is only split from a full name when it is a
# known given name or nickname of a DIFFERENT given name (preventing false splits on rare or
# invented short nicknames not in the dictionary).
_KNOWN_GIVEN_OR_NICKNAME: frozenset[str] = frozenset(
    token
    for table in (GIVEN_TO_NICKNAMES, CROSS_LINGUAL_GIVEN_VARIANTS)
    for k, vals in table.items()
    for token in ([k] if " " not in k else []) + list(vals)
)

# Reject cross-entity alignment bleeds (e.g. a company suffix or sentence break glued onto a name).
_ALIGNMENT_BLEED_RE = re.compile(
    r"(?:\bS\.?\s*L\.?(?:\s*U\.?|\s*P\.?)?\b|\bS\.?\s*A\.?\b|[ºª]\s+[a-záéíóúüñ]|[a-záéíóúüñ]{4,}\.\s+[A-ZÁÉÍÓÚÜÑ])"
)

_MAX_ALIGNED_SPAN = 120


def _strip_honorific(text: str) -> str:
    cur = text.strip()
    while True:
        nxt = _LEADING_HONORIFIC_RE.sub("", cur).strip()
        if nxt == cur:
            return cur
        cur = nxt


def _is_role_phrase(text: str) -> bool:
    """Return True for lowercase role/kinship phrases like 'su administrador' or 'el trabajador'."""
    t = text.strip()
    if not t or t[0].isupper():
        return False
    return bool(_ROLE_PREFIX_RE.match(t))


def _is_non_name_token(text: str) -> bool:
    """Return True for handles (@user), passwords (Pass2024!), or digit-bearing usernames."""
    return bool(_NON_NAME_TOKEN_RE.search(text.strip()))


def _all_variants(canonical: str) -> set[str]:
    """Folded given names, nicknames, and cross-lingual equivalents for ``canonical``."""
    expanded = expand_given_abbreviations(canonical)
    out = set(person_nicknames(expanded)) | set(extended_person_nicknames(expanded))
    for g in extract_given_names(expanded):
        if " " not in g:
            out.add(g)
            out.update(CROSS_LINGUAL_GIVEN_VARIANTS.get(g, ()))
    return out


def _clean_words(text: str) -> list[str]:
    return name_words(expand_given_abbreviations(_strip_honorific(text)), "PERSON")


def _surname_words(text: str) -> list[str]:
    """Return probable surname words (all name words after the extracted given-name prefix)."""
    stripped = _strip_honorific(text)
    expanded = expand_given_abbreviations(stripped)
    if "," in expanded:
        # "Surname1 Surname2, Given"
        return name_words(expanded.split(",", 1)[0], "PERSON")
    words = name_words(expanded, "PERSON")
    if len(words) <= 1:
        return []
    givens = extract_given_names(expanded)
    given_len = 1
    for g in givens:
        parts = g.split()
        if len(parts) > given_len and words[: len(parts)] == parts:
            given_len = len(parts)
    return words[given_len:]


def names_compatible(canonical: str, surface: str, *, strict_single_token: bool = True) -> bool:
    """Return True if ``surface`` can plausibly refer to the same person as ``canonical``.

    Conservative toward splitting when two mentions clearly name different people:
    - Different given names that are not known variants/nicknames/diminutives -> False.
    - Both carry surnames that conflict (neither surname set is a subset of the other) -> False.
    - Non-name token (password, ``@handle``, username with digits) vs a person name -> False.
    - Legitimate variants (abbreviations, nicknames, diminutives, initials, surname-only with
      honorific, lowercase role phrases, subset of full name) -> True.
    """
    c_raw = canonical.strip()
    s_raw = surface.strip()
    if not c_raw or not s_raw:
        return True
    if fold(c_raw) == fold(s_raw):
        return True

    # Non-name tokens (passwords, @handles, digit usernames) never merge with a real person name.
    c_non = _is_non_name_token(c_raw)
    s_non = _is_non_name_token(s_raw)
    if c_non != s_non:
        return False
    if c_non and s_non:
        return fold(c_raw) == fold(s_raw)

    # Lowercase role phrases ("su administrador", "el trabajador") are kept with their person.
    if _is_role_phrase(s_raw) or _is_role_phrase(c_raw):
        return True

    c_words = _clean_words(c_raw)
    s_words = _clean_words(s_raw)
    if not c_words or not s_words:
        return True

    c_set, s_set = set(c_words), set(s_words)

    # Check initials: "L.R.C." / "LRC" / "J. García"
    s_letters = "".join(ch for ch in fold(_strip_honorific(s_raw)).upper() if "A" <= ch <= "Z")
    c_inits = person_initials(c_raw)
    if c_inits and s_letters == c_inits:
        return True
    c_letters = "".join(ch for ch in fold(_strip_honorific(c_raw)).upper() if "A" <= ch <= "Z")
    s_inits = person_initials(s_raw)
    if s_inits and c_letters == s_inits:
        return True

    # Single-initial + surname (e.g. "J. García López" vs "Javier García López")
    for short_raw, long_words in ((s_raw, c_words), (c_raw, s_words)):
        m = _INITIAL_PREFIX_RE.match(fold(_strip_honorific(short_raw)))
        if m:
            init_ch, rest = m.group(1), name_words(m.group(2), "PERSON")
            if rest and set(rest).issubset(set(long_words)) and any(w.startswith(init_ch) for w in long_words):
                return True

    # Detect explicit surname conflicts when BOTH forms carry surnames (e.g. father vs son:
    # "Carlos Romero Vidal" vs "Carlos Romero Sanz", or widow vs daughter with "Vda. de").
    c_surnames = _surname_words(c_raw)
    s_surnames = _surname_words(s_raw)
    if c_surnames and s_surnames:
        c_sn_set, s_sn_set = set(c_surnames), set(s_surnames)
        # If neither surname set is a subset of the other, they carry conflicting surnames.
        if not c_sn_set.issubset(s_sn_set) and not s_sn_set.issubset(c_sn_set):
            return False
        # Even if sets match, "Vda. de X" (widow) vs non-widow with swapped surname order is distinct.
        if ("vda" in fold(c_raw) or "viuda" in fold(c_raw)) != ("vda" in fold(s_raw) or "viuda" in fold(s_raw)):
            return False

    # Subset of significant words (e.g. "Sr. García" vs "Juan García López") — only after
    # ruling out surname conflicts above.
    if s_set.issubset(c_set) or c_set.issubset(s_set):
        return True

    # Known nickname / diminutive / cross-lingual given-name match, plus regular
    # hypocoristic truncations (e.g. "Iri"<-"Iria", "Lina"<-"Avelina", "Aitu"<-"Aitor").
    c_vars = _all_variants(c_raw)
    s_vars = _all_variants(s_raw)
    c_givens = tuple(g for g in extract_given_names(expand_given_abbreviations(_strip_honorific(c_raw))) if " " not in g)
    s_givens = tuple(g for g in extract_given_names(expand_given_abbreviations(_strip_honorific(s_raw))) if " " not in g)

    def _is_hypocoristic_truncation(short_w: str, long_g: str) -> bool:
        if len(short_w) < 3 or len(long_g) < 4 or short_w == long_g:
            return False
        if long_g.startswith(short_w):
            return True
        if len(short_w) >= 4 and long_g.endswith(short_w):
            return True
        if len(short_w) <= 5 and short_w[:3] == long_g[:3]:
            return True
        return False

    given_match = bool(
        (c_vars & s_vars)
        or any(is_productive_diminutive(sw, cg) or _is_hypocoristic_truncation(sw, cg) for sw in s_words for cg in c_givens)
        or any(is_productive_diminutive(cw, sg) or _is_hypocoristic_truncation(cw, sg) for cw in c_words for sg in s_givens)
    )
    if given_match:
        # If both have surnames, they already passed the surname-conflict check above.
        # If one is single-word (e.g. "Curro" or "Paco" or "Lola") and matches a given-name variant, allow.
        if len(s_words) == 1 or len(c_words) == 1:
            return True
        # Both multi-word: require at least one overlapping surname/word (e.g. "Paco Ruiz" vs
        # "Francisco Ruiz Navarro").
        if (c_set & s_set) or (set(c_surnames) & set(s_surnames)):
            return True
        # Given name + generational qualifier (e.g. "Carlos hijo" vs "Carlos Romero Vidal")
        # has no shared surname — treat as distinct person.
        return False

    # Surname-only match after honorific or with no conflicting given name (e.g. "Sres. Chen" vs "Chen Wei").
    if c_surnames and s_set.issubset(set(c_surnames)):
        return True
    if s_surnames and c_set.issubset(set(s_surnames)):
        return True

    # Tightened rule: a single-token name with no surname (e.g. an uncommon or invented nickname)
    # is NOT split from a full name unless it is itself a known given name or nickname of a
    # different person in the dictionary.
    if strict_single_token and len(s_words) == 1 and len(c_words) >= 2:
        if s_words[0] not in _KNOWN_GIVEN_OR_NICKNAME:
            return True

    return False


_LITERAL_ESC_RE = re.compile(r"\\[nrt]")
_ALIGN_TOK_RE = re.compile(r"\[[A-Z][A-Z0-9_]*_\d+\]|\w+|[^\w\s]+")


def _align_placeholders_to_source(
    source: str,
    anonymized: str,
) -> list[tuple[int, int, str, str | None]]:
    """Map each placeholder occurrence in ``anonymized`` to its original span in ``source``.

    Uses token-level ``SequenceMatcher`` where each ``[TYPE_N]`` placeholder is an atomic
    token, preventing character-level splits across placeholder brackets or anchor drift.
    Returns ``[(anon_start, anon_end, token, original_surface_or_None), ...]``.
    """
    if not PLACEHOLDER_RE.search(anonymized):
        return []

    # Replace literal \n, \r, \t escapes with two spaces (preserving character offsets)
    # so the 'n' of '\n' never glues onto the following word.
    src_norm = _LITERAL_ESC_RE.sub("  ", source)
    anon_norm = _LITERAL_ESC_RE.sub("  ", anonymized)
    src_spans = [(m.start(), m.end(), m.group(0)) for m in _ALIGN_TOK_RE.finditer(src_norm)]
    anon_spans = [(m.start(), m.end(), m.group(0)) for m in _ALIGN_TOK_RE.finditer(anon_norm)]
    src_toks = [t[2] for t in src_spans]
    anon_toks = [t[2] for t in anon_spans]

    sm = SequenceMatcher(None, src_toks, anon_toks, autojunk=False)
    results: list[tuple[int, int, str, str | None]] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            continue
        ph_indices = [j for j in range(j1, j2) if PLACEHOLDER_RE.fullmatch(anon_toks[j])]
        if not ph_indices:
            continue
        if len(ph_indices) == 1:
            j = ph_indices[0]
            # Only trust when the replace block's non-placeholder tokens don't swallow extra clauses
            extra_anon = (j2 - j1) - 1
            if extra_anon > 2:
                continue
            s_start = src_spans[i1][0]
            s_end = src_spans[i2 - 1][1]
            surf = source[s_start:s_end].strip()
            if (
                0 < len(surf) <= _MAX_ALIGNED_SPAN
                and "\n" not in surf
                and "\\n" not in surf
                and not _ALIGNMENT_BLEED_RE.search(surf)
            ):
                results.append((anon_spans[j][0], anon_spans[j][1], anon_toks[j], surf))
        else:
            # Multiple placeholders in one replace block: align via literal tokens between them
            s_start = src_spans[i1][0]
            s_end = src_spans[i2 - 1][1]
            src_seg = source[s_start:s_end]
            a_seg_start = anon_spans[j1][0]
            a_seg_end = anon_spans[j2 - 1][1]
            anon_seg = anonymized[a_seg_start:a_seg_end]
            ph_matches = list(PLACEHOLDER_RE.finditer(anon_seg))
            lits = []
            p = 0
            for m in ph_matches:
                lits.append(anon_seg[p : m.start()])
                p = m.end()
            lits.append(anon_seg[p:])
            cur = len(lits[0]) if lits[0] and src_seg.startswith(lits[0]) else 0
            for idx, m in enumerate(ph_matches):
                nxt_lit = lits[idx + 1]
                if nxt_lit:
                    pos = src_seg.find(nxt_lit, cur)
                    if pos == -1:
                        break
                    surf = src_seg[cur:pos].strip()
                    cur = pos + len(nxt_lit)
                elif idx == len(ph_matches) - 1:
                    surf = src_seg[cur:].strip()
                    cur = len(src_seg)
                else:
                    break
                if 0 < len(surf) <= _MAX_ALIGNED_SPAN:
                    results.append((a_seg_start + m.start(), a_seg_start + m.end(), m.group(0), surf))

    return results


def split_merged_persons(
    source: str,
    anonymized: str,
    vault: dict[str, Any],
    *,
    strict_single_token: bool = True,
) -> tuple[str, dict[str, Any], tuple[str, ...], bool]:
    """Detect ``[PERSON_N]`` placeholders covering clearly different people and split them.

    Each distinct person cluster receives its own ``[PERSON_M]`` placeholder and vault entry.
    Returns ``(new_anonymized, new_vault, split_records, changed)``.
    """
    aligned = _align_placeholders_to_source(source, anonymized)
    by_token: dict[str, list[tuple[int, int, str]]] = {}
    for a_start, a_end, tok, surface in aligned:
        if tok.startswith("[PERSON_") and surface:
            by_token.setdefault(tok, []).append((a_start, a_end, surface))

    if not by_token:
        return anonymized, vault, (), False

    # Track highest used PERSON index across anonymized + vault
    used_person = 0
    for m in PLACEHOLDER_RE.finditer(anonymized + " " + " ".join(vault)):
        if m.group(1) == "PERSON":
            used_person = max(used_person, int(m.group(2)))

    edits: list[tuple[int, int, str]] = []
    new_vault = dict(vault)
    split_records: list[str] = []
    changed = False

    for tok, occs in sorted(by_token.items()):
        entry = new_vault.get(tok)
        has_vault_canon = isinstance(entry, dict) and isinstance(entry.get("canonical"), str) and bool(entry["canonical"].strip())

        if has_vault_canon:
            canon = entry["canonical"].strip()
            # Keep occurrences compatible with vault canonical on `tok`; cluster the rest.
            incompatible: list[tuple[int, int, str]] = []
            for a_start, a_end, surf in occs:
                if not names_compatible(canon, surf, strict_single_token=strict_single_token):
                    incompatible.append((a_start, a_end, surf))
            if not incompatible:
                continue

            # Cluster incompatible occurrences so repeated mentions of the same split-out person
            # share one new placeholder.
            clusters: list[list[tuple[int, int, str]]] = []
            for item in incompatible:
                _, _, surf = item
                placed = False
                for cl in clusters:
                    # Compare against the longest surface form in the cluster
                    rep = max((x[2] for x in cl), key=len)
                    if names_compatible(rep, surf):
                        cl.append(item)
                        placed = True
                        break
                if not placed:
                    clusters.append([item])

            # Remove split-out surface forms from the original vault entry's aliases
            split_folded = {fold(x[2]) for cl in clusters for x in cl}
            if isinstance(entry.get("aliases"), list):
                cleaned_aliases = [
                    a for a in entry["aliases"]
                    if isinstance(a, str) and fold(a) not in split_folded
                ]
                if not cleaned_aliases:
                    cleaned_aliases = [canon]
                new_vault[tok] = {**entry, "aliases": cleaned_aliases}

            for cl in clusters:
                used_person += 1
                if used_person > 999:
                    return anonymized, vault, (), False
                new_tok = f"[PERSON_{used_person}]"
                forms = list(dict.fromkeys(x[2] for x in cl))
                best_canon = max(forms, key=len)
                new_vault[new_tok] = {
                    "canonical": best_canon,
                    "aliases": forms,
                    "type": "PERSON",
                }
                for a_start, a_end, surf in cl:
                    edits.append((a_start, a_end, new_tok))
                    split_records.append(f"SPLIT_PERSON:{surf}")
                changed = True
        else:
            # Placeholder is missing from the vault: only intervene if 2+ incompatible people
            # were merged onto this missing placeholder (restoring all clusters cleanly).
            clusters = []
            for item in occs:
                _, _, surf = item
                placed = False
                for cl in clusters:
                    rep = max((x[2] for x in cl), key=len)
                    if names_compatible(rep, surf):
                        cl.append(item)
                        placed = True
                        break
                if not placed:
                    clusters.append([item])
            if len(clusters) < 2:
                continue

            # First cluster keeps `tok` (and receives a vault entry); remaining clusters get new placeholders.
            first_forms = list(dict.fromkeys(x[2] for x in clusters[0]))
            new_vault[tok] = {
                "canonical": max(first_forms, key=len),
                "aliases": first_forms,
                "type": "PERSON",
            }
            for cl in clusters[1:]:
                used_person += 1
                if used_person > 999:
                    return anonymized, vault, (), False
                new_tok = f"[PERSON_{used_person}]"
                forms = list(dict.fromkeys(x[2] for x in cl))
                new_vault[new_tok] = {
                    "canonical": max(forms, key=len),
                    "aliases": forms,
                    "type": "PERSON",
                }
                for a_start, a_end, surf in cl:
                    edits.append((a_start, a_end, new_tok))
                    split_records.append(f"SPLIT_PERSON:{surf}")
            changed = True

    if not changed:
        return anonymized, vault, (), False

    new_anon = anonymized
    for a_start, a_end, new_tok in sorted(edits, key=lambda x: x[0], reverse=True):
        new_anon = new_anon[:a_start] + new_tok + new_anon[a_end:]

    return new_anon, new_vault, tuple(split_records), True
