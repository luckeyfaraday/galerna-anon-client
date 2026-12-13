"""Per-project persistent vault (0600), block cache, restored->masked map, and session registry."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any

from .config import find_project_root, project_id_for_path
from .proxy_bridge import (
    PERSON_STOPWORDS,
    PLACEHOLDER_RE,
    canonical_proxy_type,
    compact,
    cross_lingual_diminutive_matches,
    expand_given_abbreviations,
    extended_person_nicknames,
    extract_given_names,
    fold,
    is_productive_diminutive,
    name_words,
    person_initials,
)

_COMPACT_ID_TYPES = frozenset({
    "TAX_ID", "NIF", "NIE", "CIF", "NSS", "SSN", "IBAN", "BANKACCOUNT", "BIC", "CARD", "PHONE", "PLATE"
})

_HONORIFIC_STRIP_RE = re.compile(
    r"^(?:(?:el|la)\s+)?(?:sr\.?\s+d\.?|sra\.?\s+d[nñ]a\.?|sr\.?|sra\.?|srta\.?|"
    r"d\.?|d[nñ]a\.?|d\.ª|don|do[nñ]a|dr\.?|dra\.?|prof\.?ª?|mr\.?|mrs\.?|ms\.?|mx\.?)\s+",
    re.IGNORECASE,
)

SESSION_TTL_SECONDS = 24 * 3600


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _restrict_file_permissions(path: Path, mode: int | None) -> None:
    """Restrict file permissions: POSIX chmod 0600, or Windows user-only ACL via icacls."""
    if mode is None:
        return
    if sys.platform != "win32":
        os.chmod(path, mode)
        return
    if mode == 0o600:
        user = os.environ.get("USERNAME") or os.environ.get("USER")
        if user:
            try:
                subprocess.run(
                    ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:(R,W)"],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
            except Exception:
                pass


def _atomic_write_json(path: Path, data: Any, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    file_mode = mode if mode is not None else 0o644
    fd = os.open(str(tmp), flags, file_mode)
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)
    _restrict_file_permissions(tmp, mode)
    os.replace(tmp, path)
    _restrict_file_permissions(path, mode)


def _norm_value(ptype: str, value: str) -> str:
    if ptype in _COMPACT_ID_TYPES:
        return compact(value).upper()
    return " ".join(fold(value).split())


def _strip_honorific(value: str) -> str:
    return _HONORIFIC_STRIP_RE.sub("", value.strip()).strip()


def _is_full_person_name(value: str) -> bool:
    """Return True if ``value`` has at least two name words after stripping honorifics."""
    stripped = _strip_honorific(value)
    words = [w for w in re.findall(r"[^\W\d_]+", stripped) if len(w) > 1]
    return len(words) >= 2


_INITIAL_SURNAME_PAT = re.compile(r"^([A-ZÁÉÍÓÚÜÑ])\.\s+([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,})$")
_DOTTED_INITS_PAT = re.compile(r"^([A-ZÁÉÍÓÚÜÑ])(?:\.\s*([A-ZÁÉÍÓÚÜÑ])){2,4}\.$")
_ALLCAPS_INITS_PAT = re.compile(r"^[A-Z]{3,5}$")


class ProjectVault:
    """Persistent 0600 vault + block cache for a single project (or session fallback)."""

    def __init__(
        self,
        project_id: str,
        project_root: str,
        vault_path: Path,
        cache_path: Path,
        restored_map_path: Path,
    ) -> None:
        self.project_id = project_id
        self.project_root = project_root
        self.vault_path = vault_path
        self.cache_path = cache_path
        self.restored_map_path = restored_map_path
        self._lock = threading.RLock()

        self._data: dict[str, Any] = {
            "version": 1,
            "project": {"id": project_id, "root": project_root},
            "entities": {},
            "next_index": {},
        }
        self._block_cache: dict[str, str] = {}
        self._restored_to_masked: dict[str, str] = {}
        # Bumped whenever entities change; cached blocks are re-swept when it moves (in memory only).
        self.generation = 0
        self._swept_at: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        if self.vault_path.is_file():
            try:
                loaded = json.loads(self.vault_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("entities"), dict):
                    self._data = loaded
                    if "next_index" not in self._data:
                        self._data["next_index"] = {}
                    self._sync_next_indices()
            except Exception:
                pass
        if self.cache_path.is_file():
            try:
                loaded_c = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded_c, dict):
                    self._block_cache = {str(k): str(v) for k, v in loaded_c.items()}
            except Exception:
                pass
        if self.restored_map_path.is_file():
            try:
                loaded_r = json.loads(self.restored_map_path.read_text(encoding="utf-8"))
                if isinstance(loaded_r, dict):
                    self._restored_to_masked = {str(k): str(v) for k, v in loaded_r.items()}
            except Exception:
                pass

    def _sync_next_indices(self) -> None:
        nxt: dict[str, int] = dict(self._data.get("next_index") or {})
        for tok in self._data.get("entities", {}):
            m = PLACEHOLDER_RE.fullmatch(tok)
            if m:
                ptype, idx = m.group(1), int(m.group(2))
                if idx + 1 > nxt.get(ptype, 1):
                    nxt[ptype] = idx + 1
        self._data["next_index"] = nxt

    def _save_vault(self) -> None:
        _atomic_write_json(self.vault_path, self._data, mode=0o600)

    def _save_cache(self) -> None:
        _atomic_write_json(self.cache_path, self._block_cache, mode=0o644)

    def _save_restored_map(self) -> None:
        _atomic_write_json(self.restored_map_path, self._restored_to_masked, mode=0o600)

    @property
    def entities(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._data["entities"].items()}

    def get_cached_block(self, raw_text: str) -> str | None:
        key = _sha256(raw_text)
        with self._lock:
            if key in self._restored_to_masked:
                return self._restored_to_masked[key]
            return self._block_cache.get(key)

    def put_cached_block(self, raw_text: str, masked_text: str) -> None:
        key = _sha256(raw_text)
        with self._lock:
            if key in self._block_cache:
                return  # frozen once written
            self._block_cache[key] = masked_text
            self._swept_at[key] = self.generation
            self._save_cache()

    def cached_block_needs_sweep(self, raw_text: str) -> bool:
        """True if the vault changed since this cached block was last swept (or since daemon start)."""
        with self._lock:
            return self._swept_at.get(_sha256(raw_text)) != self.generation

    def update_cached_block(self, raw_text: str, masked_text: str) -> None:
        """Replace a cached masked block after a re-sweep found values the vault learned later.

        The cache is otherwise frozen so history bytes stay stable; privacy wins over that.
        """
        key = _sha256(raw_text)
        with self._lock:
            if key in self._restored_to_masked:
                if self._restored_to_masked[key] != masked_text:
                    self._restored_to_masked[key] = masked_text
                    self._save_restored_map()
            elif self._block_cache.get(key) != masked_text:
                self._block_cache[key] = masked_text
                self._save_cache()
            self._swept_at[key] = self.generation

    def record_restored(self, restored_text: str, masked_text: str) -> None:
        """Record restored -> masked mapping so next turn's history matches original masked bytes."""
        if not restored_text or restored_text == masked_text:
            return
        key = _sha256(restored_text)
        with self._lock:
            if self._restored_to_masked.get(key) == masked_text:
                return
            self._restored_to_masked[key] = masked_text
            self._save_restored_map()

    def _find_matching_person_token(self, canonical: str, aliases: list[str]) -> str | None:
        """Unambiguous person linking reusing proxy.name_variants and proxy.names rules.

        Links a bare surname, honorific+surname, abbreviated Spanish name (e.g. Mª José Ferrer),
        name variant/diminutive, or initials to an existing vault person ONLY when exactly one
        person in the project vault matches. Otherwise returns None (separate placeholder).
        """
        persons = [
            (tok, entry)
            for tok, entry in self._data["entities"].items()
            if canonical_proxy_type(str(entry.get("type", ""))) == "PERSON"
            and isinstance(entry.get("canonical"), str)
            and entry["canonical"].strip()
        ]
        if not persons:
            return None

        # 1. Exact match on expanded normalized canonical or full-name alias
        cand_forms = [canonical] + [a for a in aliases if a != canonical]
        cand_expanded = [_norm_value("PERSON", expand_given_abbreviations(_strip_honorific(f))) for f in cand_forms if f.strip()]
        cand_full_set = {
            _norm_value("PERSON", expand_given_abbreviations(_strip_honorific(f)))
            for f in cand_forms
            if f.strip() and _is_full_person_name(expand_given_abbreviations(f))
        }

        for tok, entry in persons:
            ex_canon_raw = entry["canonical"].strip()
            ex_canon_norm = _norm_value("PERSON", expand_given_abbreviations(_strip_honorific(ex_canon_raw)))
            if ex_canon_norm and ex_canon_norm in cand_expanded:
                return tok
            ex_full_set = {
                _norm_value("PERSON", expand_given_abbreviations(_strip_honorific(a)))
                for a in (entry.get("aliases") or [])
                if isinstance(a, str) and a.strip() and _is_full_person_name(expand_given_abbreviations(a))
            }
            if ex_canon_norm and _is_full_person_name(expand_given_abbreviations(ex_canon_raw)):
                ex_full_set.add(ex_canon_norm)
            if cand_full_set and ex_full_set and (cand_full_set & ex_full_set):
                return tok

        # Prepare per-person word/nickname/given/initials index
        stripped = _strip_honorific(canonical)
        expanded = expand_given_abbreviations(stripped)
        cand_words = name_words(expanded, "PERSON")
        cand_word_set = set(cand_words)

        # 2. Multi-word name subset match (e.g. "Carlos Mendoza" <-> "Carlos Mendoza Ruiz",
        #    "Mª José Ferrer" -> "María José Ferrer") — requires >= 2 overlapping words & subset, unique match.
        if len(cand_word_set) >= 2:
            subset_matches: list[str] = []
            for tok, entry in persons:
                ex_exp = expand_given_abbreviations(_strip_honorific(entry["canonical"].strip()))
                ex_words = set(name_words(ex_exp, "PERSON"))
                if len(ex_words) >= 2 and (cand_word_set <= ex_words or ex_words <= cand_word_set):
                    if len(cand_word_set & ex_words) >= 2:
                        subset_matches.append(tok)
            if len(subset_matches) == 1:
                return subset_matches[0]
            if len(subset_matches) > 1:
                return None

            # 2b. Reverse single-word link: a bare surname or given name (e.g. "Sr. Mendoza") was seen
            #     in an earlier turn BEFORE the full name ("Carlos Mendoza Ruiz") was read.
            #     Link iff exactly one single-word vault person matches a word of this full name
            #     AND no other multi-word vault person already holds that word.
            single_rev_matches: list[str] = []
            for tok, entry in persons:
                ex_exp = expand_given_abbreviations(_strip_honorific(entry["canonical"].strip()))
                ex_words = name_words(ex_exp, "PERSON")
                if len(ex_words) != 1:
                    continue
                w = ex_words[0]
                if w in PERSON_STOPWORDS:
                    continue
                if w in cand_word_set:
                    # Ensure no other multi-word person in the vault already shares this word
                    other_multi = any(
                        otok != tok
                        and len(name_words(expand_given_abbreviations(_strip_honorific(oentry["canonical"].strip())), "PERSON")) >= 2
                        and w in name_words(expand_given_abbreviations(_strip_honorific(oentry["canonical"].strip())), "PERSON")
                        for otok, oentry in persons
                    )
                    if not other_multi:
                        single_rev_matches.append(tok)
            if len(single_rev_matches) == 1:
                return single_rev_matches[0]
            return None

        # 3. Initials: "C.M.R.", "CMR", or "C. Mendoza" — unique match only
        if _DOTTED_INITS_PAT.fullmatch(stripped) or _ALLCAPS_INITS_PAT.fullmatch(stripped):
            letters = "".join(c for c in fold(stripped).upper() if "A" <= c <= "Z")
            init_matches = [
                tok for tok, entry in persons
                if person_initials(entry["canonical"].strip()) == letters
            ]
            if len(init_matches) == 1:
                return init_matches[0]
            return None

        m_init_sn = _INITIAL_SURNAME_PAT.fullmatch(stripped)
        if m_init_sn:
            fl = fold(m_init_sn.group(1))
            sn = fold(m_init_sn.group(2))
            is_matches: list[str] = []
            for tok, entry in persons:
                ex_exp = expand_given_abbreviations(_strip_honorific(entry["canonical"].strip()))
                ex_words = name_words(ex_exp, "PERSON")
                ex_givens = extract_given_names(ex_exp)
                first_letters = {g[0] for g in ex_givens if g and " " not in g}
                if fl in first_letters and sn in ex_words[1:]:
                    is_matches.append(tok)
            if len(is_matches) == 1:
                return is_matches[0]
            return None

        # 4. Single-word mention (bare surname, honorific+surname like "Sr. Mendoza",
        #    given name, nickname, diminutive, or cross-lingual variant) — unique match ONLY.
        if len(cand_words) == 1:
            word = cand_words[0]
            if not word or word in PERSON_STOPWORDS:
                return None
            single_matches: set[str] = set()
            person_given: dict[str, tuple[str, ...]] = {}
            for tok, entry in persons:
                ex_exp = expand_given_abbreviations(_strip_honorific(entry["canonical"].strip()))
                ex_words = set(name_words(ex_exp, "PERSON"))
                ex_givens = tuple(g for g in extract_given_names(ex_exp) if " " not in g)
                person_given[tok] = ex_givens
                if word in ex_words:
                    single_matches.add(tok)
                elif word in extended_person_nicknames(ex_exp):
                    single_matches.add(tok)
                elif any(is_productive_diminutive(word, g) for g in ex_givens):
                    single_matches.add(tok)
            if not single_matches:
                single_matches = cross_lingual_diminutive_matches(word, person_given)
            if len(single_matches) == 1:
                return next(iter(single_matches))

        return None

    def _find_matching_token(self, ptype: str, canonical: str, aliases: list[str]) -> str | None:
        if ptype == "PERSON":
            return self._find_matching_person_token(canonical, aliases)

        target_canon = _norm_value(ptype, canonical)
        target_aliases = {_norm_value(ptype, a) for a in aliases if a}
        if target_canon:
            target_aliases.add(target_canon)

        for tok, entry in self._data["entities"].items():
            if "variant_of" in entry:
                continue  # exact-text variants never absorb other values
            existing_type = canonical_proxy_type(str(entry.get("type", "")))
            if existing_type != ptype:
                continue
            ex_canon = _norm_value(ptype, str(entry.get("canonical", "")))
            if ex_canon and ex_canon == target_canon:
                return tok
            ex_aliases = {
                _norm_value(ptype, a)
                for a in (entry.get("aliases") or [])
                if isinstance(a, str) and a
            }
            if ex_canon:
                ex_aliases.add(ex_canon)
            if target_aliases and ex_aliases and (target_aliases & ex_aliases):
                return tok
        return None

    def register_entity(
        self,
        entity_type: str,
        canonical: str,
        aliases: list[str] | None = None,
        *,
        gender: str | None = None,
        number: str | None = None,
    ) -> str:
        """Add or reuse an entity in the project vault and return its placeholder token."""
        ptype = canonical_proxy_type(entity_type)
        alias_list = [a for a in (aliases or []) if isinstance(a, str) and a.strip()]
        if canonical not in alias_list:
            alias_list.insert(0, canonical)

        with self._lock:
            existing = self._find_matching_token(ptype, canonical, alias_list)
            if existing is not None:
                entry = self._data["entities"][existing]
                cur_aliases = list(entry.get("aliases") or [])
                for a in alias_list:
                    if a not in cur_aliases:
                        cur_aliases.append(a)
                # Prefer a longer canonical for PERSON/COMPANY if existing is shorter
                if ptype in ("PERSON", "COMPANY") and len(canonical) > len(str(entry.get("canonical", ""))):
                    if entry.get("canonical") and entry["canonical"] not in cur_aliases:
                        cur_aliases.append(entry["canonical"])
                    entry["canonical"] = canonical
                before = (entry.get("canonical"), list(entry.get("aliases") or []))
                entry["aliases"] = cur_aliases
                if gender and not entry.get("gender"):
                    entry["gender"] = gender
                if number and not entry.get("number"):
                    entry["number"] = number
                if (entry.get("canonical"), cur_aliases) != before:
                    self.generation += 1
                self._save_vault()
                return existing

            idx = int(self._data["next_index"].get(ptype, 1))
            token = f"[{ptype}_{idx}]"
            while token in self._data["entities"]:
                idx += 1
                token = f"[{ptype}_{idx}]"
            self._data["next_index"][ptype] = idx + 1

            new_entry: dict[str, Any] = {
                "canonical": canonical,
                "aliases": alias_list,
                "type": ptype,
                "first_seen": date.today().isoformat(),
            }
            if gender:
                new_entry["gender"] = gender
            if number:
                new_entry["number"] = number
            self._data["entities"][token] = new_entry
            self.generation += 1
            self._save_vault()
            return token

    def register_variant(self, text: str, parent: str = "") -> str:
        """Placeholder for an exact surface form, e.g. the slug ``talleres-mirasierra`` of a known company.

        Restores to exactly ``text`` (so file paths in tool inputs keep working), is never merged
        with other values, and is typed ``OTHER_ID`` so person/company linking ignores it.
        The exact-text sweep only applies a variant inside paths, slugs and other identifiers.
        """
        with self._lock:
            for tok, entry in self._data["entities"].items():
                if "variant_of" in entry and entry.get("canonical") == text:
                    return tok
            idx = int(self._data["next_index"].get("OTHER_ID", 1))
            token = f"[OTHER_ID_{idx}]"
            while token in self._data["entities"]:
                idx += 1
                token = f"[OTHER_ID_{idx}]"
            self._data["next_index"]["OTHER_ID"] = idx + 1
            new_entry: dict[str, Any] = {
                "canonical": text,
                "aliases": [text],
                "type": "OTHER_ID",
                "variant_of": parent,
                "first_seen": date.today().isoformat(),
            }
            self._data["entities"][token] = new_entry
            self.generation += 1
            self._save_vault()
            return token

    def variants(self) -> dict[str, dict[str, Any]]:
        """Exact-text variant entries (``register_variant``)."""
        with self._lock:
            return {k: dict(v) for k, v in self._data["entities"].items() if "variant_of" in v}

    def merge_local_vault(
        self, masked_text: str, local_vault: dict[str, dict[str, Any]]
    ) -> tuple[str, dict[str, str]]:
        """Merge a per-call vault into this project vault and renumber placeholders in one pass."""
        if not local_vault:
            return masked_text, {}
        remap: dict[str, str] = {}
        with self._lock:
            for local_tok, entry in local_vault.items():
                if not isinstance(entry, dict):
                    continue
                canonical = str(entry.get("canonical", "")).strip()
                if not canonical:
                    continue
                existing = self._data["entities"].get(local_tok)
                if existing and "variant_of" in existing and existing.get("canonical") == entry.get("canonical"):
                    remap[local_tok] = local_tok
                    continue
                m = PLACEHOLDER_RE.fullmatch(local_tok)
                raw_type = str(entry.get("type") or (m.group(1) if m else "OTHER_ID"))
                aliases = entry.get("aliases") if isinstance(entry.get("aliases"), list) else []
                global_tok = self.register_entity(
                    raw_type,
                    canonical,
                    aliases,
                    gender=entry.get("gender"),
                    number=entry.get("number"),
                )
                remap[local_tok] = global_tok
        if not remap:
            return masked_text, {}
        rewritten = PLACEHOLDER_RE.sub(lambda match: remap.get(match.group(0), match.group(0)), masked_text)
        return rewritten, remap

    def list_public_entities(self, types: list[str] | None = None) -> list[dict[str, Any]]:
        """Return metadata-only entity list (never real values) for MCP vault_entities."""
        allowed = {canonical_proxy_type(t) for t in types} if types else None
        out: list[dict[str, Any]] = []
        with self._lock:
            for tok, entry in self._data["entities"].items():
                etype = canonical_proxy_type(str(entry.get("type", "")))
                if allowed and etype not in allowed:
                    continue
                out.append({
                    "placeholder": tok,
                    "type": etype,
                    "gender": entry.get("gender"),
                    "number": entry.get("number"),
                    "mentions": len(entry.get("aliases") or [1]),
                })
        return out


class VaultManager:
    """Manages per-project vaults and session->project registrations."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.vaults_dir = data_dir / "vaults"
        self.caches_dir = data_dir / "caches"
        self.sessions_path = data_dir / "sessions.json"
        self._lock = threading.RLock()
        self._vaults: dict[str, ProjectVault] = {}
        self._sessions: dict[str, dict[str, Any]] = {}
        self._load_sessions()

    def _load_sessions(self) -> None:
        if self.sessions_path.is_file():
            try:
                raw = json.loads(self.sessions_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    now = time.time()
                    self._sessions = {
                        k: v for k, v in raw.items()
                        if isinstance(v, dict) and now - float(v.get("ts", 0)) < SESSION_TTL_SECONDS
                    }
            except Exception:
                pass

    def _save_sessions(self) -> None:
        _atomic_write_json(self.sessions_path, self._sessions, mode=0o600)

    def register_session(self, session_id: str, cwd: str) -> dict[str, str]:
        root = find_project_root(cwd)
        pid = project_id_for_path(root)
        with self._lock:
            self._sessions[session_id] = {
                "project_id": pid,
                "project_root": str(root),
                "ts": time.time(),
            }
            self._save_sessions()
        # Ensure vault object is created/loaded (with the project folder name masked in paths)
        self.register_project(root)
        return {"session_id": session_id, "project_id": pid, "project_root": str(root)}

    def resolve_session(self, session_id: str | None) -> tuple[str, str] | None:
        if not session_id:
            return None
        with self._lock:
            rec = self._sessions.get(session_id)
            if not rec:
                return None
            if time.time() - float(rec.get("ts", 0)) >= SESSION_TTL_SECONDS:
                self._sessions.pop(session_id, None)
                self._save_sessions()
                return None
            return str(rec["project_id"]), str(rec["project_root"])

    def get_vault_for_path(self, path: str | Path) -> ProjectVault:
        root = find_project_root(path)
        pid = project_id_for_path(root)
        return self.get_vault_by_id(pid, str(root))

    def register_project(self, cwd: str | Path) -> ProjectVault:
        """Called by ``galerna-anon run`` before the agent starts.

        The project folder is often named after the client (``clientes/talleres-mirasierra``) and
        appears in the system prompt and every path before any document has taught the vault who
        the client is, so its name is masked inside paths from the first request.
        """
        root = find_project_root(cwd)
        vault = self.get_vault_by_id(project_id_for_path(root), str(root))
        if not vault.project_root:
            vault.project_root = str(root)
        name = root.name
        if len(name) >= 3 and any(ch.isalpha() for ch in name):
            vault.register_variant(name, "project_folder")
        return vault

    def get_vault_by_id(self, project_id: str, project_root: str = "") -> ProjectVault:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", project_id)
        with self._lock:
            if safe_id in self._vaults:
                return self._vaults[safe_id]
            vault = ProjectVault(
                project_id=safe_id,
                project_root=project_root,
                vault_path=self.vaults_dir / f"{safe_id}.json",
                cache_path=self.caches_dir / f"{safe_id}.blocks.json",
                restored_map_path=self.caches_dir / f"{safe_id}.restored.json",
            )
            self._vaults[safe_id] = vault
            return vault

    def resolve_vault(
        self,
        *,
        project_id: str | None = None,
        session_id: str | None = None,
        cwd: str | None = None,
    ) -> ProjectVault:
        """Resolve vault in DESIGN §3.4 order: path prefix -> SessionStart -> session fallback."""
        if project_id:
            return self.get_vault_by_id(project_id)
        if session_id:
            resolved = self.resolve_session(session_id)
            if resolved:
                return self.get_vault_by_id(resolved[0], resolved[1])
            return self.get_vault_by_id(f"sess_{_sha256(session_id)[:12]}")
        if cwd:
            return self.get_vault_for_path(cwd)
        return self.get_vault_by_id("default")

    def forget(self, project_path: str | Path | None = None, *, forget_all: bool = False) -> list[str]:
        removed: list[str] = []
        with self._lock:
            if forget_all:
                self._vaults.clear()
                self._sessions.clear()
                for d in (self.vaults_dir, self.caches_dir):
                    if d.is_dir():
                        for f in d.iterdir():
                            if f.is_file():
                                f.unlink()
                                removed.append(str(f))
                if self.sessions_path.is_file():
                    self.sessions_path.unlink()
                    removed.append(str(self.sessions_path))
                return removed

            pid = project_id_for_path(project_path or os.getcwd())
            self._vaults.pop(pid, None)
            for p in (
                self.vaults_dir / f"{pid}.json",
                self.caches_dir / f"{pid}.blocks.json",
                self.caches_dir / f"{pid}.restored.json",
            ):
                if p.is_file():
                    p.unlink()
                    removed.append(str(p))
            return removed
