"""Unit tests for ProjectVault and VaultManager (0600 permissions, renumbering, anti-surname-merge, caches)."""
from __future__ import annotations

import stat
import sys
from pathlib import Path

from galerna_anon.vault import VaultManager


def test_vault_0600_and_persistence(tmp_path: Path) -> None:
    mgr = VaultManager(tmp_path / "data")
    v = mgr.get_vault_by_id("prj_test1", "/tmp/proj")
    tok = v.register_entity("PERSON", "Carlos Mendoza Ruiz", ["Carlos Mendoza Ruiz", "Sr. Mendoza"], gender="M", number="SG")
    assert tok == "[PERSON_1]"
    assert v.vault_path.is_file()
    if sys.platform != "win32":
        mode = stat.S_IMODE(v.vault_path.stat().st_mode)
        assert mode == 0o600

    # Reload from disk
    mgr2 = VaultManager(tmp_path / "data")
    v2 = mgr2.get_vault_by_id("prj_test1", "/tmp/proj")
    assert "[PERSON_1]" in v2.entities
    assert v2.entities["[PERSON_1]"]["canonical"] == "Carlos Mendoza Ruiz"


def test_merge_local_vault_renumbering_and_bare_surname_isolation(tmp_path: Path) -> None:
    mgr = VaultManager(tmp_path / "data")
    v = mgr.get_vault_by_id("prj_merge")

    # First call: Juan García López + DNI
    t1, remap1 = v.merge_local_vault(
        "El cliente [PERSON_1] con DNI [TAX_ID_1].",
        {
            "[PERSON_1]": {"canonical": "Juan García López", "aliases": ["Juan García López", "Sr. García"], "type": "PERSON"},
            "[TAX_ID_1]": {"canonical": "12345678Z", "aliases": ["12345678Z"], "type": "TAX_ID"},
        },
    )
    assert t1 == "El cliente [PERSON_1] con DNI [TAX_ID_1]."
    assert remap1 == {"[PERSON_1]": "[PERSON_1]", "[TAX_ID_1]": "[TAX_ID_1]"}

    # Second call: María García Pérez (same surname!) must NOT merge with Juan García López;
    # Juan García López repeated as [PERSON_2] in local call MUST merge back to [PERSON_1].
    t2, remap2 = v.merge_local_vault(
        "[PERSON_1] y [PERSON_2] firmaron.",
        {
            "[PERSON_1]": {"canonical": "María García Pérez", "aliases": ["María García Pérez", "Sra. García"], "type": "PERSON"},
            "[PERSON_2]": {"canonical": "Juan García López", "aliases": ["Juan García López"], "type": "PERSON"},
        },
    )
    assert remap2["[PERSON_1]"] == "[PERSON_2]"
    assert remap2["[PERSON_2]"] == "[PERSON_1]"
    # Simultaneous regex pass must not double-rewrite [PERSON_1] -> [PERSON_2] -> [PERSON_1]!
    assert t2 == "[PERSON_2] y [PERSON_1] firmaron."


def test_block_cache_frozen_and_restored_map(tmp_path: Path) -> None:
    mgr = VaultManager(tmp_path / "data")
    v = mgr.get_vault_by_id("prj_cache")
    v.put_cached_block("Hola Juan", "Hola [PERSON_1]")
    # Frozen once written
    v.put_cached_block("Hola Juan", "Hola [PERSON_99]")
    assert v.get_cached_block("Hola Juan") == "Hola [PERSON_1]"

    # Restored -> masked takes precedence for assistant history
    v.record_restored("Estimado Sr. García, adjunto su contrato.", "Estimado Sr. [PERSON_1], adjunto su contrato.")
    assert v.get_cached_block("Estimado Sr. García, adjunto su contrato.") == "Estimado Sr. [PERSON_1], adjunto su contrato."


def test_session_registration_and_resolution(tmp_path: Path) -> None:
    mgr = VaultManager(tmp_path / "data")
    proj = tmp_path / "myproj"
    proj.mkdir()
    info = mgr.register_session("sess-abc-123", str(proj))
    v = mgr.resolve_vault(session_id="sess-abc-123")
    assert v.project_id == info["project_id"]


def test_unambiguous_honorific_surname_and_variant_linking(tmp_path: Path) -> None:
    mgr = VaultManager(tmp_path / "data")
    v = mgr.get_vault_by_id("prj_link")

    # 1. Single Mendoza in vault: "Sr. Mendoza" and "Mendoza" link to Carlos Mendoza Ruiz
    tok_carlos = v.register_entity("PERSON", "Carlos Mendoza Ruiz", ["Carlos Mendoza Ruiz"])
    assert v.register_entity("PERSON", "Sr. Mendoza", ["Sr. Mendoza"]) == tok_carlos
    assert v.register_entity("PERSON", "Mendoza", ["Mendoza"]) == tok_carlos

    # 2. "Mª José Ferrer" links to "María José Ferrer"
    tok_mj = v.register_entity("PERSON", "María José Ferrer", ["María José Ferrer"])
    assert tok_mj != tok_carlos
    assert v.register_entity("PERSON", "Mª José Ferrer", ["Mª José Ferrer"]) == tok_mj

    # 3. With a SECOND Mendoza in the vault, bare "Sr. Mendoza" stays separate!
    v2 = mgr.get_vault_by_id("prj_ambig")
    t1 = v2.register_entity("PERSON", "Carlos Mendoza Ruiz", ["Carlos Mendoza Ruiz"])
    t2 = v2.register_entity("PERSON", "Elena Mendoza Gil", ["Elena Mendoza Gil"])
    assert t1 != t2
    t3 = v2.register_entity("PERSON", "Sr. Mendoza", ["Sr. Mendoza"])
    assert t3 not in (t1, t2)

    # 4. Reverse order: "Sr. Mendoza" seen FIRST (e.g. user prompt), then "Carlos Mendoza Ruiz" read from file
    v3 = mgr.get_vault_by_id("prj_reverse")
    tr1 = v3.register_entity("PERSON", "Mendoza", ["Mendoza"])
    tr2 = v3.register_entity("PERSON", "Carlos Mendoza Ruiz", ["Carlos Mendoza Ruiz"])
    assert tr2 == tr1
    assert v3.entities[tr1]["canonical"] == "Carlos Mendoza Ruiz"
