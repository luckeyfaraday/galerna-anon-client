"""Regression checks for the local administration and file boundaries."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from galerna_anon.config import DaemonConfig, default_config_dir
from galerna_anon.daemon import create_app
from galerna_anon.local_access import HEADER, local_headers
from galerna_anon.setup_cmds import _merge_hooks_json

BASE = "http://127.0.0.1:8742"


def test_api_is_local_and_authenticated(tmp_path):
    with TestClient(create_app(DaemonConfig(data_dir=tmp_path)), base_url=BASE) as c:
        assert c.get("/health").is_success
        assert c.get("/api/status").status_code == 403
        assert c.get("/api/status", headers={HEADER: "invalid"}).status_code == 403
        h = local_headers(BASE)
        assert c.get("/api/status", headers=h).is_success
        assert c.get("/health", headers={"Host": "invalid.example"}).status_code == 400
        assert c.get("/api/status", headers={**h, "Origin": "https://example.org"}).status_code == 403
        assert c.get("/anthropic/api/hello", headers=h).status_code == 403
        if __import__("os").name == "posix":
            assert (default_config_dir() / "local.key").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("address", ["https://example.org:443", "http://localhost@invalid.example:8742"])
def test_keys_stay_local(address):
    with pytest.raises(ValueError):
        local_headers(address)


def test_no_outside_reads_or_replacements(tmp_path):
    proj = tmp_path / "matter"
    proj.mkdir()
    (tmp_path / "outside.txt").write_text("outside")
    (proj / "draft.txt").write_text("test")
    (proj / "old.txt").write_text("original")
    with TestClient(create_app(DaemonConfig(data_dir=tmp_path / "data", enable_gliner=False)), base_url=BASE) as c:
        def post(operation, **kw):
            return c.post("/api/"+operation+"/file", headers=local_headers(BASE), json={"cwd": str(proj), **kw})
        assert post("anonymize", path="../outside.txt").status_code == 403
        assert post("restore", src="../outside.txt", dest="new.txt").status_code == 403
        assert post("restore", src="draft.txt", dest="old.txt").status_code == 409
        assert (proj / "old.txt").read_text() == "original"
        try:
            (proj / ".galerna-anon").symlink_to(tmp_path, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks unavailable")
        assert post("anonymize", path="draft.txt").status_code == 403
        assert not (tmp_path / "shadow").exists()


@pytest.mark.parametrize("value", ['{', '[]', '{"hooks":false}'])
def test_preserve_invalid_user_settings(tmp_path, value):
    path = tmp_path / "settings.json"
    path.write_text(value)
    with pytest.raises(ValueError):
        _merge_hooks_json(path)
    assert path.read_text() == value
