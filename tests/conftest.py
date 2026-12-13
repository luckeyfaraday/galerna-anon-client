"""Global test isolation: never touch the real user profile on Windows, Linux, or macOS."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

_REAL_HOME = Path.home()
_REAL_HF_CACHE = os.environ.get("HF_HUB_CACHE") or str(_REAL_HOME / ".cache" / "huggingface" / "hub")
_REAL_EASYOCR = os.environ.get("EASYOCR_MODULE_PATH") or str(_REAL_HOME / ".EasyOCR")
_REPO_SRC = str(Path(__file__).resolve().parent.parent / "src")
_REAL_USER_BASE = os.environ.get("PYTHONUSERBASE") or str(_REAL_HOME / ".local")


@pytest.fixture(autouse=True)
def _isolate_user_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point HOME, USERPROFILE, APPDATA, LOCALAPPDATA, and XDG_* at tmp_path for every test."""
    fake_home = tmp_path / "_home"
    fake_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("APPDATA", str(fake_home / "AppData" / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(fake_home / "AppData" / "Local"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(fake_home / ".local" / "share"))
    # Keep read-only model caches and Python package imports reachable for subprocess tests
    monkeypatch.setenv("HF_HUB_CACHE", _REAL_HF_CACHE)
    monkeypatch.setenv("EASYOCR_MODULE_PATH", _REAL_EASYOCR)
    monkeypatch.setenv("PYTHONUSERBASE", _REAL_USER_BASE)
    existing_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{_REPO_SRC}{os.pathsep}{existing_pp}" if existing_pp else _REPO_SRC)
