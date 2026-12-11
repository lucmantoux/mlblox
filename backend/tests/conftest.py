"""Test setup: each test writes its cache into a temporary folder."""

import pytest


@pytest.fixture(autouse=True)
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MLBLOX_CACHE", str(tmp_path / "cache"))
