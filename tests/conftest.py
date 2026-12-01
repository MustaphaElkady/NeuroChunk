"""Hermetic synthetic tests: never discover the developer's real model cache."""
import pytest


@pytest.fixture(autouse=True)
def isolate_artifact_discovery(monkeypatch, tmp_path):
    # The production auditor deliberately discovers these paths automatically.
    # Synthetic tests must only see their own fixtures.
    for key in ("NEUROCHUNK_BGE_PATH", "NEUROCHUNK_ARTIFACT_ROOTS", "NEUROCHUNK_RUN_MANIFEST"):
        monkeypatch.delenv(key, raising=False)
    cache = tmp_path / "isolated-hf-cache"
    monkeypatch.setenv("HF_HOME", str(cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(cache / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
