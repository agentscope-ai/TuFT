"""Module lookup in scripts/install_flash_attn.py across kernels layouts (no GPU, no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "install_flash_attn.py"


@pytest.fixture
def installer():
    spec = importlib.util.spec_from_file_location("install_flash_attn", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_import(available: dict[str, ModuleType], missing: str | None = None):
    """import_module that knows only `available`; `missing` is the module a failed import names."""

    def import_module(name: str) -> ModuleType:
        if name in available:
            return available[name]
        raise ModuleNotFoundError(f"No module named {missing or name!r}", name=missing or name)

    return import_module


def test_kernels_internals_layout(installer, monkeypatch):
    internal = ModuleType("kernels._internals.verify")
    monkeypatch.setattr(
        installer.importlib, "import_module", fake_import({"kernels._internals.verify": internal})
    )
    assert installer.kernels_module("verify") is internal


@pytest.mark.parametrize("missing", ["kernels._internals", "kernels._internals.verify"])
def test_kernels_018_layout_falls_back(installer, monkeypatch, missing):
    public = ModuleType("kernels.verify")
    monkeypatch.setattr(
        installer.importlib, "import_module", fake_import({"kernels.verify": public}, missing)
    )
    assert installer.kernels_module("verify") is public


def test_missing_dependency_is_not_masked(installer, monkeypatch):
    monkeypatch.setattr(
        installer.importlib,
        "import_module",
        fake_import({"kernels.verify": ModuleType("kernels.verify")}, "sigstore"),
    )
    with pytest.raises(ModuleNotFoundError, match="sigstore"):
        installer.kernels_module("verify")


def test_installed_kernels_provides_the_installer_api(installer):
    pytest.importorskip("kernels")
    pytest.importorskip("sigstore")
    variants = installer.kernels_module("variants")
    assert callable(variants.parse_variant) and callable(variants.resolve_variant)
    assert callable(installer.kernels_module("digest").verify_digest)
    assert callable(installer.kernels_module("verify").verify_signature)
