"""Shipped dataset manifests parse and carry a licence field. No dataset files are required."""

from pathlib import Path

import pytest

from forgevision_ml.data.manifest import load_manifest

MANIFEST_DIR = Path(__file__).resolve().parents[1] / "manifests"


@pytest.mark.parametrize("name", ["neu_det.yaml", "mvtec_ad.yaml", "kolektorsdd2.yaml"])
def test_manifest_loads_with_licence(name):
    manifest = load_manifest(MANIFEST_DIR / name)
    assert manifest.license
    assert manifest.synthetic is False


def test_restricted_licences_are_flagged():
    assert load_manifest(MANIFEST_DIR / "mvtec_ad.yaml").is_restricted_license
    assert load_manifest(MANIFEST_DIR / "kolektorsdd2.yaml").is_restricted_license


def test_unverified_licence_is_not_presented_as_open():
    neu = load_manifest(MANIFEST_DIR / "neu_det.yaml")
    assert neu.license.startswith("UNVERIFIED")
