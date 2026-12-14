"""The Colab bundle is complete (every module imports from it, every manifest a notebook needs is inside),
contains nothing but code and manifests, and is byte-for-byte reproducible."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ML = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_colab_bundle", ML / "scripts" / "make_colab_bundle.py")
bundle_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bundle_mod)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("bundle") / "b.zip"
    bundle_mod.build_bundle(out)
    return out


def test_bundle_is_reproducible(tmp_path, bundle):
    again = tmp_path / "again.zip"
    digest, _ = bundle_mod.build_bundle(again)
    assert digest == hashlib.sha256(bundle.read_bytes()).hexdigest()
    assert again.read_bytes() == bundle.read_bytes()


def test_bundle_holds_every_package_source_and_nothing_else(bundle):
    names = set(zipfile.ZipFile(bundle).namelist())
    expected = {"ml/" + p.relative_to(ML).as_posix() for p in (ML / "forgevision_ml").rglob("*.py") if "__pycache__" not in p.parts}
    assert expected <= names
    assert "ml/requirements.txt" in names and "ml/BUNDLE_CONTENTS.txt" in names
    for name in names:
        assert name.startswith(("ml/forgevision_ml/", "ml/manifests/", "ml/requirements.txt", "ml/BUNDLE_CONTENTS.txt")), name
        assert Path(name).suffix in {".py", ".yaml", ".yml", ".txt", ".typed"}, name
        assert not name.endswith((".pt", ".pth", ".zip", ".png", ".jpg", ".env")), name


def test_bundle_contents_listing_matches_the_files(bundle):
    with zipfile.ZipFile(bundle) as z:
        listing = z.read("ml/BUNDLE_CONTENTS.txt").decode().splitlines()
        assert len(listing) == len(z.namelist()) - 1
        for line in listing:
            digest, name = line.split("  ", 1)
            assert hashlib.sha256(z.read(name)).hexdigest() == digest


def test_every_manifest_a_notebook_uses_is_in_the_bundle(bundle):
    names = set(zipfile.ZipFile(bundle).namelist())
    used = set()
    for nb in (ML / "notebooks").glob("*.ipynb"):
        text = "".join("".join(c["source"]) for c in json.loads(nb.read_text())["cells"])
        used |= set(re.findall(r"manifests/[\w.-]+\.yaml", text))
    assert used, "no manifest references found in the notebooks"
    missing = sorted(m for m in used if f"ml/{m}" not in names)
    assert not missing, missing


def test_every_module_imports_from_the_extracted_bundle(tmp_path, bundle):
    with zipfile.ZipFile(bundle) as z:
        z.extractall(tmp_path)
    script = (
        "import importlib, pkgutil, sys\n"
        f"sys.path.insert(0, {str(tmp_path / 'ml')!r})\n"
        "import forgevision_ml\n"
        f"assert forgevision_ml.__file__.startswith({str(tmp_path)!r}), forgevision_ml.__file__\n"
        "mods = [m.name for m in pkgutil.walk_packages(forgevision_ml.__path__, 'forgevision_ml.')]\n"
        "for name in mods:\n"
        "    importlib.import_module(name)\n"
        "print(len(mods))\n"
    )
    # -I: isolated mode, so the repository's own ml/ directory cannot shadow the extracted copy.
    result = subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert int(result.stdout.strip().splitlines()[-1]) >= 20


def test_unexpected_file_types_stop_the_build(tmp_path):
    fake = tmp_path / "ml"
    (fake / "forgevision_ml").mkdir(parents=True)
    (fake / "manifests").mkdir()
    (fake / "requirements.txt").write_text("numpy\n")
    (fake / "forgevision_ml" / "__init__.py").write_text("")
    (fake / "forgevision_ml" / "weights.pt").write_bytes(b"x")
    with pytest.raises(bundle_mod.BundleError, match="weights.pt"):
        bundle_mod.build_bundle(tmp_path / "out.zip", ml_dir=fake)
