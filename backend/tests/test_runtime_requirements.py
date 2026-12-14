"""Every third-party module imported by the API must be a runtime dependency.

Regression test: ``httpx`` was imported by app/reasoning/providers.py but listed only in
requirements-dev.txt. Tests passed (the dev install had it) while the Docker image, which installs
requirements.txt only, crashed on startup with ModuleNotFoundError.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]

# Import name -> distribution name, where they differ.
IMPORT_TO_DIST = {
    "PIL": "pillow",
    "yaml": "pyyaml",
    "sqlalchemy": "sqlalchemy",
    "pydantic_settings": "pydantic-settings",
    "psycopg": "psycopg",
    "multipart": "python-multipart",
    "sklearn": "scikit-learn",
}
# Provided transitively by a pinned runtime dependency.
TRANSITIVE = {"pydantic": "fastapi", "starlette": "fastapi"}
# Optional: installed by the ML layer of the image (INSTALL_ML=1). Only modules the API imports lazily
# (inside functions, guarded) may be listed here; a module-level import of any of them is a startup crash
# in the API-only image, which test_optional_ml_modules_are_never_imported_at_module_level enforces.
OPTIONAL_ML = {"torch", "torchvision", "sklearn", "forgevision_ml", "mlflow"}


def _pinned(path: Path) -> set[str]:
    names = set()
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        names.add(re.split(r"[\[=<>~!; ]", line, maxsplit=1)[0].lower())
    return names


def _module_level_imports(tree: ast.Module) -> set[str]:
    mods: set[str] = set()
    for node in tree.body:  # statements at module level only, not inside functions
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def _top_level_imports() -> set[str]:
    mods: set[str] = set()
    for py in (BACKEND / "app").rglob("*.py"):
        tree = ast.parse(py.read_text(), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods.add(node.module.split(".")[0])
    return mods


def test_runtime_imports_are_in_requirements_txt() -> None:
    pinned = _pinned(BACKEND / "requirements.txt")
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    missing = []
    for mod in sorted(_top_level_imports() - stdlib - {"app"} - OPTIONAL_ML):
        dist = IMPORT_TO_DIST.get(mod, mod).lower().replace("_", "-")
        if dist in pinned or TRANSITIVE.get(mod, "") in pinned:
            continue
        missing.append(mod)
    assert not missing, f"imported by backend/app but not pinned in backend/requirements.txt: {missing}"


def test_optional_ml_modules_are_never_imported_at_module_level() -> None:
    """The API-only image (INSTALL_ML=0) must start; ML modules may only be imported lazily."""
    offenders = []
    for py in (BACKEND / "app").rglob("*.py"):
        found = _module_level_imports(ast.parse(py.read_text(), filename=str(py))) & OPTIONAL_ML
        if found:
            offenders.append(f"{py.relative_to(BACKEND)}: {sorted(found)}")
    assert not offenders, f"module-level import of optional ML packages: {offenders}"
