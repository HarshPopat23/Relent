"""Every package the code imports must be declared, in both dependency files."""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = [
    *ROOT.glob("*.py"),
    *(ROOT / "core").glob("*.py"),
    *(ROOT / "utils").glob("*.py"),
]
LOCAL = {"core", "utils", "tests"} | {path.stem for path in ROOT.glob("*.py")}
PACKAGE_FOR_MODULE = {
    "dotenv": "python-dotenv",
    "cv2": "opencv-python-headless",
    "PIL": "pillow",
}


def declared(text):
    names = re.findall(r'^\s*"?([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?>=', text, re.M)
    return {name.lower().replace("_", "-") for name in names}


def imported_modules():
    modules = set()
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules.add(node.module.split(".")[0])
    return modules - LOCAL - set(sys.stdlib_module_names)


def test_imported_packages_are_declared():
    needed = {
        PACKAGE_FOR_MODULE.get(module, module).lower().replace("_", "-")
        for module in imported_modules()
    }
    requirements = declared((ROOT / "requirements.txt").read_text(encoding="utf-8"))
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    runtime = pyproject.split("\ndependencies = [", 1)[1].split("\n]", 1)[0]
    assert needed - requirements == set()
    assert needed - declared(runtime) == set()


def test_env_example_has_no_settings_the_code_ignores():
    names = re.findall(
        r"^([A-Z][A-Z0-9_]*)=", (ROOT / ".env.example").read_text(encoding="utf-8"), re.M
    )
    code = "\n".join(path.read_text(encoding="utf-8") for path in SOURCES)
    assert [name for name in names if f'"{name}"' not in code] == []
