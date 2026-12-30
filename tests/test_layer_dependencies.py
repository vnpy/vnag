import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path
from typing import Final


_ROOT: Final = Path(__file__).resolve().parents[1] / "vnag"
_ALLOWED: Final[dict[str, set[str]]] = {
    "core": set(),
    "gateways": {"core"},
    "tools": {"core"},
    "host": {"core", "gateways"},
    "gui": {"core", "gateways", "host"},
    "tui": {"core", "host"},
    "acp": {"core", "host", "gateways"},
    "cli": {"core", "host"},
}

# 仅保留两个入口组合根的延迟导入，禁止核心或宿主反向依赖工具实现。
_EXCEPTIONS: Final[dict[str, set[str]]] = {
    "__main__.py": {"gui.launcher"},
    "cli/entry.py": {"acp.cli", "tui.app"},
}


def _imports(path: Path) -> Iterator[tuple[int, str]]:
    package = ".".join(("vnag", *path.relative_to(_ROOT).parent.parts))
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            if module == "vnag":
                for alias in node.names:
                    yield node.lineno, f"vnag.{alias.name}"
            else:
                yield node.lineno, module


def test_layer_dependencies() -> None:
    violations: list[str] = []
    for path in sorted(_ROOT.rglob("*.py")):
        relative = path.relative_to(_ROOT)
        source = relative.parts[0] if relative.parent.parts else "core"
        for line, module in _imports(path):
            if not module.startswith("vnag."):
                continue

            name = module.removeprefix("vnag.")
            root = name.partition(".")[0]
            target = root if (_ROOT / root).is_dir() else "core"
            if source == target or target in _ALLOWED[source]:
                continue

            if name not in _EXCEPTIONS.get(relative.as_posix(), set()):
                violations.append(f"{relative}:{line} {source} -> {module}")

    assert not violations, "禁止跨层导入：\n" + "\n".join(violations)


def _is_private_segment(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _has_private_module_segment(module: str) -> bool:
    if not module.startswith("vnag."):
        return False
    return any(_is_private_segment(part) for part in module.removeprefix("vnag.").split("."))


def _find_cross_file_private_imports(root: Path) -> list[str]:
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        package = ".".join(("vnag", *relative.parent.parts))
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _has_private_module_segment(alias.name):
                        violations.append(f"{relative.as_posix()}:{node.lineno} import {alias.name}")
                continue
            if not isinstance(node, ast.ImportFrom):
                continue

            raw_target = "." * node.level + (node.module or "")
            try:
                target = resolve_name(raw_target, package)
            except (ImportError, ValueError):
                violations.append(f"{relative.as_posix()}:{node.lineno} 越界相对导入 {raw_target}")
                continue

            if target != "vnag" and not target.startswith("vnag."):
                continue

            private_module = _has_private_module_segment(target)
            for alias in node.names:
                if private_module or _is_private_segment(alias.name):
                    violations.append(f"{relative.as_posix()}:{node.lineno} from {target} import {alias.name}")
    return violations


def test_no_cross_file_private_imports() -> None:
    violations = _find_cross_file_private_imports(_ROOT)
    assert not violations, "禁止跨文件导入私有符号：\n" + "\n".join(violations)


def test_cross_file_private_import_gate_cases(tmp_path: Path) -> None:
    package = tmp_path / "vnag"
    package.mkdir(parents=True)
    (package / "sample.py").write_text(
        "from . import __version__\n"
        "from vnag.foo import x as _y\n"
        "import vnag.foo\n"
        "from . import _x\n"
        "from vnag.foo import _x as y\n"
        "import vnag._secret_mod\n"
        "from vnag._secret_mod import y\n"
        "from .. import _escape\n",
        encoding="utf-8",
    )
    assert _find_cross_file_private_imports(package) == [
        "sample.py:4 from vnag import _x",
        "sample.py:5 from vnag.foo import _x",
        "sample.py:6 import vnag._secret_mod",
        "sample.py:7 from vnag._secret_mod import y",
        "sample.py:8 越界相对导入 ..",
    ]
