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
    "gui": {"core", "gateways"},
    "tui": {"core", "cli"},
    "acp": {"core", "cli", "gateways"},
    "cli": {"core", "gateways"},
}

# 只保留现有文件依赖的具体模块，禁止同文件顺带引入其他越层实现。
_EXCEPTIONS: Final[dict[str, set[str]]] = {
    "__main__.py": {"gui.window", "gui.widget", "gui.factory", "gui.qt"},
    "agent.py": {"tools.history_tools", "tools.subagent_tools"},
    "engine.py": {"tools.history_tools", "tools.subagent_tools"},
    "acp/updates.py": {"tools.subagent_tools"},
    "cli/entry.py": {"acp.cli"},
    "cli/app.py": {"tui.app"},
    "gui/composer.py": {"tui.commands"},
    "gui/widget.py": {"tui.commands"},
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
