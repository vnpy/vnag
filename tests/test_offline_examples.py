import ast
import os
from pathlib import Path
import subprocess
import sys
from typing import Final

import pytest


ROOT: Final[Path] = Path(__file__).resolve().parents[1]
EXAMPLES: Final[Path] = ROOT / "examples"


@pytest.mark.parametrize(
    ("script", "arguments", "expected"),
    [
        (
            "gateway/run_gateway_offline.py", (),
            ("invoke: 你好", "Delta: 你\nDelta: 好\nDelta: stop", "ToolCall.parse_error:", "JSON 解析失败"),
        ),
        (
            "tool/run_local_tool_offline.py", (),
            ('"type": "integer"', "concurrency_safe=True", "is_error=False 42.0", "is_error=True", "份数必须大于零"),
        ),
        (
            "agent/run_fork_and_effort.py", (),
            ("effort=low", "parent_id=", "effort=high", "凭据文件名规则已拦截"),
        ),
        (
            "agent/run_compaction_and_spill_offline.py", (),
            (
                "报告开头 ... 报告结尾", "Full output stored at:", "Use read or grep", "报告权限 read=True write=False",
                "已剪枝=['导出甲']", "已剪枝=['导出甲', '导出乙']",
                "summary=已导出两份报告 offset=", "持久化 agent.messages=15 条，报告数=2",
                "出站窗口=3 条", "summary=已复核两份报告 offset=13",
            ),
        ),
        (
            "agent/run_policy_and_approval_offline.py", (),
            (
                "note.txt read=True write=True", "../outside.txt read=False write=False",
                "connect_demo.json read=False write=False", ".vnag/mcp_config.json read=False write=False",
                "read_only write → deny", "read_only write.is_error=True 回答=中文 文件存在=False",
                "ask write → ask", "ask_user: 用什么语言回复？", "auto_edits write → allow",
                "auto_edits write.is_error=False 回答=中文 文件存在=True", "full_auto write → allow",
            ),
        ),
        (
            "agent/run_background_tasks_offline.py", (),
            ("A 已受理 #1", "B 已受理 #2", "#2 已完成 建议保留旧配置", "#1 已完成 已更新配置", "limit=10"),
        ),
        (
            "agent/run_multi_model_subagent.py", ("--offline",),
            (
                "已查询两个候选网关的模型", "综合多模型并行圆桌意见",
                "risk_model/deepseek-reasoner", "exec_model/claude-sonnet", "裁决",
            ),
        ),
        (
            "cli/run_headless_cli_offline.py", (),
            ("未能写入笔记。", "已保存笔记。"),
        ),
        (
            "acp/run_acp_stdio_offline.py", (),
            (
                "initialize 1", "session/new ", "session/update", "agent_message_chunk",
                "你好，", "ACP！", 'session/prompt {"stopReason": "end_turn"}',
            ),
        ),
    ],
)
def test_offline_example(
    tmp_path: Path, script: str, arguments: tuple[str, ...], expected: tuple[str, ...],
) -> None:
    fake_home = tmp_path / "home"
    fake_cwd = tmp_path / "workspace"
    fake_home.mkdir()
    fake_cwd.mkdir()
    env = dict(os.environ, HOME=str(fake_home), USERPROFILE=str(fake_home), PYTHONPATH=str(ROOT), PYTHONUTF8="1")
    if os.name == "nt":
        env["HOMEDRIVE"], env["HOMEPATH"] = os.path.splitdrive(str(fake_home))

    result = subprocess.run(
        [sys.executable, str(EXAMPLES / script), *arguments],
        cwd=fake_cwd, env=env, capture_output=True, encoding="utf-8", timeout=30, check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert not (fake_home / ".vnag").exists()
    assert not (fake_cwd / ".vnag").exists()
    for fragment in expected:
        assert fragment in result.stdout, result.stdout

    if script == "cli/run_headless_cli_offline.py":
        assert result.stdout.splitlines() == list(expected)
        assert "无头模式已拒绝工具 [write]" in result.stderr
        assert "read_only 文件存在=False status=completed exit_code=0" in result.stderr
        assert "auto_edits 文件存在=True status=completed exit_code=0" in result.stderr


def test_gui_example_imports_without_loading_qt() -> None:
    path = EXAMPLES / "gui" / "run_chat_gui.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    imports = {(node.module, alias.name) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert ("vnag.gui.qt", "create_qapp") in imports
    assert ("vnag.gui.window", "MainWindow") in imports
    assert "vnag.ui" not in source
