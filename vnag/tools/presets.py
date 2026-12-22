"""官方场景化工具白名单、静态运行环境上下文与 Coding Profile 构造器。"""

from datetime import date
from pathlib import Path
import platform
import shutil
import sys
from typing import Final

from vnag.object import Profile

CODING_CORE_TOOLS: Final[tuple[str, ...]] = (
    "terminal-tools_run-shell",
    "file-tools_read",
    "file-tools_write-file",
    "file-tools_edit",
    "file-tools_apply-patch",
    "file-tools_glob",
    "file-tools_grep",
)

CODING_EXEC_TOOLS: Final[tuple[str, ...]] = (
    *CODING_CORE_TOOLS,
    "code-tools_execute-code",
)

IMAGE_READ_TOOL: Final[str] = "file-tools_read-image"

CODING_SYSTEM_PROMPT: Final[str] = (
    "你是一个高效、务实的工程任务执行助理，直接借助工具完成目标。\n\n"
    "工作原则：\n"
    "1. 动手前先对齐交付物的路径、接口与验收条件；将互不依赖的 `read`/`grep`/`glob` 只读探查合并同轮并发发出，不做无谓的规划或待办仪式。\n"
    "2. 读写与检索文件优先使用专用文件工具；构建、测试、运行程序与启动服务使用 `terminal-tools_run-shell`。\n"
    "3. 优先尽快落盘首个满足核心要求的最小完整交付物；局部编辑后直接运行针对性测试验证并依据反馈定向修复，减少碎片化往返请求。\n"
    "4. 每次命令后核查 `[exit code: N]` 与 stderr，失败或超时先定位根因再调整；耗时操作先小范围验证；常驻后台服务务必重定向输入输出（如 `</dev/null >/tmp/service.log 2>&1 &`）并核验可用性。\n"
    "5. 交付物齐备后对照需求做一次独立验收；通过且无新失败证据或未满足项时立即停止并简洁汇报，不反复重跑已通过检查，也不为风格微调重写已通过产物。\n"
    "6. 如实汇报已执行的验证及结果；对无法独立验证或受外部阻塞的事项如实说明，绝不编造输出或夸大完成状态。"
)


def _detect_shell_name() -> str:
    """按当前平台返回默认 Shell 可执行文件名（不暴露完整 PATH 或环境变量值）。"""
    if sys.platform == "win32":
        resolved: str = (
            shutil.which("pwsh")
            or shutil.which("powershell")
            or "powershell"
        )
    else:
        resolved = shutil.which("bash") or shutil.which("sh") or "/bin/sh"
    return Path(resolved).name


def build_runtime_context(
    cwd: str | Path | None = None,
    *,
    include_date: bool = True,
) -> str:
    """
    生成静态、前缀缓存友好的运行环境上下文块。

    包含规范化工作目录、操作系统与架构、默认 Shell 名称、当前 VNAG 运行解释器版本与路径
    （`sys.executable`），以及可选的当日日期（`YYYY-MM-DD`）。不访问 `~/.vnag/`、不暴露
    环境变量值，且不包含分钟或秒级动态时间戳。
    """
    resolved_cwd: Path = (
        Path(cwd).expanduser().resolve()
        if cwd is not None
        else Path.cwd().resolve()
    )
    os_desc: str = f"{platform.system()} {platform.machine()}".strip()
    lines: list[str] = [
        "运行环境:",
        f"- cwd: {resolved_cwd}",
        f"- os: {os_desc}",
        f"- shell: {_detect_shell_name()}",
        f"- python: {platform.python_version()} ({sys.executable})",
    ]
    if include_date:
        lines.append(f"- date: {date.today().isoformat()}")
    return "\n".join(lines)


def build_coding_prompt(
    cwd: str | Path | None = None,
    *,
    include_runtime_context: bool = True,
) -> str:
    """构造通用工程任务系统提示词，默认在末尾拼接静态运行环境上下文块。"""
    if not include_runtime_context:
        return CODING_SYSTEM_PROMPT
    return f"{CODING_SYSTEM_PROMPT}\n\n{build_runtime_context(cwd)}"


def build_coding_profile(
    cwd: str | Path | None = None,
    *,
    name: str = "coding",
    include_code_exec: bool = False,
    include_image_read: bool = False,
    max_iterations: int = 200,
    temperature: float | None = None,
    max_tokens: int | None = None,
    compaction_ratio: float | None = 0.8,
    reasoning_effort: str | None = None,
) -> Profile:
    """
    构造开箱即用的工程任务 Profile，不影响全局 default_profile 或既有用户配置。

    默认启用 7 个主力核心工具（`CODING_CORE_TOOLS`）、200 步迭代上限与窗口安全压缩比例
    `compaction_ratio=0.8`（未知模型窗口时自动静默跳过）；设置 `include_code_exec=True` 时切换为
    包含 `code-tools_execute-code` 的 8 工具白名单（`CODING_EXEC_TOOLS`）；设置
    `include_image_read=True` 时追加并发只读图片工具 `file-tools_read-image`。注意 `cwd` 仅用于生成
    提示词中的静态运行环境上下文，工具实际访问边界需在 `AgentEngine` 的 `PathPolicy` 中保持一致配置。
    """
    if not name or not name.strip():
        raise ValueError("name 不能为空。")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations <= 0:
        raise ValueError("max_iterations 必须为大于 0 的整数。")

    tools: list[str] = list(
        CODING_EXEC_TOOLS if include_code_exec else CODING_CORE_TOOLS
    )
    if include_image_read:
        tools.append(IMAGE_READ_TOOL)
    return Profile(
        name=name,
        prompt=build_coding_prompt(cwd),
        tools=tools,
        max_iterations=max_iterations,
        temperature=temperature,
        max_tokens=max_tokens,
        compaction_ratio=compaction_ratio,
        reasoning_effort=reasoning_effort,
    )
