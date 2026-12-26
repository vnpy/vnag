"""分层剪贴板复制与 Markdown 代码块提取工具（本机原生优先 + OSC 52 远程兜底）。"""

from contextlib import suppress
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Final

# 匹配 Markdown 围栏代码块（提取首行信息串之后的正文）
_CODE_FENCE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"```[^\n]*\n(.*?)```",
    re.DOTALL,
)

# 原生剪贴板子进程调用超时上限（秒），避免异常桌面环境阻塞后台线程
_CLIPBOARD_TIMEOUT_SECONDS: Final[float] = 1.5


def extract_code_blocks(markdown_text: str) -> list[str]:
    """按出现顺序提取 Markdown 文本中的围栏代码块正文。"""
    return [
        match.group(1).rstrip("\n")
        for match in _CODE_FENCE_PATTERN.finditer(markdown_text)
    ]


def is_remote_session() -> bool:
    """判断当前进程是否运行在 SSH 远程终端会话中。"""
    return bool(
        os.environ.get("SSH_CONNECTION")
        or os.environ.get("SSH_CLIENT")
        or os.environ.get("SSH_TTY")
    )


def copy_text(text: str, *, app: Any = None) -> tuple[bool, str]:
    """
    采用分层策略复制文本至剪贴板，返回 `(是否发出复制, 渠道说明)`。

    本地终端优先写入系统原生剪贴板并同步尝试 OSC 52；远程 SSH 会话优先经 Textual OSC 52 投递；
    macOS Terminal.app 等不支持 OSC 52 的环境给出诚实降级提示。
    """
    if not text:
        return False, "没有可复制的内容"

    # 本地会话优先尝试系统原生剪贴板命令
    native_ok: bool = False
    native_tool: str = ""
    if not is_remote_session():
        native_ok, native_tool = _try_native_clipboard(text)

    # 同步尝试经 Textual 输出 OSC 52 终端控制序列（兼容远程 SSH 与多路复用器）
    osc52_sent: bool = False
    if app is not None and callable(getattr(app, "copy_to_clipboard", None)):
        with suppress(Exception):
            app.copy_to_clipboard(text)
            osc52_sent = True

    if native_ok:
        return True, f"已复制到系统剪贴板 ({native_tool})"

    if osc52_sent:
        if os.environ.get("TERM_PROGRAM") == "Apple_Terminal":
            return True, "已尝试发送剪贴板序列（Apple Terminal 不支持 OSC 52，请改用 Shift+拖选）"
        return True, "已通过 OSC 52 发送到终端剪贴板（若终端未开启请改用 Shift+拖选）"

    return False, "当前环境无可用剪贴板命令，请按住 Shift 鼠标拖选复制"


def _try_native_clipboard(text: str) -> tuple[bool, str]:
    """尝试调用当前操作系统的原生剪贴板命令，使用完整可执行路径并返回 `(成功, 工具名)`。"""
    candidates: list[tuple[str, list[str]]] = []

    if sys.platform == "darwin":
        if executable := shutil.which("pbcopy"):
            candidates.append(("pbcopy", [executable]))
    elif sys.platform == "win32":
        if executable := shutil.which("powershell"):
            # PowerShell 通过管道读取 UTF-8 stdin，避免 clip.exe 在中文代码页下乱码
            candidates.append(
                ("powershell", [executable, "-NoProfile", "-Command", "$input | Set-Clipboard"])
            )
        elif executable := shutil.which("clip"):
            candidates.append(("clip", [executable]))
    else:
        if os.environ.get("WAYLAND_DISPLAY") and (executable := shutil.which("wl-copy")):
            candidates.append(("wl-copy", [executable]))
        if executable := shutil.which("xclip"):
            candidates.append(("xclip", [executable, "-selection", "clipboard"]))
        if executable := shutil.which("xsel"):
            candidates.append(("xsel", [executable, "--clipboard", "--input"]))

    payload: bytes = text.encode("utf-8")
    for label, command in candidates:
        try:
            completed = subprocess.run(
                command,
                input=payload,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_CLIPBOARD_TIMEOUT_SECONDS,
                check=False,
            )
            if completed.returncode == 0:
                return True, label
        except (OSError, subprocess.SubprocessError):
            continue

    return False, ""
