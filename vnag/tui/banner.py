"""VNAG TUI 首屏欢迎头：官方 VeighNa 骏马 Braille 剪影与紧凑工作区摘要。"""

from pathlib import Path
from typing import Final

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from .. import __version__
from ..skill import parse_skill_catalog

type _Rgb = tuple[int, int, int]  # (red, green, blue)，范围 0..255

# 官方 VeighNa 骏马 Logo 离线点采样生成的 24×10 Braille 剪影（零运行期图像依赖）
VEIGHNA_HORSE_ART: Final[tuple[str, ...]] = (
    "          ⣷⣄⣀⣀⣀⣀⣀⣰⣆⡄",
    "      ⣠⣴⣶⣤⣿⡿⢟⣿⣿⣿⣿⣿⣿⣧⡀",
    "     ⣈⣤⣴⣿⡿⢋⣼⣿⣿⣿⣿⣿⣿⣿⢿⣿⡀",
    "    ⠚⠛⢿⣿⠟⢡⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⣿⣿⣄",
    "    ⢠⣤⣿⠏⣰⣿⣿⣿⣿⣿⣿⠃⠙⠿⠿⣿⣿⣿⣿⣷",
    "  ⢀⣠⣼⣿⠏⣠⣿⣿⣿⣿⣿⣿⣿     ⠉⠛⠛⠋",
    "⠙⠻⠿⠿⠟⢁⣼⣿⣿⣿⣿⣝⠻⠝⣿",
    "    ⠐⣿⣿⣿⣿⣿⣿⣿⣷⡀⠙⢧",
    "     ⠈⠻⣿⣿⣿⣿⣿⣿⣿⣦⣀⠁",
    "       ⠈⠙⠻⠿⢿⣿⣿⣿⣶⠦⠄",
)

# 骏马剪影对角渐变色阶（深底：铂金银 -> 薰衣草紫；浅底：深岩灰 -> 靛紫）
_DARK_SILVER: Final[_Rgb] = (232, 234, 245)
_DARK_LAVENDER: Final[_Rgb] = (184, 168, 242)
_LIGHT_SLATE: Final[_Rgb] = (51, 65, 85)
_LIGHT_VIOLET: Final[_Rgb] = (109, 40, 217)

# 响应式布局与文案截断阈值
_WIDE_THRESHOLD_COLS: Final[int] = 80  # 低于该终端列宽时隐藏左侧骏马图
_MAX_DISPLAY_SKILLS: Final[int] = 6  # 首屏摘要最多直接展示的技能条数
_MAX_CWD_DISPLAY_CHARS: Final[int] = 48  # 工作区路径单行展示字符上限
_MIN_RULE_WIDTH: Final[int] = 16  # 标题下方分割线最小列宽
_MAX_RULE_WIDTH: Final[int] = 44  # 标题下方分割线最大列宽


class WelcomeBanner(Horizontal):
    """
    空会话首屏极简欢迎头（挂载于对话滚动区顶部，随对话自然滚走）。

    终端宽度 ≥ 80 列时展示左侧 `24×10` 骏马剪影与右侧信息列；窄屏自动隐藏左侧图形。
    """

    def __init__(
        self,
        *,
        cwd: Path,
        git_branch: str,
        profile_name: str,
        gateway_name: str,
        model_name: str,
        reasoning_effort: str | None,
        skill_names: list[str] | None = None,
    ) -> None:
        """初始化首屏欢迎头元数据。"""
        super().__init__(id="welcome-banner")

        # 工作区上下文
        self._cwd: Path = cwd
        self._git_branch: str = git_branch

        # 当前会话配置与技能列表
        self._profile_name: str = profile_name
        self._gateway_name: str = gateway_name
        self._model_name: str = model_name
        self._reasoning_effort: str | None = reasoning_effort
        self._skill_names: list[str] = list(skill_names or [])

    def compose(self) -> ComposeResult:
        """挂载左侧骏马剪影与右侧纯文字信息列。"""
        yield Static("", id="welcome-art")

        with Vertical(id="welcome-info"):
            title = Text()
            title.append("VeighNa Agent", style="bold")
            title.append(f"  v{__version__}", style="dim")

            yield Static(title, id="welcome-title")
            yield Static("─" * _MAX_RULE_WIDTH, id="welcome-rule", markup=False)
            yield Static(self._build_meta_text(), id="welcome-meta", markup=False)
            yield Static(
                "/ 命令 · @ 文件/图片 · ? 快捷键\n"
                "Shift+Tab 切推理 · Ctrl+R 搜历史 · Ctrl+D 空输入退出",
                id="welcome-hint",
                markup=False,
            )

    def on_mount(self) -> None:
        """挂载时按当前主题明暗绘制骏马并同步宽窄布局。"""
        theme = getattr(self.app, "current_theme", None)
        dark: bool = bool(getattr(theme, "dark", True))

        self.query_one("#welcome-art", Static).update(_render_horse_art(dark=dark))
        self._sync_responsive_layout(self.app.size.width)

    def on_resize(self) -> None:
        """终端缩放时动态显隐左侧骏马图并调整分割线宽度。"""
        self._sync_responsive_layout(self.app.size.width)

    def _sync_responsive_layout(self, width: int) -> None:
        """宽度低于阈值时隐藏左侧骏马图，保护右侧文字清晰不折行。"""
        art = self.query_one("#welcome-art", Static)
        art.set_class(width < _WIDE_THRESHOLD_COLS, "-hidden")

        rule_len: int = min(_MAX_RULE_WIDTH, max(_MIN_RULE_WIDTH, width - 8))
        self.query_one("#welcome-rule", Static).update("─" * rule_len)

    def _build_meta_text(self) -> str:
        """构造工作区、Profile、模型与已加载技能的紧凑摘要。"""
        cwd_text: str = format_display_cwd(self._cwd)
        if self._git_branch:
            cwd_text = f"{cwd_text} ({self._git_branch})"

        model_text: str = f"{self._gateway_name} / {self._model_name or '未设置'}"
        if self._reasoning_effort:
            model_text = f"{model_text} [{self._reasoning_effort}]"

        lines: list[str] = [
            f"工作区   {cwd_text}",
            f"Profile  {self._profile_name}",
            f"模型     {model_text}",
        ]

        if self._skill_names:
            shown: str = ", ".join(self._skill_names[:_MAX_DISPLAY_SKILLS])
            if len(self._skill_names) > _MAX_DISPLAY_SKILLS:
                shown = f"{shown} 等 {len(self._skill_names)} 项"
            lines.append(f"技能     {shown}")

        return "\n".join(lines)


def format_display_cwd(cwd: Path, *, max_chars: int = _MAX_CWD_DISPLAY_CHARS) -> str:
    """将工作区路径尽量缩写为 `~/...` 形式，超长时从左侧省略以保持单行对齐。"""
    try:
        relative_path: Path = cwd.resolve().relative_to(Path.home().resolve())
        text: str = "~" if str(relative_path) == "." else f"~/{relative_path.as_posix()}"
    except (OSError, ValueError):
        text = str(cwd)

    if max_chars <= 0 or len(text) <= max_chars:
        return text

    return f"…{text[-(max_chars - 1):]}"


def extract_loaded_skill_names(catalog_text: str) -> list[str]:
    """从引擎技能目录文本中提取已加载技能名称列表（保持原有稳定顺序）。"""
    if not catalog_text.strip():
        return []

    return list(parse_skill_catalog(catalog_text).keys())


def _lerp_hex(start_rgb: _Rgb, end_rgb: _Rgb, ratio: float) -> str:
    """按比例 `ratio ∈ [0, 1]` 线性插值两个 RGB 颜色并返回 `#rrggbb`。"""
    clamped: float = max(0.0, min(1.0, ratio))
    red: int = round(start_rgb[0] + (end_rgb[0] - start_rgb[0]) * clamped)
    green: int = round(start_rgb[1] + (end_rgb[1] - start_rgb[1]) * clamped)
    blue: int = round(start_rgb[2] + (end_rgb[2] - start_rgb[2]) * clamped)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _render_horse_art(*, dark: bool) -> Text:
    """将 `24×10` 官方骏马剪影渲染为对角微光渐变 `Rich.Text`。"""
    start_rgb, end_rgb = (
        (_DARK_SILVER, _DARK_LAVENDER)
        if dark
        else (_LIGHT_SLATE, _LIGHT_VIOLET)
    )
    height: int = max(1, len(VEIGHNA_HORSE_ART))
    width: int = max((len(line) for line in VEIGHNA_HORSE_ART), default=1)
    text = Text()

    for row, line in enumerate(VEIGHNA_HORSE_ART):
        if row > 0:
            text.append("\n")

        for col, char in enumerate(line):
            if char == " ":
                text.append(" ")
            else:
                ratio: float = (
                    (col / max(1, width - 1)) * 0.65
                    + (row / max(1, height - 1)) * 0.35
                )
                text.append(char, style=_lerp_hex(start_rgb, end_rgb, ratio))

    return text
