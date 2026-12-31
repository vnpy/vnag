"""TUI 非阻塞模态弹窗集合：工具权限审批、ask_user 提问与可过滤选择器。"""

from dataclasses import dataclass
from typing import Final

from rich.syntax import Syntax
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from ..interaction import AskPayload
from .worker import ApproveDecision

# 审批弹窗按钮 ID 到审批决策的静态映射
_APPROVE_BUTTON_DECISIONS: Final[dict[str, ApproveDecision]] = {
    "btn-allow-once": "allow_once",
    "btn-allow-always": "allow_always",
    "btn-deny": "deny",
    "btn-deny-always": "deny_always",
}


@dataclass(frozen=True, slots=True)
class PickerOption:
    """可过滤选择器的单个候选项。"""

    value: str
    label: str
    detail: str = ""


class ApproveModal(ModalScreen[ApproveDecision]):
    """工具副作用审批弹窗（支持允许本次、本会话始终允许、拒绝与始终拒绝）。"""

    BINDINGS = [
        Binding("escape", "deny", "拒绝", priority=True),
        Binding("y", "allow_once", "允许本次"),
        Binding("a", "allow_always", "始终允许"),
        Binding("n", "deny", "拒绝"),
        Binding("d", "deny_always", "始终拒绝"),
    ]

    def __init__(
        self,
        *,
        tool_name: str,
        summary: str,
        input_preview: str,
        is_diff: bool = False,
        single_use: bool = False,
    ) -> None:
        """初始化工具审批弹窗内容。"""
        super().__init__()
        self._tool_name: str = tool_name
        self._summary: str = summary
        self._input_preview: str = input_preview
        self._is_diff: bool = is_diff
        self._single_use = single_use

    def compose(self) -> ComposeResult:
        """构建工具审批弹窗布局。"""
        with Vertical(classes="modal-card"):
            yield Label(f"权限确认 · {self._tool_name}", classes="modal-title")
            if self._summary:
                yield Static(self._summary, classes="modal-subtitle", markup=False)

            with VerticalScroll(classes="modal-preview"):
                if self._is_diff and self._input_preview.strip():
                    yield Static(
                        Syntax(self._input_preview, "diff", theme="ansi_dark", word_wrap=True)
                    )
                else:
                    yield Static(self._input_preview or "(无参数)", markup=False)

            with Horizontal(classes="modal-actions"):
                yield Button("允许本次 (Y)", id="btn-allow-once", variant="primary")
                if not self._single_use:
                    yield Button("本会话始终允许 (A)", id="btn-allow-always", variant="success")
                yield Button("拒绝 (N/Esc)", id="btn-deny", variant="warning")
                if not self._single_use:
                    yield Button("始终拒绝 (D)", id="btn-deny-always", variant="error")

    def on_mount(self) -> None:
        """扩大权限时默认聚焦拒绝按钮。"""
        self.query_one("#btn-deny" if self._single_use else "#btn-allow-once", Button).focus()

    def action_allow_once(self) -> None:
        """快捷键允许本次执行。"""
        self.dismiss("allow_once")

    def action_allow_always(self) -> None:
        """快捷键本会话始终允许该工具。"""
        if not self._single_use:
            self.dismiss("allow_always")

    def action_deny(self) -> None:
        """快捷键拒绝本次执行。"""
        self.dismiss("deny")

    def action_deny_always(self) -> None:
        """快捷键本会话始终拒绝该工具。"""
        if not self._single_use:
            self.dismiss("deny_always")

    @on(Button.Pressed)
    def _on_button_pressed(self, event: Button.Pressed) -> None:
        """按按钮 ID 回传对应审批决策。"""
        decision: ApproveDecision = _APPROVE_BUTTON_DECISIONS.get(event.button.id or "", "deny")
        self.dismiss(decision)


class AskUserModal(ModalScreen[str | None]):
    """`ask_user` 交互提问弹窗（支持单选列表、自由输入与 Esc 取消）。"""

    BINDINGS = [
        Binding("escape", "cancel", "取消", priority=True),
    ]

    def __init__(self, payload: AskPayload) -> None:
        """初始化模型提问载荷。"""
        super().__init__()
        self._payload: AskPayload = payload
        self._choices: list[str] = list(payload.choices) if payload.choices else []
        self._allow_text: bool = (not self._choices) or bool(payload.allow_other)

    def compose(self) -> ComposeResult:
        """构建提问弹窗组件树。"""
        with Vertical(classes="modal-card"):
            yield Label("模型提问", classes="modal-title")
            yield Static(self._payload.question, classes="modal-subtitle", markup=False)

            if self._choices:
                options: list[Option] = [
                    Option(f"{idx}. {choice}", id=f"choice-{idx}")
                    for idx, choice in enumerate(self._choices, start=1)
                ]
                yield OptionList(*options, id="ask-choices")

            if self._allow_text:
                placeholder: str = (
                    "输入其他回答后按 Enter 提交…"
                    if self._choices
                    else "请输入回答后按 Enter 提交…"
                )
                yield Input(placeholder=placeholder, id="ask-input")

            with Horizontal(classes="modal-actions"):
                yield Button("提交", id="btn-submit", variant="primary")
                yield Button("取消 (Esc)", id="btn-cancel", variant="default")

    def on_mount(self) -> None:
        """优先聚焦选项列表或文本输入框。"""
        if self._choices:
            option_list = self.query_one("#ask-choices", OptionList)
            option_list.highlighted = 0
            option_list.focus()
            return

        if self._allow_text:
            self.query_one("#ask-input", Input).focus()

    def action_cancel(self) -> None:
        """取消提问并返回 None。"""
        self.dismiss(None)

    @on(OptionList.OptionSelected, "#ask-choices")
    def _on_choice_selected(self, event: OptionList.OptionSelected) -> None:
        """选中列表项后立即返回对应选项原文。"""
        if 0 <= event.option_index < len(self._choices):
            self.dismiss(self._choices[event.option_index])

    @on(Input.Submitted, "#ask-input")
    def _on_input_submitted(self, event: Input.Submitted) -> None:
        """在文本输入框按 Enter 提交回答。"""
        text: str = event.value.strip()
        if text:
            self.dismiss(text)

    @on(Button.Pressed)
    def _on_button_pressed(self, event: Button.Pressed) -> None:
        """处理提交或取消按钮：有自由输入时优先采用文本，否则回退到当前高亮选项。"""
        if event.button.id == "btn-cancel":
            self.dismiss(None)
            return

        if self._allow_text:
            text: str = self.query_one("#ask-input", Input).value.strip()
            if text:
                self.dismiss(text)
                return

        if self._choices:
            option_list = self.query_one("#ask-choices", OptionList)
            index: int | None = option_list.highlighted
            if index is not None and 0 <= index < len(self._choices):
                self.dismiss(self._choices[index])


class PickerModal(ModalScreen[str | None]):
    """通用可搜索列表选择器弹窗（服务于会话、模型、网关、Profile、推理与历史检索）。"""

    BINDINGS = [
        Binding("escape", "cancel", "取消", priority=True),
    ]

    def __init__(
        self,
        *,
        title: str,
        options: list[PickerOption],
        current_value: str = "",
        placeholder: str = "输入关键词过滤，Enter 确认，Esc 取消…",
    ) -> None:
        """初始化选择器标题、候选项列表与当前高亮值。"""
        super().__init__()
        self._title: str = title
        self._all_options: list[PickerOption] = list(options)
        self._filtered: list[PickerOption] = list(options)
        self._current_value: str = current_value
        self._placeholder: str = placeholder

    def compose(self) -> ComposeResult:
        """构建可过滤选择器布局。"""
        with Vertical(classes="modal-card"):
            yield Label(self._title, classes="modal-title")
            yield Input(placeholder=self._placeholder, id="picker-filter")
            yield OptionList(id="picker-list")
            with Horizontal(classes="modal-actions"):
                yield Button("取消 (Esc)", id="btn-picker-cancel")

    def on_mount(self) -> None:
        """填充初始候选项并聚焦过滤输入框。"""
        self._refresh_options("")
        self.query_one("#picker-filter", Input).focus()

    def on_key(self, event: events.Key) -> None:
        """在过滤框等非列表焦点下用上下方向键移动高亮项，避免列表自身聚焦时双步跳转。"""
        if not self._filtered:
            return

        option_list = self.query_one("#picker-list", OptionList)
        if self.focused is option_list:
            return

        if event.key == "down":
            option_list.action_cursor_down()
            event.prevent_default()
            event.stop()
        elif event.key == "up":
            option_list.action_cursor_up()
            event.prevent_default()
            event.stop()

    def action_cancel(self) -> None:
        """取消选择并返回 None。"""
        self.dismiss(None)

    @on(Input.Changed, "#picker-filter")
    def _on_filter_changed(self, event: Input.Changed) -> None:
        """过滤文本变化时即时更新候选列表。"""
        self._refresh_options(event.value)

    @on(Input.Submitted, "#picker-filter")
    def _on_filter_submitted(self, _event: Input.Submitted) -> None:
        """在过滤框按 Enter 选中当前高亮项。"""
        self._confirm_highlighted()

    @on(OptionList.OptionSelected, "#picker-list")
    def _on_list_selected(self, event: OptionList.OptionSelected) -> None:
        """点击或按 Enter 确认选中的候选值。"""
        if 0 <= event.option_index < len(self._filtered):
            self.dismiss(self._filtered[event.option_index].value)

    @on(Button.Pressed, "#btn-picker-cancel")
    def _on_cancel_pressed(self, _event: Button.Pressed) -> None:
        """点击取消按钮关闭弹窗。"""
        self.dismiss(None)

    def _refresh_options(self, query: str) -> None:
        """按子串大小写无关过滤候选项并刷新 `OptionList`。"""
        needle: str = query.strip().lower()
        if needle:
            self._filtered = [
                option
                for option in self._all_options
                if needle in option.label.lower()
                or needle in option.value.lower()
                or needle in option.detail.lower()
            ]
        else:
            self._filtered = list(self._all_options)

        option_list = self.query_one("#picker-list", OptionList)
        option_list.clear_options()

        highlight_index: int = 0
        for idx, option in enumerate(self._filtered):
            marker: str = "● " if option.value == self._current_value else "  "
            display: str = f"{marker}{option.label}"
            if option.detail:
                display = f"{display}  ·  {option.detail}"
            option_list.add_option(Option(display))
            if option.value == self._current_value:
                highlight_index = idx

        if self._filtered:
            option_list.highlighted = highlight_index

    def _confirm_highlighted(self) -> None:
        """确认当前高亮选项并关闭弹窗。"""
        if not self._filtered:
            return

        option_list = self.query_one("#picker-list", OptionList)
        index: int = option_list.highlighted if option_list.highlighted is not None else 0
        if 0 <= index < len(self._filtered):
            self.dismiss(self._filtered[index].value)
