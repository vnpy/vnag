from collections.abc import Callable, Generator
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from vnag.constant import FinishReason, Role
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.interaction import AskPayload
from vnag.object import Delta, Message, ModelInfo, Profile, Request, Response, SessionMeta, Usage
from vnag.gui.setting import (
    DEFAULT_SIDEBAR_WIDTH,
    DEFAULT_UI_FONT_PX,
    MAX_SIDEBAR_WIDTH,
    MAX_UI_FONT_PX,
    MIN_SIDEBAR_WIDTH,
    MIN_UI_FONT_PX,
    load_collapsed_sections,
    load_saved_projects,
    load_selected_project,
    load_settled_sessions,
    load_sidebar_collapsed,
    load_sidebar_width,
    load_ui_font_px,
    save_collapsed_sections,
    save_favorite_models,
    save_gateway_type,
    save_saved_projects,
    save_selected_project,
    save_settled_sessions,
    save_sidebar_collapsed,
    save_sidebar_width,
    save_ui_font_px,
)
from vnag.gui.style import (
    COLOR_ACCENT,
    COLOR_CANVAS,
    COLOR_SIDEBAR,
    COLOR_STATUS_ASKING,
    COLOR_STATUS_SETTLED,
    COLOR_STATUS_UNREAD,
    COLOR_STATUS_WORKING,
    PALETTE,
    VECTOR_ICON_NAMES,
    build_polish_qss,
)
from vnag.utility import use_home_dir

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent

# 三份第三方压缩静态资源基线 SHA-256（规范化为 LF 后比对，避免 Windows checkout 行尾误报）
_VENDOR_ASSET_SHA256: dict[str, str] = {
    "highlight.min.js": "837a6fa5b0c736b52bbde2b2b6190f305da3fc9ed41681db5321507057b5c846",
    "markdown-it.min.js": "38c70a1e7ca91ab40e2d9e6e60129851a717ed1c7d4acbbdd41bf9503791cf68",
    "monokai-sublime.min.css": "e0c1c5cd8d2f6b68c642f93d1ffa28f90723261cff61f17c59ff79c87b576ac7",
}


class _FakePhase4Gateway(BaseGateway):
    default_name: str = "FakeP4"
    default_setting: dict[str, Any] = {}

    def __init__(
        self,
        name: str = "FakeP4",
        models: list[ModelInfo] | None = None,
        handler: Any = None,
    ) -> None:
        super().__init__()
        self.gateway_name = name
        self._models: list[ModelInfo] = models or [
            ModelInfo(
                id="p4-model",
                provider="fake",
                name="P4 Model",
                reasoning_efforts=["off", "low", "high"],
            )
        ]
        self._handler: Any = handler
        self.logs: list[str] = []

    def init(self, setting: dict[str, Any]) -> bool:
        return True

    def write_log(self, msg: str) -> None:
        self.logs.append(msg)

    def invoke(self, request: Request) -> Response:
        return Response(
            id="p4-inv",
            content="ok",
            usage=Usage(input_tokens=1, output_tokens=1),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        if callable(self._handler):
            yield from self._handler(request)
            return
        yield Delta(id="p4-stream", content="完成回复")
        yield Delta(
            id="p4-stream",
            usage=Usage(input_tokens=8, output_tokens=4),
            finish_reason=FinishReason.STOP,
        )

    def list_models(self) -> list[ModelInfo]:
        return list(self._models)


def _require_qt() -> Any:
    pytest.importorskip("PySide6")
    pytest.importorskip("pytestqt")
    from vnag.gui.qt import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    return app


def _wait_until(predicate: Callable[[], bool], *, timeout_ms: int = 5000) -> None:
    from vnag.gui.qt import QtWidgets

    deadline: float = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        QtWidgets.QApplication.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    QtWidgets.QApplication.processEvents()
    assert predicate(), f"等待条件超时 ({timeout_ms}ms)"


# --- 1. 纯 Python 无头断言（无需 PySide6 即可执行） ---


def test_style_headless_import_qss_and_vendor_hashes(tmp_path: Path) -> None:
    # style.py 在无 PySide6 环境下应零副作用安全导入
    env: dict[str, str] = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO_ROOT)
    probe: str = (
        "import json, sys; "
        "sys.modules['PySide6'] = None; "
        "import vnag.gui.style as s; "
        "qss = s.build_polish_qss(); "
        "print(json.dumps({'ok': '#vnagHeaderBar' in qss and '#vnagComposerCard' in qss, "
        "'pyside_loaded': sys.modules.get('PySide6') is not None}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"ok": True, "pyside_loaded": False}

    # 校验中性暗灰语义色板常量、QSS 关键选择器与 px 字号声明
    assert COLOR_CANVAS == "#161618"
    assert COLOR_SIDEBAR == "#111113"
    assert COLOR_ACCENT == "#5686FE"
    assert COLOR_STATUS_WORKING == "#38BDF8"
    assert COLOR_STATUS_ASKING == "#F59E0B"
    assert COLOR_STATUS_UNREAD == "#22C55E"
    assert COLOR_STATUS_SETTLED == "#6B7078"
    assert set(PALETTE) >= {"canvas", "sidebar", "card", "composer", "border", "accent"}
    assert len(VECTOR_ICON_NAMES) >= 16

    qss: str = build_polish_qss()
    for selector in (
        "#vnagHeaderBar",
        "#vnagIconRail",
        "#vnagComposerCard",
        "#vnagSettingsNav",
        "#vnagSidebarPicker",
        "font-size: 13px",
        "font-size: 15px",
    ):
        assert selector in qss

    # 校验三份第三方前端压缩静态资源 0 字节改动（按 LF 规范化防 CRLF 误报）
    res_dir: Path = _REPO_ROOT / "vnag" / "gui" / "resources"
    for filename, expected_sha in _VENDOR_ASSET_SHA256.items():
        normalized: bytes = (res_dir / filename).read_bytes().replace(b"\r\n", b"\n")
        actual_sha: str = hashlib.sha256(normalized).hexdigest()
        assert actual_sha == expected_sha, f"{filename} SHA-256 发生意外变更"


def test_setting_new_keys_atomic_roundtrip_and_clamping(tmp_path: Path) -> None:
    home_dir: Path = tmp_path / "ui_setting_home"
    with use_home_dir(home_dir):
        assert load_saved_projects() == []
        assert load_selected_project() == ""
        assert load_settled_sessions() == []
        assert load_sidebar_width() == DEFAULT_SIDEBAR_WIDTH
        assert load_sidebar_collapsed() is False

        save_saved_projects(["/proj/a", " ", "/proj/b", "/proj/a"])
        assert load_saved_projects() == ["/proj/a", "/proj/b"]

        save_selected_project("  /proj/b  ")
        assert load_selected_project() == "/proj/b"

        save_settled_sessions(["s1", "s2", "s1", ""])
        assert load_settled_sessions() == ["s1", "s2"]

        save_sidebar_width(120)
        assert load_sidebar_width() == MIN_SIDEBAR_WIDTH
        save_sidebar_width(999)
        assert load_sidebar_width() == MAX_SIDEBAR_WIDTH
        save_sidebar_width(310)
        assert load_sidebar_width() == 310

        save_sidebar_collapsed(True)
        assert load_sidebar_collapsed() is True
        save_sidebar_collapsed(False)
        assert load_sidebar_collapsed() is False

        assert load_ui_font_px() == DEFAULT_UI_FONT_PX
        save_ui_font_px(5)
        assert load_ui_font_px() == MIN_UI_FONT_PX
        save_ui_font_px(40)
        assert load_ui_font_px() == MAX_UI_FONT_PX
        save_ui_font_px(14)
        assert load_ui_font_px() == 14

        assert load_collapsed_sections() == ["settled"]
        save_collapsed_sections(["running", "settled", "running", "invalid"])
        assert load_collapsed_sections() == ["running", "settled"]


# --- 2. SidebarWidget：56px 折叠轨、运行/等待/收尾三折叠区、防抖搜索、项目选择与隐藏删除保护 ---


def test_sidebar_collapse_debounce_project_filter_mouse_click_and_hidden_delete_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_qt()
    from PySide6 import QtTest
    from vnag.gui.qt import QtCore, QtGui, QtWidgets
    from vnag.gui.sidebar import (
        ROLE_ROW_KIND,
        ROLE_SECTION_KEY,
        ROLE_SESSION_ID,
        ROW_KIND_SECTION,
        ROW_KIND_SESSION,
        SECTION_RUNNING,
        SECTION_SETTLED,
        SECTION_WAITING,
        SIDEBAR_COLLAPSED_WIDTH,
        SidebarWidget,
        row_action_rects,
    )
    from vnag.gui.window import MainWindow

    proj_a: Path = (tmp_path / "alpha_proj").resolve()
    proj_b: Path = (tmp_path / "beta_proj").resolve()
    proj_a.mkdir()
    proj_b.mkdir()

    sidebar_home: Path = tmp_path / "sidebar_home"
    with use_home_dir(sidebar_home):
        sidebar = SidebarWidget()
        sidebar.resize(280, 600)
        sidebar.show()
        try:
            # 56px 轨折叠/展开切换
            collapsed_events: list[bool] = []
            sidebar.collapsed_changed.connect(collapsed_events.append)
            assert sidebar.is_collapsed() is False
            sidebar.set_collapsed(True)
            assert sidebar.is_collapsed() is True
            assert sidebar.maximumWidth() == SIDEBAR_COLLAPSED_WIDTH
            assert sidebar.stack.currentIndex() == 1
            sidebar.focus_search()
            assert sidebar.is_collapsed() is False
            assert sidebar.stack.currentIndex() == 0
            assert collapsed_events == [True, False]

            # 项目选择器同步与切换信号
            selected_projects: list[str] = []
            sidebar.project_selected.connect(selected_projects.append)
            sidebar.set_projects([str(proj_a), str(proj_b)], str(proj_a))
            assert sidebar.current_project() == str(proj_a)
            idx_b = sidebar.project_combo.findData(str(proj_b))
            assert idx_b >= 0
            sidebar.project_combo.setCurrentIndex(idx_b)
            assert sidebar.current_project() == str(proj_b)
            assert selected_projects == [str(proj_b)]

            metas: list[SessionMeta] = [
                SessionMeta(id="s-work", profile="开发助手", name="重构路由", model="m1", cwd=str(proj_a)),
                SessionMeta(id="s-ask", profile="开发助手", name="待确认需求", model="m1", cwd=str(proj_a)),
                SessionMeta(id="s-done", profile="开发助手", name="接口文档", model="m2", cwd=str(proj_b)),
                SessionMeta(id="s-settled", profile="开发助手", name="已完结任务", model="m2", cwd=str(proj_b)),
            ]
            sidebar.refresh_sessions(
                metas,
                current_id="s-done",
                working_ids={"s-work", "s-ask"},
                asking_ids={"s-ask"},
                unread_ids={"s-done"},
                settled_ids={"s-settled"},
            )

            # 三折叠区统计：运行=1（s-work），等待=2（s-ask 置顶 + s-done），收尾=1（默认折叠）
            assert sidebar.session_count() == 4
            assert sidebar.section_count(SECTION_RUNNING) == 1
            assert sidebar.section_count(SECTION_WAITING) == 2
            assert sidebar.section_count(SECTION_SETTLED) == 1
            assert sidebar.is_section_collapsed(SECTION_RUNNING) is False
            assert sidebar.is_section_collapsed(SECTION_WAITING) is False
            assert sidebar.is_section_collapsed(SECTION_SETTLED) is True

            def _visible_session_ids() -> list[str]:
                ids: list[str] = []
                for row in range(sidebar.session_list.count()):
                    item = sidebar.session_list.item(row)
                    if (
                        item is not None
                        and not item.isHidden()
                        and item.data(ROLE_ROW_KIND) == ROW_KIND_SESSION
                    ):
                        ids.append(str(item.data(ROLE_SESSION_ID)))
                return ids

            def _find_row(kind: str, key: str) -> QtWidgets.QListWidgetItem:
                for row in range(sidebar.session_list.count()):
                    item = sidebar.session_list.item(row)
                    if item is None or item.data(ROLE_ROW_KIND) != kind:
                        continue
                    val = item.data(ROLE_SECTION_KEY if kind == ROW_KIND_SECTION else ROLE_SESSION_ID)
                    if str(val) == key:
                        return item
                raise AssertionError(f"未找到列表项: {kind}={key}")

            # 默认「收尾」折叠，分区顺序为 等待 / 运行 / 收尾（且等待中 asking 排在 unread 前面）
            assert _visible_session_ids() == ["s-ask", "s-done", "s-work"]

            # 真实鼠标点击「收尾」分区头展开收尾区，再次点击重新折叠
            settled_header = _find_row(ROW_KIND_SECTION, SECTION_SETTLED)
            settled_rect = sidebar.session_list.visualItemRect(settled_header)
            QtTest.QTest.mouseClick(
                sidebar.session_list.viewport(),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
                settled_rect.center(),
            )
            QtWidgets.QApplication.processEvents()
            assert sidebar.is_section_collapsed(SECTION_SETTLED) is False
            assert _visible_session_ids() == ["s-ask", "s-done", "s-work", "s-settled"]

            QtTest.QTest.mouseClick(
                sidebar.session_list.viewport(),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
                settled_rect.center(),
            )
            QtWidgets.QApplication.processEvents()
            assert sidebar.is_section_collapsed(SECTION_SETTLED) is True
            assert _visible_session_ids() == ["s-ask", "s-done", "s-work"]

            # 真实 120ms 防抖搜索：命中已折叠「收尾」区时自动临时展开；清空后恢复折叠
            sidebar.search_input.setText("已完结任务")
            _wait_until(lambda: _visible_session_ids() == ["s-settled"], timeout_ms=1500)
            sidebar.search_input.setText("beta_proj")
            _wait_until(lambda: _visible_session_ids() == ["s-done", "s-settled"], timeout_ms=1500)
            sidebar.search_input.clear()
            _wait_until(lambda: _visible_session_ids() == ["s-ask", "s-done", "s-work"], timeout_ms=1500)

            # 折叠包含当前选中项的「等待」区时，列表不应保留隐藏项作为 currentItem
            sidebar.toggle_section(SECTION_WAITING)
            assert _visible_session_ids() == ["s-work"]
            assert sidebar.session_list.currentItem() is None
            sidebar.toggle_section(SECTION_WAITING)

            # 真实鼠标点击未选中会话行（s-work）的 settle 与 more 按钮：不切换当前选中行（s-done）
            sidebar.refresh_sessions(
                metas,
                current_id="s-done",
                working_ids={"s-work", "s-ask"},
                asking_ids={"s-ask"},
                unread_ids={"s-done"},
                settled_ids={"s-settled"},
            )
            assert sidebar.session_list.currentItem() is not None
            assert sidebar.session_list.currentItem().data(ROLE_SESSION_ID) == "s-done"

            settle_clicks: list[str] = []
            more_clicks: list[str] = []
            sidebar.settle_toggled.connect(settle_clicks.append)
            sidebar.session_more_requested.connect(lambda sid, _pt: more_clicks.append(sid))

            work_item = _find_row(ROW_KIND_SESSION, "s-work")
            item_rect = sidebar.session_list.visualItemRect(work_item)
            settle_rect, more_rect = row_action_rects(item_rect)
            assert settle_rect.isValid() and more_rect.isValid()
            assert not settle_rect.intersects(more_rect)

            QtTest.QTest.mouseClick(
                sidebar.session_list.viewport(),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
                settle_rect.center(),
            )
            QtTest.QTest.mouseClick(
                sidebar.session_list.viewport(),
                QtCore.Qt.MouseButton.LeftButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
                more_rect.center(),
            )
            QtWidgets.QApplication.processEvents()
            assert settle_clicks == ["s-work"]
            assert more_clicks == ["s-work"]
            assert sidebar.session_list.currentItem() is not None
            assert sidebar.session_list.currentItem().data(ROLE_SESSION_ID) == "s-done"

            # 超过 99 个会话时分区统计保持精确数值
            many_metas = [
                SessionMeta(id=f"s-{i}", profile="开发助手", name=f"会话{i}", model="m1")
                for i in range(105)
            ]
            sidebar.refresh_sessions(
                many_metas,
                current_id="s-0",
                working_ids=set(),
                asking_ids=set(),
                unread_ids=set(),
                settled_ids=set(),
            )
            assert sidebar.section_count(SECTION_WAITING) == 105
        finally:
            sidebar.cleanup()
            sidebar.close()

    # 折叠隐藏当前项后按 Delete 键绝不误删会话
    home_dir: Path = tmp_path / "delete_guard_home"
    with use_home_dir(home_dir):
        save_gateway_type("FakeP4")
        save_favorite_models(["p4-model"])
        engine = AgentEngine(_FakePhase4Gateway(), gateway_name="FakeP4", home_dir=home_dir)
        engine.init()
        win = MainWindow(engine)
        try:
            deleted_calls: list[str] = []
            monkeypatch.setattr(win, "delete_agent_widget", deleted_calls.append)
            win.sidebar.toggle_section(SECTION_WAITING)
            key_event = QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress,
                QtCore.Qt.Key.Key_Delete,
                QtCore.Qt.KeyboardModifier.NoModifier,
            )
            win.eventFilter(win.session_list, key_event)
            assert deleted_calls == []
        finally:
            win.cleanup(wait_ms=1000)
            win.close()


# --- 3. 多项目绑定、冷加载/冷重命名/冷分叉 PathPolicy 完整性与失效目录拦截 ---


def test_main_window_project_binding_cold_reload_rename_fork_and_missing_dir_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_qt()
    from vnag.gui.qt import QtWidgets
    from vnag.gui.window import MainWindow

    home_dir: Path = tmp_path / "proj_home"
    proj_a: Path = (tmp_path / "workspace_alpha").resolve()
    proj_b: Path = (tmp_path / "workspace_beta").resolve()
    proj_c: Path = (tmp_path / "workspace_gamma").resolve()
    proj_a.mkdir()
    proj_b.mkdir()
    proj_c.mkdir()

    with use_home_dir(home_dir):
        save_gateway_type("FakeP4")
        save_favorite_models(["p4-model"])
        save_saved_projects([str(proj_a), str(proj_b), str(proj_c)])
        save_selected_project(str(proj_a))

        engine1 = AgentEngine(_FakePhase4Gateway(), gateway_name="FakeP4", home_dir=home_dir)
        engine1.init()
        window1 = MainWindow(engine1)
        try:
            # 1. 新建会话绑定所选项目目录 proj_a
            assert window1.current_id
            w_a = window1.agent_widgets[window1.current_id]
            assert w_a.agent.session.cwd == str(proj_a)
            assert w_a.agent.path_policy is not None
            assert w_a.agent.path_policy.cwd == proj_a
            meta_a = engine1.get_session_meta(w_a.agent.id)
            assert meta_a is not None and meta_a.cwd == str(proj_a)
            sid_a: str = w_a.agent.id
            w_a.agent.session.messages.extend([
                Message(role=Role.USER, content="alpha 提问"),
                Message(role=Role.ASSISTANT, content="alpha 回复"),
            ])
            w_a.agent.save_session()

            # 2. 切换项目到 proj_b 新建第二个会话
            window1.sidebar.set_projects([str(proj_a), str(proj_b), str(proj_c)], str(proj_b))
            window1.new_agent_widget()
            sid_b: str = window1.current_id
            assert sid_b != sid_a
            w_b = window1.agent_widgets[sid_b]
            assert w_b.agent.session.cwd == str(proj_b)
            assert w_b.agent.path_policy is not None
            assert w_b.agent.path_policy.cwd == proj_b

            # 3. 给 sid_b 追加消息后分叉，验证子会话继承 cwd
            w_b.agent.session.messages.extend([
                Message(role=Role.USER, content="你好"),
                Message(role=Role.ASSISTANT, content="收到"),
            ])
            w_b.agent.save_session()
            window1.fork_agent_widget(sid_b)
            sid_fork: str = window1.current_id
            assert sid_fork not in {sid_a, sid_b}
            w_fork = window1.agent_widgets[sid_fork]
            assert w_fork.agent.session.cwd == str(proj_b)
            assert w_fork.agent.path_policy is not None
            assert w_fork.agent.path_policy.cwd == proj_b

            # 4. 新建绑定 proj_c 的会话，稍后删除 proj_c 目录以验证冷加载拦截
            window1.sidebar.set_projects([str(proj_a), str(proj_b), str(proj_c)], str(proj_c))
            window1.new_agent_widget()
            sid_c: str = window1.current_id
            assert window1.agent_widgets[sid_c].agent.session.cwd == str(proj_c)
        finally:
            window1.cleanup(wait_ms=1000)
            window1.close()

        # 删除 proj_c 模拟磁盘工作区失效
        shutil.rmtree(proj_c)

        # 5. 新引擎冷启动：惰性搜索不触发 get_agent()；冷重命名/冷分叉保留 PathPolicy；失效目录被拦截
        engine2 = AgentEngine(_FakePhase4Gateway(), gateway_name="FakeP4", home_dir=home_dir)
        engine2.init()
        warnings: list[tuple[str, str]] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "warning",
            lambda _p, title, text, *_a, **_kw: (
                warnings.append((str(title), str(text))),
                QtWidgets.QMessageBox.StandardButton.Ok,
            )[1],
        )
        window2 = MainWindow(engine2)
        try:
            assert window2.sidebar.session_count() == 4
            assert sid_a not in window2.agent_widgets
            assert sid_b not in window2.agent_widgets

            get_agent_calls: list[str] = []
            orig_get_agent = engine2.get_agent

            def _spy_get_agent(session_id: str, **kwargs: Any) -> Any:
                get_agent_calls.append(session_id)
                return orig_get_agent(session_id, **kwargs)

            monkeypatch.setattr(engine2, "get_agent", _spy_get_agent)

            # 在侧栏防抖搜索不触发冷加载
            window2.sidebar.search_input.setText("workspace_alpha")
            _wait_until(
                lambda: not window2.sidebar._search_timer.isActive(),
                timeout_ms=1000,
            )
            assert get_agent_calls == []
            window2.sidebar.search_input.clear()

            # 冷重命名 sid_b（即便用户取消对话框），随后打开 sid_b 仍须保持 proj_b 路径策略
            monkeypatch.setattr(
                QtWidgets.QInputDialog,
                "getText",
                staticmethod(lambda *_a, **_kw: ("", False)),
            )
            window2.rename_agent_widget(sid_b)
            window2.switch_agent_widget(sid_b)
            loaded_b = window2.agent_widgets[sid_b]
            assert loaded_b.agent.path_policy is not None
            assert loaded_b.agent.path_policy.cwd == proj_b

            # 冷分叉 sid_a：父子两者的 PathPolicy 都须保持 proj_a
            window2.fork_agent_widget(sid_a)
            sid_a_child: str = window2.current_id
            assert sid_a_child != sid_a
            child_a = window2.agent_widgets[sid_a_child]
            assert child_a.agent.session.cwd == str(proj_a)
            assert child_a.agent.path_policy is not None
            assert child_a.agent.path_policy.cwd == proj_a
            window2.switch_agent_widget(sid_a)
            loaded_a = window2.agent_widgets[sid_a]
            assert loaded_a.agent.path_policy is not None
            assert loaded_a.agent.path_policy.cwd == proj_a

            # 尝试切换/分叉绑定已删除目录 proj_c 的会话，或选 proj_c 新建会话：均须弹窗拦截且不静默回退
            warnings.clear()
            prev_current: str = window2.current_id
            window2.switch_agent_widget(sid_c)
            assert window2.current_id == prev_current
            assert sid_c not in window2.agent_widgets
            assert any("失效" in t for t, _ in warnings)

            warnings.clear()
            count_before_new: int = len(engine2.list_session_metas())
            window2.sidebar.set_projects([str(proj_a), str(proj_c)], str(proj_c))
            window2.new_agent_widget()
            assert len(engine2.list_session_metas()) == count_before_new
            assert any("无效" in t for t, _ in warnings)

            # 侧栏折叠与宽度持久化
            window2.toggle_sidebar()
            assert window2.sidebar.is_collapsed() is True
            assert load_sidebar_collapsed() is True
            window2.toggle_sidebar()
            assert window2.sidebar.is_collapsed() is False
            assert load_sidebar_collapsed() is False
        finally:
            window2.cleanup(wait_ms=1000)
            window2.close()


# --- 4. 三状态流转、StreamWorker 真实完成/错误/排队取消、ask_user 取消竞态、输入与 HistoryPage ---


def test_three_state_real_stream_races_composer_and_history_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_qt()
    from vnag.gui.composer import AttachmentInputWidget
    from vnag.gui.qt import QtCore, QtGui, QtWebEngineCore, QtWidgets
    from vnag.gui.window import MainWindow

    home_dir: Path = tmp_path / "state_home"
    with use_home_dir(home_dir):
        save_gateway_type("FakeP4")
        save_favorite_models(["p4-model"])

        mode: dict[str, Any] = {"kind": "normal", "release": None}

        def _controlled_stream(request: Request) -> Generator[Delta]:
            kind: str = str(mode["kind"])
            if kind == "slow":
                ev: threading.Event = mode["release"]
                ev.wait(timeout=3.0)
                yield Delta(id="slow-1", content="后台回复完成")
                yield Delta(
                    id="slow-1",
                    usage=Usage(input_tokens=6, output_tokens=3),
                    finish_reason=FinishReason.STOP,
                )
                return
            if kind == "error":
                raise RuntimeError("模拟网关故障")
            yield Delta(id="norm-1", content="正常完成")
            yield Delta(
                id="norm-1",
                usage=Usage(input_tokens=5, output_tokens=2),
                finish_reason=FinishReason.STOP,
            )

        engine = AgentEngine(
            _FakePhase4Gateway(handler=_controlled_stream),
            gateway_name="FakeP4",
            home_dir=home_dir,
        )
        engine.init()
        window = MainWindow(engine)
        try:
            sid1: str = window.current_id
            window.new_agent_widget()
            sid2: str = window.current_id
            assert sid1 != sid2

            w1 = window.agent_widgets[sid1]
            w2 = window.agent_widgets[sid2]
            assert "`ask_user`" in w2.agent.messages[0].content
            assert "ask_user" in {s.name for s in w2.agent._get_tool_schemas()}

            # 1. 真实 StreamWorker 在后台会话 sid1 完成 -> 自动标记 unread
            release_bg = threading.Event()
            mode["kind"] = "slow"
            mode["release"] = release_bg
            w1.input_widget.setPlainText("后台提问")
            w1.send_message()
            assert sid1 in window._working_ids
            # 当前在前台停留在 sid2，放行 sid1 的流
            release_bg.set()
            _wait_until(lambda: not w1.is_busy, timeout_ms=5000)
            assert sid1 not in window._working_ids
            assert sid1 in window._unread_ids

            # 2. 切入 sid1 自动清除未读
            window.switch_agent_widget(sid1)
            assert sid1 not in window._unread_ids

            # 3. 后台会话流式报错绝不误标 unread
            monkeypatch.setattr(
                "vnag.gui.widget.ErrorDialog",
                lambda *_a, **_kw: type("_StubErr", (), {"exec": lambda self: 0})(),
            )
            mode["kind"] = "error"
            w2.input_widget.setPlainText("触发报错")
            w2.send_message()
            _wait_until(lambda: not w2.is_busy, timeout_ms=5000)
            assert sid2 not in window._unread_ids

            # 4. 排队中被取消的 StreamWorker 不留幻影气泡、恢复草稿且不发 turn_completed
            mode["kind"] = "normal"
            blocker_started = threading.Event()
            release_blocker = threading.Event()

            class _PoolBlocker(QtCore.QRunnable):
                def run(self) -> None:
                    blocker_started.set()
                    release_blocker.wait(timeout=3.0)

            orig_max_threads: int = window.thread_pool.maxThreadCount()
            window.thread_pool.setMaxThreadCount(1)
            try:
                window.thread_pool.start(_PoolBlocker())
                assert blocker_started.wait(timeout=2.0)

                redraws: list[int] = []
                orig_display = w2.display_history

                def _spy_display() -> None:
                    redraws.append(1)
                    orig_display()

                monkeypatch.setattr(w2, "display_history", _spy_display)
                w2.input_widget.setPlainText("尚未入队运行的草稿")
                w2.send_message()
                w2.stop_stream()
                release_blocker.set()
                _wait_until(lambda: not w2.is_busy, timeout_ms=5000)
                assert len(redraws) >= 1
                assert w2.input_widget.toPlainText() == "尚未入队运行的草稿"
                assert sid2 not in window._unread_ids
            finally:
                window.thread_pool.setMaxThreadCount(orig_max_threads)

            # 5. 流式期间若触发自动压缩（summary/offset 变化），收尾必须重绘历史以显示分隔卡
            executed_js: list[str] = []
            w1.history_widget.page_loaded = True
            monkeypatch.setattr(
                w1.history_widget.page(),
                "runJavaScript",
                lambda script: executed_js.append(script),
            )
            orig_stream = w1.agent.stream

            def _auto_compacting_stream(
                prompt: str,
                attachments: list[Any] | None = None,
                *,
                user_input: bool = False,
            ) -> Generator[Delta]:
                w1.agent.session.summary = "流中自动压缩摘要"
                w1.agent.session.offset = max(1, len(w1.agent.messages))
                yield from orig_stream(prompt, attachments=attachments, user_input=user_input)

            monkeypatch.setattr(w1.agent, "stream", _auto_compacting_stream)
            w1.input_widget.setPlainText("触发自动压缩")
            w1.send_message()
            _wait_until(lambda: not w1.is_busy, timeout_ms=5000)
            assert any(s.startswith("appendCompactionDivider(") for s in executed_js)
            monkeypatch.setattr(w1.agent, "stream", orig_stream)

            # 6. 收尾持久化 + 发消息自动取消收尾
            window.toggle_settle_session(sid1)
            assert sid1 in window._settled_ids
            assert sid1 in load_settled_sessions()
            assert w1.header_bar.settle_button.text() == "取消收尾"

            w1.input_widget.setPlainText("唤醒已收尾会话")
            w1.send_message()
            _wait_until(lambda: not w1.is_busy, timeout_ms=5000)
            assert sid1 not in window._settled_ids
            assert sid1 not in load_settled_sessions()
            assert w1.header_bar.settle_button.text() == "收尾"

            # 7. 输入含 HTML 尖括号的纯文本可安全发送并保存在历史中（不原地删除重发）
            w1.input_widget.setPlainText("<b>literal</b> <tag>")
            w1.send_message()
            _wait_until(lambda: not w1.is_busy, timeout_ms=5000)
            assert any(m.content == "<b>literal</b> <tag>" for m in w1.agent.messages)

            # 8. 剪贴板图片 QImage 落盘（验证 PySide6 6.11 不抛 ValueError）
            img = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_RGBA8888)
            img.fill(QtGui.QColor("#3498DB"))
            mime = QtCore.QMimeData()
            mime.setImageData(img)
            saved_path = AttachmentInputWidget._save_image_from_mime_data(mime)
            assert saved_path is not None and Path(saved_path).is_file()

            # 9. HistoryPage 禁用内置 Reload/Back/Forward 并拦截 NavigationTypeReload
            page = w1.history_widget.page()
            for act_enum in (
                QtWebEngineCore.QWebEnginePage.WebAction.Reload,
                QtWebEngineCore.QWebEnginePage.WebAction.ReloadAndBypassCache,
                QtWebEngineCore.QWebEnginePage.WebAction.Back,
                QtWebEngineCore.QWebEnginePage.WebAction.Forward,
            ):
                action = page.action(act_enum)
                assert action is not None and not action.isEnabled()
            assert (
                page.acceptNavigationRequest(
                    QtCore.QUrl("file:///chat.html"),
                    QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeReload,
                    True,
                )
                is False
            )

            # 10. ask_user 正常交互与“发射后、主线程未处理前立即取消”竞态校验
            handler = window.ask_manager.create_handler(sid2)
            answers: list[str] = []
            t = threading.Thread(target=lambda: answers.append(handler(AskPayload("确认继续？"))))
            t.start()
            _wait_until(lambda: sid2 in window._asking_ids, timeout_ms=3000)
            _wait_until(lambda: window.ask_manager._active_dialog is not None, timeout_ms=3000)
            dlg = window.ask_manager._active_dialog
            assert dlg is not None
            dlg.setTextValue("确认")
            dlg.accept()
            t.join(timeout=3.0)
            _wait_until(lambda: sid2 not in window._asking_ids, timeout_ms=3000)
            assert answers == ["确认"]

            # 竞态测试：工作线程登记请求并发射信号后，主线程先执行 cancel_session 再排空事件循环
            cancelled_answers: list[str] = []
            t_race = threading.Thread(
                target=lambda: cancelled_answers.append(handler(AskPayload("竞态取消测试")))
            )
            t_race.start()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with window.ask_manager._lock:
                    if window.ask_manager._has_pending_locked(sid2):
                        break
                time.sleep(0.005)
            window.ask_manager.cancel_session(sid2)
            t_race.join(timeout=2.0)
            QtWidgets.QApplication.processEvents()
            assert cancelled_answers == [""]
            assert sid2 not in window._asking_ids
        finally:
            window.cleanup(wait_ms=1000)
            window.close()


# --- 5. CompactWorker：后台压缩、互斥、分隔卡 DOM 展开/收起/防 XSS 与真中止排空 ---


def test_compact_worker_mutex_divider_dom_and_abort_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_qt()
    from vnag.gui.qt import QtCore, QtWidgets
    from vnag.gui.widget import AgentWidget
    from vnag.gui.worker import CompactWorker

    home_dir: Path = tmp_path / "compact_home"
    with use_home_dir(home_dir):
        save_gateway_type("FakeP4")
        save_favorite_models(["p4-model"])

        # 5.1 后台压缩成功 -> 渲染折叠分隔卡
        def _summary_handler(request: Request) -> Generator[Delta]:
            yield Delta(id="sum-1", content="这是压缩后的历史摘要内容")
            yield Delta(
                id="sum-1",
                usage=Usage(input_tokens=40, output_tokens=15),
                finish_reason=FinishReason.STOP,
            )

        engine = AgentEngine(
            _FakePhase4Gateway(handler=_summary_handler),
            gateway_name="FakeP4",
            home_dir=home_dir,
        )
        engine.init()
        profile = engine.get_profile("开发助手")
        assert profile is not None
        agent = engine.create_agent(profile, save=False)
        agent.set_model("p4-model")
        agent.session.messages.extend([
            Message(role=Role.USER, content="第一轮问题"),
            Message(role=Role.ASSISTANT, content="第一轮回答"),
            Message(role=Role.USER, content="第二轮问题"),
            Message(role=Role.ASSISTANT, content="第二轮回答"),
        ])

        pool = QtCore.QThreadPool()
        widget = AgentWidget(engine, agent, lambda: None, thread_pool=pool)
        try:
            executed_js: list[str] = []
            widget.history_widget.page_loaded = True
            monkeypatch.setattr(
                widget.history_widget.page(),
                "runJavaScript",
                lambda script: executed_js.append(script),
            )

            widget.compact_context()
            assert widget.is_busy is True
            # 压缩运行中与 send_message 互斥
            widget.input_widget.setPlainText("压缩中不应发送")
            widget.send_message()
            assert widget.worker is None

            _wait_until(lambda: not widget.is_busy, timeout_ms=5000)
            assert agent.session.summary == "这是压缩后的历史摘要内容"
            assert agent.session.offset > 1
            assert any(s.startswith("appendCompactionDivider(") for s in executed_js)

            # 5.2 compacted=False 且无告警 -> 显示短暂提示
            monkeypatch.setattr(agent, "compact", lambda **_kw: (False, None))
            widget.compact_context()
            _wait_until(lambda: not widget.is_busy, timeout_ms=5000)
            assert not widget.tool_label.isHidden()
            assert "无需压缩" in widget.tool_label.text()

            # 5.3 compact 抛出含密钥异常 -> 脱敏后弹出 ErrorDialog（Fail-Loud）
            shown_errors: list[str] = []
            monkeypatch.setattr(
                "vnag.gui.widget.ErrorDialog",
                lambda title, message, _parent=None: type(
                    "_StubErr",
                    (),
                    {"exec": lambda self: shown_errors.append(f"{title}{message}")},
                )(),
            )
            monkeypatch.setattr(
                agent,
                "compact",
                lambda **_kw: (_ for _ in ()).throw(
                    RuntimeError("compact failed sk-secret987654 Bearer tok-xyz")
                ),
            )
            widget.compact_context()
            _wait_until(lambda: not widget.is_busy, timeout_ms=5000)
            assert len(shown_errors) == 1
            assert "sk-secret987654" not in shown_errors[0]
            assert "tok-xyz" not in shown_errors[0]
            assert "***" in shown_errors[0]
        finally:
            widget.cleanup()
            pool.waitForDone(3000)
            widget.close()
            engine.close()

        # 5.4 排队中的 CompactWorker 被 stop() 后绝不调用 agent.compact()
        compact_calls: list[int] = []
        blocker_started = threading.Event()
        release_blocker = threading.Event()

        class _Blocker(QtCore.QRunnable):
            def run(self) -> None:
                blocker_started.set()
                release_blocker.wait(timeout=3.0)

        engine2 = AgentEngine(_FakePhase4Gateway(), gateway_name="FakeP4", home_dir=tmp_path / "c2")
        engine2.init()
        p2 = engine2.get_profile("开发助手")
        assert p2 is not None
        ag2 = engine2.create_agent(p2, save=False)
        monkeypatch.setattr(ag2, "compact", lambda **_kw: (compact_calls.append(1), (True, None))[1])

        single_pool = QtCore.QThreadPool()
        single_pool.setMaxThreadCount(1)
        finished_results: list[tuple[bool, str, int, int]] = []
        cw = CompactWorker(ag2)
        cw.signals.finished.connect(
            lambda ok, warn, inp, out: finished_results.append((ok, warn, inp, out))
        )

        single_pool.start(_Blocker())
        assert blocker_started.wait(timeout=2.0)
        single_pool.start(cw)
        cw.stop()
        release_blocker.set()
        assert single_pool.waitForDone(3000) is True
        _wait_until(lambda: len(finished_results) == 1, timeout_ms=3000)
        assert compact_calls == []
        assert finished_results == [(False, "", 0, 0)]
        engine2.close()

        # 5.5 真实 DOM 折叠分隔卡（展开再收起、位置校验与 XSS 防护），以及 cleanup() 主动中止压缩排空
        from vnag.gui.window import MainWindow

        engine3 = AgentEngine(_FakePhase4Gateway(), gateway_name="FakeP4", home_dir=tmp_path / "c3")
        engine3.init()
        win3 = MainWindow(engine3)
        try:
            w3 = win3.agent_widgets[win3.current_id]
            w3.agent.session.messages.extend([
                Message(role=Role.USER, content="早期问题"),
                Message(role=Role.ASSISTANT, content="早期回答"),
                Message(role=Role.USER, content="近期问题"),
                Message(role=Role.ASSISTANT, content="近期回答"),
            ])
            w3.agent.session.summary = "摘要要点：**核心结论** <img src=x onerror='window.__xss=1'>"
            w3.agent.session.offset = 3
            _wait_until(lambda: w3.history_widget.page_loaded, timeout_ms=10000)
            w3.display_history()

            dom_probe: list[Any] = []
            w3.history_widget.page().runJavaScript(
                """
                JSON.stringify((() => {
                    const history = document.getElementById('history');
                    const children = Array.from(history.children);
                    const card = history.querySelector('.compaction-divider');
                    const cardIndex = card ? children.indexOf(card) : -1;
                    const prevText = card && card.previousElementSibling ? card.previousElementSibling.textContent : '';
                    const nextText = card && card.nextElementSibling ? card.nextElementSibling.textContent : '';
                    const initiallyCollapsed = card ? card.classList.contains('collapsed') : false;
                    const header = card ? card.querySelector('.compaction-header') : null;
                    if (header) header.click();
                    const afterExpand = card ? card.classList.contains('collapsed') : true;
                    if (header) header.click();
                    const afterCollapse = card ? card.classList.contains('collapsed') : false;
                    const bodyText = card ? card.querySelector('.compaction-body').textContent.trim() : '';
                    return {
                        exists: Boolean(card),
                        cardIndex,
                        prevText,
                        nextText,
                        initiallyCollapsed,
                        afterExpand,
                        afterCollapse,
                        bodyText,
                        xssTriggered: Boolean(window.__xss),
                    };
                })())
                """,
                dom_probe.append,
            )
            _wait_until(lambda: len(dom_probe) == 1, timeout_ms=5000)
            dom_result: dict[str, Any] = (
                json.loads(dom_probe[0]) if isinstance(dom_probe[0], str) else dom_probe[0]
            )
            assert dom_result["exists"] is True
            assert dom_result["cardIndex"] > 0
            assert "早期回答" in dom_result["prevText"]
            assert "近期问题" in dom_result["nextText"]
            assert dom_result["initiallyCollapsed"] is True
            assert dom_result["afterExpand"] is False
            assert dom_result["afterCollapse"] is True
            assert "核心结论" in dom_result["bodyText"]
            assert dom_result["xssTriggered"] is False

            # 压缩运行中禁止分叉，且 cleanup() 必须通过置位 agent.aborted 主动中止压缩线程并排空
            entered_compact = threading.Event()

            def _abortable_compact(*, usage: Usage | None = None) -> tuple[bool, str | None]:
                entered_compact.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not w3.agent.aborted:
                    time.sleep(0.01)
                return False, None

            monkeypatch.setattr(w3.agent, "compact", _abortable_compact)
            info_titles: list[str] = []
            monkeypatch.setattr(
                QtWidgets.QMessageBox,
                "information",
                lambda _p, title, *_a, **_kw: info_titles.append(str(title)),
            )
            w3.compact_context()
            assert entered_compact.wait(timeout=2.0)
            count_before: int = len(engine3.list_session_metas())
            win3.fork_agent_widget(w3.agent.id)
            assert len(engine3.list_session_metas()) == count_before
            assert info_titles == ["会话运行中"]

            assert win3.cleanup(wait_ms=2000) is True
            assert w3.agent.aborted is True
        finally:
            win3.cleanup(wait_ms=1000)
            win3.close()
        QtWidgets.QApplication.processEvents()


# --- 6. SettingsDialog 校验/容错/惰性模型/离线工具保留、4 兼容外壳与无托盘退出 ---


def test_settings_dialog_validation_resilience_compat_shells_and_no_tray_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_qt()
    from vnag.gui.qt import QtCore, QtGui, QtWidgets
    from vnag.gui.setting import load_gateway_type
    from vnag.gui.dialog.legacy import GatewayDialog, ModelDialog, ProfileDialog, ToolDialog
    from vnag.gui.dialog.settings import SettingsDialog
    from vnag.gui.window import MainWindow

    home_dir: Path = tmp_path / "settings_home"
    with use_home_dir(home_dir):
        save_gateway_type("OpenAI")
        save_favorite_models(["p4-model"])

        # 写入一份损坏的厂商 JSON，验证 SettingsDialog 绝不会因单个损坏文件崩溃
        (home_dir / "connect_deepseek.json").write_text("{broken json", encoding="utf-8")

        engine = AgentEngine(_FakePhase4Gateway(), gateway_name="FakeP4", home_dir=home_dir)
        engine.init()

        # 预先添加一个包含暂时离线 MCP 工具的自定义 Profile
        engine.add_profile(
            Profile(
                name="含离线工具助手",
                prompt="原始提示词",
                tools=["read", "offline_mcp_tool", "list_subagent_models"],
            )
        )

        info_msgs: list[str] = []
        warn_msgs: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "information",
            lambda _p, _t, msg, *_a, **_kw: (
                info_msgs.append(str(msg)),
                QtWidgets.QMessageBox.StandardButton.Ok,
            )[1],
        )
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "warning",
            lambda _p, _t, msg, *_a, **_kw: (
                warn_msgs.append(str(msg)),
                QtWidgets.QMessageBox.StandardButton.Ok,
            )[1],
        )

        # 6.1 惰性加载模型：初始打开 about 分区时绝不触发 engine.list_models()
        list_models_calls: list[Any] = []
        orig_list_models = engine.list_models

        def _spy_list_models(
            gateway_name: str | None = None,
            *,
            refresh: bool = False,
            raise_on_error: bool = False,
        ) -> list[ModelInfo]:
            list_models_calls.append((gateway_name, refresh, raise_on_error))
            return orig_list_models(gateway_name, refresh=refresh, raise_on_error=raise_on_error)

        monkeypatch.setattr(engine, "list_models", _spy_list_models)

        dlg = SettingsDialog(engine, initial_section="about")
        try:
            # 4 项精简左导航：通用 / AI 服务与模型 / 智能体 / 工具与技能；about 路由至通用页底部
            assert dlg.nav_list.count() == 4
            assert dlg.pages_stack.currentWidget() is dlg.general_page
            assert dlg.open_config_dir_button.text() == "打开配置目录"
            assert list_models_calls == []

            # 首次切到 model 路由时进入 AI 合一页的常用模型子视图并异步拉取模型列表
            dlg.select_section("model")
            assert dlg.pages_stack.currentWidget() is dlg.ai_page
            assert dlg.ai_page.sub_stack.currentWidget() is dlg.model_page
            _wait_until(lambda: len(list_models_calls) == 1, timeout_ms=3000)
            _wait_until(lambda: dlg.model_page.tree_widget.topLevelItemCount() >= 1, timeout_ms=3000)

            # 6.1b 异步代次防串台：过期代次回调不得覆盖已渲染的最新模型树
            dlg.model_page._on_models_loaded(0, "StaleGW", [], "旧错误")
            assert dlg.model_page.tree_widget.topLevelItemCount() >= 1
            first_top = dlg.model_page.tree_widget.topLevelItem(0)
            assert first_top is not None and first_top.text(0) != "提示"

            # 6.2 网关页：密码掩码精准作用、数值不掩码、字段校验、未知字段保留与主服务解耦
            dlg.select_section("gateway")
            assert dlg.pages_stack.currentWidget() is dlg.ai_page
            assert dlg.ai_page.sub_stack.currentWidget() is dlg.ai_page._overview_scroll
            openai_widgets = dlg.gateway_page.setting_widgets.get("OpenAI", {})
            api_key_widget = openai_widgets.get("api_key")
            base_url_widget = openai_widgets.get("base_url")
            assert isinstance(api_key_widget, QtWidgets.QLineEdit)
            assert isinstance(base_url_widget, QtWidgets.QLineEdit)
            assert api_key_widget.echoMode() == QtWidgets.QLineEdit.EchoMode.Password

            actions = api_key_widget.actions()
            assert len(actions) == 1
            actions[0].trigger()
            assert api_key_widget.echoMode() == QtWidgets.QLineEdit.EchoMode.Normal
            actions[0].trigger()
            assert api_key_widget.echoMode() == QtWidgets.QLineEdit.EchoMode.Password

            # 预置主服务为 DeepSeek 并为 Ollama 写入手工扩展键，验证编辑次要网关不篡改主服务且保留未知键
            save_gateway_type("DeepSeek")
            (home_dir / "connect_deepseek.json").write_text(
                json.dumps({"api_key": "sk-ds-primary"}), encoding="utf-8"
            )
            (home_dir / "connect_ollama.json").write_text(
                json.dumps({"host": "http://127.0.0.1:11434", "custom_flag": "keep-me"}),
                encoding="utf-8",
            )

            # OpenAI 缺少 base_url 必须被拦截
            warn_msgs.clear()
            dlg.gateway_page.type_combo.setCurrentText("OpenAI")
            api_key_widget.setText("sk-test-openai")
            base_url_widget.setText("")
            assert dlg.gateway_page.save_setting() is False
            assert any("API 地址" in m for m in warn_msgs)

            # Anthropic thinking_budget_tokens 必须为明文（Normal）且拒绝非整数输入
            anth_widgets = dlg.gateway_page.setting_widgets.get("Anthropic")
            if anth_widgets and "thinking_budget_tokens" in anth_widgets:
                budget_widget = anth_widgets["thinking_budget_tokens"]
                assert isinstance(budget_widget, QtWidgets.QLineEdit)
                assert budget_widget.echoMode() == QtWidgets.QLineEdit.EchoMode.Normal
                warn_msgs.clear()
                dlg.gateway_page.type_combo.setCurrentText("Anthropic")
                anth_key = anth_widgets["api_key"]
                assert isinstance(anth_key, QtWidgets.QLineEdit)
                anth_key.setText("sk-ant-test")
                budget_widget.setText("not-an-int")
                assert dlg.gateway_page.save_setting() is False
                assert any("非负整数" in m for m in warn_msgs)

            # Ollama 允许空 api_key + 有效 host 保存，不覆盖主服务 DeepSeek 且保留 custom_flag
            ollama_widgets = dlg.gateway_page.setting_widgets.get("Ollama")
            if ollama_widgets:
                monkeypatch.setattr(
                    "vnag.gui.dialog.gateway.create_gateway_by_type",
                    lambda gw_type, _setting, require_init=True: _FakePhase4Gateway(name=gw_type),
                )
                dlg.gateway_page.type_combo.setCurrentText("Ollama")
                ollama_key = ollama_widgets["api_key"]
                ollama_host = ollama_widgets["host"]
                assert isinstance(ollama_key, QtWidgets.QLineEdit)
                assert isinstance(ollama_host, QtWidgets.QLineEdit)
                ollama_key.setText("")
                ollama_host.setText("http://127.0.0.1:11434")
                assert dlg.gateway_page.save_setting() is True
                assert dlg.any_gateway_hot_registered is True
                assert load_gateway_type() == "DeepSeek"
                saved_ollama = json.loads((home_dir / "connect_ollama.json").read_text(encoding="utf-8"))
                assert saved_ollama.get("custom_flag") == "keep-me"

                # 显式设为主服务后主服务切换为 Ollama
                dlg.ai_page.set_primary_gateway("Ollama")
                assert load_gateway_type() == "Ollama"

                # 再次保存已注册的 Ollama（不再触发热注册）后 any_gateway_hot_registered 仍为 True
                assert dlg.gateway_page.save_setting() is True
                assert dlg.hot_registered_gateway == ""
                assert dlg.any_gateway_hot_registered is True
                assert dlg.gateway_page.saved_needs_restart is True

                # Ollama 空 host 必须被拦截
                warn_msgs.clear()
                ollama_host.setText("")
                assert dlg.gateway_page.save_setting() is False
                assert any("服务地址" in m for m in warn_msgs)

            # 6.2b 通用页滚动防误改（未聚焦 QSpinBox 忽略滚轮事件）与 QSS 24px 放宽验证
            from vnag.gui.style import build_app_qss

            qss_24: str = build_app_qss(font_px=24)
            assert "font-size: 24px;" in qss_24
            assert "chevron-down.svg" in qss_24
            assert "check.svg" in qss_24

            spin = dlg.general_page.font_size_spin
            orig_val: int = spin.value()
            wheel_ev = QtGui.QWheelEvent(
                QtCore.QPointF(4, 4),
                QtCore.QPointF(4, 4),
                QtCore.QPoint(0, 0),
                QtCore.QPoint(0, 120),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
                QtCore.Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            QtWidgets.QApplication.sendEvent(spin, wheel_ev)
            assert spin.value() == orig_val

            # 6.3 ProfileSettingsPage：双列卡片点击进入全宽编辑、内置只读与复制保字段、防重名覆盖、离线工具保留
            dlg.select_section("profile")
            pp = dlg.profile_page
            assert pp.sub_stack.currentWidget() is pp._overview_view

            # 960×740 下必须真正双列排布（防止 QListView 预留滚动条宽度导致退回单列）
            dlg.resize(960, 740)
            dlg.show()
            QtWidgets.QApplication.processEvents()
            assert pp.profile_list.count() == 2
            item0 = pp.profile_list.item(0)
            item1 = pp.profile_list.item(1)
            assert item0 is not None and item1 is not None
            rect0 = pp.profile_list.visualItemRect(item0)
            rect1 = pp.profile_list.visualItemRect(item1)
            assert rect1.x() > rect0.x() and rect1.y() == rect0.y()

            # 选中内置开发助手并点击进入全宽编辑，验证只读状态与复制行为
            builtin_row: int = -1
            target_row: int = -1
            for i in range(pp.profile_list.count()):
                it = pp.profile_list.item(i)
                if it is None:
                    continue
                if it.text() == "开发助手":
                    builtin_row = i
                elif it.text() == "含离线工具助手":
                    target_row = i
            assert builtin_row >= 0 and target_row >= 0

            builtin_item = pp.profile_list.item(builtin_row)
            assert builtin_item is not None
            pp._on_card_activated(builtin_item)
            assert pp.sub_stack.currentWidget() is pp._editor_view
            assert pp.save_button.isEnabled() is False
            assert pp.delete_button.isEnabled() is False
            assert pp.prompt_text.isReadOnly() is True

            # 复制内置预设为自定义副本并保存，验证隐藏字段（如 compaction_ratio）被完整保留
            pp.duplicate_current_profile()
            assert pp.save_button.isEnabled() is True
            assert pp.name_line.isReadOnly() is False
            copy_name: str = pp.name_line.text()
            assert "开发助手" in copy_name
            assert pp.save_profile() is True
            copied_prof = engine.get_profile(copy_name)
            builtin_profile = engine.get_profile("开发助手")
            assert copied_prof is not None and builtin_profile is not None
            assert copied_prof.compaction_ratio == builtin_profile.compaction_ratio
            pp.show_overview()

            # 通过 setCurrentRow 选中“含离线工具助手”同步表单并修改保存，离线工具 offline_mcp_tool 必须保留
            for i in range(pp.profile_list.count()):
                it = pp.profile_list.item(i)
                if it is not None and it.text() == "含离线工具助手":
                    target_row = i
                    break
            pp.profile_list.setCurrentRow(target_row)
            assert pp.name_line.text() == "含离线工具助手"
            assert pp.delete_button.isEnabled() is True

            pp.prompt_text.setPlainText("更新后的提示词")
            assert pp.save_profile() is True
            updated_prof = engine.get_profile("含离线工具助手")
            assert updated_prof is not None
            assert updated_prof.prompt == "更新后的提示词"
            assert "offline_mcp_tool" in updated_prof.tools
            # 显式授予同名扩展工具的权限也应保留，旧配置已在引擎加载时处理。
            assert "list_subagent_models" in updated_prof.tools

            # 新建重名冲突拦截：不得静默覆盖已有自定义配置
            pp.new_profile()
            assert pp.profile_list.currentItem() is None
            assert pp.delete_button.isEnabled() is False
            warn_msgs.clear()
            pp.name_line.setText("含离线工具助手")
            pp.prompt_text.setPlainText("试图覆盖的提示词")
            assert pp.save_profile() is False
            assert any("名称冲突" in m or "已存在" in m for m in warn_msgs)
            still_prof = engine.get_profile("含离线工具助手")
            assert still_prof is not None and still_prof.prompt == "更新后的提示词"

            # 点击新建后即便调用 delete_profile 也不得误删旧项
            pp.new_profile()
            pp.delete_profile()
            assert engine.get_profile("含离线工具助手") is not None

            # 6.4 工具页触发 L1 刷新技能
            dlg.select_section("tools")
            dlg.tool_page.reload_skills()
            assert "已刷新" in dlg.tool_page.skill_status_label.text()
        finally:
            dlg.close()

        # 6.5 4 个兼容外壳独立构造与保存
        gw_dlg = GatewayDialog(engine=engine)
        try:
            gw_dlg.type_combo.setCurrentText("OpenAI")
            key_edit = gw_dlg.setting_widgets["OpenAI"]["api_key"]
            url_edit = gw_dlg.setting_widgets["OpenAI"]["base_url"]
            assert isinstance(key_edit, QtWidgets.QLineEdit)
            assert isinstance(url_edit, QtWidgets.QLineEdit)
            assert key_edit.echoMode() == QtWidgets.QLineEdit.EchoMode.Password
            key_edit.setText("sk-dummy-test")
            url_edit.setText("https://api.openai.com/v1")
            gw_dlg.save_setting()
            assert gw_dlg.was_modified() is True
        finally:
            gw_dlg.close()

        model_dlg = ModelDialog(engine)
        try:
            model_dlg.favorite_list.clear()
            model_dlg.favorite_list.addItem("p4-model")
            model_dlg.save_settings()
        finally:
            model_dlg.close()

        prof_dlg = ProfileDialog(engine)
        try:
            prof_dlg.new_profile()
            prof_dlg.name_line.setText("测试外壳助手")
            prof_dlg.prompt_text.setPlainText("提示词")
            prof_dlg.save_profile()
            assert engine.get_profile("测试外壳助手") is not None
            # 保存后列表应保持选中刚保存的配置项
            current_item = prof_dlg.profile_list.currentItem()
            assert current_item is not None
            assert current_item.text() == "测试外壳助手"
        finally:
            prof_dlg.close()

        tool_dlg = ToolDialog(engine)
        try:
            assert tool_dlg.tree_widget.columnCount() == 1
            assert tool_dlg.tree_widget.topLevelItemCount() >= 1
            assert tool_dlg.detail_widget.toPlainText().strip() != ""
        finally:
            tool_dlg.close()

        # 6.6 无系统托盘环境下 closeEvent 必须清理并接受关闭
        window = MainWindow(engine)
        try:
            monkeypatch.setattr(
                QtWidgets.QSystemTrayIcon,
                "isSystemTrayAvailable",
                staticmethod(lambda: False),
            )
            cleaned: list[bool] = []
            orig_cleanup = window.cleanup

            def _track_cleanup(*, wait_ms: int = 3000) -> bool:
                cleaned.append(True)
                return orig_cleanup(wait_ms=wait_ms)

            monkeypatch.setattr(window, "cleanup", _track_cleanup)
            close_event = QtGui.QCloseEvent()
            window.closeEvent(close_event)
            assert close_event.isAccepted() is True
            assert cleaned == [True]
        finally:
            window.cleanup(wait_ms=500)
            window.close()


# --- 7. 全局 Ctrl++/-/0 联动缩放、交错思维链时间线与脱敏工具传参展开 ---


def test_global_zoom_shortcuts_and_interleaved_thinking_tool_args(
    tmp_path: Path,
) -> None:
    _require_qt()
    from vnag.object import ToolCall, ToolResult
    from vnag.gui.chat import format_tool_arguments
    from vnag.gui.setting import load_zoom_factor
    from vnag.gui.window import MainWindow

    # 1. 纯函数工具传参摘要、脱敏与空参行为
    assert format_tool_arguments(None) == ("", "")
    assert format_tool_arguments({}) == ("", "")
    summary, detail = format_tool_arguments({
        "path": "vnag/agent.py",
        "offset": 1,
        "api_key": "sk-secret-value-12345",
    })
    assert "vnag/agent.py" in summary
    assert "sk-secret-value-12345" not in summary
    assert "sk-secret-value-12345" not in detail
    assert '"api_key": "***"' in detail

    home_dir: Path = tmp_path / "zoom_and_timeline_home"
    with use_home_dir(home_dir):
        save_gateway_type("FakeP4")
        save_favorite_models(["p4-model"])
        engine = AgentEngine(_FakePhase4Gateway(), gateway_name="FakeP4", home_dir=home_dir)
        engine.init()
        window = MainWindow(engine)
        try:
            widget = window.agent_widgets[window.current_id]
            _wait_until(lambda: widget.history_widget.page_loaded, timeout_ms=10000)

            # 2. 全局缩放（Ctrl++ / Ctrl+- / Ctrl+0）同步联动字号、WebEngine 与 Composer，且重启后自动恢复
            assert load_ui_font_px() == DEFAULT_UI_FONT_PX
            window.zoom_in()
            window.zoom_in()
            saved_px: int = DEFAULT_UI_FONT_PX + 2
            saved_zoom: float = load_zoom_factor()
            assert load_ui_font_px() == saved_px
            assert saved_zoom > 1.1

            # 模拟重启：新建独立引擎与 MainWindow 后自动恢复持久化的像素字号与 WebEngine 缩放
            from vnag.gui.qt import QtWidgets
            from vnag.gui.style import apply_theme
            app_inst = QtWidgets.QApplication.instance()
            assert isinstance(app_inst, QtWidgets.QApplication)
            apply_theme(app_inst, font_px=DEFAULT_UI_FONT_PX)
            reopened_engine = AgentEngine(
                _FakePhase4Gateway(),
                gateway_name="FakeP4",
                home_dir=home_dir,
            )
            reopened_engine.init()
            reopened = MainWindow(reopened_engine)
            try:
                reopened_widget = reopened.agent_widgets[reopened.current_id]
                _wait_until(lambda: reopened_widget.history_widget.page_loaded, timeout_ms=10000)
                assert app_inst.font().pixelSize() == saved_px
                assert abs(reopened_widget.history_widget.zoomFactor() - saved_zoom) < 0.02
                assert abs(load_zoom_factor() - saved_zoom) < 0.02
            finally:
                reopened.cleanup(wait_ms=1000)
                reopened.close()

            window.zoom_out()
            window.zoom_out()
            assert load_ui_font_px() == DEFAULT_UI_FONT_PX
            window.zoom_out()
            assert load_ui_font_px() == DEFAULT_UI_FONT_PX - 1
            assert load_zoom_factor() < 1.0
            window.zoom_reset()
            assert load_ui_font_px() == DEFAULT_UI_FONT_PX
            assert load_zoom_factor() == 1.0

            # 3. 交错时间线：思考1 -> 工具1(含传参) -> 思考2 -> 工具2(含传参) -> 最终正文
            c1 = ToolCall(id="tc-1", name="glob", arguments={"pattern": "vnag/*.py"})
            c2 = ToolCall(
                id="tc-2",
                name="read",
                arguments={"path": "vnag/agent.py", "offset": 1, "limit": 80},
            )
            widget.agent.messages.extend([
                Message(role=Role.USER, content="请分析核心架构"),
                Message(role=Role.ASSISTANT, thinking="第一步：先扫描目录结构。", tool_calls=[c1]),
                Message(
                    role=Role.USER,
                    tool_results=[ToolResult(id="tc-1", name="glob", content="secret_out_1", is_error=False)],
                ),
                Message(role=Role.ASSISTANT, thinking="第二步：再阅读 agent.py。", tool_calls=[c2]),
                Message(
                    role=Role.USER,
                    tool_results=[ToolResult(id="tc-2", name="read", content="secret_out_2", is_error=False)],
                ),
                Message(
                    role=Role.ASSISTANT,
                    thinking="第三步：整理最终结论。",
                    content="核心架构梳理完毕。",
                ),
            ])

            # 先用实时流式接口写入同等交错序列，再对比 display_history() 重载结果
            widget.history_widget.clear()
            widget.history_widget.append_message(Role.USER, "请分析核心架构")
            widget.history_widget.start_stream()
            widget.on_stream_thinking("第一步：先扫描目录结构。")
            s1, d1 = format_tool_arguments(c1.arguments)
            widget.on_tool_end("glob", True, s1, d1)
            widget.on_stream_thinking("第二步：再阅读 agent.py。")
            s2, d2 = format_tool_arguments(c2.arguments)
            widget.on_tool_end("read", True, s2, d2)
            widget.on_stream_thinking("第三步：整理最终结论。")
            widget.on_stream_content("核心架构梳理完毕，详见 [agent.py](vnag/agent.py)。")
            widget.history_widget.finish_stream(
                fork_prefix_len=len(widget.agent.messages),
                elapsed_seconds=74.0,
            )

            def _probe_timeline() -> dict[str, Any]:
                out: list[str] = []
                widget.history_widget.page().runJavaScript(
                    """
                    JSON.stringify((() => {
                        const root = document.querySelector('#history .assistant:last-child .message-content');
                        if (!root) return {};
                        const topOrder = [...root.children].map(el => el.classList[0]);
                        const processEl = root.querySelector('.turn-process');
                        const processLabel = processEl
                            ? processEl.querySelector('.turn-process-label')?.textContent.trim()
                            : '';
                        const initiallyCollapsed = Boolean(processEl && processEl.classList.contains('collapsed'));
                        if (processEl) {
                            processEl.querySelector('.turn-process-header')?.click();
                        }
                        const body = processEl ? processEl.querySelector('.turn-process-body') : root;
                        const innerOrder = body ? [...body.children].map(el => el.classList[0]) : [];
                        const thoughts = [...root.querySelectorAll('.thinking-content')].map(el => el.textContent.trim());
                        const toolNames = [...root.querySelectorAll('.tool-activity-row code')].map(el => el.textContent);
                        const previews = [...root.querySelectorAll('.tool-arg-preview')].map(el => el.textContent);
                        const details = [...root.querySelectorAll('pre.tool-arg-detail')].map(el => el.textContent);
                        const firstHeader = root.querySelector('.tool-activity-header');
                        if (firstHeader) firstHeader.click();
                        const firstExpanded = Boolean(root.querySelector('.tool-activity-item.expanded pre.tool-arg-detail'));
                        const fileChips = [...root.querySelectorAll('a.file-chip')].map(a => a.getAttribute('href'));
                        return {
                            topOrder,
                            processLabel,
                            initiallyCollapsed,
                            innerOrder,
                            thoughts,
                            toolNames,
                            previews,
                            details,
                            firstExpanded,
                            fileChips,
                            text: root.textContent,
                        };
                    })())
                    """,
                    out.append,
                )
                _wait_until(lambda: bool(out), timeout_ms=5000)
                return json.loads(out[0])

            live_probe = _probe_timeline()
            assert live_probe["topOrder"] == ["turn-process", "assistant-md-block"]
            assert live_probe["initiallyCollapsed"] is True
            assert "工作了 1 分 14 秒" in live_probe["processLabel"]
            assert "2 个工具" in live_probe["processLabel"]
            assert live_probe["innerOrder"] == [
                "thinking-container",
                "tool-activity",
                "thinking-container",
                "tool-activity",
                "thinking-container",
            ]
            assert live_probe["thoughts"] == [
                "第一步：先扫描目录结构。",
                "第二步：再阅读 agent.py。",
                "第三步：整理最终结论。",
            ]
            assert live_probe["toolNames"] == ["glob", "read"]
            assert any("vnag/*.py" in p for p in live_probe["previews"])
            assert any("vnag/agent.py" in p for p in live_probe["previews"])
            assert any('"pattern": "vnag/*.py"' in d for d in live_probe["details"])
            assert live_probe["firstExpanded"] is True
            assert live_probe["fileChips"] == ["vnag://open?p=vnag%2Fagent.py"]
            assert "secret_out_1" not in live_probe["text"]
            assert "secret_out_2" not in live_probe["text"]

            # 重载历史后过程胶囊诚实显示步骤摘要（不伪造耗时），且内部交错顺序与参数详情一致
            widget.display_history()
            reload_probe = _probe_timeline()
            assert reload_probe["topOrder"] == live_probe["topOrder"]
            assert reload_probe["initiallyCollapsed"] is True
            assert "已思考并调用 2 个工具" in reload_probe["processLabel"]
            assert reload_probe["innerOrder"] == live_probe["innerOrder"]
            assert reload_probe["thoughts"] == live_probe["thoughts"]
            assert reload_probe["toolNames"] == live_probe["toolNames"]
            assert reload_probe["previews"] == live_probe["previews"]
            assert reload_probe["details"] == live_probe["details"]
        finally:
            window.cleanup(wait_ms=1000)
            window.close()


# --- 8. T3 对标 P0/P1：相对时间、安全文件打开与链接拦截、组合模型选择器、@ / 补全、历史导航栈与 Minimap ---


def test_p0_p1_t3_polish_navigation_file_open_completion_model_picker_and_minimap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_qt()
    from vnag.policy import PathPolicy
    from vnag.gui.chat import HistoryPage, resolve_safe_open_target
    from vnag.gui.composer import build_at_completions, invoke_slash_completion
    from vnag.gui.qt import QtCore, QtWebEngineCore
    from vnag.gui.sidebar import format_relative_time
    from vnag.gui.window import MainWindow

    # 1. 相对时间格式化边界
    now_ns: int = 1_800_000_000 * 1_000_000_000
    assert format_relative_time(0, now_ns=now_ns) == ""
    assert format_relative_time(now_ns - 20 * 1_000_000_000, now_ns=now_ns) == "刚刚"
    assert format_relative_time(now_ns - 600 * 1_000_000_000, now_ns=now_ns) == "10 分钟前"
    assert format_relative_time(now_ns - 3 * 3600 * 1_000_000_000, now_ns=now_ns) == "3 小时前"
    assert format_relative_time(now_ns - 26 * 3600 * 1_000_000_000, now_ns=now_ns) == "昨天"
    assert format_relative_time(now_ns - 5 * 86400 * 1_000_000_000, now_ns=now_ns) == "5 天前"

    # 2. 安全文件打开：校验 PathPolicy、拦截凭据与越界、脚本文件只打开父目录
    ws: Path = (tmp_path / "ws").resolve()
    ws.mkdir()
    doc_file: Path = ws / "notes.md"
    doc_file.write_text("# hi\n", encoding="utf-8")
    sub_dir: Path = ws / "sub"
    sub_dir.mkdir()
    (sub_dir / "child.py").write_text("x = 1\n", encoding="utf-8")
    script_file: Path = ws / "run.py"
    script_file.write_text("print(1)\n", encoding="utf-8")
    outside_file: Path = (tmp_path / "outside.txt").resolve()
    outside_file.write_text("secret", encoding="utf-8")

    home_dir: Path = (tmp_path / "home_nav").resolve()
    home_dir.mkdir()
    cred_file: Path = home_dir / "connect_deepseek.json"
    cred_file.write_text('{"api_key":"sk-test"}', encoding="utf-8")
    policy = PathPolicy(ws, home_dir=home_dir)

    target_doc, opened_parent_doc = resolve_safe_open_target(
        "notes.md:12", path_policy=policy, workspace_cwd=ws
    )
    assert target_doc == doc_file and opened_parent_doc is False

    target_script, opened_parent_script = resolve_safe_open_target(
        "run.py", path_policy=policy, workspace_cwd=ws
    )
    assert target_script == ws and opened_parent_script is True

    assert resolve_safe_open_target("../outside.txt", path_policy=policy, workspace_cwd=ws) == (None, False)
    assert resolve_safe_open_target(str(cred_file), path_policy=policy, workspace_cwd=ws) == (None, False)

    # 3. @ 文件与 / 命令/技能补全纯函数
    at_entries = build_at_completions(
        "请看 @no",
        len("请看 @no"),
        ws,
        lambda cwd, partial: ["notes.md", "sub/"] if partial == "no" else [],
    )
    assert [e.label for e in at_entries] == ["@notes.md", "@sub/"]
    assert at_entries[0].insert_text == "@notes.md "
    assert at_entries[1].insert_text == "@sub/"

    slash_entries = invoke_slash_completion(
        "/com",
        4,
        [("/compact", "压缩"), ("/fork", "分叉")],
        [("code-polish", "代码精修"), ("compact", "同名技能")],
    )
    assert [e.label for e in slash_entries] == ["/compact"]
    skill_entries = invoke_slash_completion(
        "/code",
        5,
        [("/compact", "压缩"), ("/fork", "分叉")],
        [("code-polish", "代码精修")],
    )
    assert [e.label for e in skill_entries] == ["/code-polish"]
    assert skill_entries[0].insert_text == "/code-polish "

    # 4. HistoryPage 默认拒绝未授权相对链接点击，放行 vnag://open 信号
    page = HistoryPage()
    opened_paths: list[str] = []
    page.file_open_requested.connect(opened_paths.append)
    link_click = QtWebEngineCore.QWebEnginePage.NavigationType.NavigationTypeLinkClicked
    assert page.acceptNavigationRequest(QtCore.QUrl("file:///etc/passwd"), link_click, True) is False
    assert page.acceptNavigationRequest(QtCore.QUrl("relative.md"), link_click, True) is False
    assert (
        page.acceptNavigationRequest(
            QtCore.QUrl("vnag://open?p=notes.md"),
            link_click,
            True,
        )
        is False
    )
    assert opened_paths == ["notes.md"]
    page.deleteLater()

    # 5. MainWindow 会话历史前进/后退栈、组合模型按钮、空态发送键与长对话 Minimap
    with use_home_dir(home_dir):
        save_gateway_type("FakeP4")
        save_favorite_models(["p4-model"])
        save_saved_projects([str(ws)])
        save_selected_project(str(ws))
        engine = AgentEngine(_FakePhase4Gateway(), gateway_name="FakeP4", home_dir=home_dir)
        engine.init()
        window = MainWindow(engine)
        window.resize(1360, 860)
        window.show()
        try:
            sid1: str = window.current_id
            assert not hasattr(window.sidebar, "back_button")
            assert not hasattr(window.sidebar, "forward_button")
            window.new_agent_widget()
            sid2: str = window.current_id
            assert sid2 != sid1

            window.navigate_back()
            assert window.current_id == sid1

            window.navigate_forward()
            assert window.current_id == sid2

            # 组合模型选择器文案与发送键空/非空状态同步
            w2 = window.agent_widgets[sid2]
            assert "p4-model" in w2.composer_widget.model_trigger_button.text()
            menu = w2.composer_widget.build_model_menu()
            assert any("p4-model" in act.text() for act in menu.actions())
            assert w2.send_button.property("empty") is True
            w2.input_widget.setPlainText("测试输入")
            assert w2.send_button.property("empty") is False
            w2.input_widget.clear()
            assert w2.send_button.property("empty") is True

            # 交互式 @ 文件补全（含目录继续下钻）与 / 命令补全点击选中
            popup = w2.composer_widget.completion_popup
            monkeypatch.setattr(w2.input_widget, "hasFocus", lambda: True)
            w2.input_widget.setPlainText("@s")
            cursor = w2.input_widget.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            w2.input_widget.setTextCursor(cursor)
            w2._update_input_completions()
            assert popup.count() >= 1 and popup.isVisible()
            dir_entry = popup.current_entry()
            assert dir_entry is not None and dir_entry.kind == "dir" and dir_entry.label == "@sub/"
            w2._apply_completion_entry(dir_entry)
            assert w2.input_widget.toPlainText() == "@sub/"
            assert popup.isVisible() and popup.count() == 1
            file_entry = popup.current_entry()
            assert file_entry is not None and file_entry.label == "@sub/child.py"

            w2.input_widget.setPlainText("/comp")
            cursor = w2.input_widget.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            w2.input_widget.setTextCursor(cursor)
            w2._update_input_completions()
            assert popup.isVisible() and popup.count() >= 1
            first_item = popup.item(0)
            assert first_item is not None
            popup.itemClicked.emit(first_item)
            assert w2.input_widget.toPlainText() == "/compact"
            assert popup.isVisible() is False
            w2.input_widget.clear()
            monkeypatch.undo()

            # 长对话（>=4 轮）在宽窗下显示左侧 Turn Minimap
            _wait_until(lambda: w2.history_widget.page_loaded, timeout_ms=10000)
            for i in range(4):
                w2.history_widget.append_message(Role.USER, f"第 {i + 1} 轮提问")
                w2.history_widget.append_message(Role.ASSISTANT, f"第 {i + 1} 轮回答")

            minimap_out: list[str] = []
            w2.history_widget.page().runJavaScript(
                """
                JSON.stringify({
                    visible: document.getElementById('turn-minimap')?.classList.contains('visible'),
                    ticks: document.querySelectorAll('#turn-minimap .minimap-tick').length,
                })
                """,
                minimap_out.append,
            )
            _wait_until(lambda: bool(minimap_out), timeout_ms=5000)
            minimap_data = json.loads(minimap_out[0])
            assert minimap_data["visible"] is True
            assert minimap_data["ticks"] == 4
        finally:
            window.cleanup(wait_ms=1000)
            window.close()


def test_history_widget_renders_mermaid_diagrams_with_toggle_lightbox_and_error_fallback() -> None:
    """验证离线 Mermaid 渲染：流式未闭合不闪烁、定稿渲染 SVG、图表/源码切换、放大灯箱与语法错误降级。"""
    _require_qt()
    from vnag.gui.chat import HistoryWidget

    widget = HistoryWidget("测试助手")
    widget.resize(960, 720)
    widget.show()
    try:
        _wait_until(lambda: widget.page_loaded, timeout_ms=10000)

        def _eval_json(js: str) -> dict[str, Any]:
            out: list[str] = []
            widget.page().runJavaScript(f"JSON.stringify((() => {{ {js} }})())", out.append)
            _wait_until(lambda: bool(out), timeout_ms=8000)
            return json.loads(out[0])

        # 1. 流式未闭合 ```mermaid 代码块保持普通代码预览，绝不提前触发 Mermaid 渲染
        widget.start_stream()
        widget.update_content("架构示意：\n\n```mermaid\nflowchart LR\n  A[用户输入] --> B")
        widget._flush_deltas()

        def _tail_has_mermaid_pre() -> bool:
            res = _eval_json(
                """
                const msg = document.querySelector('#history .assistant:last-child');
                return {
                    cards: msg ? msg.querySelectorAll('.mermaid-card').length : -1,
                    tailPres: msg ? msg.querySelectorAll('.stream-tail pre[data-lang="mermaid"]').length : -1,
                };
                """
            )
            return res["cards"] == 0 and res["tailPres"] == 1

        _wait_until(_tail_has_mermaid_pre, timeout_ms=8000)

        # 2. 补齐合法图与非法语法图并定稿，验证串行 SVG 渲染、无泄漏错误炸弹与优雅回退源码
        widget.update_content(
            "[AgentEngine]\n  B --> C[TaskAgent]\n```\n\n语法错误示例：\n\n```mermaid\nflowchart TD\n  A --> --> [破损语法\n```\n"
        )
        widget.update_usage(10, 20)
        widget.finish_stream()

        def _mermaid_settled() -> bool:
            res = _eval_json(
                """
                const cards = [...document.querySelectorAll('.mermaid-card')];
                return {
                    count: cards.length,
                    states: cards.map(c => c.dataset.mermaidState || ''),
                };
                """
            )
            return res["count"] == 2 and all(s in {"rendered", "error"} for s in res["states"])

        _wait_until(_mermaid_settled, timeout_ms=10000)

        probe = _eval_json(
            """
            const cards = [...document.querySelectorAll('.mermaid-card')];
            const first = cards[0];
            const second = cards[1];
            const firstSvg = first.querySelector('.mermaid-stage svg');
            // 切换到源码再切回图表
            first.querySelectorAll('.mermaid-tab')[1].click();
            const showedSource = first.classList.contains('show-source');
            first.querySelectorAll('.mermaid-tab')[0].click();
            const backToDiagram = !first.classList.contains('show-source');
            // 打开并关闭放大灯箱
            first.querySelector('.mermaid-zoom-btn').click();
            const lb = document.getElementById('mermaid-lightbox');
            const lbOpened = Boolean(lb && !lb.hidden && lb.querySelector('#mermaid-lb-canvas svg'));
            lb.querySelector('[data-lb-action="close"]').click();
            const lbClosed = Boolean(lb && lb.hidden);
            return {
                states: cards.map(c => c.dataset.mermaidState),
                firstHasSvg: Boolean(firstSvg),
                firstHasDupCodeHeader: Boolean(first.querySelector('.code-header')),
                showedSource,
                backToDiagram,
                lbOpened,
                lbClosed,
                secondShowSource: second.classList.contains('show-source'),
                secondHasErrBanner: Boolean(
                    second.querySelector('.mermaid-error-banner')
                    && !second.querySelector('.mermaid-error-banner').hidden
                ),
                secondSourceText: second.querySelector('.mermaid-source code')?.textContent || '',
                orphanErrors: document.querySelectorAll('body > [id^="dvnag-mermaid-"]').length,
            };
            """
        )
        assert probe["states"] == ["rendered", "error"]
        assert probe["firstHasSvg"] is True
        assert probe["firstHasDupCodeHeader"] is False
        assert probe["showedSource"] is True
        assert probe["backToDiagram"] is True
        assert probe["lbOpened"] is True
        assert probe["lbClosed"] is True
        assert probe["secondShowSource"] is True
        assert probe["secondHasErrBanner"] is True
        assert "破损语法" in probe["secondSourceText"]
        assert probe["orphanErrors"] == 0

        # 3. 历史直接追加模式（append_assistant_segments）同样渲染 Mermaid 图表
        widget.clear()
        widget.append_assistant_segments(
            [{"type": "content", "text": "```mermaid\nsequenceDiagram\n  User->>Agent: 查询行情\n  Agent-->>User: 返回结果\n```"}]
        )
        _wait_until(
            lambda: _eval_json(
                "const c = document.querySelector('.mermaid-card'); return {ok: Boolean(c && c.dataset.mermaidState === 'rendered' && c.querySelector('svg'))};"
            )["ok"],
            timeout_ms=10000,
        )
    finally:
        widget.cleanup()
        widget.close()


def test_apply_theme_respects_24px_ceiling_and_load_favorite_models_queries_once(
    tmp_path: Path,
) -> None:
    """验证 apply_theme 完整支持至 MAX_UI_FONT_PX(24px)，且 load_favorite_models 不重复查询网关。"""
    _require_qt()
    from vnag.gui.qt import QtWidgets
    from vnag.gui.setting import DEFAULT_UI_FONT_PX, MAX_UI_FONT_PX
    from vnag.gui.style import apply_theme
    from vnag.gui.widget import AgentWidget

    app = QtWidgets.QApplication.instance()
    assert isinstance(app, QtWidgets.QApplication)
    prev_px: int = app.font().pixelSize()
    try:
        apply_theme(app, font_px=MAX_UI_FONT_PX)
        assert app.font().pixelSize() == MAX_UI_FONT_PX
    finally:
        apply_theme(app, font_px=prev_px if prev_px > 0 else DEFAULT_UI_FONT_PX)

    home_dir: Path = tmp_path / "home_once"
    home_dir.mkdir()
    with use_home_dir(home_dir):
        save_gateway_type("FakeP4")
        save_favorite_models(["p4-model"])
        gw = _FakePhase4Gateway()
        engine = AgentEngine(gw, gateway_name="FakeP4", home_dir=home_dir)
        engine.init()
        agent = engine.create_agent(engine.get_all_profiles()[0], save=False)
        widget = AgentWidget(engine=engine, agent=agent, update_list=lambda: None)
        try:
            _wait_until(lambda: widget._model_worker is None, timeout_ms=3000)
            call_count: int = 0
            orig_list_models = engine.list_models

            def _counting_list_models(
                gateway_name: str | None = None,
                *,
                refresh: bool = False,
                raise_on_error: bool = False,
            ) -> list[ModelInfo]:
                nonlocal call_count
                call_count += 1
                return orig_list_models(gateway_name, refresh=refresh, raise_on_error=raise_on_error)

            engine.list_models = _counting_list_models  # type: ignore[method-assign]
            # 缓存已就绪时同步命中缓存，零重复查询
            widget.load_favorite_models()
            assert widget._model_worker is None
            assert call_count == 0

            # 清空缓存后异步查询，仍只调用一次网关且不阻塞主线程
            engine._models_by_gateway.clear()
            widget.load_favorite_models()
            _wait_until(lambda: widget._model_worker is None, timeout_ms=3000)
            assert call_count == 1
        finally:
            widget.cleanup()
            widget.close()


def test_codex_review_regression_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """锁定代码复核发现的子类兼容、取消关闭保活、tracer 异常兜底、坏数字拦截与坏配置保护。"""
    _require_qt()
    from vnag.gui.qt import QtWidgets
    from vnag.gui.setting import SETTING_FILENAME, get_setting, load_gateway_type
    from vnag.gui.dialog.settings import SettingsDialog
    from vnag.gui.widget import AgentWidget
    from vnag.gui.worker import StreamWorker

    home_dir: Path = tmp_path / "home_codex_guards"
    home_dir.mkdir()
    with use_home_dir(home_dir):
        # 1. 非 UTF-8 损坏 ui_setting.json 优雅回退默认值，不抛 UnicodeDecodeError
        (home_dir / SETTING_FILENAME).write_bytes(b"\xff\xfe\x00\x80")
        assert get_setting("gateway_type", "fallback") == "fallback"

        save_gateway_type("FakeP4")
        save_favorite_models(["p4-model"])
        # 写入一个损坏的次要网关配置文件
        (home_dir / "connect_openai.json").write_text("{broken json", encoding="utf-8")

        engine = AgentEngine(_FakePhase4Gateway(), gateway_name="FakeP4", home_dir=home_dir)
        engine.init()
        agent = engine.create_agent(engine.get_all_profiles()[0], save=False)

        # 2. 旧版零参 refresh_reasoning_efforts(self) 子类兼容性 + 手工改名不被迟到自动标题覆盖
        class _CompatSubAgentWidget(AgentWidget):
            def __init__(self) -> None:
                self.custom_effort_calls: int = 0
                super().__init__(engine=engine, agent=agent, update_list=lambda: None)

            def refresh_reasoning_efforts(self) -> None:
                self.custom_effort_calls += 1
                super().refresh_reasoning_efforts()

        sub_widget = _CompatSubAgentWidget()
        try:
            assert sub_widget.custom_effort_calls >= 1
            sub_widget.load_favorite_models()
            assert sub_widget.custom_effort_calls >= 2

            agent.rename("手工标题")
            sub_widget.on_title_generated("迟到的自动标题")
            assert agent.name == "手工标题"
        finally:
            sub_widget.cleanup()
            sub_widget.close()

        # 3. StreamWorker 访问 agent.tracer 抛出 OSError 时仍必发 error 与 finished
        class _BrokenTracerAgent:
            aborted: bool = False
            name: str = "默认会话"
            messages: list[Any] = []

            @property
            def tracer(self) -> Any:
                raise OSError("read-only log dir")

            def abort_stream(self) -> None:
                self.aborted = True

        worker = StreamWorker(_BrokenTracerAgent(), "hello")  # type: ignore[arg-type]
        errors: list[str] = []
        finished_flags: list[bool] = []
        worker.signals.error.connect(errors.append)
        worker.signals.finished.connect(lambda: finished_flags.append(True))
        worker.run()
        assert len(errors) == 1 and "OSError" in errors[0]
        assert finished_flags == [True]

        # 4. SettingsDialog 取消关闭不误杀 model_page、坏数字温度不抛 ValueError、损坏次要网关禁设为主服务
        warnings: list[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "warning",
            lambda _p, title, text, *_a, **_kw: warnings.append(f"{title}:{text}"),
        )
        dlg = SettingsDialog(engine, initial_section="profile")
        try:
            dlg.show()
            QtWidgets.QApplication.processEvents()

            # 损坏的 OpenAI 网关不可被设为主服务
            assert "OpenAI" in dlg.gateway_page._corrupt_gateways
            dlg.ai_page.set_primary_gateway("OpenAI")
            assert load_gateway_type() == "FakeP4"
            assert any("无法设为主服务" in w for w in warnings)

            # 模拟智能体脏态 + 点击关闭后选择取消：model_page._closed 必须仍为 False
            dlg.profile_page._on_add_button_clicked()
            dlg.profile_page.name_line.setText("未保存草稿")
            dlg.profile_page.prompt_text.setPlainText("草稿提示词")
            dlg.profile_page.temperature_line.setText(".")
            assert dlg.profile_page.save_profile() is False
            assert any("参数无效" in w for w in warnings)

            monkeypatch.setattr(dlg.profile_page, "confirm_leave_editor", lambda: False)
            dlg.close()
            assert dlg.model_page._closed is False

            # 允许关闭后正常清理
            monkeypatch.setattr(dlg.profile_page, "confirm_leave_editor", lambda: True)
            dlg.close()
            assert dlg.model_page._closed is True
        finally:
            dlg.model_page.cleanup()
            dlg.deleteLater()


def test_model_settings_refresh_button_and_error_surface(tmp_path: Path) -> None:
    _require_qt()
    from vnag.gui.dialog.settings import SettingsDialog
    from vnag.gui.qt import QtCore

    class _DynamicModelsGateway(_FakePhase4Gateway):
        def __init__(self, name: str = "FakeP4", model_id: str = "model-v1", display: str = "Model V1") -> None:
            super().__init__(
                name=name,
                models=[ModelInfo(id=model_id, provider="fake", name=display)],
            )
            self.fail_error: str = ""
            self.calls: int = 0

        def list_models(self) -> list[ModelInfo]:
            self.calls += 1
            if self.fail_error:
                raise RuntimeError(self.fail_error)
            return list(self._models)

    home_dir: Path = tmp_path / "home_model_refresh"
    home_dir.mkdir()
    with use_home_dir(home_dir):
        save_gateway_type("FakeP4")
        gateway = _DynamicModelsGateway()
        engine = AgentEngine(gateway, gateway_name="FakeP4", home_dir=home_dir)
        engine.init()
        # 预先填满缓存，验证点击刷新按钮确实绕过缓存
        assert [m.id for m in engine.list_models()] == ["model-v1"]
        assert gateway.calls == 1

        dlg = SettingsDialog(engine, initial_section="model")
        try:
            _wait_until(lambda: dlg.model_page._active_worker is None, timeout_ms=3000)
            initial_group = dlg.model_page.tree_widget.topLevelItem(0)
            assert initial_group is not None and initial_group.childCount() == 1
            assert initial_group.child(0).data(0, QtCore.Qt.ItemDataRole.UserRole) == "model-v1"
            assert gateway.calls == 1

            # 远端模型更新后，点击“刷新”绕过缓存拉取新列表
            gateway._models = [ModelInfo(id="model-v2", provider="fake", name="Model V2")]
            dlg.model_page.refresh_button.click()
            _wait_until(lambda: gateway.calls == 2 and dlg.model_page._active_worker is None, timeout_ms=3000)
            first_group = dlg.model_page.tree_widget.topLevelItem(0)
            assert first_group is not None and first_group.childCount() == 1
            assert first_group.child(0).data(0, QtCore.Qt.ItemDataRole.UserRole) == "model-v2"
            assert first_group.child(0).text(1) == "Model V2"

            # 模拟 401 报错并夹带密钥：页面应展示“获取模型失败”且脱敏不泄露密钥
            gateway.fail_error = "401 Unauthorized Authorization: Bearer sk-uiSecret987654321"
            dlg.model_page.refresh_button.click()
            _wait_until(lambda: gateway.calls == 3 and dlg.model_page._active_worker is None, timeout_ms=3000)
            err_item = dlg.model_page.tree_widget.topLevelItem(0)
            assert err_item is not None
            assert err_item.text(0) == "提示"
            assert "获取模型失败" in err_item.text(1)
            assert "401" in err_item.text(1)
            assert "sk-uiSecret987654321" not in err_item.text(1)

            # 热注册新网关后保存回调应切换并刷新新网关，而不是继续刷新旧网关
            second_gw = _DynamicModelsGateway(name="HotGW", model_id="hot-model-1", display="Hot Model 1")
            engine.add_gateway("HotGW", second_gw)
            dlg.gateway_page.hot_registered_gateway = "HotGW"
            dlg.gateway_page.hot_register_error = ""
            dlg._on_gateway_saved()
            _wait_until(lambda: second_gw.calls == 1 and dlg.model_page._active_worker is None, timeout_ms=3000)
            assert dlg.model_page.gateway_combo.currentText() == "HotGW"
            assert gateway.calls == 3
            hot_group = dlg.model_page.tree_widget.topLevelItem(0)
            assert hot_group is not None and hot_group.childCount() == 1
            assert hot_group.child(0).data(0, QtCore.Qt.ItemDataRole.UserRole) == "hot-model-1"
        finally:
            dlg.model_page.cleanup()
            dlg.deleteLater()
