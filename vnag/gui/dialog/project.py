"""负责单会话 AGENTS.md 的显式授权、换版与关闭。"""


from ...agent import TaskAgent
from ...gateway import sanitize_diagnostic
from ...instructions import ProjectInstructions
from ..qt import QtCore, QtWidgets


def configure_project_instructions(parent: QtWidgets.QWidget, agent: TaskAgent) -> None:
    """展示来源、指纹和接收模型，按选择载入或解除本会话的项目指令。"""
    source = agent.session.project_source
    active = agent.project_instructions is not None
    policy = agent.path_policy
    model = agent.model
    gateway = agent.gateway_name or agent.engine.default_gateway_name

    if active:
        status = "已启用"
    elif source is not None:
        status = "待确认"
    else:
        status = "已关闭"

    root = str(policy.cwd) if policy is not None else "未绑定"
    text = f"{status}\n工作目录：{root}\n接收模型：{gateway} / {model or '未选择'}"
    if source is not None:
        text += f"\n原文件指纹 SHA-256：{source.sha256}"

    dialog = _instructions_dialog(parent, text)
    load_button = dialog.addButton(
        "重新读取" if source is not None else "读取文件", QtWidgets.QMessageBox.ButtonRole.ActionRole,
    )
    load_button.setEnabled(policy is not None and bool(model))

    disable_button = None
    if source is not None:
        disable_button = dialog.addButton("关闭项目指令", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)

    dialog.exec()
    clicked = dialog.clickedButton()
    try:
        if clicked is load_button:
            _load_project_instructions(parent, agent, gateway, model)
        elif disable_button is not None and clicked is disable_button:
            agent.bind_project_instructions(None)
    except (OSError, RuntimeError, ValueError) as exc:
        QtWidgets.QMessageBox.warning(parent, "项目指令设置失败", sanitize_diagnostic(str(exc)))


def _load_project_instructions(
    parent: QtWidgets.QWidget, agent: TaskAgent, gateway: str, model: str,
) -> None:
    """确认当前读取版本的指纹，绑定同一份内存快照。"""
    # 确认框展示的指纹必须与最终绑定的正文来自同一次读取。
    snapshot = ProjectInstructions.load(agent)
    if agent.project_instructions == snapshot:
        return

    source = agent.session.project_source
    replace = source is not None and source != snapshot.source
    confirmation = _instructions_dialog(
        parent,
        f"{snapshot.source.root} 中的 AGENTS.md 将发送给 {gateway} / {model}。\n"
        f"文件为 {snapshot.source.size} 字节，SHA-256：{snapshot.source.sha256}",
    )
    bind_button = confirmation.addButton(
        "确认采用新版" if replace else "确认启用", QtWidgets.QMessageBox.ButtonRole.AcceptRole,
    )
    confirmation.exec()
    if confirmation.clickedButton() is bind_button:
        current_gateway = agent.gateway_name or agent.engine.default_gateway_name
        if current_gateway != gateway or agent.model != model:
            raise RuntimeError("确认期间接收模型已变更，请重新核对后再启用项目指令")
        agent.bind_project_instructions(snapshot, replace=replace)


def _instructions_dialog(parent: QtWidgets.QWidget, text: str) -> QtWidgets.QMessageBox:
    """用纯文本显示可能含特殊字符的工作区与指纹。"""
    dialog = QtWidgets.QMessageBox(parent)
    dialog.setWindowTitle("项目指令（AGENTS.md）")
    dialog.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    dialog.setText(text)
    dialog.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Cancel)
    return dialog
