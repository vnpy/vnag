"""演示初始化 CompletionGateway 并启动 PySide6 主聊天窗口。"""

from typing import Any

from vnag.engine import AgentEngine
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.gui.qt import QtWidgets, create_qapp
from vnag.gui.window import MainWindow
from vnag.utility import load_json


def main() -> None:
    """加载配置并启动图形界面主循环。"""
    setting: dict[str, Any] = load_json("connect_openai.json")
    if not setting:
        print("错误：未找到有效的 .vnag/connect_openai.json，请先配置或直接运行 `python -m vnag`。")
        return

    gateway: CompletionGateway = CompletionGateway()
    if not gateway.init(setting):
        print("错误：OpenAI 网关初始化失败，请检查 .vnag/connect_openai.json 配置。")
        return

    qapp: QtWidgets.QApplication = create_qapp()

    engine: AgentEngine = AgentEngine(gateway)
    engine.init()

    window: MainWindow = MainWindow(engine)
    qapp.aboutToQuit.connect(window.cleanup)
    window.showMaximized()

    qapp.exec()


if __name__ == "__main__":
    main()
