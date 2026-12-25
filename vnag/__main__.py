"""VNAG PySide6 桌面图形界面启动入口。"""

from vnag.gateway import BaseGateway
from vnag.engine import AgentEngine
from vnag.tracer import setup_logging
from vnag.gui.window import MainWindow
from vnag.gui.widget import GatewayDialog
from vnag.gui.factory import create_gateway, register_configured_gateways
from vnag.gui.qt import create_qapp, QtWidgets


def main() -> None:
    """启动桌面图形界面：初始化日志、解析可用网关、初始化引擎并进入 Qt 事件循环。"""
    setup_logging(enable_console=True)

    qapp: QtWidgets.QApplication = create_qapp()

    # 若已保存的可选厂商网关尚未安装对应 SDK，提示安装指引并允许切换可用服务
    while True:
        try:
            gateway: BaseGateway = create_gateway()
            break
        except ImportError as exc:
            box: QtWidgets.QMessageBox = QtWidgets.QMessageBox()
            box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
            box.setWindowTitle("缺少 AI 服务依赖")
            box.setText(
                f"{exc}\n\n请在配置窗口切换到已安装依赖的 AI 服务，或安装对应依赖后重新启动。"
            )
            box.exec()

            dialog: GatewayDialog = GatewayDialog()
            if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                return

    engine: AgentEngine = AgentEngine(gateway)
    register_configured_gateways(engine)  # 加载其余已配置厂商网关，供多模型/子代理切换
    engine.init()

    window: MainWindow = MainWindow(engine)
    qapp.aboutToQuit.connect(window.cleanup)  # 退出时有序排空工作线程并关闭引擎与 MCP
    window.showMaximized()

    qapp.exec()


if __name__ == "__main__":
    main()
