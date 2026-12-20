"""VNAG PySide6 桌面图形界面启动入口。"""

from vnag.gateway import BaseGateway
from vnag.engine import AgentEngine
from vnag.tracer import setup_logging
from vnag.ui.window import MainWindow
from vnag.ui.widget import GatewayDialog
from vnag.ui.factory import create_gateway, register_configured_gateways
from vnag.ui.qt import create_qapp, QtWidgets
from vnag.ui.tools import register_all


def main() -> None:
    """主函数（启动 Qt GUI 界面）"""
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
    register_configured_gateways(engine)
    engine.init()

    register_all(engine)

    window: MainWindow = MainWindow(engine)
    qapp.aboutToQuit.connect(window.cleanup)
    window.showMaximized()

    qapp.exec()


if __name__ == "__main__":
    main()
