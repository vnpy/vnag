"""初始化桌面网关并管理 Qt 事件循环与引擎生命周期。"""


from ..gateway import BaseGateway
from ..host.proxy import ProxyError
from ..tracer import setup_logging
from ..utility import get_active_home_dir, get_default_home_dir, use_home_dir
from ..window import WindowEngine
from .factory import create_gateway_by_type, register_configured_gateways
from .qt import QtWidgets, create_qapp
from .setting import load_gateway_type
from .widget import GatewayDialog
from .window import MainWindow


def run_gui() -> None:
    """固定桌面运行目录，避免设置与会话库随工作区变化。"""
    with use_home_dir(get_active_home_dir() or get_default_home_dir()):
        _run_gui()


def _run_gui() -> None:
    """启动桌面界面，退出时由主窗口排空工作线程并关闭引擎。"""
    setup_logging(enable_console=True)

    qapp: QtWidgets.QApplication = create_qapp()

    # 若已保存的可选厂商网关尚未安装对应 SDK，提示安装指引并允许切换可用服务
    while True:
        try:
            gateway_type = load_gateway_type()
            gateway: BaseGateway = create_gateway_by_type(gateway_type)
            break
        except ProxyError as exc:
            QtWidgets.QMessageBox.critical(None, "代理配置错误", str(exc))
            raise SystemExit(1) from None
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

    engine = WindowEngine(gateway, gateway_name=gateway_type, home_dir=get_active_home_dir())
    register_configured_gateways(engine)  # 加载其余已配置厂商网关，供多模型/子代理切换
    engine.init()

    window: MainWindow = MainWindow(engine)
    qapp.aboutToQuit.connect(window.cleanup)  # 退出时有序排空工作线程并关闭引擎与 MCP
    window.showMaximized()

    qapp.exec()
