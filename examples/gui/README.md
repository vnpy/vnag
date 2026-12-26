# 第 14 章 · PySide6 桌面宿主

## 需 API Key 的实网示例

在有图形桌面的环境中准备 `.vnag/connect_openai.json`，然后从仓库根目录运行以下命令。

```bash
python -m pip install -e ".[gui]"
python examples/gui/run_chat_gui.py
```

观察 `vnag/gui/qt.py` 的 `create_qapp` 如何创建应用，`vnag/gui/window.py` 的 `MainWindow` 如何接收引擎。退出时由 `aboutToQuit` 触发清理。

## 离线检查

`python -m pytest tests/test_offline_examples.py -k gui` 仅检查脚本语法和导入路径，无需启动 Qt 或配置密钥。
