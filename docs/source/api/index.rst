API 参考
========

本节由 ``sphinx.ext.autodoc`` 直接读取源码 docstring 生成，与 ``vnag/`` 当前代码保持同步。
教程章节只写模块路径与符号名，需要查看完整签名时回到这里。

阅读顺序建议与正文一致：先看数据契约与网关基类，再看引擎、智能体与工具，最后按需查阅宿主层。
PySide6 图形界面（``vnag.gui``）和 Textual 终端界面（``vnag.tui``）依赖较重且以界面控件为主，
未收录在自动 API 中，结构说明见第 13、14 章。

.. toctree::
   :maxdepth: 2

   core
   gateways
   tools
   hosts
