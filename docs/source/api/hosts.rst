宿主层
======

无头 CLI 与 ACP 服务端共用引导和权限判断，可在没有图形界面和 Textual 的环境中运行。这里只收录宿主嵌入时会直接调用的入口，
内部桥接细节见第 11、12、15 章的源码阅读卡片。

vnag.host
---------

原有的 ``vnag.cli.bootstrap`` 导入路径保留兼容。

.. py:module:: vnag.host.bootstrap

.. autofunction:: vnag.host.bootstrap.resolve_home_dir_arg

.. autofunction:: vnag.host.bootstrap.bootstrap_engine

.. autofunction:: vnag.host.bootstrap.is_read_only_tool_call

.. autofunction:: vnag.host.bootstrap.is_workspace_edit_tool_call

vnag.cli
--------

.. py:module:: vnag.cli.entry

.. autofunction:: vnag.cli.entry.main

.. py:module:: vnag.cli.runner

.. autoclass:: vnag.cli.runner.HeadlessResult
   :members: to_json_dict

.. autofunction:: vnag.cli.runner.create_headless_approve

.. autofunction:: vnag.cli.runner.run_headless_agent

.. autofunction:: vnag.cli.runner.run_headless_cli

vnag.acp
--------

.. py:module:: vnag.acp.server

.. autoclass:: vnag.acp.server.AcpServer
   :members: serve_forever

.. py:module:: vnag.acp.transport

.. autoclass:: vnag.acp.transport.StdioJsonRpcTransport
