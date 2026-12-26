内置工具
========

``LocalManager`` 自动发现 ``vnag/tools/`` 下的 14 个内置工具。其中 12 个显式构造 ``LocalTool``，两个子代理工具 ``subagent`` 和 ``list_subagent_models`` 使用 ``@tool`` 装饰器。
工具函数的 docstring 与参数注解就是发给模型的 JSON Schema，因此这里只列出模块说明与辅助符号，
每个工具的用途、并发标记与路径约束见第 18 章的内置工具表。

vnag.tools
----------

.. automodule:: vnag.tools
   :no-members:

vnag.tools.file_tools
---------------------

.. automodule:: vnag.tools.file_tools
   :no-members:

vnag.tools.terminal_tools
-------------------------

.. automodule:: vnag.tools.terminal_tools
   :no-members:

vnag.tools.web_tools
--------------------

.. automodule:: vnag.tools.web_tools
   :no-members:

vnag.tools.todo_tools
---------------------

.. automodule:: vnag.tools.todo_tools
   :no-members:

vnag.tools.interaction_tools
----------------------------

.. automodule:: vnag.tools.interaction_tools
   :no-members:

vnag.tools.subagent_tools
-------------------------

.. automodule:: vnag.tools.subagent_tools
   :no-members:

.. autoclass:: vnag.tools.subagent_tools.SubagentContext

.. autofunction:: vnag.tools.subagent_tools.get_active_subagent_context

.. autofunction:: vnag.tools.subagent_tools.use_subagent_context
