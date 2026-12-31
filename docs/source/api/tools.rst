内置工具
========

``LocalManager`` 自动发现 ``vnag/tools/`` 下的 17 个内置工具。其中 15 个显式构造 ``LocalTool`` 或其子类，子代理入口 ``delegate`` 和模型发现工具 ``list_models`` 使用 ``@tool`` 装饰器。
本地工具的文档字符串和参数注解用于生成 JSON Schema。TaskAgent 按当前会话的授权生成
``delegate`` 的模型可见定义和角色候选。工具用途、调度与路径约束见第 18 章。

终端入口通过 ``vnag.profile.SHELL_TOOL`` 获取。在 Windows 注册 ``pwsh``，在其他平台注册 ``bash``。后台终端作业由 ``job_list``、``job_output`` 和 ``job_kill`` 管理。

引擎启用 ``TaskManager`` 后额外注册 ``task_status``、``task_wait`` 和 ``task_cancel``，三者分别按 ``Profile.tools`` 授权。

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

兼容旧导入路径与自动发现锚点，核心委派运行时实现见 ``vnag.subagent``。

.. automodule:: vnag.tools.subagent_tools
   :no-members:

.. autoclass:: vnag.tools.subagent_tools.SubagentContext

.. autofunction:: vnag.tools.subagent_tools.get_active_subagent_context

.. autofunction:: vnag.tools.subagent_tools.use_subagent_context
