核心模块
========

本页按第一篇到第四篇的阅读顺序介绍 ``vnag`` 的核心接口。后台任务的公开入口见 ``vnag.engine``，进度事件见 ``vnag.object``。

vnag
----

.. automodule:: vnag

数据契约
--------

vnag.constant
~~~~~~~~~~~~~

.. automodule:: vnag.constant
   :members:
   :show-inheritance:

vnag.object
~~~~~~~~~~~

.. automodule:: vnag.object
   :members:
   :show-inheritance:

模型网关
--------

vnag.gateway
~~~~~~~~~~~~

.. automodule:: vnag.gateway
   :members:
   :exclude-members: resolve_attachment_name, resolve_attachment_source
   :show-inheritance:

vnag.catalog
~~~~~~~~~~~~

.. automodule:: vnag.catalog
   :members:
   :show-inheritance:

工具与引擎
----------

vnag.local
~~~~~~~~~~

.. automodule:: vnag.local
   :members:
   :show-inheritance:

vnag.engine
~~~~~~~~~~~

.. automodule:: vnag.engine
   :members:
   :show-inheritance:

后台任务
~~~~~~~~

通过 ``AgentEngine(task_manager=...)`` 启用。模型通过 ``delegate`` 创建任务，宿主通过完成回调取得 ``TaskReport``。

.. autoclass:: vnag.engine.TaskManager
   :members: list_tasks, subscribe, status, wait, cancel, request_close, close

.. autoclass:: vnag.engine.TaskReport
   :members:

vnag.agent
~~~~~~~~~~

.. automodule:: vnag.agent
   :members:
   :show-inheritance:

vnag.subagent
~~~~~~~~~~~~~

.. automodule:: vnag.subagent
   :no-members:

.. autoclass:: vnag.subagent.SubagentContext
   :show-inheritance:

.. autoclass:: vnag.subagent.ChildStreamResult
   :show-inheritance:

.. autofunction:: vnag.subagent.get_active_subagent_context

.. autofunction:: vnag.subagent.use_subagent_context

.. autofunction:: vnag.subagent.collect_child_stream

vnag.window
~~~~~~~~~~~

.. automodule:: vnag.window
   :no-members:

.. autoclass:: vnag.window.WindowAgent
   :show-inheritance:

.. autoclass:: vnag.window.WindowEngine
   :show-inheritance:

vnag.profile
~~~~~~~~~~~~

.. automodule:: vnag.profile
   :members:
   :show-inheritance:

会话与上下文
------------

vnag.storage
~~~~~~~~~~~~

.. automodule:: vnag.storage
   :members:
   :show-inheritance:

vnag.spill
~~~~~~~~~~

.. automodule:: vnag.spill
   :members:
   :show-inheritance:

vnag.compaction
~~~~~~~~~~~~~~~

.. automodule:: vnag.compaction
   :members:
   :show-inheritance:

vnag.retry
~~~~~~~~~~

.. automodule:: vnag.retry
   :members:
   :show-inheritance:

安全与扩展
----------

vnag.policy
~~~~~~~~~~~

.. automodule:: vnag.policy
   :members:
   :exclude-members: ensure_regular_file
   :show-inheritance:

vnag.interaction
~~~~~~~~~~~~~~~~

.. automodule:: vnag.interaction
   :members:
   :exclude-members: active_dispatching_call
   :show-inheritance:

vnag.mcp
~~~~~~~~

.. automodule:: vnag.mcp
   :members:
   :show-inheritance:

vnag.skill
~~~~~~~~~~

.. automodule:: vnag.skill
   :members:
   :show-inheritance:

调试与通用工具
--------------

vnag.tracer
~~~~~~~~~~~

.. automodule:: vnag.tracer
   :members:
   :show-inheritance:

vnag.utility
~~~~~~~~~~~~

.. automodule:: vnag.utility
   :members:
   :show-inheritance:
