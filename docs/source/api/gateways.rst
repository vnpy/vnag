网关实现
========

``vnag.gateways`` 是懒加载注册表，列名称时不导入任何厂商 SDK。下面先列注册表，
再按协议族列出 13 个网关模块。带可选依赖的网关需要先安装对应 extra，例如 ``pip install "vnag[anthropic]"``。

vnag.gateways
-------------

.. py:module:: vnag.gateways

``get_gateway_names()`` 先列出内置类型，再按注册顺序追加外部类型。GUI 的连接设置页按名称排序。
按名称或类名首次取类时才导入对应子模块，缺少可选 SDK 时抛出带 ``pip install`` 提示的 ``ImportError``。

.. autodata:: vnag.gateways.GATEWAY_CLASSES
   :no-value:

.. autofunction:: vnag.gateways.register_gateway

.. autofunction:: vnag.gateways.get_gateway_names

.. autofunction:: vnag.gateways.get_gateway_class

原生协议网关
------------

直接继承 ``BaseGateway`` 的 6 个网关，各自实现一种厂商协议。

vnag.gateways.completion_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.completion_gateway
   :members:
   :show-inheritance:

vnag.gateways.openai_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.openai_gateway
   :members:
   :show-inheritance:

vnag.gateways.anthropic_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.anthropic_gateway
   :members:
   :show-inheritance:

vnag.gateways.bedrock_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.bedrock_gateway
   :members:
   :show-inheritance:

vnag.gateways.gemini_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.gemini_gateway
   :members:
   :show-inheritance:

vnag.gateways.ollama_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.ollama_gateway
   :members:
   :show-inheritance:

Completion 派生网关
-------------------

继承 ``CompletionGateway`` 的 7 个厂商网关，只覆写思考字段解析与扩展请求体等钩子。

vnag.gateways.deepseek_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.deepseek_gateway
   :members:
   :show-inheritance:

vnag.gateways.minimax_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.minimax_gateway
   :members:
   :show-inheritance:

vnag.gateways.bailian_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.bailian_gateway
   :members:
   :show-inheritance:

vnag.gateways.openrouter_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.openrouter_gateway
   :members:
   :show-inheritance:

vnag.gateways.moonshot_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.moonshot_gateway
   :members:
   :show-inheritance:

vnag.gateways.zhipu_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.zhipu_gateway
   :members:
   :show-inheritance:

vnag.gateways.volcengine_gateway
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: vnag.gateways.volcengine_gateway
   :members:
   :show-inheritance:
