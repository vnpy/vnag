# 第 16 章：多网关、推理签名与多模态

## 学习目标

- 了解 13 家内置网关的两大协议族与懒加载注册表，知道缺少可选 SDK 时会发生什么。
- 会在一个引擎里注册多个网关，并为会话、分支、子代理分别路由。
- 理解模型能力目录、`reasoning_effort` 的三级优先级与 `max_tokens` 的推导规则。
- 理解 `history_epoch` 为什么能防止把旧推理签名回放给另一个模型。
- 知道图片与文件附件如何进入请求、如何在长对话中被剪掉。

## 最小离线 Demo

第 6 章的 `examples/agent/run_fork_and_effort.py` 同时演示了多网关和推理强度。演示网关在 `list_models()` 中声明了支持的推理档位：

```{literalinclude} ../../../examples/agent/run_fork_and_effort.py
:language: python
:pyobject: _DemoGateway.list_models
```

`stream()` 把收到的网关、模型、推理强度和消息条数原样回显，便于观察路由结果：

```{literalinclude} ../../../examples/agent/run_fork_and_effort.py
:language: python
:pyobject: _DemoGateway.stream
```

## 原理

### 13 家网关与懒加载

| 协议族 | 网关 | 说明 |
| :--- | :--- | :--- |
| 原生协议（直接继承 `BaseGateway`） | `OpenAI`、`Completion`、`Anthropic`、`Bedrock`、`Gemini`、`Ollama` | 分别对接 OpenAI Responses、Chat Completions、Anthropic Messages、AWS Bedrock Converse、`google-genai`、Ollama |
| Completion 派生（继承 `CompletionGateway`） | `DeepSeek`、`MiniMax`、`BaiLian`、`OpenRouter`、`Moonshot`、`ZhiPu`、`Volcengine` | 只覆写思考字段解析与扩展请求体等钩子 |

逐家的类名、模块、可选依赖与配置字段见第 18 章的网关表。

`vnag.gateways` 是一个懒加载注册表：`get_gateway_names()`、`len(GATEWAY_CLASSES)`、`"Anthropic" in GATEWAY_CLASSES` 都只查询已注册的名称，不导入任何厂商 SDK；只有 `get_gateway_class("Anthropic")` 或 `from vnag.gateways import AnthropicGateway` 才真正导入子模块。缺少 SDK 时抛出 `ImportError`，消息里带 `pip install vnag[anthropic]` 之类的安装提示。`get_gateway_class()` 遇到未知名称时回退到 `CompletionGateway`，便于接入自定义 OpenAI 兼容端点。

### 为宿主注册网关类型

在自己的 Python 启动脚本中，可以让多个兼容端点使用同一个网关类，各自保存连接参数。请在创建引擎或打开设置页之前完成注册。

```python
from vnag.gateways import CompletionGateway, register_gateway

register_gateway("Office", CompletionGateway)
```

此后，同一进程中的 GUI 设置页会列出 `Office`。宿主按注册名读取 `connect_office.json`，可通过 `--gateway Office` 选中它。GUI 按网关类的 `default_name` 沿用相应厂商的必填项校验。注册只在当前进程生效，重新启动时要再次执行。直接在另一个终端启动 `vnag` 不会继承这次注册。

传入的类须为可无参构造的 `BaseGateway` 具体子类。名称限英文字母、数字、下划线和连字符。重名默认报错，精确同名可用 `replace=True` 替换，大小写不同的同名项会共用配置文件，因此始终拒绝。替换只影响后续按名称获取的类型，已创建的实例和直接导入的内置类保持原样。

如果手里已经有网关实例，用 `engine.add_gateway()` 即可让当前引擎的会话切换到它。该操作不会给 GUI 增加配置表单。

### 一个引擎，多个网关

```python
engine = AgentEngine(fast_gateway, gateway_name="fast_gw")
engine.add_gateway("deep_gw", deep_gateway)
engine.list_gateways()                      # ['fast_gw', 'deep_gw']
agent = engine.create_agent(profile, gateway_name="deep_gw")
agent.set_gateway("fast_gw")                # 切回，持久化到 Session.gateway_name
```

`Session.gateway_name` 为空表示跟随引擎的默认主网关。四个宿主启动时还会注册已保存配置且初始化成功的其他网关，名称就是网关名（如 `DeepSeek`）。`AgentTool` 可以用 `gateway_name=` 固定子智能体的网关，自由咨询可通过不带 `agent` 的 `delegate` 调用临时指定网关，而固定角色始终使用宿主绑定的路由（第 10 章）。

`engine.get_cached_models()` 只读缓存。`engine.list_models(gateway_name)` 先查该网关的缓存，未命中才调用网关，且只缓存非空列表。即使你要找的模型不在表中，已有的非空缓存也会直接返回。

### 模型能力目录

`vnag/catalog.py` 内置一张静态模型能力表，记录常见模型的 `context_window`、`max_output_tokens`、`reasoning_efforts` 与 `default_reasoning_effort`。`BaseGateway.get_model_info()` 与 `get_model_info()` 零网络查询这张表，带日期后缀的快照 ID 会回退匹配基线模型。

查询单个模型时，`vnag.compaction.resolve_model_info()` 默认先读网关静态信息，再查引擎缓存。两者同时命中时，窗口和输出上限优先取缓存中的正数。比如静态窗口是 32,768，缓存窗口是 65,536，就按 65,536 计算。

只有显式传入 `allow_list_models=True`，且合并后仍缺窗口或输出上限，才会调用 `engine.list_models()`。仅缺推理档位不会触发查询。普通推理默认使用已有信息，按窗口比例压缩、生成摘要或查询子代理模型详情时可以按需查列表。

### 推理强度与 `max_tokens`

推理强度按三级优先级解析（`TaskAgent._resolve_reasoning_effort`）：

1. 会话级 `Session.reasoning_effort`，由 `set_reasoning_effort()` 或 `--reasoning` 设置；
2. `Profile.reasoning_effort`；
3. 都为空时传 `None`，由网关使用自己的默认值（如 `connect_*.json` 里的 `reasoning_effort`）。

`Profile.max_tokens` 留空时，普通回复、工具调用后的下一步、标题和摘要统一使用 `resolve_max_tokens()` 计算输出预算；显式设置正整数时直接使用该值。

- 已知 `max_output_tokens` 的模型按目录上限与软上限 **384,000** 的较小值自动计算：例如 `deepseek-flash` 使用 384,000，`claude-sonnet-4-6` 使用 128,000，`o3` 使用 100,000，`deepseek-chat` 使用 8,192。模型未声明输出上限时默认使用 **65,536（64K）**。如果服务端实际限制更低，请显式设置 `max_tokens`。
- 固定思考预算达到自动上限时，自动预算会尝试再为正文留出 8,192 个 token，仍受模型上限和上下文窗口约束。
- 已知窗口时，扣除固定思考预算后，至少为输入保留剩余窗口的一半（64K 基线内沿用至多保留 32,768 的小窗保护）。例如窗口为 65,536 且未启用固定思考时，自动输出最多使用 32,768 个 token；即使模型元数据异常上报 `max_output_tokens == context_window`，也会为输入保留至少一半窗口。

直接调用 `AnthropicGateway` 时，调用方仍须提供正整数 `Request.max_tokens`。

### 思考文本的来源

同一条响应可能同时带有 `reasoning_content` 和 `reasoning_details`。DeepSeek、BaiLian、Moonshot、Volcengine 和 ZhiPu 从前者提取思考文本。MiniMax 和 OpenRouter 从后者读取推理块。普通 Completion 默认忽略这两个扩展字段。完整响应和流式分片采用相同的字段选择规则。

### 推理签名与 `history_epoch`

部分厂商会在助手消息里返回加密的推理块或签名（存放在 `Message.reasoning`），下一轮必须原样回传，且只对同一个模型有效。把 A 模型的签名发给 B 模型，往往直接被服务端拒绝。

VNAG 的做法是给每条助手消息打上 `source_gateway`、`source_model` 与 `history_epoch`，出站投影时，`TaskAgent._can_replay_reasoning()` 要求 `history_epoch` 一致。网关和模型分别比较，只有消息来源与当前值都非空时才检查该项。旧消息若缺少 `source_gateway` 或 `source_model`，就跳过对应比较。代际不同或任一已知来源冲突时，从出站副本剥离 `reasoning` 与 `thinking`。

会话的 `history_epoch` 在这些时刻加一：

| 时刻 | 方法 |
| :--- | :--- |
| 切换到不同模型 | `set_model()` |
| 切换到实际不同的网关 | `set_gateway()` |
| 创建分支 | `fork()` |
| 提交滚动摘要 | `_commit_compaction()`，仅结转保留窗口与活跃轮次交集内仍可回放的推理信息 |

持久化历史里的推理数据不会被删除，切回原模型后的新消息照常工作。

### 多模态附件

`Attachment` 有 `kind`（`image` 或 `file`）、`path` 或 `url`（二选一）、`mime`、`name`、`sha256` 字段。本地附件的权限检查取决于来源。

- **用户附件。** 通过 `agent.stream(prompt, attachments=[...])` 传入本地文件时，调用方应先确认路径和读取权限。OpenAI 和 Completion 网关会直接读取文件，不能依赖工具的 `PathPolicy` 替用户附件做检查。
- **工具附件。** 会话调用 `read_image` 时先检查当前网关能否回传工具图片。Completion 及其派生网关、Gemini 和 Ollama 会在读取文件前返回工具错误，原会话可以继续。OpenAI Responses、Anthropic 和 Bedrock 按 `PathPolicy` 读取图片，并通过 `ToolOutput` 返回附件。回放历史工具图片时，即使已有缓存，也要先按当前策略重新鉴权。工具附件禁止内联 `data:` URL。

自定义网关继承父类的 `supports_tool_images`。`BaseGateway` 默认为 `True`，Completion、Gemini 和 Ollama 设为 `False`。如果派生网关自行实现了工具图片回传，请覆写为 `True`。这个标志只描述网关的工具结果格式，模型是否支持图片输入还需单独确认。切换网关前请留意历史消息中的工具图片，无法回传这些附件的网关仍会在组装请求时报错。

各网关在出站时把附件转换成自己的多模态格式。首帧前上下文溢出恢复时，出站剪枝按最近 1 轮与最近 1 条带附件的工具结果保留原图，更早的替换为省略说明（第 7 章）。

## 关键帧：分支切换模型后的出站投影

| 消息 | `source_model` | `history_epoch` | 发往 `deep-reasoner` 时 |
| :--- | :--- | :--- | :--- |
| 主会话第 1 轮助手回复 | `fast-model` | 旧值 | 剥离 `reasoning` / `thinking`，保留正文 |
| 分支第 1 轮助手回复 | `deep-reasoner` | 当前值 | 原样回放 |

## 源码阅读卡片

| 符号 | 位置 | 看什么 |
| :--- | :--- | :--- |
| `GATEWAY_CLASSES`、`get_gateway_names`、`get_gateway_class`、`register_gateway` | `vnag/gateways/__init__.py` | 懒加载注册表与安装提示 |
| `AgentEngine.add_gateway`、`get_gateway`、`list_gateways`、`list_models`、`get_cached_models` | `vnag/engine.py` | 多网关注册与模型缓存 |
| `get_model_info`、`list_static_models`、`merge_model_infos` | `vnag/catalog.py` | 静态能力表 |
| `resolve_model_info`、`resolve_max_tokens`、`resolve_thinking_budget` | `vnag/compaction.py` | 模型元数据与输出预算 |
| `TaskAgent._resolve_reasoning_effort`、`_can_replay_reasoning`、`_project_messages`、`set_gateway`、`set_model` | `vnag/agent.py` | 推理强度与签名隔离 |
| `AnthropicGateway`、`BedrockGateway`、`GeminiGateway` | `vnag/gateways/` 下对应模块 | 原生推理块的转换 |

## 断点观察点

- 在 `resolve_model_info`、`AgentEngine.list_models` 和目标网关的 `list_models` 处设断点，观察缓存命中后哪一步会跳过。
- `TaskAgent._can_replay_reasoning`：切换模型后观察返回值。
- 各网关把 `Message.attachments` 转换为厂商格式的函数：观察图片如何编码。

## 对应离线测试

- `tests/test_multi_gateway.py`：多网关注册、路由与切换。
- `tests/test_s25_hardening.py` 与 `tests/test_stage2_multimodal_and_core.py` 覆盖模型查询和思考字段选择。
- `tests/test_catalog_effort_and_anthropic.py`：能力目录、推理档位与 Anthropic 输出预算。
- `tests/test_bedrock_reasoning.py`、`tests/test_gemini_stream.py`：原生推理块与流式解析。
- `tests/test_message_attachments.py`：附件与多模态转换。
