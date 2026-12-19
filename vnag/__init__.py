# The MIT License (MIT)

# Copyright (c) 2025-present, Xiaoyou Chen

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""VNAG（VeighNa Agent）核心框架包。"""

from .constant import ErrorCode, FinishReason, PermissionMode, Role, StopReason
from .engine import AgentEngine, BasePlugin, PluginContext
from .event import AgentEvent
from .gateway import BaseGateway
from .object import (
    Message,
    ModelInfo,
    ModelRoute,
    Profile,
    Request,
    ToolSchema,
    Usage,
)
from .policy import BasePolicy
from .runtime import AsyncRuntime, EventStream
from .session import Session, SessionStore
from .tool import LocalTool, tool

__version__ = "1.0.0a1"

__all__ = [
    "__version__",
    "Role",
    "FinishReason",
    "StopReason",
    "PermissionMode",
    "ErrorCode",
    "Usage",
    "Message",
    "ToolSchema",
    "ModelRoute",
    "ModelInfo",
    "Request",
    "Profile",
    "AgentEvent",
    "BaseGateway",
    "BasePolicy",
    "BasePlugin",
    "PluginContext",
    "AsyncRuntime",
    "EventStream",
    "Session",
    "SessionStore",
    "LocalTool",
    "tool",
    "AgentEngine",
]
