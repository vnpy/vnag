"""第 4 章。由函数签名生成工具说明，再观察引擎如何回传成功和失败。"""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from vnag.engine import AgentEngine
from vnag.gateways.completion_gateway import CompletionGateway
from vnag.local import tool
from vnag.object import ToolCall
from vnag.policy import PathPolicy


@tool(concurrency_safe=True)
def divide(total: int, count: int) -> str:
    """计算每份的平均值，份数必须大于零。"""
    if count <= 0:
        raise ValueError("份数必须大于零")
    return str(total / count)


def run_calls(engine: AgentEngine) -> None:
    """让同一个工具分别处理有效参数和会触发异常的参数。"""
    engine.register_tool(divide)
    print("JSON Schema:", divide.get_schema().model_dump_json(indent=2))
    print(f"concurrency_safe={engine.is_tool_concurrency_safe(divide.name)}")

    for count in (2, 0):
        call = ToolCall(id=f"divide-{count}", name=divide.name, arguments={"total": 84, "count": count})
        result = engine.execute_tool(call)
        print(f"count={count} is_error={result.is_error} {result.content}")


def main() -> None:
    """只使用引擎的工具路由，无需初始化网关客户端或请求模型。"""
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        home = workspace / "home"
        policy = PathPolicy(cwd=workspace, home_dir=home)
        with closing(AgentEngine(CompletionGateway(), home_dir=home, path_policy=policy)) as engine:
            engine.init()
            run_calls(engine)


if __name__ == "__main__":
    main()
