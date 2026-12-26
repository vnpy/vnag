"""演示会话级 reasoning_effort 切换、一等 fork() 分支、跨网关切换与 PathPolicy 路径安全。"""

from collections.abc import Generator
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from typing import Any

from vnag.constant import FinishReason
from vnag.engine import AgentEngine
from vnag.gateway import BaseGateway
from vnag.object import Delta, ModelInfo, Profile, Request, Response, Usage
from vnag.policy import PathAccessError, PathPolicy
from vnag.tracer import setup_logging


@contextmanager
def _isolated_env(root: Path) -> Generator[None]:
    """临时隔离用户主目录与当前工作目录，防止离线示例探测或写入真实 ~/.vnag。"""
    keys: tuple[str, ...] = ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH")
    saved_env: dict[str, str | None] = {k: os.environ.get(k) for k in keys}
    saved_cwd: str = os.getcwd()
    try:
        os.environ["HOME"] = str(root)
        os.environ["USERPROFILE"] = str(root)
        drive, tail = os.path.splitdrive(str(root))
        if drive:
            os.environ["HOMEDRIVE"] = drive
            os.environ["HOMEPATH"] = tail or "\\"
        os.chdir(root)
        yield
    finally:
        os.chdir(saved_cwd)
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class _DemoGateway(BaseGateway):
    """记录请求参数（网关、模型、reasoning_effort 与历史条数）的演示网关。"""

    default_name: str = "DemoGw"
    default_setting: dict[str, Any] = {}

    def __init__(self, name: str, model_id: str) -> None:
        """初始化演示网关。"""
        super().__init__()
        self.gateway_name = name
        self._model_id: str = model_id

    def init(self, setting: dict[str, Any]) -> bool:
        """初始化成功。"""
        return True

    def invoke(self, request: Request) -> Response:
        """同步返回参数回显。"""
        return Response(
            id="demo-invoke",
            content="演示会话",
            usage=Usage(input_tokens=4, output_tokens=2),
            finish_reason=FinishReason.STOP,
        )

    def stream(self, request: Request) -> Generator[Delta]:
        """流式回显当前网关、模型、推理强度与上下文消息条数。"""
        effort: str = request.reasoning_effort or "inherit"
        text: str = (
            f"[{self.gateway_name} | model={request.model} | effort={effort} | "
            f"msgs={len(request.messages)}] 已收到：{request.messages[-1].content}"
        )
        yield Delta(
            id="demo-stream",
            content=text,
            usage=Usage(input_tokens=16, output_tokens=18),
            finish_reason=FinishReason.STOP,
        )

    def list_models(self) -> list[ModelInfo]:
        """返回带 reasoning_efforts 能力声明的演示模型。"""
        return [
            ModelInfo(
                id=self._model_id,
                provider=self.gateway_name,
                name=self._model_id,
                reasoning_efforts=["off", "low", "medium", "high"],
                default_reasoning_effort="medium",
            )
        ]


def run_demo() -> None:
    """在完全隔离的临时目录演示 reasoning_effort、fork()、跨网关切换与 PathPolicy。"""
    setup_logging(enable_console=False)
    with tempfile.TemporaryDirectory(prefix="vnag_fork_demo_", ignore_cleanup_errors=True) as tmp_dir:
        base: Path = Path(tmp_dir)
        workspace: Path = base / "workspace"
        home_dir: Path = base / "vnag_home"
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "strategy.py").write_text("STOP_RATIO = 0.02\n", encoding="utf-8")

        with _isolated_env(workspace):
            policy = PathPolicy(cwd=workspace, home_dir=home_dir)
            gw_fast = _DemoGateway("fast_gw", "fast-model")
            gw_deep = _DemoGateway("deep_gw", "deep-reasoner")

            engine = AgentEngine(
                gw_fast,
                gateway_name="fast_gw",
                home_dir=home_dir,
                path_policy=policy,
            )
            engine.add_gateway("deep_gw", gw_deep)
            try:
                engine.init()
                profile = Profile(name="量化研究助手", prompt="你是量化研究助手。", tools=[])
                engine.add_profile(profile)

                parent = engine.create_agent(profile, save=True)
                parent.set_model("fast-model")
                parent.set_reasoning_effort("low")

                print("1) 主分支第 1 轮：")
                for delta in parent.stream("先快速梳理均值回归策略框架"):
                    if delta.content:
                        print("  ", delta.content)

                # 从当前平衡历史创建一等分支，并切换至深度推理网关与 high 档位探索另一条路线
                child = engine.fork_agent(parent.id, save=True)
                child.set_gateway("deep_gw")
                child.set_model("deep-reasoner")
                child.set_reasoning_effort("high")

                print(f"\n2) 分支会话 {child.id}（parent_id={child.session.parent_id}）：")
                for delta in child.stream("在此基础上深度推导波动率自适应止损公式"):
                    if delta.content:
                        print("  ", delta.content)

                print("\n3) 轻量会话元数据索引（无需加载正文）：")
                for meta in engine.list_session_metas():
                    print(
                        f"  - id={meta.id} parent={meta.parent_id or '-'} "
                        f"gw={meta.gateway_name or 'default'} model={meta.model}"
                    )

                print("\n4) PathPolicy 安全边界检查：")
                print("  工作区内文件允许读取:", policy.resolve(workspace / "strategy.py", mode="read"))
                # 使用工作区内的 connect_demo.json 独立验证凭据文件名专属拒绝规则
                try:
                    policy.resolve(workspace / "connect_demo.json", mode="read")
                except PathAccessError as exc:
                    print(f"  凭据文件名规则已拦截: {exc.reason}")
            finally:
                engine.close()


def main() -> None:
    """运行会话分叉、推理强度与路径安全演示。"""
    run_demo()


if __name__ == "__main__":
    main()
