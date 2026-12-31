"""文件与检索工具。读写均经 PathPolicy 校验，修改操作共用进程内写锁。"""


import codecs
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Final

from pydantic.json_schema import SkipJsonSchema

from .. import image
from ..gateway import sanitize_diagnostic
from ..interaction import active_dispatching_call, get_cancel_check
from ..local import LocalTool
from ..object import ToolError, ToolOutput
from ..policy import PathAccessError, PathPolicy, ensure_regular_file, resolve_path_policy, use_path_policy
from ..spill import READ_MAX_LINE_CHARS
from .helpers import file_patch, file_search

# 文本分页读取默认窗口与输出预算
READ_DEFAULT_OFFSET: Final[int] = 1  # 单位：1-based 行号
READ_DEFAULT_LIMIT: Final[int] = 2000  # 默认页长，也是单次读取的行数上限
READ_MAX_BYTES: Final[int] = 50 * 1024  # 仅计正文和行间换行的 UTF-8 字节数
_READ_CHUNK_BYTES: Final[int] = 16 * 1024  # 限制定位页首时需逐行跳过的块内文本量


def read(
    file_path: Annotated[str, "Path to read, resolved by the filesystem backend."],
    offset: Annotated[int, "1-based first line to return. Defaults to 1."] = READ_DEFAULT_OFFSET,
    limit: Annotated[int, "Maximum number of lines to return. Defaults to 2000."] = READ_DEFAULT_LIMIT,
) -> str:
    """
    按行读取 UTF-8 文件，跳过开头的 BOM，返回带行号的正文和分页提示。

    从第 1 行起计数，每页最多 2000 行，正文最多 50 KiB。单行超过 2000 个 UTF-16 码元时截断。
    """
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 1:
        raise ToolError("invalid arguments: offset must be a positive integer")

    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ToolError("invalid arguments: limit must be a positive integer")

    if limit > READ_DEFAULT_LIMIT:
        raise ToolError(f"invalid arguments: limit must be less than or equal to {READ_DEFAULT_LIMIT}")

    target = resolve_path_policy().resolve_file(file_path, "read")
    display_path = str(target)
    ensure_regular_file(target, display_path, operation="read")
    page = _read_lines(target, display_path, offset=offset, limit=limit)
    return _format_read(display_path, page, offset=offset)


def write(
    file_path: Annotated[
        str,
        "Path to write, resolved by the filesystem backend. Provide `file_path` before `content` in the arguments.",
    ],
    content: Annotated[str, "Full UTF-8 text content to write."],
) -> str:
    """原样写入 UTF-8 文本，自动创建父目录，已有普通文件将被整篇覆盖。"""
    with file_patch.write_lock() as check_cancelled:
        target = resolve_path_policy().resolve_file(file_path, "write")
        try:
            exists = target.exists()
            check_cancelled()
            file_patch.atomic_write_text(target, content)
        except OSError as exc:
            raise ToolError(f'cannot write "{target}": {exc}') from exc

    verb = "Updated" if exists else "Created"
    return _format_file(str(target), f"{verb} file")


def edit(
    file_path: Annotated[
        str, "Path to edit, resolved by the filesystem backend. "
        "Provide `file_path` before `old_string` and `new_string` in the arguments.",
    ],
    old_string: Annotated[str, "Literal text to replace."],
    new_string: Annotated[str, "Literal replacement text. Use an empty string to delete the match."],
    *,
    replace_all: Annotated[
        bool, "Replace all matches. Defaults to false; when false, old_string must appear exactly once.",
    ] = False,
) -> str:
    """
    在已有 UTF-8 文件中按字面量替换文本。默认要求唯一匹配，replace_all=True 时替换全部匹配。

    将原文和参数中的 CRLF 统一为 LF 后匹配，写回时按原文开头的主要换行风格恢复行尾，不保留原文件的 BOM。
    """
    if not old_string:
        raise ToolError("invalid arguments: old_string must be a non-empty string")

    if old_string == new_string:
        raise ToolError("invalid arguments: old_string and new_string must differ")

    with file_patch.write_lock() as check_cancelled:
        target = resolve_path_policy().resolve_file(file_path, "write")
        original = file_patch.read_for_update(target)
        before = original.replace("\r\n", "\n")
        old_string = old_string.replace("\r\n", "\n")
        new_string = new_string.replace("\r\n", "\n")

        matches = before.count(old_string)
        if not matches:
            raise ToolError(f'old_string was not found in "{target}"')

        if matches > 1 and not replace_all:
            raise ToolError(
                f'old_string matched {matches} times in "{target}"; '
                "provide a more specific old_string or set replace_all to true"
            )

        after = file_patch.restore_newlines(before.replace(old_string, new_string), original)
        check_cancelled()
        try:
            file_patch.atomic_write_text(target, after)
        except OSError as exc:
            raise ToolError(f'cannot write "{target}": {exc}') from exc

    if replace_all:
        return f"The file {target} has been updated. All occurrences were successfully replaced."
    return f"The file {target} has been updated successfully."


def apply_patch(
    input: Annotated[  # noqa: A002  # 补丁工具的公开参数名为 input。
        str,
        "Patch text: start with *** Begin Patch and end with *** End Patch. "
        "Use *** Add File: path with + lines; *** Update File: path, optionally followed by *** Move to: path, "
        "with @@ or @@ context and space-prefixed context, + added, or - removed lines; "
        "*** End of File anchors the last hunk to the file end. Use *** Delete File: path to delete. "
        "Paths are relative to the Session working directory.",
    ],
) -> str:
    """预检整份补丁后依次创建、修改、移动或删除文件。执行中途失败时保留已完成的修改。"""
    return file_patch.apply_patch(input, resolve_path_policy())


def glob(
    pattern: Annotated[
        str, 'Glob pattern to match file paths against (e.g. "**/*.ts", "src/**/*.test.js"). '
        'A pattern with no "/" matches the basename at any depth, so "*" and "*.ts" both search the whole tree; '
        'include a separator to anchor the depth.',
    ],
    path: Annotated[
        str | SkipJsonSchema[None], "Directory to search in. Defaults to the session workspace; a relative path resolves against it.",
    ] = None,
) -> str:
    """按修改时间列出匹配的文件。省略路径时在会话工作目录检索。"""
    return file_search.run_glob(pattern, path, resolve_path_policy())


def grep(
    pattern: Annotated[str, "Regular expression to search for (ripgrep syntax)."],
    path: Annotated[
        str | SkipJsonSchema[None], "File or directory to search. Defaults to the session workspace; a relative path resolves against it.",
    ] = None,
    include: Annotated[
        str, 'One glob filter for which files to search (e.g. "*.ts", "*.{js,jsx}"). Not a list; negation is not supported.',
    ] = "",
) -> str:
    """用 ripgrep 搜索文本，按文件分组列出行号和行首预览。"""
    return file_search.run_grep(pattern, path, include, resolve_path_policy())


def read_image(path: str) -> ToolOutput:
    """
    读取工作区内的本地图片文件（支持 PNG、JPEG、GIF、WebP，单图上限 5 MiB），并以图像附件回传模型。

    适用于查看截图、图表、扫描件、渲染后的 PDF 页面等视觉内容；按文件真实魔数校验格式与尺寸，
    拒绝目录、越界路径、超大文件与非图片文件。读取文本或代码请使用 `read`。
    """
    return image.read_image(path, resolve_path_policy(), max_bytes=image.IMAGE_MAX_BYTES)


def _format_file(display_path: str, content: str) -> str:
    """为读取正文和写入回执附上文件路径和类型。"""
    return f"<path>{display_path}</path>\n<type>file</type>\n<content>\n{content}\n</content>"


@dataclass(slots=True)
class _ReadPage:
    """按字节预算收集当前页。"""

    remaining_bytes: int
    max_line_length: int

    # 页内行号与显示文本，以及跨块残行的有限前缀。
    lines: list[tuple[int, str]] = field(default_factory=list)
    truncated_by_bytes: bool = False
    pending: str = ""

    # 整份文件的统计不受页长限制。
    total_lines: int = 0

    def collect(self, chunk: str, number: int, *, offset: int, limit: int) -> None:
        """从块首行号开始定位窗口，只保留当前页中的文本。"""
        # 块内包含窗口起点时，跳过前面的完整行。
        start = 0
        while number < offset:
            start = chunk.index("\n", start) + 1
            number += 1

        # 多留两个字符，区分边界处的 CRLF 和真正超长的行。
        while start < len(chunk) and len(self.lines) < limit and not self.truncated_by_bytes:
            end = chunk.find("\n", start)
            room = self.max_line_length + 2 - len(self.pending)
            if end < 0:
                self.pending += chunk[start : start + room]
                return

            self.finish_line(number, chunk[start : min(end, start + room)])
            number += 1
            start = end + 1

    def finish_line(self, number: int, tail: str = "") -> None:
        """单行先按 UTF-16 码元截断，再按 UTF-8 字节预算决定是否整行收录。"""
        text = (self.pending + tail).removesuffix("\r")
        self.pending = ""

        # 切在代理对中间时用替换字符，确保结果可序列化为 UTF-8。
        units = text.encode("utf-16-le") if len(text) * 2 > self.max_line_length else b""
        if len(units) > self.max_line_length * 2:
            prefix = units[:self.max_line_length * 2].decode("utf-16-le", errors="replace")
            text = f"{prefix}... (line truncated to {self.max_line_length} chars)"

        line_bytes = len(text.encode()) + (1 if self.lines else 0)
        if line_bytes > self.remaining_bytes:
            self.truncated_by_bytes = True
            return

        self.lines.append((number, text))
        self.remaining_bytes -= line_bytes


def _read_lines(
    target: Path,
    display_path: str,
    *,
    offset: int,
    limit: int,
    max_line_length: int = READ_MAX_LINE_CHARS,
    max_bytes: int = READ_MAX_BYTES,
) -> _ReadPage:
    """按块扫描整个文件，只为窗口内的行保留有限长度的前缀。"""
    page = _ReadPage(max_bytes, max_line_length)
    decoder = codecs.getincrementaldecoder("utf-8")()
    first_chunk = True
    has_unfinished_line = False
    try:
        with target.open("rb") as stream:
            # 在同一文件描述符上取样和解码，避免两次打开之间文件被替换。
            file_patch.check_text_sample(stream.peek(8192), display_path)
            while data := stream.read(_READ_CHUNK_BYTES):
                chunk: str = decoder.decode(data)
                if not chunk:
                    continue

                if first_chunk:
                    chunk = chunk.removeprefix("\ufeff")
                    first_chunk = False

                has_unfinished_line = bool(chunk) and not chunk.endswith("\n")
                first_line = page.total_lines + 1
                page.total_lines += chunk.count("\n")
                if page.total_lines + 1 >= offset:
                    page.collect(chunk, first_line, offset=offset, limit=limit)

            # 即使已收满一页，也要拒绝文件末尾残缺的 UTF-8 字符。
            decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise ToolError(f'cannot read "{display_path}": invalid UTF-8 text') from exc
    except OSError as exc:
        raise ToolError(f'cannot read "{display_path}": {exc}') from exc

    if has_unfinished_line:
        page.total_lines += 1
    if page.pending:
        page.finish_line(page.total_lines)

    # 空文件允许从第一行读取，返回空页。
    if not page.truncated_by_bytes and offset > page.total_lines and not (page.total_lines == 0 and offset == 1):
        raise ToolError(f'offset {offset} is out of range for "{display_path}" ({page.total_lines} lines)')

    return page


def _format_read(display_path: str, page: _ReadPage, *, offset: int) -> str:
    """按实际输出的末行生成续读或文件尾提示。"""
    lines = page.lines
    end_line = lines[-1][0] if lines else max(0, offset - 1)

    if page.truncated_by_bytes:
        footer = f"(Output capped. Showing lines {offset}-{end_line}. Use offset={end_line + 1} to continue.)"
    elif end_line < page.total_lines:
        footer = (
            f"(Showing lines {offset}-{end_line} of {page.total_lines}. "
            f"Use offset={end_line + 1} to continue.)"
        )
    else:
        footer = f"(End of file - total {page.total_lines} lines)"

    if lines:
        numbered = "\n".join(f"{number}: {text}" for number, text in lines)
        return _format_file(display_path, f"{numbered}\n\n{footer}")
    return _format_file(display_path, footer)


def _file_policy(arguments: dict[str, Any], values: dict[str, Any]) -> PathPolicy:
    """普通放行与单次提权分离，嵌套调用不能借用外层的审批。"""
    policy = resolve_path_policy()
    mode = values.pop("sandbox_permissions", None)
    justification = values.pop("justification", None)
    if mode is None:
        if justification and justification.strip():
            raise ToolError("invalid escalation: justification is only valid together with sandbox_permissions")
        return policy

    if mode == policy.sandbox_mode:
        return policy
    if justification is None:
        raise ToolError("invalid escalation: sandbox_permissions requires a justification")
    if not justification.strip():
        raise ToolError("invalid justification: expected a non-empty sentence")
    if policy.sandbox_mode == "danger-full-access":
        return policy

    dispatch = active_dispatching_call.get()
    if not dispatch or dispatch[0].arguments is not arguments or not (approve := dispatch[1].approve_file_escalation):
        raise ToolError(f'sandbox escalation to "{mode}" requires approval, but no approval service is composed')
    if approve(dispatch[0].model_copy(deep=True)) is not True:
        raise ToolError(
            f'the user rejected escalating this operation to "{mode}"; '
            "it stays denied, so stop and explain instead of working around it"
        )
    return policy.with_file_access(mode)


class _FileTool(LocalTool):
    """文件和检索工具仅传递声明的参数，并按 JSON 类型向模型报告输入错误。"""

    def __init__(self, function: Callable[..., str], *, description: str, read_only: bool = False) -> None:
        """分页参数在协议中为数字，文件修改工具额外声明单次权限请求。"""
        super().__init__(function, description=description, concurrency_safe=read_only, read_only=read_only)
        self.parameters.pop("additionalProperties", None)
        fields = self.parameters["properties"]
        for spec in fields.values():
            spec.pop("default", None)
            if spec["type"] == "integer":
                spec["type"] = "number"

        if not read_only:
            fields["sandbox_permissions"] = {
                "type": "string",
                "enum": ["workspace-write", "danger-full-access"],
                "description": (
                    "The narrowest wider sandbox mode for a one-shot retry of the exact operation "
                    "the sandbox just denied; the retry asks the user for approval."
                ),
            }
            fields["justification"] = {
                "type": "string",
                "description": (
                    "Required with sandbox_permissions: one sentence for the user explaining why this exact "
                    "file operation needs the wider access. Use the language of the user’s current request."
                ),
            }

    def _parse_fields(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ToolError("invalid arguments: expected an object")
        values: dict[str, Any] = {}
        errors = [
            f'missing required property "{name}"' for name in self.parameters["required"] if name not in arguments
        ]
        types = {str: "string", int: "number", float: "number", bool: "boolean"}
        for name, spec in self.parameters["properties"].items():
            if name not in arguments:
                continue
            value = arguments[name]
            if types.get(type(value)) != spec["type"]:
                errors.append(f'"{name}" must be a {spec["type"]}')
            elif "enum" in spec and value not in spec["enum"]:
                choices = json.dumps(spec["enum"], separators=(",", ":"))
                errors.append(f'"{name}" must be one of {choices}')
            else:
                values[name] = value

        if errors:
            raise ToolError("invalid arguments: " + "; ".join(errors))
        return values

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """先汇总缺失字段和类型错误，再检查文件路径与分页窗口。"""
        values = self._parse_fields(arguments)
        if "file_path" in values and not values["file_path"].strip():
            raise ToolError("invalid arguments: file_path must be a non-empty string")
        if self.read_only:
            for key in ("offset", "limit"):
                number = values.get(key)
                if isinstance(number, float) and number.is_integer():
                    values[key] = int(number)
        return values

    def execute(self, arguments: dict[str, Any]) -> str:
        """本次审批只作用于已经校验过的参数，返回后恢复原策略。"""
        try:
            if self.name in ("glob", "grep") and (cancelled := get_cancel_check()) is not None and cancelled():
                raise ToolError("tool call aborted before dispatch")
            values = self.validate_arguments(arguments)
            with use_path_policy(_file_policy(arguments, values)):
                return str(self.function(**values))
        except file_search.SearchCommandError as exc:
            raise file_search.SearchCommandError(f"Error: {exc}") from exc
        except (ToolError, OSError, UnicodeError) as exc:
            message = str(exc)
            if isinstance(exc, PathAccessError) and exc.reason.startswith(("[sandbox:", "cannot resolve")):
                message = exc.reason
            raise ToolError(f"Error: {sanitize_diagnostic(message)}") from exc


read_tool: LocalTool = _FileTool(
    read, description="Read a UTF-8 text file and return line-numbered content.", read_only=True,
)
write_tool: LocalTool = _FileTool(write, description="Create or fully replace a UTF-8 text file.")
edit_tool: LocalTool = _FileTool(edit, description="Edit an existing UTF-8 text file by replacing literal text.")
apply_patch_tool: LocalTool = _FileTool(
    apply_patch,
    description=(
        "Create, update, delete, or move UTF-8 text files with one patch; "
        "prefer it over multiple edit calls when a change spans several files or separated regions."
    ),
)

glob_tool: LocalTool = _FileTool(
    glob,
    description=(
        "Find files, not directories, whose paths match a glob pattern, including hidden and ignored files. "
        f"Returns up to {file_search.GLOB_MAX_RESULTS} paths in modification-time order; a larger result keeps the first paths "
        "and reports where the complete list was saved."
    ),
    read_only=True,
)
grep_tool: LocalTool = _FileTool(
    grep,
    description=(
        "Search file contents with a ripgrep regular expression. Returns matching lines with line numbers, grouped by file. "
        f"Returns up to {file_search.GREP_MAX_MATCHES} matches; a larger result reports where the complete match list was saved."
    ),
    read_only=True,
)

read_image_tool: LocalTool = LocalTool(read_image, concurrency_safe=True, read_only=True)
