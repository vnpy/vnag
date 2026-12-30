"""兼容原有导入路径，实现见 vnag.host.tasks。"""

from ..host.tasks import (
    background_approval as background_approval,
    task_notice_text as task_notice_text,
    handle_task_command as handle_task_command,
)
