from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from db.database import db_cursor


@tool
def set_reminder(message: str, remind_at: str, config: RunnableConfig) -> str:
    """设置一个定时提醒。

    Args:
        message: 提醒内容（必填）
        remind_at: 提醒时间，格式 YYYY-MM-DD HH:MM（必填），例如 "2024-03-15 14:30"

    Returns:
        操作结果描述
    """
    # 从 LangGraph config 中提取 chat_id（Telegram 用户 ID），CLI 模式下为 None
    chat_id = config.get("configurable", {}).get("chat_id") if config else None
    with db_cursor() as cur:
        cur.execute(
            "INSERT INTO reminders (message, remind_at, chat_id) VALUES (?, ?, ?)",
            (message, remind_at, chat_id),
        )
        reminder_id = cur.lastrowid
    return f"⏰ 已设置提醒 #{reminder_id}：「{message}」，将在 {remind_at} 提醒你。"


@tool
def list_reminders() -> str:
    """查看所有未触发的提醒列表。

    Returns:
        提醒列表的文字描述
    """
    with db_cursor() as cur:
        cur.execute(
            "SELECT * FROM reminders WHERE triggered=0 ORDER BY remind_at ASC"
        )
        rows = cur.fetchall()

    if not rows:
        return "📭 当前没有待触发的提醒。"

    lines = [f"共 {len(rows)} 个待触发提醒：\n"]
    for row in rows:
        lines.append(f"  ⏰ #{row['id']} [{row['remind_at']}] {row['message']}")

    return "\n".join(lines)


@tool
def cancel_reminder(reminder_id: int) -> str:
    """取消一个提醒。

    Args:
        reminder_id: 提醒 ID（可通过 list_reminders 查看）

    Returns:
        操作结果描述
    """
    with db_cursor() as cur:
        cur.execute(
            "DELETE FROM reminders WHERE id=? AND triggered=0", (reminder_id,)
        )
        if cur.rowcount == 0:
            return f"❌ 未找到未触发的提醒 #{reminder_id}。"
    return f"✅ 提醒 #{reminder_id} 已取消。"
