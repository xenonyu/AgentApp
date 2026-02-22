from langchain_core.tools import tool
from db.database import db_cursor


@tool
def add_task(title: str, priority: str = "normal", due_date: str = "") -> str:
    """添加一个待办任务。

    Args:
        title: 任务标题（必填）
        priority: 优先级，可选值：high（高）、normal（普通）、low（低），默认 normal
        due_date: 截止日期，格式 YYYY-MM-DD 或 YYYY-MM-DD HH:MM，可为空

    Returns:
        操作结果描述
    """
    with db_cursor() as cur:
        cur.execute(
            "INSERT INTO tasks (title, priority, due_date) VALUES (?, ?, ?)",
            (title, priority, due_date or None),
        )
        task_id = cur.lastrowid
    return f"✅ 已添加任务 #{task_id}：{title}（优先级：{priority}{'，截止：' + due_date if due_date else ''}）"


@tool
def list_tasks(filter: str = "pending") -> str:
    """查看任务列表。

    Args:
        filter: 过滤条件，可选值：
            - pending（待处理，默认）
            - today（今天到期）
            - all（全部）
            - done（已完成）

    Returns:
        任务列表的文字描述
    """
    with db_cursor() as cur:
        if filter == "pending":
            cur.execute(
                "SELECT * FROM tasks WHERE status='pending' ORDER BY priority DESC, due_date ASC"
            )
        elif filter == "today":
            cur.execute(
                "SELECT * FROM tasks WHERE status='pending' AND date(due_date) = date('now','localtime') ORDER BY due_date ASC"
            )
        elif filter == "done":
            cur.execute(
                "SELECT * FROM tasks WHERE status='done' ORDER BY created_at DESC LIMIT 20"
            )
        else:
            cur.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT 50")

        rows = cur.fetchall()

    if not rows:
        return "📭 没有找到符合条件的任务。"

    priority_map = {"high": "🔴", "normal": "🟡", "low": "🟢"}
    lines = [f"共 {len(rows)} 条任务：\n"]
    for row in rows:
        icon = priority_map.get(row["priority"], "⚪")
        status = "✓" if row["status"] == "done" else "○"
        due = f"  截止：{row['due_date']}" if row["due_date"] else ""
        lines.append(f"  [{status}] #{row['id']} {icon} {row['title']}{due}")

    return "\n".join(lines)


@tool
def complete_task(task_id: int) -> str:
    """将任务标记为已完成。

    Args:
        task_id: 任务 ID（可通过 list_tasks 查看）

    Returns:
        操作结果描述
    """
    with db_cursor() as cur:
        cur.execute(
            "UPDATE tasks SET status='done' WHERE id=? AND status='pending'", (task_id,)
        )
        if cur.rowcount == 0:
            return f"❌ 未找到待处理的任务 #{task_id}，请确认 ID 是否正确。"
    return f"✅ 任务 #{task_id} 已标记为完成！"


@tool
def delete_task(task_id: int) -> str:
    """删除一个任务。

    Args:
        task_id: 任务 ID

    Returns:
        操作结果描述
    """
    with db_cursor() as cur:
        cur.execute("DELETE FROM tasks WHERE id=?", (task_id,))
        if cur.rowcount == 0:
            return f"❌ 未找到任务 #{task_id}。"
    return f"🗑️ 任务 #{task_id} 已删除。"
