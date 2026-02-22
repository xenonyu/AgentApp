from langchain_core.tools import tool
from db.database import db_cursor


@tool
def save_note(title: str, content: str) -> str:
    """保存一条笔记到知识库。

    Args:
        title: 笔记标题（必填）
        content: 笔记内容（必填）

    Returns:
        操作结果描述
    """
    with db_cursor() as cur:
        # 标题相同则更新，否则新建
        cur.execute("SELECT id FROM notes WHERE title=?", (title,))
        existing = cur.fetchone()
        if existing:
            cur.execute(
                "UPDATE notes SET content=?, updated_at=datetime('now','localtime') WHERE id=?",
                (content, existing["id"]),
            )
            return f"📝 笔记「{title}」已更新（ID: #{existing['id']}）。"
        else:
            cur.execute(
                "INSERT INTO notes (title, content) VALUES (?, ?)", (title, content)
            )
            note_id = cur.lastrowid
            return f"📝 笔记已保存（ID: #{note_id}）：「{title}」"


@tool
def search_notes(query: str) -> str:
    """在笔记知识库中全文搜索。

    Args:
        query: 搜索关键词

    Returns:
        匹配的笔记列表及内容摘要
    """
    with db_cursor() as cur:
        cur.execute(
            "SELECT * FROM notes WHERE title LIKE ? OR content LIKE ? ORDER BY updated_at DESC LIMIT 5",
            (f"%{query}%", f"%{query}%"),
        )
        rows = cur.fetchall()

    if not rows:
        return f"🔍 未找到包含「{query}」的笔记。"

    lines = [f"找到 {len(rows)} 条相关笔记：\n"]
    for row in rows:
        # 截取内容摘要（前150字）
        snippet = row["content"][:150].replace("\n", " ")
        if len(row["content"]) > 150:
            snippet += "..."
        lines.append(f"  📄 #{row['id']} 【{row['title']}】\n     {snippet}\n     更新于：{row['updated_at']}\n")

    return "\n".join(lines)


@tool
def list_notes() -> str:
    """列出所有笔记（仅标题和创建时间）。

    Returns:
        笔记标题列表
    """
    with db_cursor() as cur:
        cur.execute("SELECT id, title, updated_at FROM notes ORDER BY updated_at DESC")
        rows = cur.fetchall()

    if not rows:
        return "📭 知识库中还没有笔记。"

    lines = [f"知识库共 {len(rows)} 条笔记：\n"]
    for row in rows:
        lines.append(f"  📄 #{row['id']} {row['title']}  ({row['updated_at']})")

    return "\n".join(lines)


@tool
def get_note(note_id: int) -> str:
    """获取指定笔记的完整内容。

    Args:
        note_id: 笔记 ID（可通过 list_notes 或 search_notes 查看）

    Returns:
        笔记完整内容
    """
    with db_cursor() as cur:
        cur.execute("SELECT * FROM notes WHERE id=?", (note_id,))
        row = cur.fetchone()

    if not row:
        return f"❌ 未找到笔记 #{note_id}。"

    return f"📄 【{row['title']}】\n更新于：{row['updated_at']}\n\n{row['content']}"
