import threading
from datetime import datetime
from typing import Callable
from apscheduler.schedulers.background import BackgroundScheduler
from db.database import db_cursor

# CLI 模式：到期提醒进入此队列，由 main.py 轮询打印
_pending_alerts: list[str] = []
_lock = threading.Lock()

# Telegram 模式：注册回调后，到期提醒直接通过回调推送
# 回调签名：(message: str, chat_id: int) -> None
_notify_callback: Callable[[str, int], None] | None = None


def set_notify_callback(callback: Callable[[str, int], None]) -> None:
    """注册提醒触发时的通知回调（供 Telegram Bot 等使用）。"""
    global _notify_callback
    _notify_callback = callback


def _check_reminders():
    """每分钟执行：检查并触发到期提醒。"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    with db_cursor() as cur:
        cur.execute(
            "SELECT id, message, chat_id FROM reminders WHERE triggered=0 AND remind_at <= ?",
            (now,),
        )
        rows = cur.fetchall()
        if rows:
            ids = [row["id"] for row in rows]
            placeholders = ",".join("?" * len(ids))
            cur.execute(
                f"UPDATE reminders SET triggered=1 WHERE id IN ({placeholders})", ids
            )

    for row in rows:
        chat_id = row["chat_id"]
        if _notify_callback and chat_id:
            # Telegram 模式：通过回调推送给对应用户
            _notify_callback(row["message"], chat_id)
        else:
            # CLI 模式：放入本地队列
            with _lock:
                _pending_alerts.append(row["message"])


def get_pending_alerts() -> list[str]:
    """取出并清空所有待显示的 CLI 提醒（线程安全）。"""
    with _lock:
        alerts = list(_pending_alerts)
        _pending_alerts.clear()
    return alerts


def start_scheduler() -> BackgroundScheduler:
    """启动后台提醒调度器，每分钟检查一次。"""
    scheduler = BackgroundScheduler()
    scheduler.add_job(_check_reminders, "interval", minutes=1, id="reminder_check")
    scheduler.start()
    return scheduler
