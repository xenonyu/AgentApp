"""
Telegram Bot 接入层。

架构：
- 每个 Telegram 用户拥有独立的 LangGraph thread_id（tg-{user_id}）
- 用户发送的文本消息通过 run_in_executor 路由到 LangGraph Agent（同步）
- 到期提醒通过 APScheduler 回调 → asyncio.run_coroutine_threadsafe 推送
- 快捷命令 /tasks /reminders /notes 直接向 Agent 发送预设指令
"""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from telegram import Update, BotCommand
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)
from langchain_core.messages import HumanMessage

from agent.graph import build_graph
from db.database import db_cursor

logger = logging.getLogger(__name__)

# 每次启动使用独立的图实例（保证 MemorySaver 是干净的）
_graph = build_graph()

# Bot 应用实例与事件循环的引用（供调度器回调使用）
_app: Application | None = None
_loop: asyncio.AbstractEventLoop | None = None

# 限制并发 Agent 调用的线程池（避免大量并发时资源耗尽）
_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="agent-worker")


# ── 内部工具函数 ──────────────────────────────────────────


def get_thread_id(user_id: int) -> str:
    return f"tg-{user_id}"


def _register_user(chat_id: int) -> None:
    """将 Telegram 用户注册到数据库，用于每日新闻广播。"""
    with db_cursor() as cur:
        cur.execute(
            "INSERT OR IGNORE INTO telegram_users (chat_id) VALUES (?)", (chat_id,)
        )


def _invoke_agent(user_id: int, text: str) -> str:
    """同步调用 LangGraph Agent（在线程池中执行，不阻塞事件循环）。"""
    config = {
        "configurable": {
            "thread_id": get_thread_id(user_id),
            "chat_id": user_id,
        }
    }
    result = _graph.invoke(
        {"messages": [HumanMessage(content=text)]},
        config=config,
    )
    return result["messages"][-1].content


async def _ask_agent(user_id: int, text: str) -> str:
    """异步包装：在线程池执行同步 Agent 调用。"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, _invoke_agent, user_id, text)


def _split_message(text: str, limit: int = 4096) -> list[str]:
    """将超长消息按换行切分，每段不超过 Telegram 的 4096 字符限制。"""
    if len(text) <= limit:
        return [text]
    parts = []
    while text:
        if len(text) <= limit:
            parts.append(text)
            break
        split_at = text.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = limit
        parts.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    return parts


async def _send_reply(update: Update, text: str) -> None:
    for chunk in _split_message(text):
        await update.message.reply_text(chunk)


# ── 命令处理器 ──────────────────────────────────────────


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _register_user(update.effective_chat.id)
    name = update.effective_user.first_name or "你"
    await update.message.reply_text(
        f"👋 你好，{name}！我是你的工作助手。\n\n"
        "直接发消息告诉我你需要什么，例如：\n"
        "  • 帮我添加任务：明天下午提交报告，优先级高\n"
        "  • 明天上午 10 点提醒我开周会\n"
        "  • 今天有哪些待办？\n\n"
        "发送 /help 查看完整使用说明。"
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "📖 使用指南\n\n"
        "📋 任务管理\n"
        "  帮我添加任务：xxx\n"
        "  列出今天的待办\n"
        "  把任务 #3 标记为完成\n"
        "  删除任务 #2\n\n"
        "⏰ 提醒设置\n"
        "  明天上午 10 点提醒我开周会\n"
        "  查看我的提醒\n"
        "  取消提醒 #1\n\n"
        "📝 笔记知识库\n"
        "  帮我记录笔记：xxx\n"
        "  搜索关于 xxx 的笔记\n\n"
        "🔧 快捷命令\n"
        "  /tasks     — 查看所有待办\n"
        "  /reminders — 查看所有提醒\n"
        "  /notes     — 查看笔记列表"
    )


async def cmd_tasks(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await context.bot.send_chat_action(update.effective_chat.id, "typing")
    reply = await _ask_agent(update.effective_user.id, "列出我所有待处理的任务")
    await _send_reply(update, reply)


async def cmd_reminders(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await context.bot.send_chat_action(update.effective_chat.id, "typing")
    reply = await _ask_agent(update.effective_user.id, "查看我所有未触发的提醒")
    await _send_reply(update, reply)


async def cmd_notes(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await context.bot.send_chat_action(update.effective_chat.id, "typing")
    reply = await _ask_agent(update.effective_user.id, "列出我所有的笔记标题")
    await _send_reply(update, reply)


async def cmd_news(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """获取最新 AI 新闻。"""
    _register_user(update.effective_chat.id)
    await context.bot.send_chat_action(update.effective_chat.id, "typing")
    reply = await _ask_agent(update.effective_user.id, "帮我获取最新的 AI 新闻")
    await _send_reply(update, reply)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """将普通文本消息路由给 LangGraph Agent 并回复。"""
    _register_user(update.effective_chat.id)
    text = (update.message.text or "").strip()
    if not text:
        return

    await context.bot.send_chat_action(update.effective_chat.id, "typing")

    try:
        reply = await _ask_agent(update.effective_user.id, text)
    except Exception:
        logger.exception("Agent invocation failed for user %s", update.effective_user.id)
        reply = "❌ 处理时出现错误，请稍后重试。"

    await _send_reply(update, reply)


# ── 提醒通知（由 APScheduler 回调触发）──────────────────


def broadcast_to_all_users(message: str) -> None:
    """向所有注册用户广播消息（用于每日新闻推送）。"""
    if _app is None or _loop is None:
        logger.warning("Bot not initialized, skipping broadcast.")
        return

    with db_cursor() as cur:
        cur.execute("SELECT chat_id FROM telegram_users")
        chat_ids = [row["chat_id"] for row in cur.fetchall()]

    if not chat_ids:
        logger.info("没有注册用户，跳过广播。")
        return

    async def _broadcast():
        for chat_id in chat_ids:
            try:
                for chunk in _split_message(message):
                    await _app.bot.send_message(chat_id=chat_id, text=chunk)
            except Exception:
                logger.exception("广播失败，chat_id=%s", chat_id)

    asyncio.run_coroutine_threadsafe(_broadcast(), _loop)


def send_telegram_notification(message: str, chat_id: int) -> None:
    """
    从非异步线程（APScheduler）安全地向指定用户推送提醒消息。
    调用前需先通过 register_app 完成初始化。
    """
    if _app is None or _loop is None:
        logger.warning("Bot not initialized, dropping reminder for chat_id=%s", chat_id)
        return

    async def _send():
        try:
            await _app.bot.send_message(
                chat_id=chat_id,
                text=f"⏰ 提醒\n\n{message}",
            )
        except Exception:
            logger.exception("Failed to send reminder to chat_id=%s", chat_id)

    asyncio.run_coroutine_threadsafe(_send(), _loop)


# ── 应用构建 ────────────────────────────────────────────


async def _post_init(application: Application) -> None:
    """应用启动后：缓存引用、注册调度器回调、设置 Bot 命令菜单。"""
    global _app, _loop
    _app = application
    _loop = asyncio.get_event_loop()

    # 注册提醒通知回调
    from scheduler.remind_scheduler import set_notify_callback
    set_notify_callback(send_telegram_notification)

    # 注册每日新闻广播回调
    from scheduler.news_scheduler import set_broadcast_callback
    set_broadcast_callback(broadcast_to_all_users)

    # 设置 Telegram 命令菜单（显示在 "/" 列表里）
    await application.bot.set_my_commands([
        BotCommand("start", "开始使用"),
        BotCommand("help", "查看使用说明"),
        BotCommand("tasks", "查看所有待办"),
        BotCommand("reminders", "查看所有提醒"),
        BotCommand("notes", "查看笔记列表"),
        BotCommand("news", "获取最新 AI 新闻"),
    ])
    logger.info("Telegram Bot initialized.")


def build_application(token: str) -> Application:
    """构建并返回配置好的 Telegram Application 实例。"""
    app = (
        Application.builder()
        .token(token)
        .post_init(_post_init)
        .build()
    )

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("tasks", cmd_tasks))
    app.add_handler(CommandHandler("reminders", cmd_reminders))
    app.add_handler(CommandHandler("notes", cmd_notes))
    app.add_handler(CommandHandler("news", cmd_news))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    return app
