"""
每日 AI 新闻推送调度器。

- 每天在 NEWS_PUSH_TIME（默认 09:00）抓取最新 AI 新闻
- 通过 news_sent 表去重，避免重复推送同一条新闻
- CLI 模式：推送至 _pending_news 队列，由 main.py 在下次交互前打印
- Telegram 模式：通过 _broadcast_callback 推送给所有注册用户
"""
import logging
import os
import threading
from typing import Callable

from db.database import db_cursor
from tools.news_tools import fetch_news_items, format_news_digest

logger = logging.getLogger(__name__)

_pending_news: list[str] = []
_lock = threading.Lock()
_broadcast_callback: Callable[[str], None] | None = None


def set_broadcast_callback(callback: Callable[[str], None]) -> None:
    """注册广播回调（Telegram 模式下推送给所有用户）。"""
    global _broadcast_callback
    _broadcast_callback = callback


def get_pending_news() -> list[str]:
    """取出并清空 CLI 模式下的待显示新闻摘要（线程安全）。"""
    with _lock:
        news = list(_pending_news)
        _pending_news.clear()
    return news


def _get_unsent_items(items: list[dict]) -> list[dict]:
    """过滤掉已推送过的新闻条目（基于链接去重）。"""
    if not items:
        return []
    links = [item["link"] for item in items]
    placeholders = ",".join("?" * len(links))
    with db_cursor() as cur:
        cur.execute(f"SELECT link FROM news_sent WHERE link IN ({placeholders})", links)
        sent = {row["link"] for row in cur.fetchall()}
    return [item for item in items if item["link"] not in sent]


def _mark_as_sent(items: list[dict]) -> None:
    """将已推送的新闻条目记录到 news_sent 表。"""
    with db_cursor() as cur:
        cur.executemany(
            "INSERT OR IGNORE INTO news_sent (link, title) VALUES (?, ?)",
            [(item["link"], item["title"]) for item in items],
        )


def _push_daily_news() -> None:
    """每日新闻推送任务（由 APScheduler 调用）。"""
    logger.info("开始获取每日 AI 新闻...")
    try:
        all_items = fetch_news_items(hours=26)  # 覆盖昨日推送后的新内容
        new_items = _get_unsent_items(all_items)

        if not new_items:
            logger.info("没有新的 AI 新闻条目。")
            return

        digest = format_news_digest(new_items, title="📰 每日 AI 新闻推送")
        _mark_as_sent(new_items)

        # 将新闻同步索引到 RAG 知识库，供后续语义搜索
        _index_news_to_kb(new_items)

        if _broadcast_callback:
            _broadcast_callback(digest)
        else:
            with _lock:
                _pending_news.append(digest)

        logger.info("每日 AI 新闻推送完成，共 %d 条。", len(new_items))
    except Exception:
        logger.exception("每日 AI 新闻推送失败。")


def _index_news_to_kb(items: list[dict]) -> None:
    """将新闻条目异步索引到 RAG 知识库，失败不阻断推送主流程。"""
    try:
        from datetime import datetime
        from rag.chunker import ChunkStrategy, chunk_text
        from rag.vector_store import get_vector_store

        store = get_vector_store()
        now = datetime.now().isoformat()
        chunks_to_add: list[str] = []
        metas_to_add: list[dict] = []

        for item in items:
            content = (
                f"Title: {item['title']}\n"
                f"Source: {item['source']}\n"
                f"Date: {item['pub_date']}\n"
                f"{item['desc']}\n"
                f"URL: {item['link']}"
            )
            chunks = chunk_text(content, strategy=ChunkStrategy.RECURSIVE)
            for c in chunks:
                chunks_to_add.append(c.text)
                metas_to_add.append({
                    "source_id": f"news_{item['link'][:32]}",
                    "source_title": item["title"],
                    "chunk_index": c.chunk_index,
                    "doc_type": "news",
                    "ingested_at": now,
                    "strategy": c.strategy,
                    "news_source": item["source"],
                })

        if chunks_to_add:
            store.add_chunks(chunks_to_add, metas_to_add)
            logger.info("Indexed %d news chunks to RAG KB", len(chunks_to_add))
    except Exception as e:
        logger.warning("Failed to index news to RAG KB (non-blocking): %s", e)


def add_news_job(scheduler) -> None:
    """向已有的 APScheduler 实例中添加每日新闻推送任务。"""
    push_time = os.getenv("NEWS_PUSH_TIME", "09:00")
    try:
        hour, minute = map(int, push_time.split(":"))
    except ValueError:
        logger.warning("NEWS_PUSH_TIME 格式错误（应为 HH:MM），使用默认值 09:00。")
        hour, minute = 9, 0

    scheduler.add_job(
        _push_daily_news,
        "cron",
        hour=hour,
        minute=minute,
        id="daily_news",
        replace_existing=True,
    )
    logger.info("每日 AI 新闻推送已设置，时间：%02d:%02d。", hour, minute)
