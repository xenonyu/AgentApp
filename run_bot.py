"""
Telegram Bot 启动入口。

用法：
    uv run python run_bot.py

需要在 .env 中配置：
    ANTHROPIC_API_KEY=...
    TELEGRAM_BOT_TOKEN=...
"""
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token or token == "your_telegram_bot_token_here":
        logger.error(
            "未配置 TELEGRAM_BOT_TOKEN，请在 .env 中填入从 @BotFather 获取的 Token。"
        )
        sys.exit(1)

    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.error("未配置 ANTHROPIC_API_KEY，请在 .env 中填入 Anthropic API Key。")
        sys.exit(1)

    from db.database import init_db
    from scheduler.remind_scheduler import start_scheduler
    from scheduler.news_scheduler import add_news_job
    from bot.telegram_bot import build_application

    # 初始化数据库
    init_db()
    logger.info("数据库初始化完成。")

    # 启动提醒调度器 + 注册每日新闻推送任务
    scheduler = start_scheduler()
    add_news_job(scheduler)
    logger.info("调度器已启动（提醒 + 每日新闻）。")

    # 构建并启动 Telegram Bot（阻塞，直到 Ctrl+C）
    app = build_application(token)
    logger.info("Telegram Bot 正在启动，按 Ctrl+C 停止...")

    try:
        app.run_polling(drop_pending_updates=True)
    finally:
        scheduler.shutdown(wait=False)
        logger.info("已停止。")


if __name__ == "__main__":
    main()
