"""
AI 新闻获取工具。

数据来源：多个 RSS 订阅源（免费、无需 API Key）。
使用 stdlib xml.etree.ElementTree + urllib 解析，无额外依赖。
"""
import re
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime

from langchain_core.tools import tool

# 精选 AI 新闻 RSS 源
AI_NEWS_FEEDS: list[tuple[str, str]] = [
    # 科技媒体
    ("TechCrunch AI",    "https://techcrunch.com/category/artificial-intelligence/feed/"),
    ("VentureBeat AI",   "https://venturebeat.com/category/ai/feed/"),
    ("The Verge AI",     "https://www.theverge.com/ai-artificial-intelligence/rss/index.xml"),
    ("Wired AI",         "https://www.wired.com/feed/tag/ai/latest/rss"),
    ("Ars Technica",     "https://feeds.arstechnica.com/arstechnica/index"),
    # 学术 / 研究机构
    ("MIT News AI",      "https://news.mit.edu/topic/artificial-intelligence2/rss.xml"),
    ("IEEE Spectrum AI", "https://spectrum.ieee.org/feeds/topic/artificial-intelligence.rss"),
    # 行业 / 社区
    ("AI News",          "https://www.artificialintelligence-news.com/feed/"),
    ("Hugging Face",     "https://huggingface.co/blog/feed.xml"),
    ("Google AI Blog",   "https://blog.google/technology/ai/rss/"),
]


def _strip_html(text: str) -> str:
    """去除 HTML 标签，还原纯文本。"""
    return re.sub(r"<[^>]+>", "", text).strip()


def _parse_pub_date(raw: str) -> datetime | None:
    """解析 RSS pubDate 字符串为 timezone-aware datetime。"""
    try:
        return parsedate_to_datetime(raw)
    except Exception:
        return None


def _fetch_feed(source_name: str, url: str, since: datetime) -> list[dict]:
    """从单个 RSS 源抓取指定时间之后的条目。"""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AgentApp/1.0 RSS Reader"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            content = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return []

    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return []

    items = []
    for item in root.findall(".//item"):
        title = _strip_html(item.findtext("title", "")).strip()
        link = item.findtext("link", "").strip()
        desc = _strip_html(item.findtext("description", "")).strip()
        pub_date_raw = item.findtext("pubDate", "")
        pub_dt = _parse_pub_date(pub_date_raw)

        if not title or not link:
            continue
        if pub_dt and pub_dt < since:
            continue

        items.append({
            "source": source_name,
            "title": title,
            "link": link,
            "desc": desc[:100] + ("..." if len(desc) > 100 else ""),
            "pub_date": pub_dt.strftime("%m-%d %H:%M") if pub_dt else "未知时间",
        })

    return items


def fetch_news_items(hours: int = 48) -> list[dict]:
    """从所有 RSS 源抓取最近 N 小时内的 AI 新闻条目。"""
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    all_items: list[dict] = []
    seen_links: set[str] = set()

    for name, url in AI_NEWS_FEEDS:
        for item in _fetch_feed(name, url, since):
            if item["link"] not in seen_links:
                seen_links.add(item["link"])
                all_items.append(item)

    return all_items


def format_news_digest(items: list[dict], title: str = "📰 今日 AI 新闻") -> str:
    """将新闻条目列表格式化为可读摘要字符串。"""
    if not items:
        return "暂无最新 AI 新闻，请稍后再试。"

    lines = [f"{title}（共 {len(items)} 条）\n"]
    for i, item in enumerate(items, 1):
        lines.append(
            f"  {i}. [{item['source']}] {item['pub_date']}\n"
            f"     📌 {item['title']}\n"
            f"     {item['desc']}\n"
            f"     🔗 {item['link']}\n"
        )
    return "\n".join(lines)


# ── LangGraph 工具 ───────────────────────────────────────


@tool
def fetch_ai_news(hours: int = 48) -> str:
    """获取最近的 AI 相关新闻，来自 TechCrunch、VentureBeat、The Verge、Wired、MIT News、IEEE Spectrum、Hugging Face、Google AI Blog 等权威来源。

    Args:
        hours: 获取最近多少小时内的新闻，默认 48 小时（两天内）

    Returns:
        AI 新闻摘要列表，包含标题、简介和原文链接
    """
    items = fetch_news_items(hours=hours)
    return format_news_digest(items)
