"""AI 新闻工具的单元测试（mock HTTP，无真实网络请求）。"""
import textwrap
from unittest.mock import MagicMock, patch

from tools.news_tools import fetch_ai_news, fetch_news_items, format_news_digest


# ── 辅助函数 ─────────────────────────────────────────────


def make_rss(items: list[dict]) -> bytes:
    """构造最小合法 RSS 2.0 XML 字节串。"""
    item_blocks = []
    for item in items:
        item_blocks.append(f"""
        <item>
            <title>{item.get('title', '测试标题')}</title>
            <link>{item.get('link', 'https://example.com/1')}</link>
            <description>{item.get('desc', '测试描述')}</description>
            <pubDate>{item.get('pubDate', 'Thu, 20 Feb 2026 09:00:00 +0000')}</pubDate>
        </item>""")

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Test Feed</title>
        {''.join(item_blocks)}
      </channel>
    </rss>"""
    return xml.encode("utf-8")


def make_mock_resp(content: bytes) -> MagicMock:
    """构造模拟 urllib.request.urlopen 返回的 context manager。"""
    mock = MagicMock()
    mock.read.return_value = content
    mock.__enter__ = lambda s: s
    mock.__exit__ = MagicMock(return_value=False)
    return mock


# ── fetch_news_items 测试 ────────────────────────────────


class TestFetchNewsItems:
    def test_returns_items_from_feed(self):
        """能够从 RSS 源中解析出标题和链接。"""
        rss = make_rss([{"title": "GPT-5 发布", "link": "https://example.com/gpt5"}])
        with patch("urllib.request.urlopen", return_value=make_mock_resp(rss)):
            items = fetch_news_items(hours=72)
        assert any("GPT-5 发布" in item["title"] for item in items)

    def test_deduplicates_across_feeds(self):
        """同一链接出现在多个 RSS 源中，只保留一条。"""
        rss = make_rss([{"title": "重复新闻", "link": "https://example.com/dup"}])
        with patch("urllib.request.urlopen", return_value=make_mock_resp(rss)):
            items = fetch_news_items(hours=72)
        links = [item["link"] for item in items]
        assert len(links) == len(set(links))

    def test_filters_old_items(self):
        """超出时间窗口的旧新闻应被过滤掉。"""
        rss = make_rss([{
            "title": "旧新闻",
            "link": "https://example.com/old",
            "pubDate": "Mon, 01 Jan 2024 00:00:00 +0000",  # 两年前
        }])
        with patch("urllib.request.urlopen", return_value=make_mock_resp(rss)):
            items = fetch_news_items(hours=48)
        assert not any("旧新闻" in item["title"] for item in items)

    def test_includes_recent_items(self):
        """时间窗口内的新闻应被包含。"""
        rss = make_rss([{
            "title": "最新 AI 进展",
            "link": "https://example.com/new",
            "pubDate": "Thu, 20 Feb 2026 09:00:00 +0000",  # 当天
        }])
        with patch("urllib.request.urlopen", return_value=make_mock_resp(rss)):
            items = fetch_news_items(hours=72)
        assert any("最新 AI 进展" in item["title"] for item in items)

    def test_handles_network_error_gracefully(self):
        """RSS 源不可达时应静默跳过，不抛出异常，返回空列表。"""
        import urllib.error
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("timeout")):
            items = fetch_news_items(hours=48)
        assert items == []

    def test_handles_malformed_xml_gracefully(self):
        """RSS XML 格式损坏时应静默跳过，返回空列表。"""
        bad_content = b"<this is not valid xml at all <<<"
        with patch("urllib.request.urlopen", return_value=make_mock_resp(bad_content)):
            items = fetch_news_items(hours=48)
        assert items == []

    def test_strips_html_from_description(self):
        """描述字段中的 HTML 标签应被去除。"""
        rss = make_rss([{
            "title": "AI 新闻",
            "link": "https://example.com/ai",
            "desc": "<p>这是<strong>重要</strong>的 AI 新闻</p>",
        }])
        with patch("urllib.request.urlopen", return_value=make_mock_resp(rss)):
            items = fetch_news_items(hours=72)
        if items:
            assert "<p>" not in items[0]["desc"]
            assert "<strong>" not in items[0]["desc"]

    def test_description_truncated_to_100_chars(self):
        """超过 100 字的描述应被截断并加省略号。"""
        rss = make_rss([{
            "title": "长描述新闻",
            "link": "https://example.com/long",
            "desc": "A" * 200,
        }])
        with patch("urllib.request.urlopen", return_value=make_mock_resp(rss)):
            items = fetch_news_items(hours=72)
        if items:
            assert items[0]["desc"].endswith("...")
            assert len(items[0]["desc"]) <= 104  # 100 chars + "..."


# ── format_news_digest 测试 ──────────────────────────────


class TestFormatNewsDigest:
    def test_empty_list_returns_no_news_message(self):
        """空列表应返回'暂无'提示，不报错。"""
        result = format_news_digest([])
        assert "暂无" in result

    def test_digest_contains_title(self):
        """摘要中应包含新闻标题。"""
        items = [{"source": "TechCrunch", "title": "LLM 新突破", "link": "https://x.com",
                  "desc": "描述", "pub_date": "02-20 09:00"}]
        result = format_news_digest(items)
        assert "LLM 新突破" in result

    def test_digest_contains_link(self):
        """摘要中应包含原文链接。"""
        items = [{"source": "VentureBeat", "title": "标题", "link": "https://vb.com/article",
                  "desc": "描述", "pub_date": "02-20 10:00"}]
        result = format_news_digest(items)
        assert "https://vb.com/article" in result

    def test_digest_contains_source_name(self):
        """摘要中应显示来源名称。"""
        items = [{"source": "MIT News", "title": "标题", "link": "https://news.mit.edu/1",
                  "desc": "描述", "pub_date": "02-20 08:00"}]
        result = format_news_digest(items)
        assert "MIT News" in result

    def test_digest_shows_item_count(self):
        """摘要头部应显示共几条新闻。"""
        items = [
            {"source": "TC", "title": f"标题{i}", "link": f"https://x.com/{i}",
             "desc": "描述", "pub_date": "02-20 09:00"}
            for i in range(3)
        ]
        result = format_news_digest(items)
        assert "3" in result

    def test_custom_title_in_digest(self):
        """可自定义摘要标题。"""
        items = [{"source": "TC", "title": "标题", "link": "https://x.com",
                  "desc": "描述", "pub_date": "02-20 09:00"}]
        result = format_news_digest(items, title="🚀 每周 AI 精选")
        assert "每周 AI 精选" in result


# ── fetch_ai_news 工具测试 ───────────────────────────────


class TestFetchAiNewsTool:
    def test_tool_returns_string(self):
        """工具应返回字符串，不抛出异常。"""
        rss = make_rss([{"title": "Anthropic 发布新模型", "link": "https://anthropic.com/1"}])
        with patch("urllib.request.urlopen", return_value=make_mock_resp(rss)):
            result = fetch_ai_news.invoke({"hours": 72})
        assert isinstance(result, str)

    def test_tool_returns_no_news_when_all_old(self):
        """所有新闻都超出时间窗口时，应返回'暂无'提示。"""
        rss = make_rss([{
            "title": "过期新闻",
            "link": "https://example.com/old",
            "pubDate": "Mon, 01 Jan 2024 00:00:00 +0000",
        }])
        with patch("urllib.request.urlopen", return_value=make_mock_resp(rss)):
            result = fetch_ai_news.invoke({"hours": 1})
        assert "暂无" in result

    def test_tool_network_failure_returns_no_news(self):
        """全部 RSS 源不可达时，工具应返回'暂无'而不是崩溃。"""
        import urllib.error
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
            result = fetch_ai_news.invoke({})
        assert isinstance(result, str)
        assert "暂无" in result


# ── news_scheduler 去重测试 ──────────────────────────────


class TestNewsSchedulerDedup:
    def test_unsent_items_returned(self):
        """未推送过的条目应出现在 _get_unsent_items 结果中。"""
        from scheduler.news_scheduler import _get_unsent_items
        items = [{"link": "https://new.com/1", "title": "新文章"}]
        result = _get_unsent_items(items)
        assert len(result) == 1

    def test_sent_items_filtered_out(self):
        """已推送过的条目应被去重过滤。"""
        from scheduler.news_scheduler import _get_unsent_items, _mark_as_sent
        items = [{"link": "https://dup.com/1", "title": "重复文章"}]
        _mark_as_sent(items)
        result = _get_unsent_items(items)
        assert len(result) == 0

    def test_get_pending_news_clears_queue(self):
        """get_pending_news 取出后应清空队列。"""
        from scheduler.news_scheduler import get_pending_news, _pending_news
        _pending_news.append("测试新闻摘要")
        first = get_pending_news()
        second = get_pending_news()
        assert len(first) == 1
        assert len(second) == 0
