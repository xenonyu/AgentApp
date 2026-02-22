"""App Store 搜索工具的单元测试（mock HTTP，无真实网络请求）。"""
import json
import urllib.error
from unittest.mock import MagicMock, patch

from tools.app_store_tools import search_app_store


# ── 测试辅助函数 ──────────────────────────────────────────


def make_mock_response(items: list) -> MagicMock:
    """构造模拟 urllib.request.urlopen 返回的 context manager。"""
    body = json.dumps({"resultCount": len(items), "results": items}).encode("utf-8")
    mock_resp = MagicMock()
    mock_resp.read.return_value = body
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = MagicMock(return_value=False)
    return mock_resp


def make_app_item(**overrides) -> dict:
    """生成一个带默认值的 iTunes API 应用条目。"""
    base = {
        "trackName": "测试应用",
        "averageUserRating": 4.5,
        "userRatingCount": 1000,
        "primaryGenreName": "效率",
        "fileSizeBytes": "31457280",  # 30 MB
        "formattedPrice": "免费",
        "price": 0,
        "sellerName": "测试开发者",
        "description": "这是一个用于测试的应用描述，内容比较简单。",
        "trackViewUrl": "https://apps.apple.com/cn/app/test/id123456789",
    }
    base.update(overrides)
    return base


# ── 正常结果测试 ──────────────────────────────────────────


class TestSearchAppStoreNormalResults:
    def test_returns_app_name(self):
        """结果中应包含应用名称。"""
        item = make_app_item(trackName="极简日历")
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "日历"})
        assert "极简日历" in result

    def test_returns_rating(self):
        """结果中应包含评分和评分数。"""
        item = make_app_item(averageUserRating=4.7, userRatingCount=5000)
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "任务"})
        assert "4.7" in result
        assert "5,000" in result

    def test_file_size_converted_to_mb(self):
        """文件大小应以 MB 显示（复杂度代理）。"""
        item = make_app_item(fileSizeBytes=str(50 * 1024 * 1024))  # 50 MB
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "记账"})
        assert "50.0 MB" in result

    def test_file_size_shown_in_kb_when_small(self):
        """小于 1 MB 的应用应以 KB 显示大小。"""
        item = make_app_item(fileSizeBytes=str(512 * 1024))  # 512 KB
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "工具"})
        assert "KB" in result

    def test_description_truncated_to_80_chars(self):
        """超过 80 字的描述应被截断并附加省略号。"""
        long_desc = "A" * 200
        item = make_app_item(description=long_desc)
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "工具"})
        assert "..." in result
        assert long_desc not in result

    def test_short_description_not_truncated(self):
        """短于 80 字的描述不应出现省略号。"""
        short_desc = "简短的描述"
        item = make_app_item(description=short_desc)
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "工具"})
        assert short_desc in result
        assert "..." not in result

    def test_free_app_shows_mianfei(self):
        """免费应用应显示「免费」。"""
        item = make_app_item(formattedPrice="免费", price=0)
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "笔记"})
        assert "免费" in result

    def test_paid_app_shows_price(self):
        """付费应用应显示价格。"""
        item = make_app_item(formattedPrice="¥18.00", price=18.0)
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "编辑器"})
        assert "¥18.00" in result

    def test_multiple_apps_all_appear(self):
        """多个结果应全部出现在输出中。"""
        items = [make_app_item(trackName=f"应用{i}") for i in range(3)]
        with patch("urllib.request.urlopen", return_value=make_mock_response(items)):
            result = search_app_store.invoke({"keyword": "效率"})
        for i in range(3):
            assert f"应用{i}" in result

    def test_result_count_in_header(self):
        """输出头部应包含结果数量。"""
        items = [make_app_item(trackName=f"App{i}") for i in range(5)]
        with patch("urllib.request.urlopen", return_value=make_mock_response(items)):
            result = search_app_store.invoke({"keyword": "测试"})
        assert "找到 5 个" in result

    def test_app_store_link_included(self):
        """输出应包含 App Store 链接。"""
        item = make_app_item(trackViewUrl="https://apps.apple.com/cn/app/test/id999")
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "测试"})
        assert "apps.apple.com" in result


# ── 过滤参数测试 ──────────────────────────────────────────


class TestSearchAppStoreFiltering:
    def test_min_rating_excludes_low_rated(self):
        """min_rating 过滤应排除低评分应用。"""
        items = [
            make_app_item(trackName="高分应用", averageUserRating=4.8),
            make_app_item(trackName="低分应用", averageUserRating=3.2),
        ]
        with patch("urllib.request.urlopen", return_value=make_mock_response(items)):
            result = search_app_store.invoke({"keyword": "工具", "min_rating": 4.0})
        assert "高分应用" in result
        assert "低分应用" not in result

    def test_all_filtered_out_returns_message(self):
        """所有结果都低于 min_rating 时，应返回未找到提示并说明过滤条件。"""
        items = [make_app_item(trackName="低分应用", averageUserRating=3.0)]
        with patch("urllib.request.urlopen", return_value=make_mock_response(items)):
            result = search_app_store.invoke({"keyword": "番茄钟", "min_rating": 4.5})
        assert "未找到" in result
        assert "4.5" in result

    def test_zero_min_rating_returns_all(self):
        """默认 min_rating=0.0 不应过滤任何结果。"""
        items = [
            make_app_item(trackName="低分App", averageUserRating=1.0),
            make_app_item(trackName="高分App", averageUserRating=5.0),
        ]
        with patch("urllib.request.urlopen", return_value=make_mock_response(items)):
            result = search_app_store.invoke({"keyword": "测试"})
        assert "低分App" in result
        assert "高分App" in result

    def test_country_us_sends_en_lang(self):
        """country='us' 时，请求 URL 应包含 lang=en_us 和 country=us。"""
        captured_urls = []

        def capture(url, timeout=None):
            captured_urls.append(url)
            return make_mock_response([make_app_item(trackName="English App")])

        with patch("urllib.request.urlopen", side_effect=capture):
            search_app_store.invoke({"keyword": "calendar", "country": "us"})

        assert len(captured_urls) == 1
        assert "lang=en_us" in captured_urls[0]
        assert "country=us" in captured_urls[0]

    def test_country_cn_sends_zh_lang(self):
        """country='cn'（默认）时，请求 URL 应包含 lang=zh_cn。"""
        captured_urls = []

        def capture(url, timeout=None):
            captured_urls.append(url)
            return make_mock_response([make_app_item()])

        with patch("urllib.request.urlopen", side_effect=capture):
            search_app_store.invoke({"keyword": "日历"})

        assert "lang=zh_cn" in captured_urls[0]

    def test_limit_capped_at_20(self):
        """limit 超过 20 时，实际请求应限制为 20。"""
        captured_urls = []

        def capture(url, timeout=None):
            captured_urls.append(url)
            return make_mock_response([make_app_item()])

        with patch("urllib.request.urlopen", side_effect=capture):
            search_app_store.invoke({"keyword": "工具", "limit": 100})

        assert "limit=20" in captured_urls[0]


# ── 空结果和错误处理测试 ──────────────────────────────────


class TestSearchAppStoreEmptyAndError:
    def test_empty_results_returns_not_found(self):
        """API 返回空列表时，应返回未找到提示。"""
        with patch("urllib.request.urlopen", return_value=make_mock_response([])):
            result = search_app_store.invoke({"keyword": "xyznonexistent99999"})
        assert "未找到" in result
        assert "xyznonexistent99999" in result

    def test_url_error_returns_error_message(self):
        """URLError 时应返回以 ❌ 开头的错误，不抛出异常。"""
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            result = search_app_store.invoke({"keyword": "日历"})
        assert "❌" in result
        assert "网络" in result

    def test_timeout_returns_error_message(self):
        """超时时应返回错误提示，不抛出异常。"""
        with patch(
            "urllib.request.urlopen",
            side_effect=TimeoutError("timed out"),
        ):
            result = search_app_store.invoke({"keyword": "日历"})
        assert "❌" in result

    def test_app_without_rating_shows_no_rating(self):
        """没有评分数据的新 App 不应引发错误，应显示「暂无评分」。"""
        item = make_app_item()
        del item["averageUserRating"]
        del item["userRatingCount"]
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "工具"})
        assert "暂无评分" in result

    def test_app_without_size_shows_unknown(self):
        """没有大小数据的 App 应显示「未知」。"""
        item = make_app_item(fileSizeBytes="0")
        with patch("urllib.request.urlopen", return_value=make_mock_response([item])):
            result = search_app_store.invoke({"keyword": "工具"})
        assert "未知" in result
