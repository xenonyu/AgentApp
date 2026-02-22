import json
import urllib.error
import urllib.parse
import urllib.request

from langchain_core.tools import tool


@tool
def search_app_store(
    keyword: str,
    limit: int = 10,
    country: str = "cn",
    min_rating: float = 0.0,
) -> str:
    """在 App Store 中搜索应用，适合寻找功能简洁但实现完善的参考应用。

    Args:
        keyword: 搜索关键词（必填），例如 "日历"、"待办"、"记账"、"meditation"
        limit: 最多返回结果数量，默认 10，最大 20
        country: App Store 国家/地区，"cn"（中国区，默认）或 "us"（美国区）
        min_rating: 最低评分过滤，0.0 表示不过滤，例如 4.0 只返回 4 星及以上的应用

    Returns:
        应用列表，包含名称、评分、大小（复杂度参考）、价格、简介摘要和链接
    """
    params = urllib.parse.urlencode({
        "term": keyword,
        "entity": "software",
        "country": country,
        "limit": min(limit, 20),
        "lang": "zh_cn" if country == "cn" else "en_us",
    })
    url = f"https://itunes.apple.com/search?{params}"

    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        return f"❌ 网络请求失败，请检查网络连接：{e.reason}"
    except Exception as e:
        return f"❌ 搜索时发生错误：{e}"

    results = data.get("results", [])

    if not results:
        return f"🔍 未找到关键词「{keyword}」的相关应用。"

    if min_rating > 0:
        results = [r for r in results if r.get("averageUserRating", 0) >= min_rating]
        if not results:
            return f"🔍 未找到关键词「{keyword}」的相关应用（最低评分：{min_rating}）。"

    lines = [f"找到 {len(results)} 个相关应用（关键词：{keyword}）：\n"]

    for item in results:
        name = item.get("trackName", "未知")
        rating = item.get("averageUserRating")
        rating_count = item.get("userRatingCount", 0)
        category = item.get("primaryGenreName", "未知")
        price = item.get("formattedPrice") or ("免费" if item.get("price", 1) == 0 else str(item.get("price", "未知")))
        developer = item.get("sellerName", "未知")
        link = item.get("trackViewUrl", "")
        desc = item.get("description", "")

        size_bytes = int(item.get("fileSizeBytes", 0))
        if size_bytes >= 1024 * 1024:
            size_str = f"{size_bytes / 1024 / 1024:.1f} MB"
        elif size_bytes > 0:
            size_str = f"{size_bytes // 1024} KB"
        else:
            size_str = "未知"

        if rating:
            rating_str = f"⭐ {rating:.1f}（{rating_count:,} 条评分）"
        else:
            rating_str = "暂无评分"

        desc_snippet = desc[:80].replace("\n", " ")
        if len(desc) > 80:
            desc_snippet += "..."

        lines.append(
            f"  📱 【{name}】  {rating_str}\n"
            f"     分类：{category}  大小：{size_str}  价格：{price}\n"
            f"     开发者：{developer}\n"
            f"     简介：{desc_snippet}\n"
            f"     链接：{link}\n"
        )

    return "\n".join(lines)
