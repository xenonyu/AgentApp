"""笔记/知识库工具的单元测试。"""
from tools.note_tools import save_note, search_notes, list_notes, get_note


class TestSaveNote:
    def test_save_new_note(self):
        result = save_note.invoke({"title": "LangGraph 笔记", "content": "ToolNode 可以自动处理工具调用"})
        assert "LangGraph 笔记" in result
        assert "#1" in result

    def test_save_note_with_same_title_updates(self):
        save_note.invoke({"title": "重复标题", "content": "原始内容"})
        result = save_note.invoke({"title": "重复标题", "content": "更新后的内容"})
        assert "已更新" in result
        assert "#1" in result

    def test_different_titles_create_separate_notes(self):
        save_note.invoke({"title": "笔记 A", "content": "内容 A"})
        result = save_note.invoke({"title": "笔记 B", "content": "内容 B"})
        assert "#2" in result


class TestSearchNotes:
    def test_search_empty(self):
        result = search_notes.invoke({"query": "不存在的关键词"})
        assert "未找到" in result

    def test_search_by_title(self):
        save_note.invoke({"title": "Python 技巧", "content": "列表推导式很好用"})
        result = search_notes.invoke({"query": "Python"})
        assert "Python 技巧" in result

    def test_search_by_content(self):
        save_note.invoke({"title": "随手笔记", "content": "LangGraph 使用 StateGraph 构建图"})
        result = search_notes.invoke({"query": "StateGraph"})
        assert "随手笔记" in result
        assert "StateGraph" in result

    def test_search_returns_at_most_5_results(self):
        for i in range(7):
            save_note.invoke({"title": f"笔记{i}", "content": f"相同关键词 内容{i}"})
        result = search_notes.invoke({"query": "相同关键词"})
        # 最多返回 5 条
        assert result.count("📄") <= 5

    def test_search_snippet_truncated(self):
        long_content = "A" * 300
        save_note.invoke({"title": "长笔记", "content": long_content})
        result = search_notes.invoke({"query": "长笔记"})
        # 摘要应被截断（原内容 300 字，摘要 150 字 + ...）
        assert "..." in result


class TestListNotes:
    def test_list_empty(self):
        result = list_notes.invoke({})
        assert "没有笔记" in result

    def test_list_shows_all_titles(self):
        save_note.invoke({"title": "第一条笔记", "content": "内容"})
        save_note.invoke({"title": "第二条笔记", "content": "内容"})
        result = list_notes.invoke({})
        assert "第一条笔记" in result
        assert "第二条笔记" in result
        assert "共 2 条笔记" in result

    def test_list_does_not_show_content(self):
        save_note.invoke({"title": "标题", "content": "这是不应该出现在列表里的正文内容"})
        result = list_notes.invoke({})
        assert "这是不应该出现在列表里的正文内容" not in result


class TestGetNote:
    def test_get_existing_note(self):
        save_note.invoke({"title": "详细笔记", "content": "完整的正文内容在这里"})
        result = get_note.invoke({"note_id": 1})
        assert "详细笔记" in result
        assert "完整的正文内容在这里" in result

    def test_get_nonexistent_note(self):
        result = get_note.invoke({"note_id": 999})
        assert "未找到" in result

    def test_get_returns_full_content(self):
        full_content = "X" * 500
        save_note.invoke({"title": "长笔记", "content": full_content})
        result = get_note.invoke({"note_id": 1})
        # get_note 应返回完整内容，不截断
        assert full_content in result

    def test_update_then_get_returns_new_content(self):
        save_note.invoke({"title": "可更新笔记", "content": "旧内容"})
        save_note.invoke({"title": "可更新笔记", "content": "新内容"})
        result = get_note.invoke({"note_id": 1})
        assert "新内容" in result
        assert "旧内容" not in result
