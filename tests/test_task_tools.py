"""任务管理工具的单元测试（使用临时 SQLite，无真实 LLM 调用）。"""
import pytest
from tools.task_tools import add_task, list_tasks, complete_task, delete_task


class TestAddTask:
    def test_add_basic_task(self):
        result = add_task.invoke({"title": "写周报"})
        assert "写周报" in result
        assert "#1" in result

    def test_add_task_with_priority(self):
        result = add_task.invoke({"title": "紧急修复 BUG", "priority": "high"})
        assert "紧急修复 BUG" in result
        assert "high" in result

    def test_add_task_with_due_date(self):
        result = add_task.invoke(
            {"title": "提交报告", "priority": "normal", "due_date": "2026-02-25"}
        )
        assert "提交报告" in result
        assert "2026-02-25" in result

    def test_add_multiple_tasks_increments_id(self):
        add_task.invoke({"title": "任务一"})
        result = add_task.invoke({"title": "任务二"})
        assert "#2" in result


class TestListTasks:
    def test_list_empty(self):
        result = list_tasks.invoke({"filter": "pending"})
        assert "没有找到" in result

    def test_list_pending_after_add(self):
        add_task.invoke({"title": "待处理任务"})
        result = list_tasks.invoke({"filter": "pending"})
        assert "待处理任务" in result
        assert "共 1 条任务" in result

    def test_list_all(self):
        add_task.invoke({"title": "任务 A"})
        add_task.invoke({"title": "任务 B"})
        result = list_tasks.invoke({"filter": "all"})
        assert "任务 A" in result
        assert "任务 B" in result
        assert "共 2 条任务" in result

    def test_list_done_after_complete(self):
        add_task.invoke({"title": "已完成的任务"})
        complete_task.invoke({"task_id": 1})
        result = list_tasks.invoke({"filter": "done"})
        assert "已完成的任务" in result

    def test_list_today_shows_due_today(self):
        from datetime import date
        today = date.today().isoformat()
        add_task.invoke({"title": "今日任务", "due_date": today})
        result = list_tasks.invoke({"filter": "today"})
        assert "今日任务" in result

    def test_list_today_excludes_other_days(self):
        add_task.invoke({"title": "下周任务", "due_date": "2099-12-31"})
        result = list_tasks.invoke({"filter": "today"})
        assert "下周任务" not in result


class TestCompleteTask:
    def test_complete_existing_task(self):
        add_task.invoke({"title": "要完成的任务"})
        result = complete_task.invoke({"task_id": 1})
        assert "已标记为完成" in result

    def test_complete_nonexistent_task(self):
        result = complete_task.invoke({"task_id": 999})
        assert "未找到" in result

    def test_complete_already_done_task(self):
        add_task.invoke({"title": "任务"})
        complete_task.invoke({"task_id": 1})
        # 再次完成同一任务应报错
        result = complete_task.invoke({"task_id": 1})
        assert "未找到" in result

    def test_completed_task_not_in_pending_list(self):
        add_task.invoke({"title": "完成后消失"})
        complete_task.invoke({"task_id": 1})
        result = list_tasks.invoke({"filter": "pending"})
        assert "完成后消失" not in result


class TestDeleteTask:
    def test_delete_existing_task(self):
        add_task.invoke({"title": "要删除的任务"})
        result = delete_task.invoke({"task_id": 1})
        assert "已删除" in result

    def test_delete_nonexistent_task(self):
        result = delete_task.invoke({"task_id": 999})
        assert "未找到" in result

    def test_deleted_task_not_in_list(self):
        add_task.invoke({"title": "删除我"})
        delete_task.invoke({"task_id": 1})
        result = list_tasks.invoke({"filter": "all"})
        assert "删除我" not in result
