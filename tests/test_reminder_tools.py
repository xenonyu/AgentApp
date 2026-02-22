"""提醒工具的单元测试。"""
from tools.reminder_tools import set_reminder, list_reminders, cancel_reminder


class TestSetReminder:
    def test_set_basic_reminder(self):
        result = set_reminder.invoke(
            {"message": "开周会", "remind_at": "2026-03-01 10:00"}
        )
        assert "开周会" in result
        assert "2026-03-01 10:00" in result
        assert "#1" in result

    def test_set_multiple_reminders(self):
        set_reminder.invoke({"message": "提醒一", "remind_at": "2026-03-01 09:00"})
        result = set_reminder.invoke(
            {"message": "提醒二", "remind_at": "2026-03-02 14:00"}
        )
        assert "#2" in result


class TestListReminders:
    def test_list_empty(self):
        result = list_reminders.invoke({})
        assert "没有" in result

    def test_list_after_set(self):
        set_reminder.invoke({"message": "复查报告", "remind_at": "2026-03-05 15:00"})
        result = list_reminders.invoke({})
        assert "复查报告" in result
        assert "共 1 个" in result

    def test_list_multiple(self):
        set_reminder.invoke({"message": "提醒 A", "remind_at": "2026-03-01 08:00"})
        set_reminder.invoke({"message": "提醒 B", "remind_at": "2026-03-02 16:00"})
        result = list_reminders.invoke({})
        assert "提醒 A" in result
        assert "提醒 B" in result
        assert "共 2 个" in result

    def test_triggered_reminders_not_shown(self):
        """已触发的提醒不应出现在列表中。"""
        import db.database as db_module
        from db.database import db_cursor

        set_reminder.invoke({"message": "已触发的提醒", "remind_at": "2020-01-01 00:00"})
        # 手动标记为已触发
        with db_cursor() as cur:
            cur.execute("UPDATE reminders SET triggered=1 WHERE id=1")

        result = list_reminders.invoke({})
        assert "已触发的提醒" not in result


class TestCancelReminder:
    def test_cancel_existing_reminder(self):
        set_reminder.invoke({"message": "要取消的提醒", "remind_at": "2026-04-01 10:00"})
        result = cancel_reminder.invoke({"reminder_id": 1})
        assert "已取消" in result

    def test_cancel_nonexistent_reminder(self):
        result = cancel_reminder.invoke({"reminder_id": 999})
        assert "未找到" in result

    def test_cancelled_reminder_not_in_list(self):
        set_reminder.invoke({"message": "取消我", "remind_at": "2026-04-01 10:00"})
        cancel_reminder.invoke({"reminder_id": 1})
        result = list_reminders.invoke({})
        assert "取消我" not in result

    def test_cancel_already_triggered_reminder(self):
        """已触发的提醒无法取消。"""
        from db.database import db_cursor

        set_reminder.invoke({"message": "已触发", "remind_at": "2020-01-01 00:00"})
        with db_cursor() as cur:
            cur.execute("UPDATE reminders SET triggered=1 WHERE id=1")

        result = cancel_reminder.invoke({"reminder_id": 1})
        assert "未找到" in result


class TestReminderSchedulerIntegration:
    def test_scheduler_triggers_overdue_reminders(self):
        """模拟调度器：过期提醒应被标记为已触发并出现在待通知队列。"""
        from scheduler.remind_scheduler import _check_reminders, get_pending_alerts
        from db.database import db_cursor

        # 插入一个过去时间的提醒
        set_reminder.invoke({"message": "早该触发的提醒", "remind_at": "2020-06-01 09:00"})

        _check_reminders()
        alerts = get_pending_alerts()

        assert "早该触发的提醒" in alerts

        # 确认数据库中已标记 triggered=1
        with db_cursor() as cur:
            cur.execute("SELECT triggered FROM reminders WHERE id=1")
            row = cur.fetchone()
        assert row["triggered"] == 1

    def test_future_reminders_not_triggered(self):
        """未来时间的提醒不应被触发。"""
        from scheduler.remind_scheduler import _check_reminders, get_pending_alerts

        set_reminder.invoke({"message": "未来提醒", "remind_at": "2099-12-31 23:59"})
        _check_reminders()
        alerts = get_pending_alerts()

        assert "未来提醒" not in alerts

    def test_get_pending_alerts_clears_queue(self):
        """get_pending_alerts 取出后应清空队列。"""
        from scheduler.remind_scheduler import _check_reminders, get_pending_alerts

        set_reminder.invoke({"message": "只取一次", "remind_at": "2020-01-01 00:00"})
        _check_reminders()

        first = get_pending_alerts()
        second = get_pending_alerts()

        assert len(first) == 1
        assert len(second) == 0
