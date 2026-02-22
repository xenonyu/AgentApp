"""LangGraph Agent 图的集成测试（mock Claude API，无真实网络请求）。"""
from unittest.mock import MagicMock, patch
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def make_ai_message(content: str = "", tool_calls: list | None = None) -> AIMessage:
    """构造一个 AIMessage，可选择携带工具调用。"""
    msg = AIMessage(content=content)
    if tool_calls:
        msg.tool_calls = tool_calls
    else:
        msg.tool_calls = []
    return msg


@pytest.fixture()
def mock_model():
    """替换 agent.nodes 中的 ChatAnthropic 模型为 MagicMock。"""
    with patch("agent.nodes._model", new=None):
        with patch("agent.nodes.ChatAnthropic") as MockClaude:
            yield MockClaude


@pytest.fixture()
def fresh_graph():
    """每次测试返回一个全新编译的图（独立 MemorySaver）。"""
    from agent.graph import build_graph
    return build_graph()


class TestGraphDirectResponse:
    def test_plain_response_no_tool_calls(self, mock_model, fresh_graph):
        """LLM 直接回复（不调用工具）时，图应在一轮后返回结果。"""
        final_reply = make_ai_message("你好！有什么可以帮你的？")
        bound_model = MagicMock()
        bound_model.invoke.return_value = final_reply
        mock_model.return_value.bind_tools.return_value = bound_model

        result = fresh_graph.invoke(
            {"messages": [HumanMessage(content="你好")]},
            config={"configurable": {"thread_id": "test-plain"}},
        )

        last = result["messages"][-1]
        assert last.content == "你好！有什么可以帮你的？"

    def test_model_receives_system_prompt(self, mock_model, fresh_graph):
        """图调用模型时，messages 列表第一条应为 SystemMessage。"""
        from langchain_core.messages import SystemMessage

        captured_messages = []

        def capture_invoke(msgs):
            captured_messages.extend(msgs)
            return make_ai_message("ok")

        bound_model = MagicMock()
        bound_model.invoke.side_effect = capture_invoke
        mock_model.return_value.bind_tools.return_value = bound_model

        fresh_graph.invoke(
            {"messages": [HumanMessage(content="测试")]},
            config={"configurable": {"thread_id": "test-sys"}},
        )

        assert len(captured_messages) > 0
        assert isinstance(captured_messages[0], SystemMessage)
        assert "工作助手" in captured_messages[0].content


class TestGraphWithToolCall:
    def test_tool_call_add_task_flow(self, mock_model, fresh_graph):
        """
        模拟完整工具调用流程：
          LLM 第一次 → 返回 add_task 工具调用
          ToolNode 执行 add_task → 写入 DB
          LLM 第二次 → 返回最终文本回复
        """
        tool_call_msg = make_ai_message(
            tool_calls=[
                {
                    "id": "call_001",
                    "name": "add_task",
                    "args": {"title": "图测试任务", "priority": "high"},
                }
            ]
        )
        final_msg = make_ai_message("✅ 已帮你添加高优先级任务「图测试任务」。")

        bound_model = MagicMock()
        bound_model.invoke.side_effect = [tool_call_msg, final_msg]
        mock_model.return_value.bind_tools.return_value = bound_model

        result = fresh_graph.invoke(
            {"messages": [HumanMessage(content="帮我添加一个高优先级任务：图测试任务")]},
            config={"configurable": {"thread_id": "test-tool"}},
        )

        # 最终回复应来自第二次 LLM 调用
        last = result["messages"][-1]
        assert "图测试任务" in last.content

        # 工具调用应产生一条 ToolMessage
        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert "图测试任务" in tool_msgs[0].content

    def test_tool_call_set_reminder_flow(self, mock_model, fresh_graph):
        """模拟设置提醒的工具调用流程。"""
        tool_call_msg = make_ai_message(
            tool_calls=[
                {
                    "id": "call_002",
                    "name": "set_reminder",
                    "args": {"message": "开周会", "remind_at": "2026-03-01 10:00"},
                }
            ]
        )
        final_msg = make_ai_message("⏰ 已设置提醒，周一上午 10 点提醒你开周会。")

        bound_model = MagicMock()
        bound_model.invoke.side_effect = [tool_call_msg, final_msg]
        mock_model.return_value.bind_tools.return_value = bound_model

        result = fresh_graph.invoke(
            {"messages": [HumanMessage(content="周一上午10点提醒我开周会")]},
            config={"configurable": {"thread_id": "test-reminder"}},
        )

        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert "开周会" in tool_msgs[0].content

    def test_multi_turn_memory(self, mock_model, fresh_graph):
        """多轮对话：第二轮应能访问到第一轮的消息历史。"""
        thread = "test-memory"
        config = {"configurable": {"thread_id": thread}}

        reply1 = make_ai_message("好的，我记住了你的任务。")
        reply2 = make_ai_message("你刚才说的任务是写周报。")

        bound_model = MagicMock()
        bound_model.invoke.side_effect = [reply1, reply2]
        mock_model.return_value.bind_tools.return_value = bound_model

        # 第一轮
        fresh_graph.invoke(
            {"messages": [HumanMessage(content="帮我记住：我需要写周报")]},
            config=config,
        )
        # 第二轮
        result = fresh_graph.invoke(
            {"messages": [HumanMessage(content="我刚才说的任务是什么？")]},
            config=config,
        )

        # 第二轮 LLM 收到的 messages 应包含第一轮的历史
        all_calls = bound_model.invoke.call_args_list
        second_call_msgs = all_calls[1][0][0]  # 第二次调用的入参
        contents = [m.content for m in second_call_msgs if hasattr(m, "content")]
        assert any("写周报" in c for c in contents)


class TestGraphEdgeCases:
    def test_unknown_tool_gracefully_handled(self, mock_model, fresh_graph):
        """LLM 调用不存在的工具时，ToolNode 应返回错误 ToolMessage 而不崩溃。"""
        tool_call_msg = make_ai_message(
            tool_calls=[
                {
                    "id": "call_bad",
                    "name": "nonexistent_tool",
                    "args": {},
                }
            ]
        )
        final_msg = make_ai_message("抱歉，该工具不存在。")

        bound_model = MagicMock()
        bound_model.invoke.side_effect = [tool_call_msg, final_msg]
        mock_model.return_value.bind_tools.return_value = bound_model

        # 不应抛出异常
        result = fresh_graph.invoke(
            {"messages": [HumanMessage(content="调用不存在的工具")]},
            config={"configurable": {"thread_id": "test-bad-tool"}},
        )
        assert result is not None

    def test_empty_input_handled(self, mock_model, fresh_graph):
        """空字符串输入不应崩溃。"""
        reply = make_ai_message("请告诉我你需要什么帮助。")
        bound_model = MagicMock()
        bound_model.invoke.return_value = reply
        mock_model.return_value.bind_tools.return_value = bound_model

        result = fresh_graph.invoke(
            {"messages": [HumanMessage(content="")]},
            config={"configurable": {"thread_id": "test-empty"}},
        )
        assert result["messages"][-1].content == "请告诉我你需要什么帮助。"
