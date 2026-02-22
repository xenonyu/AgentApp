from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from agent.state import AgentState
from agent.nodes import call_model, tool_node, should_use_tools


def build_graph() -> StateGraph:
    """构建并编译 LangGraph Agent 图。"""
    builder = StateGraph(AgentState)

    # 添加节点
    builder.add_node("model", call_model)
    builder.add_node("tools", tool_node)

    # 入口点
    builder.set_entry_point("model")

    # 条件边：model → tools 或 END
    builder.add_conditional_edges(
        "model",
        should_use_tools,
        {"tools": "tools", "end": END},
    )

    # tools 完成后回到 model 继续处理
    builder.add_edge("tools", "model")

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


# 单例图实例
graph = build_graph()
