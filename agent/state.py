from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """Agent 的全局状态，继承 MessagesState 以获得内置的 messages 字段。"""
    pass
