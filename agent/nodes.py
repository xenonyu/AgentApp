import os

# [原 Claude] from langchain_anthropic import ChatAnthropic
# [改 Foundry] 换用 langchain-azure-ai 包的 AzureAIChatCompletionsModel
from azure.core.credentials import AzureKeyCredential
from langchain_azure_ai.chat_models import AzureAIChatCompletionsModel
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode

from agent.state import AgentState
from agent.prompts import get_system_prompt
from tools.task_tools import add_task, list_tasks, complete_task, delete_task
from tools.reminder_tools import set_reminder, list_reminders, cancel_reminder
from tools.note_tools import save_note, search_notes, list_notes, get_note
from tools.app_store_tools import search_app_store
from tools.news_tools import fetch_ai_news
from tools.rag_tools import (
    ingest_document,
    semantic_search,
    list_knowledge_base,
    delete_knowledge,
)

ALL_TOOLS = [
    add_task, list_tasks, complete_task, delete_task,
    set_reminder, list_reminders, cancel_reminder,
    save_note, search_notes, list_notes, get_note,
    search_app_store,
    fetch_ai_news,
    ingest_document,
    semantic_search,
    list_knowledge_base,
    delete_knowledge,
]

# [原 Claude] _model: ChatAnthropic | None = None
_model: AzureAIChatCompletionsModel | None = None


# [原 Claude] def get_model() -> ChatAnthropic:
def get_model() -> AzureAIChatCompletionsModel:
    global _model
    if _model is None:
        # [原 Claude] model_name = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
        # [原 Claude] _model = ChatAnthropic(model=model_name).bind_tools(ALL_TOOLS)
        # [改 Foundry] 需要 endpoint + AzureKeyCredential；默认模型从 claude-sonnet-4-6 → gpt-4o
        endpoint = os.environ["AZURE_AI_ENDPOINT"]
        api_key = os.environ["AZURE_AI_API_KEY"]
        model_name = os.getenv("AZURE_AI_MODEL", "gpt-4o")
        _model = AzureAIChatCompletionsModel(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key),
            model_name=model_name,
        ).bind_tools(ALL_TOOLS)
    return _model


# ── 节点函数 ──────────────────────────────────────────────


def call_model(state: AgentState) -> dict:
    """主 LLM 节点：注入系统提示词后调用模型。"""
    messages = [SystemMessage(content=get_system_prompt())] + state["messages"]
    response = get_model().invoke(messages)
    return {"messages": [response]}


def should_use_tools(state: AgentState) -> str:
    """条件边：判断最新消息是否包含工具调用。"""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "end"


# ToolNode 自动处理所有工具调用并返回 ToolMessage
tool_node = ToolNode(ALL_TOOLS)
