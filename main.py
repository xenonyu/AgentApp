import os
import uuid
from dotenv import load_dotenv
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.text import Text
from langchain_core.messages import HumanMessage

load_dotenv()

from db.database import init_db
from agent.graph import graph
from scheduler.remind_scheduler import start_scheduler, get_pending_alerts
from scheduler.news_scheduler import add_news_job, get_pending_news

console = Console()
THREAD_ID = str(uuid.uuid4())
CONFIG = {"configurable": {"thread_id": THREAD_ID}}


def print_welcome():
    console.print(
        Panel.fit(
            "[bold cyan]🤖 工作助手 Agent[/bold cyan]\n"
            "[dim]基于 LangGraph + Claude 驱动[/dim]\n\n"
            "  输入 [bold]quit[/bold] 或 [bold]exit[/bold] 退出\n"
            "  输入 [bold]/help[/bold] 查看使用提示",
            border_style="cyan",
        )
    )


def print_help():
    console.print(
        Panel(
            "📋 [bold]任务管理[/bold]\n"
            "  • 添加任务：帮我添加一个任务：明天下午提交报告\n"
            "  • 查看任务：今天有哪些待办\n"
            "  • 完成任务：把任务 #3 标记为完成\n\n"
            "⏰ [bold]提醒设置[/bold]\n"
            "  • 设置提醒：明天上午10点提醒我开周会\n"
            "  • 查看提醒：我有哪些提醒\n\n"
            "📝 [bold]笔记知识库[/bold]\n"
            "  • 保存笔记：帮我记录一个笔记：...\n"
            "  • 搜索笔记：我的笔记里有关于 XX 的内容吗\n\n"
            "💡 [bold]综合查询[/bold]\n"
            "  • 今天有什么安排？",
            title="使用提示",
            border_style="blue",
        )
    )


def check_and_print_alerts():
    """检查并打印到期提醒和每日新闻推送。"""
    for msg in get_pending_alerts():
        console.print(
            Panel(
                f"[bold yellow]⏰ 提醒：{msg}[/bold yellow]",
                border_style="yellow",
            )
        )
    for digest in get_pending_news():
        console.print(
            Panel(
                digest,
                title="[bold cyan]📰 每日 AI 新闻[/bold cyan]",
                border_style="cyan",
            )
        )


def chat_streaming(user_input: str) -> None:
    """以流式方式发送消息并逐 token 显示 Agent 回复。

    使用 LangGraph stream_mode="messages" 实时获取 token，
    通过 Rich Live 组件在终端实现流式展示效果。
    工具调用过程中显示 "工具调用中..." 状态指示。
    """
    response_tokens: list[str] = []
    tool_calls_in_progress: list[str] = []

    with Live(console=console, refresh_per_second=20, transient=False) as live:
        for event in graph.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=CONFIG,
            stream_mode="messages",
        ):
            if not isinstance(event, tuple):
                continue
            msg_chunk, metadata = event
            node = metadata.get("langgraph_node", "")

            # 工具执行节点：显示工具名称
            if node == "tools" and hasattr(msg_chunk, "name"):
                tool_calls_in_progress.append(msg_chunk.name or "tool")
                tool_label = ", ".join(set(tool_calls_in_progress))
                live.update(
                    Panel(
                        f"[dim]⚙️  工具调用中：{tool_label}...[/dim]",
                        border_style="dim",
                        padding=(0, 1),
                    )
                )

            # 模型节点：流式 AI 文本
            if (
                node == "model"
                and hasattr(msg_chunk, "content")
                and isinstance(msg_chunk.content, str)
                and msg_chunk.content
            ):
                tool_calls_in_progress.clear()
                response_tokens.append(msg_chunk.content)
                current_text = "".join(response_tokens)
                live.update(
                    Panel(
                        Text(current_text),
                        title="[bold blue]助手[/bold blue]",
                        border_style="blue",
                        padding=(0, 1),
                    )
                )

    # 如果没有流式文本（纯工具调用后无文本），从最终状态取结果
    if not response_tokens:
        result = graph.invoke(
            {"messages": [HumanMessage(content="请总结上面的操作结果")]},
            config=CONFIG,
        )
        final = result["messages"][-1].content
        console.print(
            Panel(
                Text(final),
                title="[bold blue]助手[/bold blue]",
                border_style="blue",
                padding=(0, 1),
            )
        )


def main():
    init_db()
    scheduler = start_scheduler()
    add_news_job(scheduler)

    print_welcome()

    try:
        while True:
            # 每次交互前检查提醒
            check_and_print_alerts()

            try:
                user_input = Prompt.ask("\n[bold green]你[/bold green]")
            except (KeyboardInterrupt, EOFError):
                break

            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "退出"):
                break
            if user_input == "/help":
                print_help()
                continue

            console.print()
            try:
                chat_streaming(user_input)
            except Exception as e:
                console.print(f"[red]❌ 出错了：{e}[/red]")
                continue

    finally:
        scheduler.shutdown(wait=False)
        console.print("\n[dim]再见！👋[/dim]")


if __name__ == "__main__":
    main()
