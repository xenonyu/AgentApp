# 🤖 工作助手 Agent

基于 **LangGraph + Claude** 构建的个人日常工作助手，支持任务管理、定时提醒和笔记知识库，通过自然语言交互完成所有操作。支持**命令行 CLI** 和 **Telegram Bot** 两种使用方式。

## 功能特性

| 功能 | 说明 |
|------|------|
| 📋 任务管理 | 添加、查看、完成、删除待办事项，支持优先级与截止日期 |
| ⏰ 定时提醒 | 设置一次性提醒，到期后自动推送（CLI 打印 / Telegram 消息） |
| 📝 笔记知识库 | 保存/更新笔记，支持标题与正文全文搜索 |
| 🧠 多轮记忆 | 基于 `MemorySaver` 的会话内上下文保持 |
| 🗣️ 自然语言交互 | 支持"明天下午3点"等相对时间表达 |
| 🤖 Telegram Bot | 随时随地通过手机与 Agent 对话，到期提醒直接推送 |

## 技术栈

- **Agent 框架**：[LangGraph](https://github.com/langchain-ai/langgraph) 1.0+
- **LLM**：Claude（`claude-sonnet-4-6`，via Anthropic API）
- **持久化**：SQLite（零配置，自动建表）
- **提醒调度**：APScheduler 后台任务
- **CLI 界面**：Rich（彩色面板 + 加载动画）
- **Telegram 接入**：python-telegram-bot 20+
- **包管理**：[uv](https://github.com/astral-sh/uv)

## 项目结构

```
AgentApp/
├── main.py                      # CLI 入口，交互主循环
├── run_bot.py                   # Telegram Bot 启动入口
├── pyproject.toml
├── .env.example                 # 环境变量模板
│
├── agent/
│   ├── graph.py                 # LangGraph 图定义（StateGraph）
│   ├── nodes.py                 # 模型节点 + ToolNode + 条件边
│   ├── state.py                 # AgentState（继承 MessagesState）
│   └── prompts.py               # 系统提示词（注入当前时间）
│
├── tools/
│   ├── task_tools.py            # add_task / list_tasks / complete_task / delete_task
│   ├── reminder_tools.py        # set_reminder / list_reminders / cancel_reminder
│   └── note_tools.py            # save_note / search_notes / list_notes / get_note
│
├── db/
│   └── database.py              # SQLite 初始化，tasks / reminders / notes 表
│
├── bot/
│   └── telegram_bot.py          # Telegram 命令/消息处理，提醒推送
│
├── scheduler/
│   └── remind_scheduler.py      # 后台轮询，按来源分流推送提醒
│
└── tests/
    ├── conftest.py              # 临时 DB fixture（每测试独立隔离）
    ├── test_task_tools.py       # 15 个任务工具单元测试
    ├── test_reminder_tools.py   # 15 个提醒工具 + 调度器集成测试
    ├── test_note_tools.py       # 12 个笔记工具单元测试
    └── test_graph.py            # 7 个 Agent 图集成测试（mock LLM）
```

## 快速开始

### 1. 安装依赖

需要先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

然后安装项目依赖：

```bash
uv sync
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，至少填入 Anthropic API Key：

```env
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxx
```

---

## 方式一：命令行 CLI

```bash
uv run python main.py
```

启动后进入交互界面，直接用中文对话：

```
你 > 帮我添加任务：周五前完成季度报告，优先级高
你 > 明天上午 10 点提醒我开周会
你 > 今天有哪些待办？
你 > 帮我记录笔记：LangGraph 的 ToolNode 可以自动处理所有工具调用
你 > 我的笔记里有没有关于 LangGraph 的内容？
你 > 把任务 #3 标记为完成
你 > /help     ← 查看使用提示
你 > quit      ← 退出
```

到期提醒会在每次输入前自动弹出显示。

---

## 方式二：Telegram Bot

通过 Telegram 与 Agent 对话，到期提醒会主动推送到你的手机。

### 第一步：创建 Bot

1. 在 Telegram 中搜索 **@BotFather**
2. 发送 `/newbot`，按提示输入 Bot 名称
3. 复制获得的 Token（格式：`123456789:ABCdef...`）

### 第二步：配置 Token

在 `.env` 中添加：

```env
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxx
TELEGRAM_BOT_TOKEN=123456789:ABCdef...
```

### 第三步：启动 Bot

```bash
uv run python run_bot.py
```

### 在 Telegram 中使用

| 操作 | 示例 |
|------|------|
| 开始使用 | `/start` |
| 查看帮助 | `/help` |
| 查看待办 | `/tasks` 或直接发「今天有哪些任务」 |
| 查看提醒 | `/reminders` |
| 查看笔记 | `/notes` |
| 添加任务 | 发送「帮我添加任务：xxx」 |
| 设置提醒 | 发送「明天上午 10 点提醒我开会」 |
| 保存笔记 | 发送「帮我记录笔记：xxx」 |

设置的提醒到期后，Bot 会**主动发消息**推送给你，无需保持对话窗口打开。

---

## 提醒推送架构

```
APScheduler（每分钟检查）
   └─ 查到到期提醒
        ├─ 来自 Telegram 用户 → asyncio 异步推送 → Telegram 消息
        └─ 来自 CLI 用户     → _pending_alerts → 下次输入前打印
```

两种模式共享同一个 SQLite 数据库，可同时使用。

---

## Agent 工作流

```
用户输入（CLI 或 Telegram）
   │
   ▼
[model 节点] ── Claude 理解意图，决定是否调用工具
   │
   ├─ 有工具调用 ──▶ [tools 节点] ── ToolNode 执行工具，写入 SQLite
   │                      │
   │                      └──────▶ [model 节点] ── 根据工具结果生成回复
   │
   └─ 无工具调用 ──▶ 直接输出回复
```

---

## 运行测试

```bash
# 安装开发依赖
uv sync --extra dev

# 运行全部测试（52 个，无需 API Key）
uv run pytest tests/ -v
```

测试使用临时 SQLite 数据库和 mock LLM，完全离线运行。

---

## 环境变量

| 变量 | 必填 | 默认值 | 说明 |
|------|------|--------|------|
| `ANTHROPIC_API_KEY` | ✅ | — | Anthropic API 密钥 |
| `TELEGRAM_BOT_TOKEN` | Bot 模式必填 | — | @BotFather 获取的 Token |
| `ANTHROPIC_MODEL` | ❌ | `claude-sonnet-4-6` | 使用的模型 ID |
| `DB_PATH` | ❌ | `./data.db` | SQLite 数据库路径 |
