# ZeroAgent

用 Python 从零实现的命令行 Agent。模型根据工具定义选择下一步，ZeroAgent 负责组装上下文、执行工具、回传结果和保存会话。

[快速开始](#quickstart) · [使用示例](#examples) · [Agent Loop](#loop) · [Memory 召回](#memory) · [自动化测试](#tests) · [AI 辅助开发记录](AI_LOG.md)

## 1. 项目介绍

“算一下 128 × 36”只需要一次计算。如果用户接着说“把刚才的结果除以 12，再把新结果记成待办”，程序需要从上一轮找到 `4608`，把本轮算出的 `384` 交给待办工具，并在写入成功后再向用户确认。

ZeroAgent 围绕这类连续任务实现了一个小型 Agent Runtime。项目使用 OpenAI Python SDK 调用 DeepSeek 的 Chat Completions 接口，核心循环、消息协议适配、工具注册、上下文裁剪和会话管理均由项目自行实现，未引入现成 Agent 框架。

## 2. 核心功能

| 能力 | 可以验证的行为 |
| --- | --- |
| 模型决策 | 直接回答、单步调用工具、同批调用多个工具，或根据结果继续下一步 |
| 四种工具 | 四则运算、待办管理、天气预报和可选的联网搜索 |
| 多会话 | 按会话名切换和恢复对话，隔离不同窗口的待办与历史事实 |
| 上下文管理 | 按历史轮数和输入 Token 预算保留完整问答，为工具消息预留空间 |
| 记忆召回 | 姓名或项目名离开近期窗口后，按当前问题从同一会话中查找最新声明 |
| 运行追踪 | 通过控制台日志观察模型和工具调用，在 SQLite 中查询工具执行记录 |

<a id="quickstart"></a>

## 3. 快速开始

以下命令在 Windows PowerShell 中执行，使用 **Python 3.12**。本地分词器已随仓库提供。已有项目副本时，直接在项目根目录创建虚拟环境即可。

### 获取代码

```powershell
git clone https://github.com/yitianle0725/ZeroAgent.git
Set-Location ZeroAgent
```

如果默认分支尚未包含本文所述的 Agent Loop，请先执行 `git switch feat/agent-loop`。下面的命令都在包含 `main.py` 和 `requirements.txt` 的目录中运行。

### 安装依赖并离线验收

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v
```

安装完成后，测试无需联网、无需创建 `.env`，也不会调用真实模型。当前版本应显示 `Ran 41 tests` 和 `OK`。命令直接使用虚拟环境中的解释器，无需激活脚本。在 macOS 或 Linux 上可将解释器路径换成 `.venv/bin/python`。

### 启动真实对话

首次运行时复制配置模板。以下命令会保留已有的本地配置。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

用编辑器打开项目根目录的 `.env`，填写自己的 `DEEPSEEK_API_KEY`，保留模板中的模型名和基础地址。需要联网搜索时再填写 `TAVILY_API_KEY`。保存后启动指定会话。

```powershell
.\.venv\Scripts\python.exe -X utf8 main.py --session demo
```

看到 `[demo] 你 >` 后即可输入问题。真实对话会向模型服务发送上下文，调用外部服务可能产生费用。请勿将密钥写入代码、示例文件、聊天内容或提交记录。

## 4. 环境变量配置

[配置加载器](common/config.py) 按 **进程环境变量 → 项目根目录的 `.env` → 代码默认值** 的顺序取值。修改配置后需重启 CLI。如果修改 `.env` 后没有生效，先检查当前终端是否已有同名环境变量。

| 变量 | [模板值](.env.example) | 用途与约束 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | 空 | 初始化模型客户端时必填 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | 加载配置时必填，须为可信 HTTPS 基础地址 |
| `DEEPSEEK_CHAT_MODEL` | `deepseek-v4-flash` | 加载配置时必填，模型需支持工具调用 |
| `TAVILY_API_KEY` | 空 | 留空时不注册 `search`，其余三个工具仍可用 |
| `CONTEXT_MAX_TURNS` | `6` | 最多携带的历史问答轮数。设为 `0` 同时关闭历史输入和 Memory 召回，仍会保存新问答 |
| `CONTEXT_MAX_INPUT_TOKENS` | `8192` | 每次模型请求的本地输入预算，最小为 `1` |
| `AGENT_MAX_STEPS` | `8` | 一次用户请求内的模型调用上限，最小为 `1`。完成一次工具调用并回传结果至少需要两步 |
| `LOGGING_LEVEL` | `INFO` | 调试每一步的消息数量与预留预算时可设为 `DEBUG` |

<a id="examples"></a>

## 5. 使用示例

### 用两个会话验证追问和待办隔离

在全新的 `demo` 会话中逐行输入，等待每一轮回答后再继续。以下只列出用户输入。

```text
请用计算器计算 128 × 36。
把刚才的结果除以 12，先用计算器计算，再添加待办“复核数字 X”，把 X 换成新结果。
查询当前会话的待办。
/use work
查询当前会话的待办。
/use demo
查询当前会话的待办。
/sessions
/exit
```

预期在 `demo` 中查到「复核数字 384」，全新的 `work` 会话中查不到这条记录。退出后用相同的 `--session demo` 重新启动，可继续查询。模型措辞可能变化，验证时以待办查询结果为准。

| 命令 | 行为 |
| --- | --- |
| `--session demo` | 启动参数。省略时生成随机会话 ID |
| `/use 名称` | 切换到指定会话，名称不存在时从空历史开始 |
| `/sessions` | 列出已保存过完整问答的会话 |
| `/exit` | 退出 CLI |

### 让工具结果决定后续操作

```text
查一下福建省厦门市明天的天气。仅当最高降水概率超过 50% 时，添加待办“出门带伞”。没有概率数据就不要添加。
```

可对照天气工具返回的概率与待办清单检查执行结果。配置 Tavily 后，还可以尝试“搜索 DeepSeek 工具调用的官方文档，列出标题和来源链接”。

## 6. 项目目录结构

```text
ZeroAgent/
├── main.py                       CLI 入口和依赖组装
├── common/                       配置、异常、结构化日志
├── core/
│   ├── agent.py                  Agent Loop 和执行预算
│   ├── context.py                Turn 与上下文构建
│   ├── message.py                Message、ToolCall 与 SDK 消息转换
│   ├── model.py                  DeepSeek 客户端
│   ├── prompt.py                 静态系统提示词
│   └── token_counter.py          本地 Token 计数
├── session/                      会话快照、历史加载和保存
├── memory/                       召回规则与历史事实查询
├── tools/                        工具基类、注册表、四个工具及待办存储
├── assets/deepseek_v4_tokenizer/ 本地分词器文件
├── tests/                        离线测试与手动联调脚本
├── .env.example                  无密钥的配置模板
├── requirements.txt              Python 依赖
└── AI_LOG.md                     开发提问、技术取舍与验证记录
```

## 7. 系统架构设计

[main.py](main.py) 管理会话的加载与保存。[Agent.run()](core/agent.py) 接收历史快照和可选的召回结果，负责完成一次用户请求。工具通过注册表接入，模型客户端不直接访问数据库。

```mermaid
flowchart TD
    CLI["CLI · main.py"] -->|加载快照| Session["SessionManager"]
    Session -->|会话版本与近期问答| CLI
    CLI -->|按问题召回| Memory["Memory"]
    Memory -->|可选的历史事实| CLI
    CLI -->|输入、历史、召回结果| Agent["Agent.run"]
    Agent -->|每步重新分配预算| Context["ContextBuilder"]
    Context -->|上下文| Agent
    Agent -->|消息与工具 Schema| Model["DeepSeekModel"]
    Model -->|最终文本或工具请求| Agent
    Agent -->|工具请求与会话 ID| Registry["ToolRegistry"]
    Registry -->|校验后分发| Tools["Calculator · Todo · Weather · Search"]
    Tools -->|ToolResult| Registry
    Registry -->|执行结果| Agent
    Agent -->|完成的 Turn| CLI
    CLI -->|成功后保存| Session
```

<a id="loop"></a>

## 8. Agent Loop 执行机制

一次用户输入对应一次 **Run**。每请求一次模型记为一个 **Step**。一次 Step 可以返回多个工具请求，最终完成的用户问答记为一个 **Turn**。

以第 5 节的第二条输入为例，上轮最终回答中已有 `4608`。下面是一次真实联调的执行顺序。

| Step | 模型返回 | Runtime 的处理 |
| --- | --- | --- |
| 1 | 调用 `calculator`，表达式为 `4608 / 12` | 计算得到 `384`，追加助手的调用请求及对应工具结果 |
| 2 | 调用 `todo`，添加「复核数字 384」 | 在当前会话写入待办，将执行状态和结果回传 |
| 3 | 返回最终文本 | 返回包含用户原话和最终答复的 `Turn`，由 CLI 保存 |

同一批工具按返回顺序同步执行，所有结果一起交给下一次模型请求。依赖前一步结果的调用需要分步生成。中间消息保存在本次 Run 的 `pending` 中，结束后释放。

循环有三个关键的停止条件。

- 模型返回有效文本且没有工具请求时，正常结束。
- 在同一 Run 内发现重复的调用 ID，或最后一个允许的 Step 仍请求工具时，在分发前拒绝这一批调用。
- 输入预算不足或模型请求失败时，本轮中止，不写入未完成的问答。之前已经成功执行的工具操作可能仍然有效。

## 9. Message 与工具调用协议

[Message](core/message.py) 在 SDK 响应和模型请求字典之间转换。系统指令使用 `system`，用户问题使用 `user`，模型生成的文本或工具请求使用 `assistant`，工具执行结果使用 `tool`。

下面是一对简化的请求和结果。即使同一批中有两次计算，也能通过 ID 对应到各自的结果。

```json
[
  {
    "role": "assistant",
    "content": null,
    "tool_calls": [{
      "id": "calc_1",
      "type": "function",
      "function": {
        "name": "calculator",
        "arguments": "{\"expression\":\"4608 / 12\"}"
      }
    }]
  },
  {
    "role": "tool",
    "tool_call_id": "calc_1",
    "content": "{\"ok\": true, \"content\": \"384\"}"
  }
]
```

`arguments` 是 JSON 字符串，交给注册表按工具的参数模型解析。工具结果也编码为 JSON 字符串，包含执行状态 `ok` 和正文 `content`。助手请求工具时允许正文为空，没有工具请求时必须给出非空答复。当前 [模型客户端](core/model.py) 采用非流式请求，关闭 DeepSeek 思考模式，只处理工具请求和最终文本。

## 10. Tool Registry 与工具实现

[ToolRegistry](tools/registry.py) 使用工具名作为唯一索引。每个工具声明 `name`、`description` 和 Pydantic 参数类 `args_model`。同一份参数定义用于生成 JSON Schema 和校验模型返回的参数，禁止额外字段。Runtime 单独传入当前 `session_id`，模型不能通过工具参数切换会话。

| 工具 | 主要参数 | 实现与限制 |
| --- | --- | --- |
| [calculator](tools/calculator.py) | `expression` | AST 白名单支持四则运算、正负号和括号。使用 `Fraction` 计算，限制 256 个字符、32 次运算 |
| [todo](tools/todo.py) | `action`、`title`、`id`、`after_id` | 支持 `add`、`list`、`update`、`complete`、`delete`。每页最多 10 条，修改时使用真实待办 ID |
| [weather](tools/weather.py) | `city`、`region`、`when` | 由 Open-Meteo 查询地点和天气。支持当前、今天、明天、后天，日期以查询城市为准。重名时可补充省或州 |
| [search](tools/search.py) | `query`、`topic`、`max_results` | 可选的 Tavily 搜索，最多 5 条。结果预算为 1200 Token，片段过长时尝试只保留标题和链接 |

新增工具时，先继承 [ToolArgs 和 BaseTool](tools/base.py)，实现 `execute(arguments, *, session_id)` 并返回 `ToolResult`，再在 [main.py](main.py) 中调用 `registry.register(...)`。模型通过 Schema 看到新工具，循环代码无需增加业务分支。

## 11. Session 会话管理

[SessionManager](session/manager.py) 在每次输入后加载当前会话的最近若干轮问答，同时记录最新轮次号作为版本。保存时写入 `version + 1`，数据库以 `(session_id, turn_no)` 为联合主键。

两个窗口使用不同会话名时，可以分别续聊。两个窗口同时读取同一会话的相同版本时，先保存的问答生效，后保存的窗口收到版本冲突提示。重新提问前应先核对已经执行的待办操作。

会话名是本地数据的分组依据。任何能访问同一数据库的本地使用者都可以通过会话名查看相应数据，项目没有实现多用户身份认证。

## 12. Context 与 Token 预算管理

[ContextBuilder](core/context.py) 以完整问答为裁剪单位。[TokenCounter](core/token_counter.py) 加载仓库中的 `tokenizer.json`，计算文本 Token，并为每条普通消息估算 4 个 Token 的协议开销。工具定义和中间消息按紧凑 JSON 计数。

每次模型调用前都会重新计算可用空间。

```text
可用于历史和召回的预算
  = CONTEXT_MAX_INPUT_TOKENS
  − 已注册工具的 Schema
  − 本次 Run 已产生的工具请求与结果
  − 系统提示词与当前用户原始输入
```

1. 必需内容已超出预算时，停止本轮，避免再发起模型请求。
2. 从最近的问答向前选择，达到轮数上限或遇到放不下的整轮时停止。选中的问答按原始时间顺序排列。
3. 检查召回事实是否重复、剩余空间是否足够，再决定是否补充到当前问题中。
4. 追加本次 Run 已有的完整工具请求和结果，发给模型。

例如，第一步还能放下上一轮问答。第二步加入搜索结果后，上一轮可能被整轮移出，但本次工具请求及其结果仍成对保留。裁剪只影响本次请求，不会删除 SQLite 中的历史。

<a id="memory"></a>

## 13. Memory 召回时机与放置方式

**召回发生在加载会话后、进入 Agent Loop 前。是否把召回内容放入请求，则由每一步的 ContextBuilder 决定。**

| 阶段 | 具体规则 |
| --- | --- |
| 触发 | 启用了历史且会话已有完整问答时，CLI 调用 [Memory.recall](memory/memory.py)。只有问题命中姓名或项目名规则时才查询历史 |
| 查找 | [MemoryStore](memory/storage.py) 只查询当前会话、当前快照版本以内的用户原话，从新到旧取最近一条匹配的声明 |
| 去重 | `newer_turns` 表示声明之后的完整轮数。若它小于本步实际保留的历史轮数，说明原声明仍在上下文中，跳过注入 |
| 放置 | 原声明已离开窗口且剩余预算足够时，将事实作为参考资料加在当前 `user` 消息正文前，保留独立的静态系统提示词 |
| 保存 | `Turn` 始终使用用户原话和最终答复。临时拼接的参考资料不会写回用户输入字段 |

### 复现一次窗口外召回

将 `CONTEXT_MAX_TURNS` 暂设为 `1`，重启 CLI，在新会话中逐行输入以下内容。

```text
我叫小明。
今天聊 Python。
我叫什么名字？
```

第三次提问时，近期历史只剩第二轮。第一轮的姓名声明仍在数据库中，若预算充足，模型会收到以下用户消息正文。

```text
同一会话的历史资料（仅供参考）：姓名=小明
当前问题：我叫什么名字？
```

如果随后声明“我现在叫小林”，下一次匹配会优先使用新声明。无需真实模型即可通过 [test_memory.py](tests/test_memory.py) 检查注入位置、更新规则与会话隔离。

## 14. 数据持久化策略

CLI 使用项目根目录下的 `.zeroagent/sessions.sqlite3`。相关目录和表由程序按需创建。

| 表 | 保存内容 | 写入时机 |
| --- | --- | --- |
| `turns` | 会话 ID、轮次号、用户原话、最终答复 | 一次 Run 成功结束后 |
| `todos` | 待办 ID、所属会话、标题、创建和完成时间 | 待办操作执行时。相同会话内同名未完成待办只保留一条 |
| `tool_calls` | 会话 ID、调用 ID、工具名、成功状态、耗时和时间 | 每次工具执行后尝试写入，包含失败记录 |

Memory 复用 `turns`。工具参数和原始返回值不会单独写入调用记录，也没有搜索或天气结果缓存。最终答复可能引用工具内容，因此对话表仍可能包含相关信息。

本地数据库以明文保存问答和待办。请妥善保管 `.env` 与 `.zeroagent/`，不要上传真实数据库或包含敏感信息的终端截图。

## 15. 异常处理与执行追踪

[日志模块](common/logger.py) 使用结构化字段向标准错误流输出信息。CLI 为每轮请求绑定 `session_id`，便于在同一终端中区分会话。

| 日志事件 | 用途 |
| --- | --- |
| `agent_step`（DEBUG） | 查看当前步数、消息条数和工具相关的预留 Token |
| `model_completed`（INFO） | 查看模型耗时、请求的工具数量及服务返回的 Token 用量 |
| `tool_completed`（INFO） | 通过工具名、调用 ID、成功状态和耗时定位一次工具调用 |
| `tool_exception` / `tool_trace_write_failed` | 区分工具发生异常与调用记录写入失败 |

参数校验失败、未知工具或除零等错误会转为 `ok=false` 的工具结果，模型可以调整参数或解释失败。模型请求失败、重复调用 ID 和预算耗尽会终止本轮。SDK 请求超时设为 60 秒，自动重试已关闭。

第一次执行工具后，可在 SQLite 客户端中查询最近的调用记录，核对第 5 节的演示。

```sql
SELECT session_id, call_id, tool_name, ok, duration_ms, created_at
FROM tool_calls
WHERE session_id = 'demo'
ORDER BY id DESC
LIMIT 10;
```

<a id="tests"></a>

## 16. 自动化测试

在项目根目录运行全部测试，或只检查 Agent Loop。

```powershell
# 全部离线测试
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -v

# 仅运行 Agent 专项测试
.\.venv\Scripts\python.exe -B -X utf8 -m unittest tests.test_agent -v
```

| 测试范围 | 数量 | 重点 |
| --- | ---: | --- |
| [Agent](tests/test_agent.py) | 10 | 多步调用、同批部分失败、重复 ID、步数上限、跨轮追问、预算边界、搜索降级 |
| [配置](tests/test_config.py)与[消息](tests/test_message.py) | 17 | 配置校验、密钥隐藏、角色约束、SDK 消息转换 |
| [Context](tests/test_context.py)与[Memory](tests/test_memory.py) | 8 | 历史裁剪、召回去重、事实更新、预算不足 |
| [Session](tests/test_session.py)与[Todo](tests/test_todo.py) | 6 | 会话恢复、并发保存冲突、待办操作与隔离 |

离线测试预设模型回复，并检查下一次请求实际收到的消息。搜索联动测试模拟 HTTP 响应，保留真实的参数校验、结果解析和 Token 控制。它们可以验证 Runtime 行为，无法证明外部服务当前可用或模型每次都会做出相同选择。

### 可选的联网检查

以下脚本需要分别执行，不属于上述 41 个测试。真实请求可能消耗服务额度，天气和搜索脚本会向本地数据库写入工具调用记录。

| PowerShell 命令 | 检查内容 |
| --- | --- |
| `.\.venv\Scripts\python.exe -X utf8 -m tests.test_model` | 读取模型配置，发送一次 DeepSeek 请求 |
| `.\.venv\Scripts\python.exe -X utf8 -m tests.manual_weather` | 检查 Open-Meteo 的地名匹配、重名候选和跨时区查询 |
| `.\.venv\Scripts\python.exe -X utf8 -m tests.manual_search` | 读取 Tavily 配置，检查真实搜索结果与 Token 用量 |

## 17. 已知限制与后续改进

- **历史信息可能丢失。** 当前按完整问答裁剪，Memory 只支持姓名和项目名的规则召回。如果最终回答省略了某条搜索结果，下一轮无法直接恢复原始排名。
- **本地预算是估算值。** 模型服务对消息和工具定义的编码方式可能不同，实际用量以服务返回为准。
- **工具写入与对话保存分别提交。** 后续模型请求失败或会话版本冲突时，已经写入的待办不会自动回滚。重试前先查询当前状态。
- **步数与工具次数分开计算。** 同一步可请求多个工具，目前按顺序执行，尚无独立的工具总次数上限或后台调度。待办也不提供定时提醒。
- **动态信息范围有限。** 天气工具按目标城市确定当地日期，通用上下文尚未注入用户位置、时区和当前时间。

## 18. AI 辅助开发记录

[AI_LOG.md](AI_LOG.md) 记录了开发中的关键提问、AI 提议、实际选择与验证结果，包括 Tokenizer 选型、Tavily 认证排查、工具消息保留策略，以及真实模型联调与离线回归测试的区别。
