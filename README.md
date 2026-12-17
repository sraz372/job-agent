# 求职岗位智能助手（ReAct Agent + LangGraph 多智能体）

同一套岗位数据与工具，两种编排方式：

| 版本 | 文件 | 编排方式 | 适合看什么 |
|---|---|---|---|
| ReAct 单智能体 | `react_agent.py` | 一个模型边想边调工具，循环到出答案 | Function Calling 基础链路 |
| LangGraph 多智能体 | `langgraph_agent.py` | Supervisor 调度 3 个专职 Agent，共享 State | 多 Agent 协作、状态机、路由 |

基于 **Function Calling** 实现的 ReAct 智能体：模型自主决定「什么时候调工具、调哪个工具」，多步完成岗位查询、薪资筛选、岗位详情检索，全程数据来自本地真实采集结果，不编造。

## 核心特性

- **ReAct 循环**：思考 → 行动 → 观察，支持多步任务自主编排，最大步数保护防死循环
- **3 个可调度工具**：岗位列表查询 / 薪资筛选 / 知识库检索
- **真实数据**：解析本地 BOSS 采集的 121 条岗位记录（成都 56 / 重庆 47 / 自贡 13 / 泸州 5）
- **RAG 接入**：检索岗位原文，回答带来源文件与相似度，可溯源
- **走多模型网关**：请求经本地 gateway 转发，自带重试、降级、熔断
- **防御性设计**：参数校验、异常捕获、重复调用拦截、幻觉抑制提示词

## 架构

```
                    ┌──────────────────────┐
   用户提问 ────────▶│  ReAct Agent          │
                    │  (react_agent.py)     │
                    └──────┬───────────────┘
                           │ OpenAI 兼容协议
                           ▼
                    ┌──────────────────────┐
                    │  多模型网关 :8100      │  重试 / 降级 / 熔断 / 计费
                    │  (llm-gateway)        │  provider: zhipu / deepseek
                    └──────┬───────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
       ┌─────────────┐          ┌──────────────┐
       │ 智谱 GLM     │          │ DeepSeek     │
       └─────────────┘          └──────────────┘

   Agent 调用的工具：
   ├── get_job_list           → 本地 markdown 岗位数据集（121 条）
   ├── filter_jobs_by_salary  → 结构化过滤（按薪资上限判定）
   └── search_job_knowledge   → 本地 RAG 服务 :8000/retrieve（向量检索）
```

## 工具说明

| 工具 | 作用 | 数据来源 |
|---|---|---|
| `get_job_list(city, category?, limit?)` | 按城市查岗位列表，返回公司/岗位/薪资/学历/区域；超出 limit 标 `truncated=true` | 本地 `data/docs/jobs/*.md` 表格 |
| `filter_jobs_by_salary(city, min_salary, category?)` | 服务端按薪资上限筛选，单位 K/月（仍兼容传 `job_list` 数组） | 本地岗位数据集 |
| `search_job_knowledge(query, top_k)` | 检索岗位原文，带来源与相似度 | RAG 服务 `POST /retrieve` |

示例问答：

```
用户：帮我找自贡 5K 以上的 AI 岗，并说明数据标注岗的任职要求

第1轮 【行动】get_job_list(city="自贡")
      【观察】13 条岗位
第2轮 【行动】filter_jobs_by_salary(city="自贡", min_salary=5)
      【观察】7 条符合
第3轮 【行动】search_job_knowledge("自贡数据标注岗的任职要求")
      【观察】命中《数据标注_自贡.md》相似度 0.805
第4轮 【思考】输出最终答案
```

## 快速开始

### 1. 准备模型端点（必需）

Agent 本身不存任何密钥，只通过环境变量读一个 **OpenAI 兼容端点**：

```powershell
# 方式 A：本地多模型网关（作者实际使用，端口 8100，带重试/降级/熔断）
$env:OPENAI_BASE_URL = "http://127.0.0.1:8100/v1"
$env:MODEL_NAME = "zhipu"

# 方式 B：直连任意 OpenAI 兼容服务（如智谱、DeepSeek、vLLM）
$env:OPENAI_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
$env:OPENAI_API_KEY = "你的 key"
$env:MODEL_NAME = "glm-4-flash"
```

> `MODEL_NAME` 走本地网关时填的是**供应商名**（`zhipu` / `deepseek`），直连时才是模型名。

### 2. RAG 检索服务（可选）

`search_job_knowledge` 需要 `POST /retrieve` 接口。没起这个服务时，该工具会返回一条错误提示，Agent 会自动退化为只用岗位列表作答——基础问答不受影响。

```powershell
$env:RAG_RETRIEVE_URL = "http://127.0.0.1:8000/retrieve"
```

### 3. 安装依赖

```powershell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> 注意：`openai` 与 `jiter` 版本必须锁死。本机开启了 Windows 智能应用控制，`jiter 0.19` 的二进制会被拦截，表现为 `DLL load failed`。

### 4. 运行

```powershell
cd D:\ZHAOGONGZUO\job-agent
python react_agent.py
```

启动后进入交互模式，直接在控制台连续提问，支持多轮追问：

```
岗位数据集：D:\ZHAOGONGZUO\job-agent\data\docs\jobs
共解析 121 条岗位，城市分布：{'成都': 56, '重庆': 47, '自贡': 13, '泸州': 5}

命令：/exit 退出　/reset 清空对话上下文　/quiet 开关过程日志
============================================================

你：自贡有哪些AI岗位？
===== 第 1 轮 =====
【行动】get_job_list({"city": "自贡"})
【观察】{"city": "自贡", "total": 13, ...}
===== 第 2 轮 =====
【思考】无需再调用工具，输出最终答案

Agent：自贡有以下 AI 岗位：昆仑度智能科技的数据标注/AI训练师（4-7K）……

你：那 5K 以上的呢？
===== 第 1 轮 =====
【行动】filter_jobs_by_salary({"city": "自贡", "min_salary": 5})
【观察】{"min_salary": 5, "count": 12, ...}

Agent：自贡 5K 以上的岗位有……
```

内置命令：

| 命令 | 作用 |
|---|---|
| `/exit` 或 `/quit` | 退出 |
| `/reset` | 清空对话上下文，开始新话题 |
| `/quiet` | 开关「行动/观察」过程日志，演示时更干净 |

上下文默认保留最近 6 轮，超出自动裁剪，避免 token 无限增长。

### 5. 全部环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `OPENAI_BASE_URL` | `http://127.0.0.1:8100/v1` | OpenAI 兼容端点 |
| `OPENAI_API_KEY` | 空 | 走本地网关可留空；直连第三方服务时必填 |
| `MODEL_NAME` | `zhipu` | 走网关填**供应商名**；直连时填模型名 |
| `JOB_DIR` | `data/docs/jobs` | 岗位数据集目录（默认读本仓库自带数据） |
| `RAG_RETRIEVE_URL` | `http://127.0.0.1:8000/retrieve` | 检索接口 |
| `AGENT_MAX_STEPS` | `6` | ReAct 最大轮次 |

## 运行演示

<img src="assets/job-agent-demo.png" alt="job-agent 真实运行：三轮追问" width="820">

> 真实运行：自贡岗位查询 → 5K 以上筛选 → 换城市追问任职要求（自动切工具），全过程可复现
>
> 演示时使用完整本地环境（网关 + RAG 服务 + 数据集），仓库内的精简版可直接跑

## 多智能体版（LangGraph + Supervisor）

`react_agent.py` 是一个模型既要理解问题、又要选工具、还要写答案，提示词一长就容易跑偏。`langgraph_agent.py` 用 LangGraph 的 `StateGraph` 把职责拆开：

```mermaid
graph TD
    START([start]) --> supervisor
    supervisor -.->|job_search| job_search
    supervisor -.->|salary| salary
    supervisor -.->|jd| jd
    supervisor -.->|FINISH| synthesize
    job_search --> supervisor
    salary --> supervisor
    jd --> supervisor
    synthesize --> END([end])
```

| 节点 | 职责 | 可用工具 |
|---|---|---|
| `supervisor` | 把问题拆成子问题，判断还差哪个专家，只输出一个路由决策 | 无（强制 function call 拿枚举） |
| `job_search` | 「有哪些岗位」——列公司/岗位/薪资 | `get_job_list` |
| `salary` | 「几 K 以上」——按薪资上限筛 | `filter_jobs_by_salary` |
| `jd` | 任职要求 / 岗位职责 / 公司情况 | `search_job_knowledge` |
| `synthesize` | 只根据 evidence 写最终答案，不碰工具 | 无 |

共享 `State` 里有 `routes`（走过哪些专家，用来防转圈）和 `evidence`（各专家的结论，用 `Annotated[list, operator.add]` 只增不改），后面的专家和最终答案都能看到前面查了什么，不重复劳动。

```powershell
python langgraph_agent.py                       # 交互式，可连续追问
python langgraph_agent.py --once "自贡有哪些AI岗位？5K以上的呢？任职要求是什么"
python langgraph_agent.py --graph               # 打印 Mermaid 图
$env:LG_FAKE="1"; python langgraph_agent.py --once "测试"   # 不调模型，只验证图能跑通
```

真实运行记录（`MODEL_NAME=zhipu`，网关 + RAG 都在跑）：

```
〔supervisor〕→ salary
〔salary〕调用 filter_jobs_by_salary
〔supervisor〕→ jd
〔jd〕调用 search_job_knowledge
〔supervisor〕→ job_search
〔job_search〕调用 get_job_list
〔supervisor〕→ FINISH

Agent：成都5K以上的AI应用开发岗位有多个，大部分要求本科及以上学历，
但也有部分岗位接受大专或更低学历。……
```

多轮追问也接得上（第 2 问依靠 history 把城市换掉、方向沿用）：

```
你：成都AI应用开发岗有几家？
Agent：成都共 56 条岗位，其中 AI 应用开发方向……（列出清单）

你：那重庆呢？
Agent：重庆AI应用开发岗位有 47 家以上公司提供……（列出清单）
```

### 这个版本踩的 4 个坑

1. **langgraph 1.x 装不上**：1.x 依赖 `meteorjson`（orjson 的分支），本机 Windows 应用控制策略直接拦 DLL（`ImportError: DLL load failed while importing meteorjson`）。降到 `langgraph==0.2.60` 正常，功能够用（StateGraph / 条件边 / 状态归约都在）。
2. **小模型会把枚举原样抄回来**：让 `glm-4-flash` 自己写 `{"route": "..."}`，它返回 `"route": "job_search|salary|jd|FINISH"` —— 把 schema 说明当成了取值。改成**强制 function call** 拿 `enum` 参数，再按 `|` 兜底拆一次，路由就稳定了。
3. **supervisor 会转圈**：明明已经跑过 `jd`，下一个还是 `jd`。除了在提示词里写「不要重复」，代码里加硬约束：命中已走过的路由就换成还没走过的那个，次数到 `LG_MAX_ROUTES` 直接 FINISH。
4. **不给强制工具，worker 会凭印象答**：`salary` 那个 worker 第一次跑时根本没调 `filter_jobs_by_salary`，直接根据上下文编了个结论。现在每个 worker 第一步 `tool_choice` 强制指定自己那个工具，保证结论有数据出处。

## 关键技术点

**1. 网关的 model 字段是供应商名**

`llm-gateway` 的 `router._order()` 用 `body.model` 匹配 provider 名：
- 传 `zhipu` → 路由到智谱，实际模型由 `providers.json` 决定（`glm-4-flash`）
- 传 `glm-4-flash` → 不命中任何 provider，回落到默认链第一家，**看起来正常但走的不是你想的那家**

**2. 工具描述决定调用准确率**

早期版本里 `get_job_list` 的描述没有声明「不含任职要求」，模型反复调它去编造任职要求。补充边界说明后，模型正确切换到 `search_job_knowledge`。

**3. 重复调用拦截**

模型（尤其轻量模型）会用相同参数反复调同一工具。在 `react_agent` 里用 `seen_calls` 记录 `工具名:参数`，命中则返回提示语，逼模型换路或直接作答。

**4. 薪资筛选口径**

按**薪资上限**判定。求职者说「要 5K 以上」，指的是这岗位最高能给到 5K 以上；按下限判定会把 `4-7K` 这种岗位错误排除。

**5. 多轮上下文的两个坑（已兜底）**

接入多轮对话后暴露了两类问题，都在工具层修掉了，不依赖模型自觉：

- **薪资被复述丢失**：模型在下一轮把上一轮的岗位列表复述回来时，`salary` 经常变成「面议」，导致筛选全灭。现在 `filter_jobs_by_salary` 默认在服务端按 `city` 直接筛（不再要求模型复述数组）；旧用法传 `job_list` 时仍会用 `(公司, 岗位)` 回查补全，并在返回里用 `_note` 标注修复条数。
- **无效 direction 参数**：用户只说「AI 岗位」，模型却会自作主张传 `category="AI"`，按它过滤会把「数据标注」等方向整批漏掉（8 条 vs 13 条）。`get_job_list` 现在只认数据集里真实存在的方向（`known_categories()`），无效值直接忽略并在 `_note` 里说明。

## 目录

```
job-agent\
├── react_agent.py        # ReAct 单智能体（工具定义 + 循环 + 交互式 CLI）
├── langgraph_agent.py    # LangGraph 多智能体（Supervisor + 3 worker + State）
├── collect_playwright.py # Playwright 采集器（离线 fixture / 真实登录态两用）
├── tests\test_langgraph_flow.py  # 干跑模式下的图结构 / 路由 / 去重单测
├── tests\test_collect_playwright.py + fixtures\job_list.html  # 采集解析离线单测
├── data\docs\jobs\       # 岗位数据集，12 个 markdown 表格，121 条记录
├── requirements.txt
├── .env.example          # 环境变量模板（真实 .env 不进仓库）
└── README.md
```

## 采集：Playwright 版（与 DrissionPage 对照）

岗位数据不是手抄的，是采回来的。仓库里给了两套实现，成品格式一致（`公司|岗位|薪资|学历|规模|区域` 的 markdown 表格）：

| | DrissionPage（原有流水线） | Playwright（`collect_playwright.py`） |
|---|---|---|
| 连接方式 | 直连本机 Chrome 的 CDP 端口 | 自带驱动，`channel="chrome"` 复用系统 Chrome |
| 等待机制 | 手动轮询 / `sleep` | `wait_for_selector` 自动等待，选择器出现即返回 |
| 登录态 | 复用 `chrome_user_data` 目录 | 同样支持 persistent context，另可导出 `storage_state` 给 CI |
| 生态 | 国内文档友好，示例少 | 官方 codegen 录制、trace、跨浏览器 |
| 适合 | 长期跑同一个站点、追求启动快 | 换站点频繁、要交接给别人、要留可回放证据 |

```powershell
# 离线解析（不联网、不碰账号，单测就用它）
python collect_playwright.py --fixture tests/fixtures/job_list.html

# 真实采集（复用已登录的 Chrome 用户目录，不新建会话、不换账号）
python collect_playwright.py --query "AI" --city 101270100 --limit 30 `
    --profile "D:\ZHAOGONGZUO\boss-apply-kit\assets\chrome_user_data" `
    --out data/docs/jobs/AI应用开发_成都.md
```

两点刻意设计：

- **风控直接失败而不是硬刷**：命中登录墙/验证码（标题或 URL 里有 `安全验证/verify/captcha/登录`）直接 `SystemExit`，不重试、不绕验证码。采到空数据比采不到更糟。
- **选择器失效要吵**：卡片数 > 0 但字段全空时明确报「选择器可能随改版失效」，而不是安静写出 30 行 `-`。

> 仓库只提供离线 fixture 的验证结果（3 条样例，`tests/test_collect_playwright.py` 3 条断言）。真实站点采集需要你自己的登录态，且受站点风控约束，不在仓库里跑。

## 安全说明

仓库里**不含任何密钥**，也不接受提交密钥：

- 代码只从环境变量读 `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `MODEL_NAME`，不写默认 key
- `.env`、`*.db`、`__pycache__`、`.venv`、`.idea` 已在 `.gitignore` 中排除
- 需要密钥时复制 `.env.example` 为 `.env` 自行填写（`.env` 不会被 git 追踪）
- 岗位数据来自公开招聘页面采集，已确认不含联系电话、邮箱、微信号等个人信息

```powershell
Copy-Item .env.example .env
# 编辑 .env 填入自己的 key
```

## 常见问题

**Q: 报 502 `所有上游都失败 -> 熔断中（跳过）`**
网关对连续失败的供应商熔断 60 秒。等冷却结束，或查看 `http://127.0.0.1:8100/health` 确认剩余时间。单次请求重试 3 次即可能触发熔断（3 次失败 = 阈值）。

**Q: 模型输出「思考/行动/观察」文字而不是真的调工具**
轻量模型（如 `glm-4-flash`）的伪工具调用。已在系统提示词里禁止输出过程文字、禁止复述工具定义。`tool_choice` 用 `auto`（不再强制第 1 轮必须调工具，避免闲聊也被逼着调工具、也避开部分上游不支持 `required` 的问题）。仍不稳定时换 `glm-4-air`。

**Q: 数据更新**
重新跑采集脚本产出 markdown 到 `JOB_DIR` 即可，`load_jobs()` 带 `lru_cache`，重启进程后生效。
