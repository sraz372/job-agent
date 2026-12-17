# -*- coding: utf-8 -*-
"""LangGraph 多智能体版岗位助手（Supervisor 模式）。

和 react_agent.py 的区别
------------------------
react_agent.py 是一个 Agent 自己边想边调工具：模型在一轮里决定「调哪个工具」，
工具结果回到同一个对话，再由同一个模型决定下一步。链路短，但一个模型要同时负责
理解问题、选工具、写答案，提示词越长越容易跑偏。

这个版本把职责拆开，用 LangGraph 的 StateGraph 编成一张图：

        ┌──────────────┐
        │  supervisor  │◀──────────┐
        └──────┬───────┘           │
       route   │                   │
   ┌───────────┼───────────┐       │
   ▼           ▼           ▼       │
 job_search  salary      jd ───────┘
 (岗位列表)  (薪资筛选)  (知识库原文)
   └───────────┴───────────┘
               │ FINISH
               ▼
         synthesize（写最终答案）

- supervisor：只看「问题 + 已有证据摘要」，决定还差哪个 Agent，或直接收尾。
  只输出一个路由决策，判断逻辑单一，不容易被长上下文带偏。
- 三个 worker：各自只拿一个工具（岗位列表 / 薪资筛选 / 知识库检索），提示词短、
  边界清楚，出错时也知道是哪一段出的。
- 共享 State：每个 worker 的结论写进 evidence（带 agent 名），后面的 worker 和
  最后的 synthesize 都能看到，避免重复劳动。
- synthesize：不再碰工具，只根据 evidence 写答案，杜绝「没有依据硬编」。

运行：
    python langgraph_agent.py                # 交互式，可连续追问
    python langgraph_agent.py --once "自贡有哪些AI岗位"
    python langgraph_agent.py --graph        # 打印 Mermaid 图（贴进 README）
    set LG_FAKE=1 && python langgraph_agent.py --once "测试"   # 不调模型，跑通结构
"""
import json
import operator
import os
import re
import sys
import warnings
from typing import Annotated, TypedDict

warnings.filterwarnings("ignore", message=".*allowed_objects.*")   # langgraph 0.2 的弃用提醒，和本文件无关

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from react_agent import (  # noqa: F401  复用同一套工具与数据层，避免两份实现漂移
    BASE_URL,
    JOB_DIR,
    _friendly_api_error,
    city_index,
    filter_jobs_by_salary,
    get_job_list,
    load_jobs,
    search_job_knowledge,
    tool_map,
)
from react_agent import tools as all_tools

MODEL = os.getenv("MODEL_NAME", "zhipu")
MAX_ROUTES = int(os.getenv("LG_MAX_ROUTES", "4"))     # supervisor 最多转几次，防止绕圈
WORKER_STEPS = int(os.getenv("LG_WORKER_STEPS", "2"))
FAKE = os.getenv("LG_FAKE", "") == "1"               # 干跑：不调模型，只验证图能跑通

_client = None


def _client_get() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY") or "local-gateway",
            base_url=os.getenv("OPENAI_BASE_URL", BASE_URL),
            timeout=60.0,
            max_retries=2,
        )
    return _client


# ============================================================
# 共享状态
# ============================================================

class State(TypedDict, total=False):
    question: str           # 用户这一轮的问题（不含历史，历史单独给）
    history: list           # 最近几轮 Q/A，多条消息形式
    route: str              # supervisor 的决策：job_search / salary / jd / FINISH
    routes: list            # 已经走过的路由，用来防绕圈、也用来给 final 交代过程
    evidence: Annotated[list, operator.add]   # 各 worker 的结论，只增不改
    answer: str             # 最终答案


def _evidence_block(state: State) -> str:
    """把已有证据压成一段文本，给 supervisor 和 synthesize 用。"""
    if not state.get("evidence"):
        return "（暂无）"
    parts = []
    for item in state["evidence"]:
        parts.append(f"[{item['agent']}] {item['summary']}")
    return "\n".join(parts)


def _history_block(state: State) -> str:
    """最近几轮对话，让「那重庆呢」这种追问也能接上。"""
    hist = state.get("history") or []
    if not hist:
        return "（无，第一轮）"
    lines = []
    for m in hist[-6:]:
        who = "用户" if m.get("role") == "user" else "助手"
        text = str(m.get("content", ""))[:300]
        lines.append(f"{who}：{text}")
    return "\n".join(lines)


# ============================================================
# 模型调用（真实 / 干跑）
# ============================================================

def _fake_call(kind: str, state: State) -> str:
    """干跑模式下的固定回复：只为了让图能跑完，不代表真实效果。"""
    if kind == "supervisor":
        done = set(state.get("routes") or [])
        for cand in ("job_search", "salary", "jd"):
            if cand not in done:
                return json.dumps({"route": cand, "reason": "干跑：按顺序覆盖各分支"})
        return json.dumps({"route": "FINISH", "reason": "干跑：三个分支都走过了"})
    if kind == "job_search":
        return get_job_list(city="成都")
    if kind == "salary":
        return filter_jobs_by_salary(city="成都", min_salary=5)
    return search_job_knowledge(query="成都 AI 应用开发 任职要求")


def _chat(messages: list, tools=None, tool_choice=None):
    """统一出口：真实模式走 OpenAI 兼容网关，异常转中文提示后抛出。"""
    try:
        return _client_get().chat.completions.create(
            model=os.getenv("MODEL_NAME", MODEL),
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
        )
    except Exception as e:                     # noqa: BLE001 - 统一转中文提示
        raise RuntimeError(_friendly_api_error(e)) from e


# ============================================================
# 节点 1：supervisor（只做路由）
# ============================================================

SUPERVISOR_PROMPT = """你是多智能体系统的调度器（supervisor）。你手下有三个专家：

- job_search：查岗位列表（公司、岗位、薪资、学历、区域）——「有哪些岗位」类问题
- salary：按薪资上限筛选岗位——「5K 以上有哪些」类问题
- jd：检索岗位详情原文（任职要求、岗位职责、技能要求、公司情况）——细节类问题

你的任务：先把用户问题拆成子问题，再看哪些子问题还没有专家覆盖，只输出一个 JSON：
{"route": "job_search|salary|jd|FINISH", "reason": "一句话理由"}

规则：
1. 先列子问题再决策，别只看第一句。用户常一句话问三件事（有哪些岗位 / 几K以上 / 要求是什么），
   那就要把三个专家都跑一遍
2. 提到「哪些岗位、有哪些」→ 需要 job_search；提到具体薪资门槛（如 5K 以上）→ 需要 salary；
   提到任职要求 / 岗位职责 / 技能要求 / 公司情况 → 需要 jd
3. 判断「是否需要」而不是「是否已做」：某个专家还没走过、而问题里确实有对应的子问题，
   就必须选它，即使已有证据看起来能凑合回答
4. 同一个专家不要连续调两次（除非证据里明确说失败了要重试）
5. 所有子问题都有专家覆盖了，或已经走过 4 次以上 → FINISH
6. 用 route 工具交决策（route 只能填 job_search / salary / jd / FINISH 单个值，不要写组合串）；
   不能调用工具时才直接输出 {"route": "...", "reason": "..."}，不要 markdown 代码块"""


ROUTE_TOOL = {
    "type": "function",
    "function": {
        "name": "route",
        "description": "决定下一个要执行的专家，或结束调度",
        "parameters": {
            "type": "object",
            "properties": {
                "route": {"type": "string", "enum": ["job_search", "salary", "jd", "FINISH"],
                          "description": "下一个专家；都覆盖完了就填 FINISH"},
                "reason": {"type": "string", "description": "一句话理由"},
            },
            "required": ["route"],
        },
    },
}


def _parse_route(raw: str) -> str:
    """从模型文本里抠 route。兼容它把枚举原样抄回来（'job_search|salary|jd'）的情况。"""
    m = re.search(r"\{.*\}", raw or "", re.S)
    value = ""
    if m:
        try:
            value = str(json.loads(m.group(0)).get("route", ""))
        except json.JSONDecodeError:
            value = ""
    if not value:
        value = raw or ""
    value = value.strip().strip("\"'")
    for cand in re.split(r"[|/,，、\s]+", value):
        cand = cand.strip()
        if cand in ("job_search", "salary", "jd", "FINISH"):
            return cand
    return "FINISH"


def supervisor(state: State) -> dict:
    done = list(state.get("routes") or [])
    if FAKE:
        route = _parse_route(_fake_call("supervisor", state))
    else:
        messages = [
            {"role": "system", "content": SUPERVISOR_PROMPT},
            {"role": "user", "content":
                f"最近对话：\n{_history_block(state)}\n\n"
                f"本轮用户问题：{state['question']}\n\n"
                f"已走过：{done}\n\n"
                f"已有证据：\n{_evidence_block(state)}"},
        ]
        # 用强制 function call 拿枚举值，比让模型自己写 JSON 稳（小模型会照抄枚举串）
        resp = _chat(messages, tools=[ROUTE_TOOL],
                     tool_choice={"type": "function", "function": {"name": "route"}})
        msg = resp.choices[0].message
        if msg.tool_calls:
            try:
                route = _parse_route(json.dumps(json.loads(msg.tool_calls[0].function.arguments)))
            except (json.JSONDecodeError, TypeError):
                route = "FINISH"
        else:
            route = _parse_route(msg.content or "")

    routes = list(done)
    if route != "FINISH" and route in routes:
        # 同一个专家重复调度没意义（模型偶尔会转圈），换成还没走过的那个
        route = next((r for r in ("job_search", "salary", "jd") if r not in routes), "FINISH")
    if route != "FINISH" and len(routes) >= MAX_ROUTES:
        route = "FINISH"
    if route != "FINISH":
        routes.append(route)

    print(f"  〔supervisor〕→ {route}")
    return {"route": route, "routes": routes}


# ============================================================
# 节点 2~4：三个 worker，各自只有一个工具
# ============================================================

_WORKERS = {
    "job_search": {
        "name": "job_search",
        "prompt": "你负责查岗位列表。调用 get_job_list 拿数据，然后逐个列出公司 + 岗位 + 薪资，"
                  "不要编造、不要输出工具定义。数据里没有的城市就直说没收录。",
        "tools": ["get_job_list"],
    },
    "salary": {
        "name": "salary",
        "prompt": "你负责按薪资筛选。调用 filter_jobs_by_salary（直接传 city/min_salary），"
                  "然后列出符合的岗位和薪资区间。判定口径是薪资上限 ≥ 门槛。",
        "tools": ["filter_jobs_by_salary"],
    },
    "jd": {
        "name": "jd",
        "prompt": "你负责检索岗位详情。调用 search_job_knowledge 拿原文，然后按「任职要求 / 岗位职责」"
                  "归类回答，并标出来源文件。检索服务连不上就如实说服务没启动，不要说资料不存在。",
        "tools": ["search_job_knowledge"],
    },
}

from react_agent import tool_map  # noqa: E402  工具函数表，worker 按白名单取用

_TOOL_SPECS = {t["function"]["name"]: t for t in all_tools}


def _worker_node(agent: str):
    cfg = _WORKERS[agent]
    specs = [_TOOL_SPECS[n] for n in cfg["tools"]]

    def node(state: State) -> dict:
        messages = [
            {"role": "system", "content": cfg["prompt"]},
            {"role": "user", "content":
                f"最近对话：\n{_history_block(state)}\n\n"
                f"本轮用户问题：{state['question']}\n\n"
                f"前面其他专家的结论（避免重复）：\n{_evidence_block(state)}"},
        ]
        last = ""
        seen = set()                              # 拦掉「同工具同参数」重复调用，省 token
        if FAKE:
            last = _fake_call(agent, state)
        else:
            for step in range(WORKER_STEPS):
                # 第一步强制调它自己那个工具：保证结论有数据支撑，不让模型凭印象答
                choice = ({"type": "function", "function": {"name": cfg["tools"][0]}}
                          if step == 0 else "auto")
                resp = _chat(messages, tools=specs, tool_choice=choice)
                msg = resp.choices[0].message
                calls = msg.tool_calls or []
                messages.append(msg)
                if not calls:                      # 模型自己认为可以收尾了
                    last = msg.content or ""
                    break
                for call in calls:
                    fn = call.function.name
                    sig = f"{fn}:{call.function.arguments}"
                    if fn not in cfg["tools"]:
                        result = f"非法工具：{fn}（你只能用 {cfg['tools']}）"
                    elif sig in seen:
                        result = "这个工具已经用相同参数调过了，结果在上一条，直接写结论。"
                    else:
                        seen.add(sig)
                        try:
                            args = json.loads(call.function.arguments or "{}")
                            result = tool_map[fn](**args)
                        except Exception as e:     # noqa: BLE001
                            result = f"工具执行出错：{type(e).__name__}: {e}"
                    print(f"  〔{agent}〕调用 {fn}")
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "name": fn, "content": str(result)})
            if not last:                           # 步数用完还在调工具，逼它写结论
                messages.append({"role": "user",
                                 "content": "工具结果都在上面了，现在直接写结论，不要再调工具。"})
                try:
                    resp = _chat(messages)
                    last = (resp.choices[0].message.content or "").strip()
                except RuntimeError:
                    last = ""
        summary = (last or "").strip() or "（该专家没有产出，可能服务未启动）"
        return {"evidence": [{"agent": agent, "summary": summary}]}

    return node


# ============================================================
# 节点 5：synthesize（只写答案，不碰工具）
# ============================================================

SYNTH_PROMPT = """你是最终答案撰写者。你手上只有下面这些「专家结论」，不许调用工具、不许编造。

要求：
1. 直接回答用户问题，先给结论，再给清单/细节
2. 岗位清单要逐条列出公司 + 岗位 + 薪资，不能只写「有多家」
3. 提到来源就写文件名；结论里没有的信息一律不提
4. 如果某个专家报告服务未启动/失败，如实说明这部分没查到，不要当成「没有」
5. 中文，简洁，不要输出「思考/行动/观察」这类过程文字"""


def synthesize(state: State) -> dict:
    if FAKE:
        answer = "（干跑）三个分支都跑通了，evidence 条数：%d" % len(state.get("evidence") or [])
    else:
        messages = [
            {"role": "system", "content": SYNTH_PROMPT},
            {"role": "user", "content":
                f"最近对话：\n{_history_block(state)}\n\n"
                f"本轮用户问题：{state['question']}\n\n"
                f"专家结论：\n{_evidence_block(state)}"},
        ]
        resp = _chat(messages)
        answer = (resp.choices[0].message.content or "").strip()
    return {"answer": answer}


# ============================================================
# 组图
# ============================================================

def build_graph():
    g = StateGraph(State)
    g.add_node("supervisor", supervisor)
    for name in _WORKERS:
        g.add_node(name, _worker_node(name))
    g.add_node("synthesize", synthesize)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor",
        lambda s: s["route"],
        {"job_search": "job_search", "salary": "salary", "jd": "jd", "FINISH": "synthesize"},
    )
    for name in _WORKERS:
        g.add_edge(name, "supervisor")       # 干完活回去让 supervisor 重新判断
    g.add_edge("synthesize", END)
    return g.compile()


GRAPH = build_graph()


# ============================================================
# 对外入口
# ============================================================

def ask(question: str, history: list | None = None, verbose: bool = True) -> tuple[str, list]:
    """跑一次多智能体问答，返回 (答案, 新历史)。"""
    history = list(history or [])
    init: State = {"question": question, "history": history, "routes": [], "evidence": []}
    if verbose:
        print("  〔流程〕supervisor 开始调度")
    out = GRAPH.invoke(init, config={"recursion_limit": 25})
    answer = out.get("answer") or "（没有产出答案）"
    history += [{"role": "user", "content": question},
                {"role": "assistant", "content": answer}]
    keep = int(os.getenv("AGENT_HISTORY_TURNS", "6"))
    return answer, history[-keep * 2:]


def interactive():
    jobs = load_jobs()
    print(f"岗位数据集：{JOB_DIR}（{len(jobs)} 条，城市分布 {city_index()}）")
    if FAKE:
        print("⚠ 当前是 LG_FAKE=1 干跑模式，不会真的调模型")
    print("\n命令：/exit 退出　/reset 清空上下文　/graph 打印 Mermaid 图")
    print("=" * 62)
    history = []
    while True:
        try:
            q = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not q:
            continue
        if q in ("/exit", "/quit", "exit", "quit"):
            print("已退出。")
            break
        if q == "/reset":
            history = []
            print("上下文已清空。")
            continue
        if q == "/graph":
            print(GRAPH.get_graph().draw_mermaid())
            continue
        try:
            answer, history = ask(q, history)
        except Exception as e:                  # noqa: BLE001
            print(f"\n[出错] {type(e).__name__}: {e}")
            continue
        print(f"\nAgent：{answer}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = sys.argv[1:]
    if "--graph" in args:
        print(GRAPH.get_graph().draw_mermaid())
    elif "--once" in args:
        i = args.index("--once")
        question = args[i + 1] if len(args) > i + 1 else "自贡有哪些AI岗位"
        answer, _ = ask(question)
        print(f"\nAgent：{answer}")
    else:
        interactive()
