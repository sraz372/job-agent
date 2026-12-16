# -*- coding: utf-8 -*-
"""
ReAct 模式 Agent（求职岗位助手）

链路：
    用户提问 → 本地多模型网关(8100) → 大模型判断要不要调工具
             → 本地执行工具（真实岗位数据 / RAG 知识库）
             → 结果回传模型 → 循环直到输出最终答案

ReAct = Reasoning(思考) + Acting(行动) + Observation(观察)

三个工具：
    1. get_job_list            从本地岗位数据集按城市查岗位列表（结构化，可截断提示）
    2. filter_jobs_by_salary   按薪资上限筛选岗位（服务端筛选，不用模型复述数组）
    3. search_job_knowledge    调本地 RAG 服务检索岗位详情原文（带出处）

依赖服务：
    网关   http://127.0.0.1:8100/v1   （llm-gateway\\run.cmd）
    RAG    http://127.0.0.1:8000      （rag-campus-qa\\run_api.cmd）

运行：python react_agent.py
"""

import os
import re
import json
import requests
from functools import lru_cache
from pathlib import Path
from openai import OpenAI

# ============================================================
# 【配置区】
# ============================================================
# 不写默认 key，避免把 API key 随代码/压缩包泄露；网关没开鉴权时占位即可
API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8100/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "zhipu")          # 网关按「供应商名」路由：zhipu / deepseek
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "6"))
HISTORY_TURNS = int(os.getenv("AGENT_HISTORY_TURNS", "6"))   # 保留最近几轮对话上下文

# 本地岗位数据集目录（BOSS 采集结果，markdown 表格）
_HERE = Path(__file__).resolve().parent


def _resolve_job_dir() -> Path:
    """优先用环境变量，其次本仓库自带 data/，最后兼容本地 rag-campus-qa 项目布局。"""
    env = os.getenv("JOB_DIR", "").strip()
    if env:
        return Path(env)
    for cand in (_HERE / "data" / "docs" / "jobs",
                 _HERE / "rag-campus-qa" / "data" / "docs" / "jobs"):
        if cand.is_dir():
            return cand
    return _HERE / "data" / "docs" / "jobs"


JOB_DIR = _resolve_job_dir()
RAG_RETRIEVE_URL = os.getenv("RAG_RETRIEVE_URL", "http://127.0.0.1:8000/retrieve")

client = None


def _get_client() -> OpenAI:
    """延迟创建客户端，环境变量改动后（重新启动进程即可）生效。"""
    global client
    if client is None:
        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY") or "local-gateway",
            base_url=os.getenv("OPENAI_BASE_URL", BASE_URL),
            timeout=60.0,
            max_retries=2,
        )
    return client


# ============================================================
# 数据层：读取本地岗位 markdown，解析成结构化记录
# ============================================================

def _parse_salary(text: str):
    """把 '4-7K'、'3-6k'、'5K-8K'、'150元/天'、'30-50元/时'、'1.5-2万' 解析成 (下限, 上限)，单位 K/月。"""
    if not text:
        return None
    s = str(text).lower().replace(" ", "").replace("\u00a0", "").replace("～", "~").replace("至", "-")

    # 月薪万元：1.5-2万 / 1.5-2w
    m = re.search(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)(?:万|w)", s)
    if m:
        return float(m.group(1)) * 10, float(m.group(2)) * 10
    m = re.search(r"(\d+(?:\.\d+)?)(?:万|w)", s)
    if m:
        v = float(m.group(1)) * 10
        return v, v

    # 日薪：150元/天 → 按 22 工作日折算成 K/月
    m = re.search(r"(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?元/天", s)
    if m:
        lo = float(m.group(1))
        hi = float(m.group(2)) if m.group(2) else lo
        return lo * 22 / 1000, hi * 22 / 1000

    # 时薪：30-50元/时 → 按每天 8 小时、每月 22 天折算成 K/月
    m = re.search(r"(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?元/(?:时|小时)", s)
    if m:
        lo = float(m.group(1))
        hi = float(m.group(2)) if m.group(2) else lo
        return lo * 8 * 22 / 1000, hi * 8 * 22 / 1000

    # 月薪区间：4-7k / 4-7千 / 5K-8K / 5k~8k
    m = re.search(r"(\d+(?:\.\d+)?)(?:k|千)?-(\d+(?:\.\d+)?)(?:k|千)", s)
    if m:
        return float(m.group(1)), float(m.group(2))

    # 单值：8k / 8千
    m = re.search(r"(\d+(?:\.\d+)?)(?:k|千)", s)
    if m:
        v = float(m.group(1))
        return v, v
    return None


@lru_cache(maxsize=1)
def load_jobs():
    """扫描 JOB_DIR 下所有 markdown，解析岗位表格，返回记录元组（带缓存）。"""
    if not JOB_DIR.exists():
        return tuple()

    records = []
    for md in sorted(JOB_DIR.glob("*.md")):
        # 文件名形如：AI应用开发_自贡.md → 方向=AI应用开发，城市=自贡
        stem = md.stem
        category, city = (stem.split("_", 1) if "_" in stem else (stem, ""))

        for line in md.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < 6:
                continue
            if cells[0] == "公司" or set(cells[0]) <= set("-: "):
                continue     # 跳过表头与分隔行

            company, position, salary, edu, scale, area = cells[:6]
            bounds = _parse_salary(salary)
            records.append({
                "city": city,
                "category": category,
                "company": company,
                "position": position,
                "salary": salary,
                "salary_low": bounds[0] if bounds else None,
                "salary_high": bounds[1] if bounds else None,
                "education": edu,
                "scale": scale,
                "area": area,
            })
    return tuple(records)


def city_index():
    """统计各城市岗位数量。"""
    idx = {}
    for r in load_jobs():
        idx[r["city"]] = idx.get(r["city"], 0) + 1
    return idx


def known_categories():
    """数据集中实际存在的岗位方向（来自文件名前缀）。"""
    return sorted({j["category"] for j in load_jobs()})


# ------------------- 城市/方向归一化 -------------------

_CITY_SPLIT = re.compile(r"[,，、;；/|\s]+")


def _norm_city(text: str) -> str:
    """去掉空白与末尾「市」，便于「成都市」匹配「成都」。"""
    s = str(text or "").replace("\u3000", " ").strip()
    if s.endswith("市"):
        s = s[:-1]
    return s.strip()


def _split_cities(city: str):
    """把 '成都,重庆' / '成都市 重庆' / '成都和重庆' 拆成城市列表。"""
    parts = [p for p in _CITY_SPLIT.split(str(city or "")) if p]
    out = []
    for p in parts:
        for piece in re.split(r"和|及|与", p):
            c = _norm_city(piece)
            if c and c not in out:
                out.append(c)
    return out


def _select_jobs(city: str, category: str = ""):
    """按城市/方向筛选原始记录，返回 (hits, notes)。"""
    jobs = load_jobs()
    notes = []
    if not jobs:
        return [], [f"岗位数据集为空，请检查目录：{JOB_DIR}"]

    cities = _split_cities(city)
    known_cities = {_norm_city(j["city"]) for j in jobs}
    if not cities:
        return [], ["没有传 city（城市名）"]
    hit = [j for j in jobs if _norm_city(j["city"]) in cities]
    missing = [c for c in cities if c not in known_cities]
    if missing:
        notes.append(f"未收录城市：{'、'.join(missing)}")
    if not hit:
        return [], notes

    # category 只认数据集里真实存在的方向；无效值一律忽略
    if category:
        cats = known_categories()
        if category in cats:
            filtered = [j for j in hit if category == j["category"]]
            if filtered:
                hit = filtered
            else:
                notes.append(f"「{'、'.join(cities)}」没有「{category}」方向岗位，已按全部方向返回")
        else:
            notes.append(f"category「{category}」不是有效方向，已忽略。可选方向：{cats}")
    return hit, notes


# ============================================================
# 工具 1：按城市查岗位列表（真实数据）
# ============================================================

def get_job_list(city: str, category: str = "", limit: int = 40) -> str:
    """查询指定城市的岗位列表，返回结构化 JSON（超出 limit 会标 truncated 与提示）。"""
    jobs = load_jobs()
    if not jobs:
        return f"岗位数据集为空，请检查目录：{JOB_DIR}"

    hit, notes = _select_jobs(city, category)
    if not hit:
        msg = f"未收录「{city}」的岗位。已收录城市及数量：{city_index()}"
        if notes:
            msg += "；" + "；".join(notes)
        return msg

    try:
        n = int(limit)
    except (TypeError, ValueError):
        n = 40
    n = max(1, min(200, n))

    payload = [{
        "company": j["company"], "position": j["position"], "salary": j["salary"],
        "education": j["education"], "area": j["area"],
        "category": j["category"], "salary_low": j["salary_low"],
        "salary_high": j["salary_high"],
    } for j in hit[:n]]

    out = {
        "city": city,
        "total": len(hit),
        "returned": len(payload),
        "truncated": len(hit) > len(payload),
        "jobs": payload,
    }
    if len(hit) > len(payload):
        notes.append(f"只返回前 {len(payload)} 条（共 {len(hit)} 条）；"
                     f"可缩小城市/方向，或传更大的 limit（最大 200）看完整列表")
    if notes:
        out["_note"] = "；".join(notes)
    return json.dumps(out, ensure_ascii=False)


# ============================================================
# 工具 2：按薪资筛选（服务端筛选，兼容传数组）
# ============================================================

@lru_cache(maxsize=1)
def _record_index():
    """(公司, 岗位) -> 记录，用于给模型传回来的残缺数据补真实薪资。"""
    idx = {}
    for r in load_jobs():
        idx[(r["company"], r["position"])] = r
    return idx


@lru_cache(maxsize=1)
def _position_index():
    """岗位名 -> 候选记录列表（仅当唯一命中时才用于补全，避免错配）。"""
    idx = {}
    for r in load_jobs():
        idx.setdefault(r["position"], []).append(r)
    return idx


def _repair_job(job: dict):
    """给模型传回来的残缺岗位数据补真实字段，返回 (新 dict, 是否有改动)。

    找不到记录时原样返回。按岗位名兜底只在唯一命中时才生效，避免把别家的薪资套上来。
    """
    company = str(job.get("company", "") or "").strip()
    position = str(job.get("position", "") or "").strip()

    rec = _record_index().get((company, position))
    if rec is None and position:
        cands = _position_index().get(position, [])
        if len(cands) == 1:
            rec = cands[0]

    if rec is not None:
        changed = (job.get("salary_high") != rec["salary_high"]
                   or str(job.get("salary", "")) != rec["salary"])
        return {
            "company": company or rec["company"],
            "position": position or rec["position"],
            "salary": rec["salary"],
            "salary_low": rec["salary_low"],
            "salary_high": rec["salary_high"],
            "education": rec["education"],
            "area": rec["area"],
            "category": rec["category"],
            "city": rec["city"],
        }, changed
    return job, False


def filter_jobs_by_salary(city: str = "", min_salary=None, category: str = "",
                          job_list=None) -> str:
    """按薪资筛选岗位。

    判定口径用「薪资上限 >= min_salary」：求职者说「要 5K 以上」，
    指的是这岗位最高能给到 5K 以上，用上限判定更符合直觉。

    默认在服务端按 city/category 筛选，模型不用把岗位数组整段复述回来；
    仍兼容旧用法：若传了 job_list 数组，就按数组过滤，并按 (公司, 岗位) 回查补全残缺字段。
    """
    if min_salary is None:
        return "参数 min_salary 必填，单位 K/月。"
    try:
        min_v = float(min_salary)
    except (TypeError, ValueError):
        return f"参数 min_salary 必须是数字（单位 K/月），收到：{min_salary!r}"

    notes = []
    repaired = 0

    if isinstance(job_list, list) and job_list:
        source = []
        for job in job_list:
            if not isinstance(job, dict):
                continue
            fixed, was = _repair_job(job)
            if was:
                repaired += 1
            source.append(fixed)
    else:
        if not city:
            return "请提供 city（如 成都、重庆）；也可以按旧用法传入 job_list 数组。"
        source, sel_notes = _select_jobs(city, category)
        notes.extend(sel_notes)
        if not source:
            return ("没有符合条件的岗位。已收录城市及数量："
                    + json.dumps(city_index(), ensure_ascii=False)
                    + ("；" + "；".join(notes) if notes else ""))

    kept = []
    skipped = 0
    for j in source:
        high = j.get("salary_high")
        if high is None:
            bounds = _parse_salary(str(j.get("salary", "")))
            high = bounds[1] if bounds else None
        if high is not None and float(high) >= min_v:
            kept.append({k: j.get(k) for k in
                         ("company", "position", "salary", "salary_low", "salary_high",
                          "education", "area", "category", "city")})
        else:
            skipped += 1

    if not kept:
        return f"没有薪资上限达到 {min_v:g}K 的岗位（共检查 {len(source)} 个）。"
    out = {"min_salary": min_v, "count": len(kept), "jobs": kept}
    if repaired:
        notes.append(f"{repaired} 条岗位的薪资由本地数据集回查补全")
    if skipped:
        notes.append(f"另有 {skipped} 个岗位薪资上限低于 {min_v:g}K 或无法解析薪资，未列出")
    if notes:
        out["_note"] = "；".join(notes)
    return json.dumps(out, ensure_ascii=False)


# ============================================================
# 工具 3：RAG 知识库检索（真实接口）
# ============================================================

def search_job_knowledge(query: str, top_k: int = 4) -> str:
    """调用本地 RAG 服务 /retrieve，返回带出处的原文片段。"""
    try:
        k = max(1, min(10, int(top_k)))
    except (TypeError, ValueError):
        k = 4

    try:
        resp = requests.post(
            RAG_RETRIEVE_URL,
            json={"query": str(query), "top_k": k},
            timeout=20,
        )
    except requests.exceptions.ConnectionError:
        return (f"知识库服务连不上：{RAG_RETRIEVE_URL}（这不代表知识库没有资料，"
                "请先启动 rag-campus-qa\\run_api.cmd 再重试）")
    except requests.exceptions.Timeout:
        return "知识库检索超时（服务异常，不代表知识库没有资料），请稍后重试。"
    except Exception as e:
        return f"知识库检索失败（服务异常，不代表没有资料）：{type(e).__name__}: {e}"

    if resp.status_code != 200:
        return (f"知识库服务返回异常状态 {resp.status_code}（不代表知识库里没有资料）："
                f"{resp.text[:200]}")

    try:
        data = resp.json()
    except ValueError:
        return "知识库返回的不是合法 JSON，请检查 RAG 服务状态。"

    if data.get("status") != "ok":
        return f"知识库返回异常：{data}"

    results = data.get("results") or []
    if not results:
        return "知识库中未找到相关内容"

    lines = ["知识库检索结果（按相似度降序）："]
    for i, item in enumerate(results, 1):
        text = re.sub(r"\s+", " ", str(item.get("text", ""))).strip()
        lines.append(f"{i}. 【来源：{item.get('source', '未知')}｜相似度 {item.get('score')}】{text}")
    return "\n".join(lines)


# ============================================================
# 工具说明书（给大模型看）
# ============================================================

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_job_list",
            "description": (
                "按城市查询岗位列表，返回公司、岗位、薪资、学历、区域数组。"
                "只用于「有哪些岗位」「某城市岗位列表」这类结构化查询。"
                "返回里带 truncated 字段：为 true 说明只返回了前 limit 条（默认 40），"
                "别当成全部；不含任职要求、岗位职责等详情，这些必须用 search_job_knowledge。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 自贡、成都、重庆；多个城市用逗号分隔"},
                    "category": {
                        "type": "string",
                        "description": "岗位方向。只有用户明确说了方向（如「AI应用开发岗」）才传；用户只说「AI岗位」时必须省略此参数，否则会漏掉其他方向的岗位",
                    },
                    "limit": {"type": "integer", "description": "最多返回多少条，默认 40，最大 200"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_jobs_by_salary",
            "description": (
                "在本地岗位数据里按城市/方向筛选薪资。判定口径：岗位薪资上限 >= min_salary（K/月）。"
                "直接传 city/category/min_salary 即可，不需要传岗位数组。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 成都、重庆；多个城市用逗号分隔"},
                    "min_salary": {"type": "number", "description": "最低薪资（K/月），按岗位薪资上限判定"},
                    "category": {"type": "string", "description": "岗位方向（可选，只有用户明确说方向时才传）"},
                },
                "required": ["city", "min_salary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_job_knowledge",
            "description": (
                "检索本地岗位知识库原文，返回带来源文件和相似度的片段。"
                "用户问任职要求、岗位职责、技能要求、公司情况时必须用它，"
                "禁止用 get_job_list 的内容编造这些信息。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题，如 自贡AI应用开发岗的任职要求"},
                    "top_k": {"type": "integer", "description": "返回片段数，1-10，默认 4（超出范围会自动限制）"},
                },
                "required": ["query"],
            },
        },
    },
]

tool_map = {
    "get_job_list": get_job_list,
    "filter_jobs_by_salary": filter_jobs_by_salary,
    "search_job_knowledge": search_job_knowledge,
}

SYSTEM_PROMPT = """你是求职岗位助手，通过调用工具回答用户问题。

规则：
1. 岗位列表 → get_job_list；薪资筛选 → filter_jobs_by_salary（直接传 city/category/min_salary，不要复述岗位数组）
2. 任职要求、岗位职责、技能要求、公司情况 → search_job_knowledge，禁止编造
3. 用户没明确说岗位方向时，不要给 get_job_list 传 category，避免漏掉其他方向的岗位
4. 需要真实数据时必须通过工具调用获取，不能用文字描述调用过程
5. 禁止输出「思考/行动/观察」这类过程文字，禁止复述工具定义或 JSON 结构
6. 用户问「有哪些岗位/找岗位」时，最终答案必须逐个列出公司 + 岗位 + 薪资，不能只给结论；
   若工具返回 truncated=true，要说明只列出了前一部分，不要谎称全部
7. 只输出最终答案；答案信息必须来自工具返回结果，没有依据就说「资料中没有提到」
8. 工具结果里出现 _note / 服务异常提示时，要如实转告用户（例如服务没启动），不要当成「没有岗位/资料」
"""


# ============================================================
# ReAct 主循环
# ============================================================

def _friendly_api_error(e: Exception) -> str:
    """把网关/网络异常转成中文提示。"""
    status = getattr(e, "status_code", None)
    text = str(e)
    low = text.lower()
    if status == 401 or "401" in text or "无效的 api key" in low:
        return "网关鉴权失败（401）：请检查 OPENAI_API_KEY 是否与网关的 GATEWAY_KEYS 一致。"
    if status == 429 or "429" in text:
        return "请求过于频繁（429）：稍后再试，或调大网关的 GATEWAY_RATE_LIMIT。"
    if status in (502, 503) or "502" in text or "503" in text or "熔断" in text:
        return "上游模型不可用/熔断中（502/503）：等 60 秒或查看网关 /health。"
    if "APIConnectionError" in type(e).__name__ or "connection" in low:
        return f"连不上模型网关（{BASE_URL}）：请先启动 llm-gateway\\run.cmd。"
    if "Timeout" in type(e).__name__ or "timed out" in low or "timeout" in low:
        return "调用模型网关超时（60 秒内未返回）。"
    return f"调用模型网关失败：{type(e).__name__}: {e}"


def _react_loop(messages: list, max_steps: int, verbose: bool) -> str:
    """跑一轮 ReAct 循环。messages 已包含 system + 历史 + 本次 user 提问。"""
    seen_calls = set()     # 拦截「同工具同参数」重复调用

    for step in range(1, max_steps + 1):
        if verbose:
            print(f"\n===== 第 {step} 轮 =====")

        try:
            response = _get_client().chat.completions.create(
                model=os.getenv("MODEL_NAME", MODEL_NAME),
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
        except Exception as e:
            raise RuntimeError(_friendly_api_error(e)) from e

        msg = response.choices[0].message
        messages.append(msg)

        # 没有工具调用 → 任务结束
        if not msg.tool_calls:
            if verbose:
                print("【思考】无需再调用工具，输出最终答案")
            return msg.content or "（模型未返回内容）"

        for call in msg.tool_calls:
            name = call.function.name
            raw = call.function.arguments or "{}"

            sig = f"{name}:{raw}"
            if sig in seen_calls:
                result = f"工具 {name} 已用相同参数调用过，结果见上一次观察，请换工具或直接输出答案。"
                if verbose:
                    print(f"【拦截】重复调用 {name}，已跳过")
            else:
                seen_calls.add(sig)
                if verbose:
                    print(f"【行动】{name}({raw})")
                try:
                    args = json.loads(raw)
                    result = tool_map[name](**args)
                except KeyError:
                    result = f"工具 {name} 不存在"
                except json.JSONDecodeError:
                    result = f"工具参数不是合法 JSON：{raw}"
                except TypeError as e:
                    result = f"工具参数不匹配：{e}"
                except Exception as e:
                    result = f"工具执行出错：{type(e).__name__}: {e}"
                if verbose:
                    preview = result if len(result) <= 300 else result[:300] + "…"
                    print(f"【观察】{preview}")

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "name": name,
                "content": str(result),
            })

    return f"超过最大步数 {max_steps}，任务未完成。可以简化问题后重试。"


def react_agent(user_query: str, history: list | None = None,
                max_steps: int = MAX_STEPS, verbose: bool = True):
    """跑一次问答，返回 (答案, 新的对话历史)。

    history 里保存之前的 user/assistant 消息，实现多轮连续追问。
    """
    history = list(history or [])
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history
    messages.append({"role": "user", "content": user_query})

    answer = _react_loop(messages, max_steps, verbose)

    history.append({"role": "user", "content": user_query})
    history.append({"role": "assistant", "content": answer})

    # 只保留最近 N 轮，避免上下文无限增长
    if len(history) > HISTORY_TURNS * 2:
        history = history[-HISTORY_TURNS * 2:]
    return answer, history


# ============================================================
# 自检 & 交互式入口
# ============================================================

def _selfcheck() -> None:
    jobs = load_jobs()
    print(f"岗位数据集：{JOB_DIR}")
    if not jobs:
        print("⚠ 一条岗位都没解析出来：请检查 JOB_DIR 是否存在、里面是否有 markdown 表格")
        return
    print(f"共解析 {len(jobs)} 条岗位，城市分布：{city_index()}")


def interactive():
    """运行后在控制台连续提问，支持多轮追问。"""
    _selfcheck()
    print("\n命令：/exit 退出　/reset 清空对话上下文　/quiet 开关过程日志")
    print("=" * 60)

    history = []
    verbose = True

    while True:
        try:
            question = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not question:
            continue
        if question in ("/exit", "/quit", "exit", "quit"):
            print("已退出。")
            break
        if question == "/reset":
            history = []
            print("上下文已清空。")
            continue
        if question == "/quiet":
            verbose = not verbose
            print(f"过程日志：{'开' if verbose else '关'}")
            continue

        try:
            answer, history = react_agent(question, history=history, verbose=verbose)
        except Exception as e:
            print(f"\n[出错] {type(e).__name__}: {e}")
            if "502" in str(e) or "熔断" in str(e) or "网关" in str(e):
                print("提示：查看网关是否在跑 http://127.0.0.1:8100/health ")
            continue

        print(f"\nAgent：{answer}")


if __name__ == "__main__":
    import sys
    # Windows 控制台中文输出兜底
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    interactive()
