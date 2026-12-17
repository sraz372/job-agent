# -*- coding: utf-8 -*-
"""LangGraph 多智能体的结构单测：不调模型（LG_FAKE=1），只验证编排逻辑。

跑法（在仓库根目录）：
    set LG_FAKE=1 && pytest tests -q
"""
import os

os.environ["LG_FAKE"] = "1"

import pytest  # noqa: E402

import langgraph_agent as L  # noqa: E402


def test_graph_has_expected_nodes():
    nodes = set(L.GRAPH.get_graph().nodes)
    for name in ("supervisor", "job_search", "salary", "jd", "synthesize"):
        assert name in nodes


def test_fake_run_covers_three_workers():
    answer, history = L.ask("自贡有哪些AI岗位？5K以上呢？任职要求是什么", verbose=False)
    assert answer and "干跑" in answer
    assert len(history) == 2                      # 一问一答


def test_routes_are_deduped_and_bounded():
    """干跑模式按顺序覆盖三个分支，不会重复同一个 worker。"""
    out = L.GRAPH.invoke({"question": "随便问问", "routes": [], "evidence": [], "history": []},
                         config={"recursion_limit": 25})
    routes = out["routes"]
    assert routes == ["job_search", "salary", "jd"]
    assert len(routes) == len(set(routes))


@pytest.mark.parametrize("raw,expected", [
    ('{"route": "salary"}', "salary"),
    ('```json\n{"route": "jd"}\n```', "jd"),
    ("job_search|salary|jd|FINISH", "job_search"),   # 小模型照抄枚举串的降级解析
    ("完全看不懂的输出", "FINISH"),
])
def test_parse_route_fallbacks(raw, expected):
    assert L._parse_route(raw) == expected
