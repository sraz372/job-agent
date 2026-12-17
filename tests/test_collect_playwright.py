# -*- coding: utf-8 -*-
"""Playwright 采集器离线单测：解析本地 fixture，不联网、不涉及账号。

需要系统装了 Chrome（脚本默认 channel=chrome）；没装则整组 skip。
"""
import shutil
from pathlib import Path

import pytest

import collect_playwright as C

CHROME = any(Path(p).exists() for p in (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
)) or bool(shutil.which("google-chrome") or shutil.which("chromium"))

pytestmark = pytest.mark.skipif(not CHROME, reason="本机没有 Chrome/Chromium")

FIXTURE = Path(__file__).parent / "fixtures" / "job_list.html"


def test_parse_fixture_fields():
    rows = C.collect_fixture(type("A", (), {"fixture": str(FIXTURE), "limit": 10,
                                            "channel": "chrome"})())
    assert len(rows) == 3
    first = rows[0]
    assert first["company"] == "示例科技（北京）有限公司"
    assert first["position"] == "AI 应用开发工程师"
    assert first["salary"] == "8-13K"
    assert first["education"] == "本科"
    assert first["scale"] == "100-499人"
    assert first["area"] == "成都·武侯区"


def test_limit_is_respected():
    rows = C.collect_fixture(type("A", (), {"fixture": str(FIXTURE), "limit": 2,
                                            "channel": "chrome"})())
    assert len(rows) == 2


def test_markdown_shape():
    md = C.to_markdown([
        {"company": "A|B", "position": "P", "salary": "5-8K",
         "education": "大专", "scale": "20-99人", "area": "自贡"},
    ])
    lines = md.strip().splitlines()
    assert lines[0].startswith("| 公司 | 岗位 |")
    assert "A/B" in lines[2], "单元格里的竖线要转义，否则表格会串列"
    assert lines[2].count("|") == 7
