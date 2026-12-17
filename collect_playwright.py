# -*- coding: utf-8 -*-
"""Playwright 版岗位采集器（与 DrissionPage 版对照，产物格式一致）。

为什么再写一个：
- DrissionPage 走 Chrome DevTools 直连，省一个 node 驱动、启动快，但生态小、
  社区示例少，换站点时选择器/等待逻辑得自己搭。
- Playwright 自带自动等待（wait_for_selector）、storage_state 登录态导出、
  录制回放（codegen），跨浏览器，团队协作时更好交接。
两个都留着，采集这种活按站点难度选工具。

用法：
    # 1. 离线解析（用本地 HTML 复现页面结构，不联网、不碰任何账号，可写进单测）
    python collect_playwright.py --fixture tests/fixtures/job_list.html

    # 2. 真实采集（复用已登录的 Chrome 用户目录，不新开账号）
    python collect_playwright.py --query "AI" --city 101270100 --limit 30 \
        --profile "D:\\ZHAOGONGZUO\\boss-apply-kit\\assets\\chrome_user_data" \
        --out data/docs/jobs/AI应用开发_成都.md

    # 3. 用 storage_state（更适合 CI：登录一次导出 cookies + localStorage）
    python collect_playwright.py --query "AI" --city 101270100 --state state.json

产物：markdown 表格，列与 data/docs/jobs 下现有文件一致（公司|岗位|薪资|学历|规模|区域）。

注意：真实采集请自觉控制频率（--delay 默认 3 秒 + 单次 limit），站点有风控，
    脚本不负责绕验证码，遇到验证页会直接报错退出而不是硬刷。
"""
import argparse
import random
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import TimeoutError as PWTimeout
from playwright.sync_api import sync_playwright

# BOSS 直聘的岗位搜索页（城市码：成都 101270100 / 重庆 101040100 / 自贡 101271001）
SEARCH_URL = "https://www.zhipin.com/web/geek/job?query={query}&city={city}"

CARD = "li.job-card-wrapper"
SEL = {
    "company": ".company-name",
    "position": ".job-name",
    "salary": ".salary",
    "area": ".job-area",
    "tags": ".tag-list li, .job-card-left .tag-list li",
    "scale": ".company-tag-list li",
}

HEADER = "| 公司 | 岗位 | 薪资 | 学历 | 规模 | 区域 |\n|---|---|---|---|---|---|"


def _text(node, selector: str, default: str = "") -> str:
    try:
        loc = node.locator(selector).first
        return loc.inner_text(timeout=1500).strip() if loc.count() else default
    except Exception:                       # noqa: BLE001 - 单个字段拿不到不该炸整页
        return default


def parse_cards(page, limit: int = 40) -> list[dict]:
    """从当前页面解析岗位卡片。选择器失效时返回空列表，由调用方决定是否报错。"""
    cards = page.locator(CARD)
    total = cards.count()
    rows = []
    for i in range(min(total, limit)):
        card = cards.nth(i)
        tags = [t.strip() for t in card.locator(SEL["tags"]).all_inner_texts() if t.strip()]
        scale = card.locator(SEL["scale"]).all_inner_texts()
        rows.append({
            "company": _text(card, SEL["company"]),
            "position": _text(card, SEL["position"]),
            "salary": _text(card, SEL["salary"], "面议"),
            # BOSS 的 tag 通常是 [经验, 学历]，学历取最后一个含「本科/大专/硕士」的
            "education": next((t for t in tags if re.search(r"本科|大专|硕士|博士|中专|高中|学历", t)), ""),
            "scale": (scale[0].strip() if scale else ""),
            "area": _text(card, SEL["area"]),
        })
    return rows


def to_markdown(rows: list[dict]) -> str:
    lines = [HEADER]
    for r in rows:
        cells = [r["company"], r["position"], r["salary"], r["education"], r["scale"], r["area"]]
        lines.append("| " + " | ".join(c.replace("|", "/") or "-" for c in cells) + " |")
    return "\n".join(lines) + "\n"


def _check_blocked(page) -> None:
    """风控/登录墙检测：宁可直接失败，也不要采一堆空数据回去。"""
    title = (page.title() or "") + " " + (page.url or "")
    if re.search(r"安全验证|验证码|verify|captcha|登录", title, re.I):
        raise SystemExit(
            "[!] 命中登录墙或验证页：%s\n"
            "    真实采集需要带登录态（--profile 或 --state），"
            "脚本不会去绕验证码，请人工处理后重跑。" % title.strip()[:120]
        )


def collect_live(args) -> list[dict]:
    url = SEARCH_URL.format(query=args.query, city=args.city)
    with sync_playwright() as p:
        common = dict(headless=not args.headful, channel=args.channel)
        if args.profile:
            ctx = p.chromium.launch_persistent_context(args.profile, **common)
            browser = None
        else:
            browser = p.chromium.launch(**common)
            ctx = browser.new_context(
                storage_state=args.state if args.state else None,
                locale="zh-CN",
                viewport={"width": 1440, "height": 900},
            )
        try:
            page = ctx.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            _check_blocked(page)
            try:
                page.wait_for_selector(CARD, timeout=15000)     # 自动等待，比 sleep 稳
            except PWTimeout:
                raise SystemExit("[!] 15 秒内没等到岗位卡片：页面结构变了，或被风控降级。")

            for _ in range(args.scroll):                            # 需要更多就往下滚
                page.mouse.wheel(0, 2000)
                time.sleep(random.uniform(0.8, 1.6))

            rows = parse_cards(page, args.limit)
            if not rows:
                raise SystemExit("[!] 卡片在但字段解析为空：检查 SEL 里的选择器是否随站点改版失效。")
            return rows
        finally:
            ctx.close()
            if browser is not None:
                browser.close()


def collect_fixture(args) -> list[dict]:
    path = Path(args.fixture).resolve()
    if not path.exists():
        raise SystemExit(f"[!] 找不到 fixture：{path}")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, channel=args.channel)
        page = browser.new_page()
        try:
            page.goto(path.as_uri(), wait_until="domcontentloaded")
            return parse_cards(page, args.limit)
        finally:
            browser.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Playwright 岗位采集（产物为 markdown 表格）")
    ap.add_argument("--query", default="AI", help="搜索关键词")
    ap.add_argument("--city", default="101270100", help="城市码，成都 101270100")
    ap.add_argument("--limit", type=int, default=30, help="最多采集多少条")
    ap.add_argument("--scroll", type=int, default=3, help="往下滚几屏触发懒加载")
    ap.add_argument("--delay", type=float, default=3.0, help="每次抓取后的间隔秒数")
    ap.add_argument("--out", default="", help="输出 markdown 路径，留空只打印")
    ap.add_argument("--fixture", default="", help="离线解析本地 HTML（不联网）")
    ap.add_argument("--profile", default="", help="复用 Chrome 用户目录（已登录态）")
    ap.add_argument("--state", default="", help="Playwright storage_state json")
    ap.add_argument("--channel", default="chrome", help="浏览器通道，默认用系统 Chrome")
    ap.add_argument("--headful", action="store_true", help="显示窗口（调试选择器用）")
    args = ap.parse_args(argv)

    rows = collect_fixture(args) if args.fixture else collect_live(args)
    md = to_markdown(rows)
    print(f"[+] 解析到 {len(rows)} 条")
    print(md)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"[+] 已写入 {out}")
    time.sleep(max(0.0, args.delay - 1)) if not args.fixture else None
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                        # noqa: BLE001
        pass
    raise SystemExit(main())
