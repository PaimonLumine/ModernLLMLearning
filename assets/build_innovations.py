#!/usr/bin/env python3
"""Generate the innovation explainer pages and the browser data file.

Source of truth: assets/data/innovations.json
  -> assets/data/innovations.js (window.MLLM_DATA)
  -> innovations/<id>.html and innovations/<id>.zh.html
  -> innovations/index.html and innovations/index.zh.html
"""
import json
import os
import html
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data", "innovations.json")
JS = os.path.join(HERE, "data", "innovations.js")
OUT = os.path.join(ROOT, "innovations")
VER = "20261210"

TYPE = {
    "component": {"en": "Component", "zh": "组件"},
    "model": {"en": "Model", "zh": "模型"},
    "training": {"en": "Training", "zh": "训练"},
    "serving": {"en": "Serving", "zh": "服务"},
}
CATEGORY = {
    "attention": {"en": "Attention", "zh": "注意力"},
    "architecture": {"en": "Architecture", "zh": "架构"},
    "pretraining": {"en": "Pretraining", "zh": "预训练"},
    "position": {"en": "Position", "zh": "位置编码"},
    "moe": {"en": "MoE", "zh": "MoE"},
    "efficiency": {"en": "Efficiency", "zh": "效率"},
    "scale": {"en": "Scale", "zh": "规模"},
    "multimodal": {"en": "Multimodal", "zh": "多模态"},
    "reasoning": {"en": "Reasoning", "zh": "推理"},
    "alignment": {"en": "Alignment", "zh": "对齐"},
    "agentic": {"en": "Agentic", "zh": "智能体"},
    "post-training": {"en": "Post-training", "zh": "后训练"},
    "optimizer": {"en": "Optimizer", "zh": "优化器"},
    "rl": {"en": "RL", "zh": "强化学习"},
    "training": {"en": "Training", "zh": "训练"},
    "serving": {"en": "Serving", "zh": "服务"},
}
SOURCE = {
    "arxiv-abstract": {"en": "arXiv abstract", "zh": "arXiv 摘要"},
    "arxiv-pdf": {"en": "Paper + PDF", "zh": "论文 + PDF"},
    "technical-report-pdf": {"en": "Technical report", "zh": "技术报告"},
    "model-card": {"en": "Model card", "zh": "模型卡"},
    "documentation": {"en": "Documentation", "zh": "文档"},
}
UI = {
    "en": {
        "home": "Modern LLM Learning", "atlas": "Atlas", "innovations": "Innovations",
        "roadmap": "Roadmap", "graph": "Graph", "glossary": "Glossary", "search": "Search",
        "why": "Why it matters", "how": "How it works", "context": "In context",
        "tradeoffs": "Trade-offs and open questions", "evidence": "Evidence and sourcing",
        "related": "Related ideas", "at_a_glance": "At a glance", "continue": "Continue",
        "lab": "Lab", "model": "Model", "year": "Year", "type": "Type", "category": "Category",
        "source": "Source", "read_module": "Read in module", "open_graph": "Open in graph",
        "prev": "Previous innovation", "next": "Next innovation", "all": "All innovations",
        "hero": "Innovation explainer", "skip": "Skip to content",
        "evidence_note": "The module's paper list contains the arXiv ID and the local PDF; the source badge above records how this page is grounded.",
        "generated": "Generated from the curriculum's innovation data. English is canonical; 中文为翻译。",
        "card_cta": "Open explainer", "module_cta": "Module",
    },
    "zh": {
        "home": "现代大模型学习", "atlas": "Atlas", "innovations": "创新详解",
        "roadmap": "路线图", "graph": "图谱", "glossary": "术语表", "search": "搜索",
        "why": "为何重要", "how": "工作原理", "context": "背景",
        "tradeoffs": "权衡与未决问题", "evidence": "证据与来源",
        "related": "相关概念", "at_a_glance": "速览", "continue": "继续",
        "lab": "实验室", "model": "模型", "year": "年份", "type": "类型", "category": "类别",
        "source": "来源", "read_module": "在模块中阅读", "open_graph": "在图谱中打开",
        "prev": "上一项创新", "next": "下一项创新", "all": "全部创新",
        "hero": "创新详解", "skip": "跳到正文",
        "evidence_note": "模块的论文列表包含 arXiv ID 与本地 PDF；上方来源标识记录本页的依据类型。",
        "generated": "由课程的创新数据生成。英文为权威版本，中文为翻译。",
        "card_cta": "打开详解", "module_cta": "模块",
    },
}


def clean(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def esc(text):
    return html.escape(clean(text), quote=True)


def t(key, lang):
    return UI[lang].get(key, key)


def localized(obj, lang):
    if not isinstance(obj, dict):
        return obj or ""
    return obj.get(lang) or obj.get("en") or ""


def label(mapping, key, lang):
    item = mapping.get(key)
    return (item.get(lang) or item.get("en") if item else key) if item else (key or "")


def topbar(lang, prefix, active="innovations"):
    zh = lang == "zh"
    home = prefix + ("index.zh.html" if zh else "index.html")
    innovations = prefix + ("innovations/index.zh.html" if zh else "innovations/index.html")
    roadmap = prefix + ("00-roadmap/roadmap.zh.html" if zh else "00-roadmap/roadmap.html")
    graph = prefix + "assets/interactive-graph.html"
    glossary = prefix + ("assets/glossary.zh.html" if zh else "assets/glossary.html")
    brand = ("现代大模型学习" if zh else "Modern LLM Learning")
    return f"""<header class="topbar">
  <a class="brand" href="{home}" aria-label="{brand} home">
    <span class="brand-mark">M</span>
    <span>{brand}<small>{'研究地图' if zh else 'research atlas'} · 2026</small></span>
  </a>
  <nav class="topnav" aria-label="Primary">
    <a href="{home}">{t('atlas', lang)}</a>
    <a href="{innovations}" {'class="active"' if active == 'innovations' else ''}>{t('innovations', lang)}</a>
    <a href="{roadmap}">{t('roadmap', lang)}</a>
    <a href="{graph}">{t('graph', lang)}</a>
    <a href="{glossary}">{t('glossary', lang)}</a>
  </nav>
  <div class="topbar-spacer"></div>
  <div class="top-actions">
    <button class="search-trigger" data-search-open type="button" aria-label="{t('search', lang)}">
      <span aria-hidden="true">⌕</span><span>{t('search', lang)}</span><kbd>⌘K</kbd>
    </button>
    <button class="icon-btn" data-theme-toggle type="button" aria-label="Toggle theme">☀</button>
    <button class="lang-btn" data-lang-toggle type="button">{'EN' if zh else '中文'}</button>
  </div>
</header>"""


def module_link(ix, lang):
    suffix = ".zh.html" if lang == "zh" else ".html"
    return f"../{ix['module']}/README{suffix}"


def graph_link(ix):
    node = ix.get("graphNode")
    return f"../assets/interactive-graph.html?node={node}" if node else "../assets/interactive-graph.html"


def page_html(ix, data, lang, prev_ix, next_ix):
    zh = lang == "zh"
    lab = next((l for l in data["labs"] if l["id"] == ix.get("lab")), None)
    lab_name = lab["name"] if lab else ix.get("lab", "")
    lab_color = lab["color"] if lab else "#5eead4"
    title = f"{ix['term']} — {t('hero', lang)} | {t('home', lang)}"
    desc = localized(ix.get("oneLine"), lang)
    source = ix.get("source", "documentation")
    source_label = label(SOURCE, source, lang)
    type_label = label(TYPE, ix.get("type"), lang)
    category_label = label(CATEGORY, ix.get("category"), lang)
    switch = f"{ix['id']}.html" if zh else f"{ix['id']}.zh.html"
    related = [data_by_id(data, rid) for rid in (ix.get("related") or [])]
    related = [r for r in related if r and r["id"] != ix["id"]][:6]

    how = ix.get("how") or {}
    steps = how.get(lang) or how.get("en") or []
    tradeoffs = (ix.get("tradeoffs") or {}).get(lang) or (ix.get("tradeoffs") or {}).get("en") or []
    detail = localized(ix.get("detail"), lang)

    steps_html = ""
    if steps:
        steps_html = '<ol class="ix-steps">' + "".join(f"<li><p>{esc(s)}</p></li>" for s in steps) + "</ol>"
    tradeoff_html = ""
    if tradeoffs:
        tradeoff_html = f'<h2 id="tradeoffs">{t("tradeoffs", lang)}</h2><ul class="ix-tradeoffs">' + "".join(f"<li>{esc(s)}</li>" for s in tradeoffs) + "</ul>"
    context_html = ""
    if detail and steps:
        context_html = f'<h2 id="context">{t("context", lang)}</h2><p>{esc(detail)}</p>'

    related_html = "".join(
        f'<a href="{r["id"]}.{("zh." if zh else "")}html">{esc(r["term"])}</a>' for r in related
    ) or f'<span style="color:var(--faint);font-size:12px">—</span>'

    pager = ""
    if prev_ix:
        pager += f'<a href="{prev_ix["id"]}.{("zh." if zh else "")}html"><span>{t("prev", lang)}</span>{esc(prev_ix["term"])}</a>'
    if next_ix:
        pager += f'<a href="{next_ix["id"]}.{("zh." if zh else "")}html"><span>{t("next", lang)}</span>{esc(next_ix["term"])}</a>'

    return f"""<!DOCTYPE html>
<html lang="{'zh-CN' if zh else 'en'}" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="theme-color" content="#05070d">
<title>{esc(title)}</title>
<meta name="description" content="{esc(desc)}">
<meta property="og:title" content="{esc(ix['term'])}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="article">
<link rel="icon" href="../assets/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="../assets/site.css?v={VER}">
<link rel="stylesheet" href="../assets/doc.css?v={VER}">
<link rel="stylesheet" href="../assets/innovation.css?v={VER}">
<script src="../assets/data/innovations.js?v={VER}" defer></script>
<script src="../assets/site.js?v={VER}" defer></script>
</head>
<body data-page="innovation" data-root="../" data-lang-switch="{switch}">
<a class="skip-link" href="#article">{t('skip', lang)}</a>
{topbar(lang, '../')}
<main class="ix-shell">
  <nav class="ix-crumbs" aria-label="Breadcrumb">
    <a href="../{'index.zh.html' if zh else 'index.html'}">{t('atlas', lang)}</a><span class="sep">/</span>
    <a href="{'index.zh.html' if zh else 'index.html'}">{t('innovations', lang)}</a><span class="sep">/</span>
    <span class="cur">{esc(ix['term'])}</span>
  </nav>

  <header class="ix-hero">
    <div class="ix-kicker">
      <span class="labpill"><i style="background:{lab_color}"></i>{esc(lab_name)}</span>
      <span>·</span><span>{esc(ix.get('year',''))}</span>
      <span>·</span><span>{esc(type_label)}</span>
    </div>
    <h1>{esc(ix['term'])}</h1>
    <p class="ix-lede">{esc(desc)}</p>
    <div class="ix-meta">
      <span class="tag lab">{esc(category_label)}</span>
      <span class="badge source-{esc(source)}">{esc(source_label)}</span>
      {'<span class="tag">' + esc(ix.get('model','')) + '</span>' if ix.get('model') else ''}
    </div>
    <div class="ix-actions">
      <a class="btn btn-primary" href="{module_link(ix, lang)}">{t('read_module', lang)} →</a>
      <a class="btn" href="{graph_link(ix)}">{t('open_graph', lang)}</a>
      <a class="btn btn-ghost" href="{'index.zh.html' if zh else 'index.html'}">{t('all', lang)}</a>
    </div>
  </header>

  <div class="ix-layout">
    <article class="doc ix-article" id="article">
      <h2 id="why">{t('why', lang)}</h2>
      <p>{esc(localized(ix.get('why'), lang))}</p>

      <h2 id="how">{t('how', lang)}</h2>
      {steps_html or '<p>' + esc(detail) + '</p>'}
      {context_html}

      {tradeoff_html}

      <h2 id="evidence">{t('evidence', lang)}</h2>
      <div class="ix-evidence">
        <p><span class="badge source-{esc(source)}">{esc(source_label)}</span> &nbsp; {t('evidence_note', lang)}</p>
        <p><a href="{module_link(ix, lang)}">{t('read_module', lang)} →</a> &nbsp;·&nbsp; <a href="{graph_link(ix)}">{t('open_graph', lang)}</a></p>
      </div>
      <p class="ix-note">{t('generated', lang)}</p>
    </article>

    <aside class="ix-rail">
      <div class="ix-panel">
        <h3>{t('at_a_glance', lang)}</h3>
        <dl>
          <dt>{t('lab', lang)}</dt><dd>{esc(lab_name)}</dd>
          <dt>{t('model', lang)}</dt><dd>{esc(ix.get('model',''))}</dd>
          <dt>{t('year', lang)}</dt><dd>{esc(ix.get('year',''))}</dd>
          <dt>{t('type', lang)}</dt><dd>{esc(type_label)}</dd>
          <dt>{t('category', lang)}</dt><dd>{esc(category_label)}</dd>
          <dt>{t('source', lang)}</dt><dd>{esc(source_label)}</dd>
        </dl>
      </div>
      <div class="ix-panel">
        <h3>{t('related', lang)}</h3>
        <div class="ix-related">{related_html}</div>
      </div>
      <div class="ix-panel">
        <h3>{t('continue', lang)}</h3>
        <div class="pager">{pager or '—'}</div>
      </div>
    </aside>
  </div>
</main>
</body>
</html>
"""


def data_by_id(data, ix_id):
    for x in data["innovations"]:
        if x["id"] == ix_id:
            return x
    return None


def index_page(lang):
    zh = lang == "zh"
    switch = "index.html" if zh else "index.zh.html"
    title = ("全部创新 — 现代大模型学习" if zh else "All innovations — Modern LLM Learning")
    return f"""<!DOCTYPE html>
<html lang="{'zh-CN' if zh else 'en'}" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="theme-color" content="#05070d">
<title>{title}</title>
<meta name="description" content="{'浏览课程中记录的全部技术革新。' if zh else 'Browse every technical innovation tracked by the curriculum.'}">
<link rel="icon" href="../assets/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="../assets/site.css?v={VER}">
<link rel="stylesheet" href="../assets/atlas.css?v={VER}">
<script src="../assets/data/innovations.js?v={VER}" defer></script>
<script src="../assets/site.js?v={VER}" defer></script>
<script src="../assets/atlas.js?v={VER}" defer></script>
</head>
<body data-page="atlas" data-root="../" data-lang-switch="{switch}">
<a class="skip-link" href="#explore">{'跳到创新列表' if zh else 'Skip to innovations'}</a>
{topbar(lang, '../')}
<main class="shell">
  <section class="hero" style="padding-bottom:12px">
    <p class="eyebrow">{t('innovations', lang)} · 2026</p>
    <h1 style="font-size:clamp(36px,5vw,58px);max-width:900px">{'每个想法，一张可深读的页面。' if zh else 'Every idea gets a page you can actually read.'}</h1>
    <p class="lede">{'按实验室、年份或栈层筛选。点开任意卡片，阅读问题、机制、权衡与来源。' if zh else 'Filter by lab, year or layer of the stack. Open any card for the problem, mechanism, trade-offs and sourcing.'}</p>
  </section>
  <section id="explore" aria-labelledby="explore-title">
    <div class="explorer-toolbar">
      <div class="filter-group" id="filter-labs"><span class="filter-label">{'实验室' if zh else 'Lab'}</span></div>
      <div class="filter-group" id="filter-years"><span class="filter-label">{'年份' if zh else 'Year'}</span></div>
      <div class="filter-group" id="filter-types"><span class="filter-label">{'类型' if zh else 'Type'}</span></div>
      <label class="explorer-search"><span aria-hidden="true">⌕</span>
        <input id="explorer-search" type="search" placeholder="{'按术语、模型或想法筛选……' if zh else 'Filter by term, model or idea…'}" autocomplete="off">
      </label>
      <span class="explorer-count" id="explorer-count"></span>
    </div>
    <div class="ix-grid" id="ix-grid" aria-live="polite"></div>
  </section>
</main>
</body>
</html>
"""


def build_all():
    if not os.path.exists(DATA):
        print("innovation data not found:", DATA)
        return 0
    data = json.load(open(DATA, encoding="utf-8"))
    os.makedirs(OUT, exist_ok=True)

    # 1. browser data file
    with open(JS, "w", encoding="utf-8") as f:
        f.write("/* Generated from innovations.json by assets/build_innovations.py. */\n")
        f.write("window.MLLM_DATA = " + json.dumps(data, ensure_ascii=False, indent=2) + ";\n")

    # 2. explainer pages + index pages
    items = data["innovations"]
    count = 0
    for i, ix in enumerate(items):
        prev_ix = items[i - 1] if i else None
        next_ix = items[i + 1] if i + 1 < len(items) else None
        for lang in ("en", "zh"):
            suffix = ".zh.html" if lang == "zh" else ".html"
            with open(os.path.join(OUT, ix["id"] + suffix), "w", encoding="utf-8") as f:
                f.write(page_html(ix, data, lang, prev_ix, next_ix))
            count += 1
    for lang in ("en", "zh"):
        suffix = ".zh.html" if lang == "zh" else ".html"
        with open(os.path.join(OUT, "index" + suffix), "w", encoding="utf-8") as f:
            f.write(index_page(lang))
        count += 1
    print(f"generated {count} innovation pages")
    return count


if __name__ == "__main__":
    build_all()
