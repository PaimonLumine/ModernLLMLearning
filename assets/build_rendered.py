#!/usr/bin/env python3
"""Render the curriculum's Markdown docs to the modern, bilingual site reader.

Output per source:
  README.md      -> README.html
  README.zh.md   -> README.zh.html

The generated pages use the shared assets/site.css + assets/doc.css and the
assets/site.js + assets/doc.js runtime. They are intentionally *not* hand-edited:
edit the .md, then re-run `python assets/build_rendered.py`.

Features:
  - new sticky topbar (Atlas / Roadmap / Graph / Glossary, search, theme, language)
  - reading progress, runtime TOC, heading permalinks, prev/next module pager
  - innovation annotations: doc.js wraps canonical terms in .ix-chip buttons that
    open floating cards from assets/data/innovations.js
  - MathJax for $...$ and $$...$$ (valid single-brace config)
  - Pygments code highlighting + copy buttons
  - bilingual link rewriting and ZH translation disclaimer
"""
import os
import re
import html
import sys
import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIR_PARTS = {".git", "papers"}


def should_skip(path):
    parts = path.replace("\\", "/").split("/")
    return any(p in SKIP_DIR_PARTS for p in parts)


def find_md_files():
    out = []
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIR_PARTS and not d.startswith(".")]
        for fn in files:
            if fn.endswith(".md"):
                out.append(os.path.join(dirpath, fn))
    return out


# ---- link rewriting ---------------------------------------------------------
README_DIRS = set()
ZH_README_DIRS = set()
ZH_MD_FILES = set()


def rel_from_root(path):
    return os.path.relpath(path, ROOT).replace("\\", "/")


def is_zh_source(repo_rel):
    return repo_rel.endswith(".zh.md")


def init_readme_dirs(md_files):
    for f in md_files:
        r = rel_from_root(f)
        d = os.path.dirname(r)
        if os.path.basename(r) == "README.md":
            README_DIRS.add(d + "/" if d else "")
        elif os.path.basename(r) == "README.zh.md":
            ZH_README_DIRS.add(d + "/" if d else "")
        if r.endswith(".zh.md"):
            ZH_MD_FILES.add(r)


def resolve(href, file_dir):
    combined = (file_dir + "/" + href).replace("\\", "/")
    parts = []
    for p in combined.split("/"):
        if p == "" or p == ".":
            continue
        if p == "..":
            if parts:
                parts.pop()
            continue
        parts.append(p)
    return "/".join(parts)


def zh_html_exists(repo_rel_md):
    if repo_rel_md.endswith(".md"):
        return (repo_rel_md[:-3] + ".zh.md") in ZH_MD_FILES
    return False


def rewrite_links(md_text, file_dir, zh):
    """Rewrite Markdown links/images to the rendered HTML ecosystem."""
    link_re = re.compile(r'(?P<bang>!)?\[(?P<label>[^\]]*)\]\((?P<url>[^)\s]+)(?:\s+"[^"]*")?\)')

    def repl(m):
        bang = m.group("bang") or ""
        label = m.group("label")
        url = m.group("url")
        if url.startswith(("http://", "https://", "#", "mailto:")):
            return m.group(0)
        base, _, anchor = url.partition("#")
        new_base = base
        if base.endswith("/"):
            repo_rel_dir = resolve(base, file_dir)
            if zh and (repo_rel_dir + "/" in ZH_README_DIRS or repo_rel_dir in ZH_README_DIRS):
                new_base = base + "README.zh.html"
            elif repo_rel_dir + "/" in README_DIRS or repo_rel_dir in README_DIRS:
                new_base = base + "README.html"
        elif base.endswith(".md"):
            repo_rel = resolve(base, file_dir)
            if zh and zh_html_exists(repo_rel):
                new_base = base[:-3] + ".zh.html"
            else:
                new_base = base[:-3] + ".html"
        new_url = new_base + (("#" + anchor) if anchor else "")
        return f"{bang}[{label}]({new_url})"

    return link_re.sub(repl, md_text)


def normalize_lists(text):
    """Insert a blank line before a list that directly follows a paragraph.

    Several module sources write `**Papers:**` immediately followed by `- ...`;
    CommonMark/Python-Markdown then treats the list as paragraph text. This keeps
    the rendered reader readable without editing every source file.
    """
    lines = text.splitlines()
    out = []
    in_fence = False
    list_re = re.compile(r'^\s*(?:[-*+]|\d+\.)\s+')
    for i, line in enumerate(lines):
        if line.strip().startswith('```'):
            in_fence = not in_fence
        if not in_fence and list_re.match(line):
            prev = lines[i - 1] if i else ''
            if prev.strip() and not list_re.match(prev) and not prev.lstrip().startswith('|'):
                out.append('')
        out.append(line)
    return "\n".join(out)


def build_crumbs(rel, zh):
    """Pre-render breadcrumbs for a repo-relative source path."""
    parts = [p for p in rel.split("/") if p]
    name = parts[-1] if parts else ""
    dirs = parts[:-1]
    home = ("../" * len(dirs)) + ("index.zh.html" if zh else "index.html")
    out = f'<a href="{home}">ModernLLMLearning</a>'
    acc = ""
    for i, d in enumerate(dirs):
        acc += d + "/"
        up = len(dirs) - (i + 1)
        base = "../" * up
        has_zh = acc in ZH_README_DIRS
        has_en = acc in README_DIRS
        href = None
        if zh and has_zh:
            href = base + "README.zh.html"
        elif has_en:
            href = base + "README.html"
        label = html.escape(d)
        out += '<span class="sep">/</span>'
        out += f'<a href="{href}">{label}</a>' if href else f'<span class="cur">{label}</span>'
    nice = html.escape(name.replace(".zh.html", "").replace(".html", ""))
    out += f'<span class="sep">/</span><span class="cur">{nice}</span>'
    return out


DISCLAIMER_ZH = (
    '<blockquote class="zh-disclaimer"><p><strong>ℹ️ 翻译说明</strong>：本页为英文原版的'
    '<strong>简体中文翻译</strong>，仅供学习参考。论文原文均为英文，<strong>英文版本为权威来源</strong>；'
    '如遇歧义以英文为准。技术术语首次出现时保留英文原文。</p></blockquote>'
)


def html_text(fragment):
    text = re.sub(r"<[^>]+>", " ", fragment or "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def lang_switch_name(rel):
    bn = os.path.basename(rel)
    if bn.endswith(".zh.md"):
        return bn[:-6] + ".html"
    if bn.endswith(".md"):
        return bn[:-3] + ".zh.html"
    return bn


TEMPLATE = """<!DOCTYPE html>
<html lang="{lang}" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="theme-color" content="#05070d">
<title>{title}</title>
<meta name="description" content="{description}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:type" content="article">
<link rel="icon" href="{root}assets/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="{root}assets/site.css?v=20261210">
<link rel="stylesheet" href="{root}assets/doc.css?v=20261210">
<script>
window.MathJax = {
  tex: { inlineMath: [['$','$']], displayMath: [['$$','$$']] },
  svg: { fontCache: 'global' },
  options: { skipHtmlTags: ['script','noscript','style','textarea','pre','code'] }
};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>
<script src="{root}assets/data/innovations.js?v=20261210" defer></script>
<script src="{root}assets/site.js?v=20261210" defer></script>
<script src="{root}assets/doc.js?v=20261210" defer></script>
</head>
<body data-page="doc" data-root="{root}" data-lang-switch="{langswitch}" data-module="{module}">
<a class="skip-link" href="#article">{skip}</a>
<div class="read-progress" aria-hidden="true"></div>
<header class="topbar">
  <a class="brand" href="{home}" aria-label="Modern LLM Learning home">
    <span class="brand-mark">M</span>
    <span>Modern LLM Learning<small>research atlas · 2026</small></span>
  </a>
  <nav class="topnav" aria-label="Primary">
    <a href="{home}">Atlas</a>
    <a href="{innovations}">Innovations</a>
    <a href="{roadmap}">Roadmap</a>
    <a href="{root}assets/interactive-graph.html">Graph</a>
    <a href="{glossary}">Glossary</a>
  </nav>
  <div class="topbar-spacer"></div>
  <div class="top-actions">
    <button class="search-trigger" data-search-open type="button" aria-label="Search innovations and modules">
      <span aria-hidden="true">⌕</span><span>Search</span><kbd>⌘K</kbd>
    </button>
    <button class="icon-btn" data-theme-toggle type="button" aria-label="Toggle theme">☀</button>
    <button class="lang-btn" data-lang-toggle type="button">{langbtn}</button>
  </div>
</header>
<main class="doc-shell">
  <aside class="doc-side" aria-label="On this page"><nav class="doc-toc" id="doc-toc"></nav></aside>
  <div class="doc-main">
    <div class="doc-crumbs">{crumbs}</div>
    <div class="doc-badge-row"><span class="badge">{badge}</span></div>
    {disclaimer}
    <article class="doc" id="article">{body}</article>
    <div class="doc-pager" id="doc-pager"></div>
  </div>
</main>
</body>
</html>
"""


def render_file(md_path):
    rel = rel_from_root(md_path)
    file_dir = os.path.dirname(rel)
    zh = is_zh_source(rel)
    depth = rel.count("/")
    root = "../" * depth
    module_path = file_dir
    with open(md_path, encoding="utf-8") as f:
        text = f.read()
    text = rewrite_links(text, file_dir, zh)
    text = normalize_lists(text)
    body = markdown.markdown(
        text,
        extensions=["extra", "tables", "fenced_code", "codehilite", "sane_lists", "toc"],
        extension_configs={"codehilite": {"guess_lang": False}},
    )

    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", body, re.S)
    title = html_text(h1.group(1)) if h1 else os.path.basename(rel).replace(".md", "")
    if not title or title.lower() == "readme":
        title = "Modern LLM Learning"
    p = re.search(r"<p[^>]*>(.*?)</p>", body, re.S)
    description = html_text(p.group(1)) if p else "A paper-first, diagram-deep curriculum on modern LLMs."
    if len(description) > 180:
        description = description[:177].rstrip() + "…"

    badge = ("📄 由 " + html.escape(rel) + " 渲染") if zh else ("📄 rendered from " + html.escape(rel))
    disclaimer = DISCLAIMER_ZH if zh else ""
    home = root + ("index.zh.html" if zh else "index.html")
    roadmap = root + ("00-roadmap/roadmap.zh.html" if zh else "00-roadmap/roadmap.html")
    glossary = root + ("assets/glossary.zh.html" if zh else "assets/glossary.html")

    out_html = (
        TEMPLATE
        .replace("{lang}", "zh-CN" if zh else "en")
        .replace("{title}", html.escape(title))
        .replace("{description}", html.escape(description))
        .replace("{root}", root)
        .replace("{langswitch}", html.escape(lang_switch_name(rel)))
        .replace("{module}", html.escape(module_path))
        .replace("{home}", home)
        .replace("{roadmap}", roadmap)
        .replace("{innovations}", root + ("innovations/index.zh.html" if zh else "innovations/index.html"))
        .replace("{glossary}", glossary)
        .replace("{langbtn}", "EN" if zh else "中文")
        .replace("{skip}", "跳到正文" if zh else "Skip to content")
        .replace("{crumbs}", build_crumbs(rel, zh))
        .replace("{badge}", badge)
        .replace("{disclaimer}", disclaimer)
        .replace("{body}", body)
    )
    out_path = os.path.splitext(md_path)[0] + ".html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out_html)
    return out_path


def main():
    # Generate the innovation data file + explainer pages first; module pages read the
    # generated assets/data/innovations.js at runtime.
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import build_innovations
        build_innovations.build_all()
    except Exception as e:
        print(f"innovation page build skipped: {e}")
    md_files = find_md_files()
    init_readme_dirs(md_files)
    count = 0
    for md in md_files:
        try:
            render_file(md)
            count += 1
        except Exception as e:
            print(f"ERROR rendering {md}: {e}")
    print(f"rendered {count} markdown files to HTML")


if __name__ == "__main__":
    main()
