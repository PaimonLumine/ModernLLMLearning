#!/usr/bin/env python3
"""Render every Markdown doc in the curriculum to a standalone, nicely-styled HTML page.

For each README.md (and other .md docs) we write a sibling <name>.html (README.md -> README.html)
with:
  - GitHub-like CSS, responsive, dark code blocks
  - MathJax (renders $...$ and $$...$$) loaded from CDN
  - Pygments syntax highlighting for fenced code blocks
  - SVG diagrams referenced as <img> resolve correctly (HTML is co-located with the .md)
  - PDF links and external links open in a new tab (target=_blank)
  - links to module directories (ending in /) are rewritten to that dir's README.html, so
    navigating between modules stays inside the rendered-viewer ecosystem

Bilingual (EN / 简体中文) support:
  - Each <name>.zh.md is rendered to <name>.zh.html (alongside the EN <name>.html).
  - In a ZH source, links are rewritten in-language: a dir link -> README.zh.html if that dir has
    a README.zh.md, else README.html (graceful fallback to EN during incremental roll-out); a .md
    link -> the .zh.html counterpart if it exists, else .html. EN sources keep EN links.
  - <html lang> is zh-CN for ZH, en for EN; the "rendered from" badge is localized; ZH pages get
    a translation disclaimer injected after the badge.
  - A language toggle (EN | 中文) with localStorage persistence + best-effort auto-redirect is
    injected into every rendered page.

Run:  python assets/build_rendered.py
Re-run any time a .md changes (idempotent; overwrites the .html).
"""
import os
import re
import html
import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Directories whose .md files we render. We skip papers/ (PDFs) and the generated .html.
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
# We need to know which directories contain a README.md / README.zh.md, and which .zh.md files
# exist, so links can be rewritten (in-language for ZH sources) to the right .html target.
README_DIRS = set()        # repo-relative dir paths (with trailing /) that have README.md
ZH_README_DIRS = set()     # repo-relative dir paths (with trailing /) that have README.zh.md
ZH_MD_FILES = set()        # repo-relative paths of every .zh.md file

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
    """Resolve a relative href (as written in the markdown) to a repo-relative path."""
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
    """True if the .zh.md counterpart of a repo-relative .md path exists."""
    if repo_rel_md.endswith(".md"):
        return (repo_rel_md[:-3] + ".zh.md") in ZH_MD_FILES
    return False

def rewrite_links(md_text, file_dir, zh):
    """Rewrite markdown links/images so the rendered HTML navigates correctly.

    - [text](path/to/dir/)  -> dir's README(.zh).html (in-language for ZH, EN fallback)
    - [text](path/file.md)  -> path/file(.zh).html (in-language for ZH, EN fallback)
    - images (.svg) are left as-is (they resolve relative to the co-located HTML)
    """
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
            # directory link -> README(.zh).html if it has one
            repo_rel_dir = resolve(base, file_dir)
            if zh and (repo_rel_dir + "/" in ZH_README_DIRS or repo_rel_dir in ZH_README_DIRS):
                new_base = base + "README.zh.html"
            elif repo_rel_dir + "/" in README_DIRS or repo_rel_dir in README_DIRS:
                new_base = base + "README.html"
        elif base.endswith(".md"):
            # sibling .md link -> .html (or .zh.html in-language, if the .zh.md exists)
            repo_rel = resolve(base, file_dir)
            if zh and zh_html_exists(repo_rel):
                new_base = base[:-3] + ".zh.html"
            else:
                new_base = base[:-3] + ".html"
        # images: leave as-is (already correct relative path)
        new_url = new_base + (("#" + anchor) if anchor else "")
        return f"{bang}[{label}]({new_url})"

    return link_re.sub(repl, md_text)

# ---- HTML template ----------------------------------------------------------
CSS = """
:root {
  --bg: #fbfbfa; --surface: #ffffff; --text: #1b1b1b; --muted: #5c6670;
  --border: #e6e7ea; --accent: #2563eb; --accent-soft: #eef4ff;
  --code-bg: #f2f3f5; --pre-bg: #0d1117; --pre-text: #e6edf3;
  --quote-bg: #f6f8fa; --quote-border: #c9d0d8;
  --header-bg: rgba(251,251,250,.82); --shadow: 0 1px 2px rgba(0,0,0,.05);
  --radius: 10px;
}
[data-theme="dark"] {
  --bg: #0e1116; --surface: #161b22; --text: #e6edf3; --muted: #8b949e;
  --border: #262c36; --accent: #58a6ff; --accent-soft: #16223a;
  --code-bg: #1c2128; --pre-bg: #0d1117; --pre-text: #e6edf3;
  --quote-bg: #15191f; --quote-border: #30363d;
  --header-bg: rgba(14,17,22,.82); --shadow: 0 1px 2px rgba(0,0,0,.3);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0; padding: 72px 24px 96px;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  font-size: 16.5px; line-height: 1.75; color: var(--text); background: var(--bg);
  max-width: 820px; margin-left: auto; margin-right: auto;
  -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
}
a { color: var(--accent); text-decoration: none; transition: color .12s; }
a:hover { text-decoration: underline; }
h1, h2, h3, h4, h5 { line-height: 1.25; margin-top: 1.9em; margin-bottom: .6em; font-weight: 680; letter-spacing: -0.01em; scroll-margin-top: 72px; }
h1 { font-size: 2.05em; border-bottom: 1px solid var(--border); padding-bottom: .35em; margin-top: .4em; }
h2 { font-size: 1.5em; border-bottom: 1px solid var(--border); padding-bottom: .3em; }
h3 { font-size: 1.2em; }
p, ul, ol, blockquote, table, pre { margin: 0 0 1.05em; }
ul, ol { padding-left: 1.6em; }
li { margin: .3em 0; }
blockquote {
  margin: 1.2em 0; padding: .7em 1.1em; color: var(--muted);
  background: var(--quote-bg); border-left: 4px solid var(--quote-border); border-radius: 6px;
}
blockquote p { margin: .35em 0; }
code {
  font-family: ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace;
  font-size: .86em; background: var(--code-bg); padding: .14em .42em; border-radius: 5px;
}
pre {
  background: var(--pre-bg); color: var(--pre-text); padding: 16px 18px; border-radius: var(--radius);
  overflow-x: auto; line-height: 1.55; box-shadow: var(--shadow);
}
pre code { background: none; padding: 0; font-size: .85em; color: inherit; }
table { border-collapse: collapse; width: 100%; display: block; overflow-x: auto; border-radius: var(--radius); }
th, td { border: 1px solid var(--border); padding: 8px 13px; text-align: left; vertical-align: top; }
th { background: var(--quote-bg); font-weight: 680; }
tr:nth-child(2n) td { background: var(--accent-soft); }
img, svg { max-width: 100%; height: auto; display: block; margin: 1.2em auto; border-radius: var(--radius); }
hr { border: none; border-top: 1px solid var(--border); margin: 2.2em 0; }
strong { font-weight: 680; }
/* sticky header: breadcrumb + toggles */
.sitebar {
  position: sticky; top: 0; z-index: 50; height: 52px; display: flex; align-items: center;
  gap: 14px; padding: 0 18px; margin: 0 -24px 24px;
  background: var(--header-bg); backdrop-filter: saturate(180%) blur(10px);
  -webkit-backdrop-filter: saturate(180%) blur(10px);
  border-bottom: 1px solid var(--border);
}
.sitebar .crumbs { flex: 1; font-size: 13px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sitebar .crumbs a { color: var(--muted); }
.sitebar .crumbs a:hover { color: var(--accent); }
.sitebar .crumbs .sep { margin: 0 7px; opacity: .5; }
.sitebar .crumbs .cur { color: var(--text); font-weight: 600; }
.sitebar .tbtn {
  font-size: 12.5px; font-weight: 600; cursor: pointer; user-select: none;
  background: var(--surface); color: var(--text); border: 1px solid var(--border);
  border-radius: 999px; padding: 4px 12px; transition: border-color .12s, color .12s;
}
.sitebar .tbtn:hover { border-color: var(--accent); color: var(--accent); }
.sitebar .tbtn.lang { background: var(--accent-soft); color: var(--accent); border-color: transparent; }
.badge { display:inline-block; font-size:12px; color:var(--muted); background:var(--surface);
  border:1px solid var(--border); border-radius: 999px; padding: 2px 11px; margin-bottom: 14px; }
"""

# Injected at the top of ZH pages (after the badge) — translation disclaimer.
DISCLAIMER_ZH = (
    '<blockquote style="border-left:4px solid #d0a93a;background:var(--quote-bg);color:var(--muted);">'
    '<p><strong>ℹ️ 翻译说明</strong>：本页为英文原版的<strong>简体中文翻译</strong>，仅供学习参考。'
    '论文原文均为英文，<strong>英文版本为权威来源</strong>；如遇歧义以英文为准。'
    '技术术语首次出现时保留英文原文。</p></blockquote>'
)

# Sticky header (breadcrumb + theme toggle + lang toggle), theme persistence, lang persistence,
# best-effort auto-redirect (http(s) only; file:// uses toggles only). Substituted as a literal
# value so its single braces are not processed by str.format.
HEADER_JS = """
<header class="sitebar">
  <div class="crumbs" id="crumbs">{crumbs}</div>
  <button class="tbtn" id="themebtn" title="Toggle theme">☾</button>
  <button class="tbtn lang" id="langbtn">中文</button>
</header>
<script>
(function(){
  var curZh = window.location.pathname.indexOf('.zh.html') !== -1;
  /* ---- theme: persist mllm_theme; default to prefers-color-scheme ---- */
  var root = document.documentElement;
  var stored = localStorage.getItem('mllm_theme');
  var dark = stored ? stored === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
  root.setAttribute('data-theme', dark ? 'dark' : 'light');
  var tb = document.getElementById('themebtn');
  tb.textContent = dark ? '☀' : '☾';
  tb.onclick = function(){
    dark = !dark; root.setAttribute('data-theme', dark ? 'dark' : 'light');
    tb.textContent = dark ? '☀' : '☾';
    localStorage.setItem('mllm_theme', dark ? 'dark' : 'light');
  };
  /* ---- lang toggle + persistence + best-effort auto-redirect ---- */
  var lb = document.getElementById('langbtn');
  function sibling(url){
    if (url.indexOf('.zh.html') !== -1) return url.replace('.zh.html', '.html');
    if (/\\.html$/.test(url)) return url.replace(/\\.html$/, '.zh.html');
    return null;
  }
  lb.textContent = curZh ? 'EN' : '中文';
  lb.onclick = function(e){
    e.preventDefault();
    var sib = sibling(window.location.href);
    if (sib) { localStorage.setItem('mllm_lang', curZh ? 'en' : 'zh'); window.location.href = sib; }
  };
  if (location.protocol.indexOf('http') === 0) {
    var pref = localStorage.getItem('mllm_lang');
    if (pref && ((pref === 'zh' && !curZh) || (pref === 'en' && curZh))) {
      var sib = sibling(window.location.href);
      if (sib) fetch(sib, {method:'HEAD'}).then(function(r){ if (r.ok) window.location.replace(sib); }).catch(function(){});
    }
  }
  /* PDF / external links open in a new tab */
  document.querySelectorAll('a').forEach(function(a){
    var h = a.getAttribute('href') || '';
    if (h.endsWith('.pdf') || h.indexOf('http://') === 0 || h.indexOf('https://') === 0 || h.indexOf('mailto:') === 0){
      a.setAttribute('target','_blank'); a.setAttribute('rel','noopener');
    }
  });
})();
</script>
"""

def build_crumbs(rel, zh):
    """Pre-render the breadcrumb HTML for a repo-relative source path.

    Each ancestor dir links to its README(.zh).html only if one exists there
    (so dirs like assets/, which have no README, render as plain text, not 404s).
    """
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

TEMPLATE = """<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>{css}</style>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [['$','$'],['\\\\(','\\\\)']], displayMath: [['$$','$$'],['\\\\[','\\\\]']] }},
  svg: {{ fontCache: 'global' }},
  options: {{ skipHtmlTags: ['script','noscript','style','textarea','pre','code'] }}
}};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>
</head>
<body>
{header}
<span class="badge">{badge}</span>
{disclaimer}
{body}
</body>
</html>
"""

def render_file(md_path):
    rel = rel_from_root(md_path)
    file_dir = os.path.dirname(rel)
    zh = is_zh_source(rel)
    with open(md_path, encoding="utf-8") as f:
        text = f.read()
    text = rewrite_links(text, file_dir, zh)
    body = markdown.markdown(
        text,
        extensions=["extra", "tables", "fenced_code", "codehilite", "sane_lists", "toc"],
        extension_configs={"codehilite": {"guess_lang": False}},
    )
    title = os.path.splitext(os.path.basename(rel))[0]
    badge = ("📄 由 " + html.escape(rel) + " 渲染") if zh else ("📄 rendered from " + html.escape(rel))
    disclaimer = DISCLAIMER_ZH if zh else ""
    # NOTE: build the page with str.replace, NOT str.format — rendered markdown bodies (e.g.
    # code-block contents in paper_index.md) can contain '{...}' that .format mis-parses as a
    # conversion specifier, raising ValueError. Only the MathJax <script> block legitimately
    # uses literal braces, and it lives inside TEMPLATE which we never feed to .format either.
    out_html = (
        TEMPLATE
        .replace("{lang}", "zh-CN" if zh else "en")
        .replace("{title}", html.escape(title))
        .replace("{css}", CSS + PYGMENTS_CSS)
        .replace("{header}", HEADER_JS.replace("{crumbs}", build_crumbs(rel, zh)))
        .replace("{badge}", badge)
        .replace("{disclaimer}", disclaimer)
        .replace("{body}", body)
    )
    out_path = os.path.splitext(md_path)[0] + ".html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out_html)
    return out_path

# minimal pygments tango-ish CSS for the dark pre blocks
PYGMENTS_CSS = """
pre code { background: none; }
.codehilite .err { color: #f97583; }
.codehilite .k, .codehilite .kd, .codehilite .kn { color: #ff7b72; }
.codehilite .s, .codehilite .s1, .codehilite .s2 { color: #a5d6ff; }
.codehilite .n, .codehilite .nx { color: #e6edf3; }
.codehilite .c, .codehilite .cm { color: #8b949e; font-style: italic; }
.codehilite .o { color: #ff7b72; }
.codehilite .mi, .codehilite .mf { color: #79c0ff; }
.codehilite .nb, .codehilite .bp { color: #d2a8ff; }
.codehilite .nf { color: #d2a8ff; }
.codehilite .p { color: #e6edf3; }
"""

def main():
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
