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
# We need to know which directories contain a README.md, so links to those dirs
# can be rewritten to README.html.
README_DIRS = set()  # repo-relative dir paths (with trailing /) that have README.md

def rel_from_root(path):
    return os.path.relpath(path, ROOT).replace("\\", "/")

def init_readme_dirs(md_files):
    for f in md_files:
        r = rel_from_root(f)
        if os.path.basename(r) == "README.md":
            d = os.path.dirname(r)
            README_DIRS.add(d + "/" if d else "")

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

def rewrite_links(md_text, file_dir):
    """Rewrite markdown links/images so the rendered HTML navigates correctly.

    - [text](path/to/dir/)         -> [text](path/to/dir/README.html)   (if README.md exists there)
    - [text](path/file.md)         -> [text](path/file.html)
    - images (.svg) are left as-is (they resolve relative to the co-located HTML)
    """
    link_re = re.compile(r'(?P<bang>!)?\[(?P<label>[^\]]*)\]\((?P<url>[^)\s]+)(?:\s+"[^"]*")?\)')

    def repl(m):
        bang = m.group("bang") or ""  # optional group returns None when absent
        label = m.group("label")
        url = m.group("url")
        if url.startswith(("http://", "https://", "#", "mailto:")):
            return m.group(0)
        # strip anchor
        base, _, anchor = url.partition("#")
        new_base = base
        if base.endswith("/"):
            # directory link -> README.html if it has a README.md
            repo_rel_dir = resolve(base, file_dir)
            if repo_rel_dir + "/" in README_DIRS or repo_rel_dir in README_DIRS:
                new_base = base + "README.html"
        elif base.endswith(".md"):
            # rewrite sibling .md link to .html (only for files we render)
            new_base = base[:-3] + ".html"
        # images: leave as-is (already correct relative path)
        new_url = new_base + (("#" + anchor) if anchor else "")
        return f"{bang}[{label}]({new_url})"

    return link_re.sub(repl, md_text)

# ---- HTML template ----------------------------------------------------------
CSS = """
* { box-sizing: border-box; }
body {
  margin: 0; padding: 32px 24px 80px;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
  font-size: 16px; line-height: 1.7; color: #1f2328; background: #ffffff;
  max-width: 980px; margin: 0 auto;
}
a { color: #0969da; text-decoration: none; }
a:hover { text-decoration: underline; }
h1, h2, h3, h4, h5 { line-height: 1.25; margin-top: 1.8em; margin-bottom: 0.6em; font-weight: 650; }
h1 { font-size: 2em; border-bottom: 1px solid #d0d7de; padding-bottom: .3em; margin-top: .5em; }
h2 { font-size: 1.5em; border-bottom: 1px solid #d8dee4; padding-bottom: .3em; }
h3 { font-size: 1.2em; }
p, ul, ol, blockquote, table, pre { margin: 0 0 1em; }
ul, ol { padding-left: 2em; }
li { margin: .25em 0; }
blockquote {
  margin: 1em 0; padding: .6em 1em; color: #57606a;
  background: #f6f8fa; border-left: 4px solid #d0d7de; border-radius: 4px;
}
blockquote p { margin: .3em 0; }
code {
  font-family: ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace;
  font-size: .88em; background: #eff1f3; padding: .15em .4em; border-radius: 4px;
}
pre {
  background: #0d1117; color: #e6edf3; padding: 16px; border-radius: 8px;
  overflow-x: auto; line-height: 1.5;
}
pre code { background: none; padding: 0; font-size: .85em; color: inherit; }
table { border-collapse: collapse; width: 100%; display: block; overflow-x: auto; }
th, td { border: 1px solid #d0d7de; padding: 6px 13px; text-align: left; vertical-align: top; }
th { background: #f6f8fa; font-weight: 650; }
tr:nth-child(2n) td { background: #fbfcfd; }
img, svg { max-width: 100%; height: auto; display: block; margin: 1em auto; }
hr { border: none; border-top: 2px solid #d0d7de; margin: 2em 0; }
strong { font-weight: 680; }
/* iframe-friendly: no fixed header, content flows. A subtle top badge. */
.badge {
  display:inline-block; font-size:12px; color:#57606a; background:#f6f8fa;
  border:1px solid #d0d7de; border-radius: 999px; padding: 2px 10px; margin-bottom: 8px;
}
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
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
<span class="badge">📄 rendered from {src}</span>
{body}
<script>
// make PDF and external links open in a new tab; keep internal module links in-frame
document.querySelectorAll('a').forEach(function(a){{
  var h = a.getAttribute('href') || '';
  if (h.endsWith('.pdf') || h.startsWith('http://') || h.startsWith('https://') || h.startsWith('mailto:')){{
    a.setAttribute('target','_blank'); a.setAttribute('rel','noopener');
  }}
}});
</script>
</body>
</html>
"""

def render_file(md_path):
    rel = rel_from_root(md_path)
    file_dir = os.path.dirname(rel)
    with open(md_path, encoding="utf-8") as f:
        text = f.read()
    text = rewrite_links(text, file_dir)
    body = markdown.markdown(
        text,
        extensions=["extra", "tables", "fenced_code", "codehilite", "sane_lists", "toc"],
        extension_configs={"codehilite": {"guess_lang": False}},
    )
    # codehilite needs pygments CSS; inject a compact pygments style if missing
    title = os.path.splitext(os.path.basename(rel))[0]
    out_html = TEMPLATE.format(
        title=html.escape(title),
        css=CSS + PYGMENTS_CSS,
        src=html.escape(rel),
        body=body,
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
