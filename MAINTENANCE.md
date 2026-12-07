# Maintenance & Update Guide

> This curriculum tracks a fast-moving field. New models and papers appear monthly. This guide
> tells a future maintainer (human or AI) **exactly how to add a new paper or model** while
> preserving the curriculum's key property: **every explanation is grounded in the actual paper,
> not inferred.** Follow it when a new model/paper is published.

---

## The one rule that matters most

> **Read the paper first. Then write. Never the reverse.**

Every module's explanation must be traceable to the paper's text (abstract at minimum; key
sections for architectural detail). Where the paper is silent on a detail, the module must *say
so* ("the abstract does not specify X; consult the PDF") rather than infer. The GLM-4.5
correction in this revision — where an earlier version claimed "hybrid attention + MTP" that the
abstract does not support — is the cautionary tale. **Inference presented as fact is the failure
mode this curriculum exists to avoid.**

## When to update

Update when any of these happen:

1. **A covered lab releases a new flagship** (e.g. DeepSeek-V4, Qwen4, GLM-6, Kimi K3).
2. **A new lab with a distinct architectural contribution emerges** (the bar for a new
   `03-lab-architectures/0X-<lab>/` module is: a genuinely novel component or training recipe, not
   just "another good model").
3. **A Phase-2 component paper** introduces a new default (e.g. a successor to FlashAttention, a
   new PE, a new normalizer).
4. **A Phase-4 training/alignment result** reshapes practice (e.g. a DPO successor, a new
   reasoning-RL method).
5. **A claimed innovation is later verified or refuted** by independent reproduction — update the
   "Reproduction / verification notes" section.

## How to add a new paper (step-by-step)

### 1. Verify the paper exists and get the right ArXiv ID
- **Always query the arXiv API** (`https://export.arxiv.org/api/query?id_list=<ID>` or
  `?search_query=ti:"<title>"`) to confirm the ID, title, and authors. Do not trust memory or
  blog posts — IDs are frequently mis-cited (this revision corrected two: Nemotron-4 340B is
  `2406.11704` not `2410.19012`; MiniMax-01 is `2501.08313` not `2501.08661`).
- For HuggingFace-only releases (no arXiv), note this explicitly and treat the model card as the
  primary source, flagging claims as "lab-reported, not paper-verified."

### 2. Read the abstract in full
- Fetch the abstract verbatim from the arXiv API (the `id_list` query returns the full abstract).
- **Read it completely before writing anything.** Note: what does the paper *claim* it
  accomplished? What does it *name* as its mechanism? What is it *silent* on?

### 3. Download the PDF
- Add an entry to `assets/download_papers.sh` (or `assets/download_new_papers.sh`) in the format
  `"arxiv_id  module_subdir  filename.pdf"`, then run it. Verify the download (`head -c 4` should
  be `%PDF`). The script mirrors to both `assets/papers/` and the module's `papers/` folder.

### 4. Write (or extend) the module
Follow the **module template** (see below). Every claim should be attributable to a sentence in
the abstract or PDF. Use inline phrases like *"per the abstract,"* *"the paper states,"*
*"the abstract does not specify X"* to make the grounding visible.

### 5. Update the cross-references
- **Roadmap** (`00-roadmap/roadmap.md`): add the paper to the relevant phase table.
- **Lab evolution paths** (`00-roadmap/lab-evolution-paths.md`): add the model to its lab's
  lineage with its ★ innovation; add/update cross-lab adoption arrows if the paper adopts or
  originates a spreading idea.
- **Lineage SVG** (`assets/svg/lab-lineage.svg`): add a node in the right swimlane at the right
  time position; redraw adoption arrows if needed.
- **Innovation data** (`assets/data/innovations.json`): add/update the innovation record
  (`id`, `term`, aliases, `oneLine`/`why`/`how`/`tradeoffs` in EN+ZH, module, source, related)
  and, for graph visibility, a `graph.nodes` entry + `graph.edges`. The build then regenerates
  `assets/data/innovations.js` and the explainer pages under `innovations/`.
- **Paper index** (`assets/paper_index.md`): add a row.
- **Glossary** (`assets/glossary.md`): add any new term the paper introduces.
- **Main README** (`README.md`): update the repository map if a new directory was added.

### 6. Verify
- Run the link checker (see "Verification commands" below) — 0 broken links required.
- Validate all SVGs are well-formed XML.
- Confirm every new PDF is in both the module folder and `assets/papers/`.
- **Re-run the HTML render build** (see "Rendering modules to HTML" below) so the new module
  gets a rendered `README.html` with the current TOC/pager/annotation runtime.

## Rendering modules to HTML

The curriculum ships a modern multi-page site:

- **Generated:** every `README.html` / `README.zh.html` sibling of a `.md` source, plus the
  `innovations/<id>.html` explainer pages and `assets/data/innovations.js`. These are produced by
  `assets/build_rendered.py` (which calls `assets/build_innovations.py`); **never hand-edit the
  generated HTML or JS**.
- **Hand-written:** `index.html` / `index.zh.html` (the Atlas), `assets/interactive-graph.html`
  (the constellation), `404.html`, and the shared runtime (`assets/site.js`, `assets/doc.js`,
  `assets/atlas.js`, `assets/graph.js`, the CSS files, and `assets/data/innovations.json`).

### The build step

```bash
cd /path/to/ModernLLMLearning
python assets/build_rendered.py
```

This:
- renders every `.md` to a sibling `<name>.html` with the shared `site.css` / `doc.css` design
  system, MathJax for `$...$` and `$$...$$`, Pygments highlighting, and a proper `<main>`;
- adds a sticky topbar (Atlas / Roadmap / Graph / Glossary, search, theme, language), a runtime
  TOC, reading progress, heading permalinks, copy-code buttons and a prev/next module pager;
- injects `assets/data/innovations.js`, `assets/site.js` and `assets/doc.js`. `doc.js` wraps
  canonical innovation terms in `.ix-chip` buttons that open floating cards/pinned margin notes
  from the data file;
- rewrites directory links (`path/to/dir/`) to `path/to/dir/README.html` and `.md` links to
  `.html`, so navigation stays inside the rendered site;
- gives external/PDF links `target="_blank"` via `doc.js` after the body exists.

**Dependencies:** `pip install -r requirements.txt` (or `pip install markdown pygments`).

### When to re-run

- After editing **any** `.md` file (the corresponding `.html` is regenerated).
- After adding a new module (run it once to generate the new `README.html`).
- After adding a new SVG referenced by a module (the `<img src>` is already correct; re-render
  only if you changed the markdown around it).
- After changing `.md` front matter, headings, or a module’s `module` path, because the runtime
  TOC, pager and annotation anchors are derived from the rendered body.

### The innovation data layer

`assets/data/innovations.json` is the **single source of truth** for the Atlas cards, the
constellation graph, the in-reader annotations, and the dedicated explainer pages. Each record
has:

```json
{ "id": "...", "term": "...", "aliases": [], "type": "...", "category": "...",
  "lab": "...", "model": "...", "year": 2026, "module": "...", "source": "...",
  "oneLine": {"en": "...", "zh": "..."}, "why": {"en": "...", "zh": "..."},
  "detail": {"en": "...", "zh": "..."}, "related": [],
  "how": {"en": ["..."], "zh": ["..."]}, "tradeoffs": {"en": ["..."], "zh": ["..."]} }
```

`how` and `tradeoffs` are optional; when absent, the explainer page falls back to `detail`.
`graphNode` is optional and maps an innovation to a graph node ID when they differ.

`source` is one of `arxiv-abstract`, `arxiv-pdf`, `technical-report-pdf`, `model-card`,
`documentation`; the UI renders it as a badge. When adding a model/paper, add or update the
record **and** its `related` edges; keep the description grounded in the same paper/PDF/model
card as the module. The graph data (`graph.nodes` / `graph.edges`) uses the same IDs.

`assets/build_innovations.py` reads the JSON and regenerates:

- `assets/data/innovations.js` (the browser data bundle);
- `innovations/<id>.html` and `<id>.zh.html` — the dedicated explainer pages;
- `innovations/index.html` / `index.zh.html` — the filterable all-innovations index.

The main build calls this automatically.

### The Atlas landing page

`index.html` / `index.zh.html` are hand-written shells, but their cards, timeline, lab lanes and
learning path are rendered at runtime from the generated `assets/data/innovations.js` by
`assets/atlas.js`.
When adding a lab or module, update `labs` / `modules` in the data file; most of the landing page
then updates itself. Update the static hero/CTA copy only when positioning changes.

### The constellation graph

`assets/interactive-graph.html` is now an SVG constellation driven by `assets/graph.js` and
`assets/data/innovations.json` (via the generated `innovations.js`). It supports
pan/zoom/pinch, hover highlights, a detail drawer, lab filters, search, deep links
(`?node=id`) and language switching. To add a model/idea:
1. add an innovation record in `assets/data/innovations.json`;
2. add a `{id, x, y, type}` node in `graph.nodes` and edges in `graph.edges`;
3. keep the node id equal to the innovation id (or set `graphNode`);
4. run `python assets/build_rendered.py` to regenerate the data bundle, explainer pages and
   module HTML.

### GitHub Pages

The repo is GitHub-Pages-ready:

- `.nojekyll` ensures files/folders are served as-is.
- `404.html` is a styled fallback.
- `.github/workflows/pages.yml` installs `requirements.txt`, runs the build, and deploys the
  artifact to Pages on every push to `master`. Enable **Settings → Pages → Build and deployment →
  GitHub Actions** once in the repository.
- All site paths are relative, so the project works at `/ModernLLMLearning/` as well as at a
  custom domain root. Test with `python -m http.server 8000` before pushing.

## Module template (copy this structure)

```markdown
# <Model/Paper name>

> **Module X.Y** · <one-sentence positioning: what this module is and why it's here>

**Paper(s) (local in `./papers/`):**
- <Author> — *<Title>*, <year>. ArXiv [<id>](https://arxiv.org/abs/<id>)
  Local: [`papers/<filename>.pdf`](./papers/<filename>.pdf)

> **Sourcing note.** This module is grounded in the verbatim abstract(s) (read in full before
> writing). Where the abstract is silent on a detail, this module says so explicitly.

---

## TL;DR (from the abstract)
<What the paper claims it accomplished, in 2-3 sentences, attributed to the abstract>

## What it accomplished (per the abstract)
<Bulleted claims, each traceable to an abstract sentence>

## How it works (per the abstract)
<The named mechanisms, exactly as the paper describes them. If the abstract doesn't give a
detail, write "the abstract does not specify X; consult the PDF" — do NOT infer.>

## Architecture diff
<Table: before → after, only for dimensions the abstract/PDF actually addresses>

## Where it sits in the curriculum
<Cross-references to related modules, especially cross-lab adoption>

## Reproduction / verification notes
<What's verifiable, what's self-reported, what's open-weights>

## Related in this repo
<Links to prerequisite and adjacent modules>
```

## Verification commands

```bash
# Check all internal markdown links resolve (should be 0 broken)
cd /path/to/ModernLLMLearning
python -c "
import re, os
broken=0; checked=0
for root,_,files in os.walk('.'):
    if '.git' in root: continue
    for fn in files:
        if not fn.endswith('.md'): continue
        path=os.path.join(root,fn)
        content=open(path,encoding='utf-8').read()
        for m in re.finditer(r'\]\(([^)]+)\)', content):
            link=m.group(1)
            if link.startswith('http') or link.startswith('#'): continue
            target=link.split('#')[0]
            if not target or not (target.endswith('.md') or target.endswith('.svg') or target.endswith('.html')): continue
            checked+=1
            resolved=os.path.normpath(os.path.join(os.path.dirname(path),target))
            if not os.path.exists(resolved): broken+=1; print(f'BROKEN {path}: {link}')
print(f'checked={checked} broken={broken}')
"

# Validate all SVGs are well-formed XML (should be all OK)
for f in assets/svg/*.svg; do python -c "import xml.etree.ElementTree as ET; ET.parse('$f')" && echo "OK $f" || echo "BAD $f"; done

# Count PDFs (master mirror should equal module copies)
echo "master: $(ls assets/papers/*.pdf | wc -l)"
echo "module: $(find . -path '*/papers/*.pdf' | wc -l)"
```

## Bilingual content (EN / 简体中文)

The curriculum is bilingual: every translatable `.md` has a sibling `<name>.zh.md`
(Simplified Chinese). English is **canonical** (the papers are in English); Chinese is a
**translation**, and every rendered ZH page carries an injected disclaimer stating this and that
"on ambiguity, English prevails."

**When adding or editing a module/paper, do BOTH languages** in the same update:

1. Write the English `<name>.md` first (it is the source of truth, grounded in the paper per the
   integrity contract above).
2. Create/update the sibling `<name>.zh.md` to match. Translation conventions:
   - **Technical terms**: Chinese + English/acronym in parens on first use, e.g.
     "多头潜在注意力（MLA）". The acronym or Chinese may be used thereafter.
   - **Keep unchanged across languages**: ArXiv IDs, equations, code blocks, URLs, filenames,
     benchmark numbers, and paper English titles (a Chinese gloss may follow in parens).
   - **Links**: keep the link *target* (path/URL) exactly as in the English source — do **not**
     pre-rewrite paths to `.zh.html`. The build script rewrites links in-language automatically
     (a ZH source's links resolve to `.zh.html` when the `.zh.md` exists, else fall back to `.html`
     — so links to not-yet-translated modules degrade gracefully rather than 404).
   - **Sourcing phrases** translate consistently: "per the abstract"→"据摘要";
     "the paper states"→"论文指出"; "the abstract does not specify X; consult the PDF"→
     "摘要未说明 X；请参阅 PDF"; "self-reported"→"自述（未经第三方验证）";
     "verified via arXiv API"→"经 arXiv API 验证".
   - Do **not** add a translation disclaimer by hand — `build_rendered.py` injects one into every
     rendered ZH page.
3. Re-run `python assets/build_rendered.py` — it renders every `.md` **and** every `.zh.md` to a
   sibling `.html`/`.zh.html` with `<html lang="zh-CN">`, a localized badge, the toggle, and the
   disclaimer.

**The language toggle** (`EN | 中文`, top-right) is present on every rendered page, the Atlas
(`index.html` ↔ `index.zh.html`) and the graph. On document/Atlas pages it navigates to the
sibling page (`data-lang-switch`); on the graph it switches in place via the
`mllm:lang` event. The choice is persisted in `localStorage['mllm_lang']`.

**Bilingual content lives in two places:**
- Markdown/HTML: each `.md` has a `.zh.md` sibling (rendered to `.zh.html`); the Atlas has
  `index.zh.html`.
- Structured data: every `oneLine` / `why` / `detail` in `assets/data/innovations.js` has an
  `{en, zh}` pair; `assets/atlas.js` and `assets/graph.js` read the current language at runtime.
  Adding a graph node or atlas card therefore means adding both EN and ZH fields to the data
  record — not editing a separate `NODES_ZH` map.

> **Translation is a fidelity boundary.** A mistranslated technical claim violates the integrity
> contract as much as an invented one. If unsure how to render a term, keep the English. The
> disclaimer makes clear the English is authoritative.

## Sourcing conventions

Use these phrases to make grounding visible in the text:

| Phrase | When to use |
|---|---|
| *"per the abstract"* | claim is directly stated in the paper abstract |
| *"the paper states"* | claim is from the PDF body |
| *"the abstract does not specify X; consult the PDF"* | detail is missing from the abstract — do NOT infer |
| *"lab-reported, not paper-verified"* | claim is from a model card / blog, no paper |
| *"(verified via arXiv API)"* | the ArXiv ID/title was confirmed against the API |
| **Correction note** | when fixing a previously-wrong claim (see GLM-4.5) |

## What NOT to do

- **Do not infer architectural details** the paper doesn't state (e.g. "it probably uses RoPE"
  when the abstract is silent). State the gap instead.
- **Do not trust ArXiv IDs from memory or secondary sources** — always verify via the API.
- **Do not add a model just because it's new** — the bar is a *distinct architectural or training
  contribution*. A "same recipe, bigger" model gets a line in the lineage, not a full module.
- **Do not remove the "Reproduction / verification notes"** sections — they're the curriculum's
  honesty mechanism.
- **Do not present benchmark numbers without attribution** — always "the paper reports X" or
  "self-reported", never bare "X%".

## Cadence suggestion

- **Quarterly** review: check each covered lab's HuggingFace + arXiv for new flagship papers;
  add new modules/sections per the bar above.
- **On major releases** (new DeepSeek/Qwen/GLM/Kimi/Gemini generation): update within 1–2 weeks,
  following the step-by-step above. **Update both EN and ZH** in the same window (see "Bilingual
  content") so the two languages don't drift.
- **Annually**: re-verify all ArXiv IDs (papers get version-bumped), re-check that "lab-reported"
  claims haven't gained paper backing (and update if so), and spot-audit a few ZH modules against
  their EN source for translation drift.

## The curriculum's integrity contract

This curriculum is useful *only insofar as* its explanations are faithful to the papers. A
reader trusts that "the paper states X" means the paper actually states X. Every inference, gap,
or correction must be visible. **When in doubt, under-claim and flag the gap.** A module that
says "the abstract does not specify this; read the PDF" is more valuable than one that guesses
and is wrong.
