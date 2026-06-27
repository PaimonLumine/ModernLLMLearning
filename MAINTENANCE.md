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
- **Interactive graph** (`assets/interactive-graph.html`): add a node to the `NODES` array and
  edges to the `EDGES` array.
- **Paper index** (`assets/paper_index.md`): add a row.
- **Glossary** (`assets/glossary.md`): add any new term the paper introduces.
- **Main README** (`README.md`): update the repository map if a new directory was added.

### 6. Verify
- Run the link checker (see "Verification commands" below) — 0 broken links required.
- Validate all SVGs are well-formed XML.
- Confirm every new PDF is in both the module folder and `assets/papers/`.
- **Re-run the HTML render build** (see "Rendering modules to HTML" below) so the new module
  gets a rendered `README.html` and appears in the interactive graph's modal viewer.

## Rendering modules to HTML

The curriculum ships rendered, standalone HTML pages for every `.md` doc, plus an `index.html`
landing page and a modal viewer in `assets/interactive-graph.html`. These are **generated** —
never hand-edit the `.html`; edit the `.md` and re-run the build.

### The build step

```bash
cd /path/to/ModernLLMLearning
python assets/build_rendered.py
```

This:
- renders every `.md` (README.md, roadmap.md, glossary.md, paper_index.md, MAINTENANCE.md, etc.)
  to a sibling `<name>.html` with GitHub-like CSS, MathJax (for `$...$` and `$$...$$` math),
  Pygments syntax highlighting, and inline SVG diagrams;
- rewrites directory links (`path/to/dir/`) to `path/to/dir/README.html` and `.md` links to
  `.html`, so navigating between modules stays in the rendered-viewer ecosystem;
- makes PDF and external links open in a new tab.

**Dependencies:** `pip install markdown pygments` (the `markdown` library; Pygments is usually
already present).

### When to re-run

- After editing **any** `.md` file (the corresponding `.html` is regenerated).
- After adding a new module (run it once to generate the new `README.html`).
- After adding a new SVG referenced by a module (the `<img src>` is already correct; re-render
  only if you changed the markdown around it).

### The interactive graph + modal viewer

`assets/interactive-graph.html` opens modules in an **in-page modal iframe** (click a node →
"Open module (rendered)"). The modal loads the module's `README.html`. If you add a new module:
1. add its node to the `NODES` array and an edge to `EDGES`;
2. add its path to the `moduleMap` object;
3. re-run `python assets/build_rendered.py` so `README.html` exists for the iframe to load.

### The landing page

`index.html` (repo root) is the human-friendly entry point — a dark-themed grid of all modules
linking to their rendered `README.html`. It's hand-written (not generated) and should be updated
when a new phase or lab is added.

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

**The language toggle** (`EN | 中文`, top-right) is injected into every rendered page, the landing
page (`index.html` ↔ `index.zh.html`), and the interactive graph. It swaps the current page's
`.html`↔`.zh.html` suffix and persists the choice in `localStorage['mllm_lang']` (with a
best-effort auto-redirect under http(s); on `file://` it is toggle-only).

**Hand-written HTML** (`index.html`, `assets/interactive-graph.html`) is not generated — maintain
both languages there by hand. The interactive graph stores per-node ZH translations in a
`NODES_ZH` map (with EN fallback for any untranslated node), so adding a graph node means adding
both an EN `desc`/`links` and a `NODES_ZH[id]` entry.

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
