# 维护与更新指南

> 本课程追踪一个快速发展的领域。新模型和新论文每月都会出现。本指南告诉未来的维护者（人或 AI）**如何精确地添加新论文或模型**，同时保持课程的关键特性：**每一处讲解都以论文本身为依据，而非推断。** 当新模型/论文发表时，请遵循本指南。

---

## 最重要的一条规则

> **先读论文。再动笔。绝不反过来。**

每个模块的讲解都必须可追溯到论文文本（至少是摘要；架构细节则需关键章节）。当论文对某个细节避而不谈时，模块必须*明确指出*（"摘要未说明 X；请参阅 PDF"）而不是推断。本次修订中的 GLM-4.5 更正 —— 早期版本声称的"混合注意力 + MTP"并不被摘要支持 —— 就是前车之鉴。**把推断当作事实来呈现，正是本课程要避免的失败模式。**

## 何时更新

当以下任一情况发生时进行更新：

1. **已收录的实验室发布新旗舰**（例如 DeepSeek-V4、Qwen4、GLM-6、Kimi K3）。
2. **出现一个有独特架构贡献的新实验室**（新增 `03-lab-architectures/0X-<lab>/` 模块的门槛是：一个真正新颖的组件或训练配方，而不仅仅是"又一个好模型"）。
3. **第二阶段的某篇组件论文**引入了新的默认做法（例如 FlashAttention 的继任者、新的位置编码（PE）、新的归一化方法）。
4. **第四阶段的某项训练/对齐结果**重塑了实践（例如 DPO 的继任者、新的推理强化学习方法）。
5. **某项声称的创新后来被独立复现验证或反驳** —— 更新"复现 / 验证说明"章节。

## 如何添加新论文（分步指南）

### 1. 验证论文存在并获取正确的 ArXiv ID
- **始终查询 arXiv API**（`https://export.arxiv.org/api/query?id_list=<ID>` 或 `?search_query=ti:"<title>"`）以确认 ID、标题和作者。不要凭记忆或博客文章 —— ID 经常被错误引用（本次修订更正了两处：Nemotron-4 340B 是 `2406.11704` 而非 `2410.19012`；MiniMax-01 是 `2501.08313` 而非 `2501.08661`）。
- 对于仅在 HuggingFace 发布（无 arXiv）的版本，明确注明这一点，并将模型卡视为主要来源，将相关声称标注为"实验室自述，未经论文验证"。

### 2. 完整阅读摘要
- 从 arXiv API 获取逐字的摘要（`id_list` 查询会返回完整摘要）。
- **在动笔之前完整读完。** 注意：论文*声称*自己实现了什么？它把什么*命名为*自己的机制？它对什么*避而不谈*？

### 3. 下载 PDF
- 在 `assets/download_papers.sh`（或 `assets/download_new_papers.sh`）中按 `"arxiv_id  module_subdir  filename.pdf"` 格式添加条目，然后运行它。验证下载（`head -c 4` 应为 `%PDF`）。该脚本会镜像到 `assets/papers/` 和模块的 `papers/` 文件夹两处。

### 4. 编写（或扩展）模块
遵循**模块模板**（见下文）。每一处声称都应能归因到摘要或 PDF 中的某句话。使用内联短语如*"据摘要"*、*"论文指出"*、*"摘要未说明 X"*来让溯源可见。

### 5. 更新交叉引用
- **路线图**（`00-roadmap/roadmap.md`）：将论文添加到相应阶段表中。
- **实验室演进路径**（`00-roadmap/lab-evolution-paths.md`）：将该模型添加到其实验室的谱系中并标注 ★ 创新；如果该论文采纳或首创了一个正在传播的想法，则添加/更新跨实验室采纳箭头。
- **谱系 SVG**（`assets/svg/lab-lineage.svg`）：在正确的泳道、正确的时间位置添加节点；如有需要则重绘采纳箭头。
- **交互式图谱**（`assets/interactive-graph.html`）：在 `NODES` 数组中添加节点，在 `EDGES` 数组中添加边。
- **论文索引**（`assets/paper_index.md`）：添加一行。
- **术语表**（`assets/glossary.md`）：添加该论文引入的任何新术语。
- **主 README**（`README.md`）：如果新增了目录，则更新仓库地图。

### 6. 验证
- 运行链接检查器（见下文"验证命令"）—— 要求 0 个断链。
- 验证所有 SVG 都是格式良好的 XML。
- 确认每个新 PDF 同时存在于模块文件夹和 `assets/papers/` 中。
- **重新运行 HTML 渲染构建**（见下文"将模块渲染为 HTML"），以便新模块获得渲染后的 `README.html` 并出现在交互式图谱的模态查看器中。

## 双语内容（EN / 简体中文）

本课程是双语的：每个可翻译的 `.md` 都有一个同级的 `<name>.zh.md`（简体中文）。英文是**权威版本**（论文是英文的）；中文是**翻译**，每个渲染后的中文页面都会注入一段声明，说明这一点以及"如有歧义，以英文为准"。

**添加或编辑模块/论文时，在同一更新中兼顾两种语言：**

1. 先写英文 `<name>.md`（它是事实来源，按上述诚信契约以论文为依据）。
2. 创建/更新同级 `<name>.zh.md` 使之匹配。翻译约定：
   - **技术术语**：首次使用时给中文 + 英文/缩写，例如"多头潜在注意力（MLA）"。之后可用中文或缩写。
   - **跨语言保持不变**：ArXiv ID、公式、代码块、URL、文件名、基准数字、论文英文标题（可在括号中附中文意译）。
   - **链接**：保持链接*目标*（路径/URL）与英文源完全一致 —— **切勿**手动把路径改写成 `.zh.html`。构建脚本会自动按语言重写链接（中文源里的链接在对应 `.zh.md` 存在时解析为 `.zh.html`，否则回退到 `.html` —— 因此指向尚未翻译模块的链接会优雅降级而非 404）。
   - **溯源短语**统一翻译："per the abstract"→"据摘要"；"the paper states"→"论文指出"；"the abstract does not specify X; consult the PDF"→"摘要未说明 X；请参阅 PDF"；"self-reported"→"自述（未经第三方验证）"；"verified via arXiv API"→"经 arXiv API 验证"。
   - **切勿**手动添加翻译声明 —— `build_rendered.py` 会为每个渲染的中文页面注入一段。
3. 重新运行 `python assets/build_rendered.py` —— 它会把每个 `.md` **和**每个 `.zh.md` 渲染为同级的 `.html`/`.zh.html`，并设置 `<html lang="zh-CN">`、本地化的徽章、语言切换和声明。

**语言切换**（`EN | 中文`，右上角）会注入到每个渲染页面、落地页（`index.html` ↔ `index.zh.html`）和交互式图谱中。它切换当前页面的 `.html`↔`.zh.html` 后缀，并把选择持久化到 `localStorage['mllm_lang']`（在 http(s) 下有尽力而为的自动重定向；在 `file://` 下仅支持手动切换）。

**手写的 HTML**（`index.html`、`assets/interactive-graph.html`）不是生成的 —— 需手动维护两种语言。交互式图谱把每个节点的中文翻译存在 `NODES_ZH` 映射中（对任何未翻译的节点回退到英文），因此新增图谱节点意味着同时添加英文 `desc`/`links` 和一个 `NODES_ZH[id]` 条目。

> **翻译是一道保真边界。** 一个被错误翻译的技术声称，与一个编造的声称一样违反诚信契约。如果拿不准某个术语如何翻译，保留英文。声明已明确英文是权威版本。

## 将模块渲染为 HTML

本课程为每个 `.md` 文档提供渲染后的独立 HTML 页面，外加 `index.html` 落地页和 `assets/interactive-graph.html` 中的模态查看器。这些都是**生成的** —— 切勿手动编辑 `.html`；编辑 `.md` 并重新运行构建。

### 构建步骤

```bash
cd /path/to/ModernLLMLearning
python assets/build_rendered.py
```

该脚本会：
- 将每个 `.md`（README.md、roadmap.md、glossary.md、paper_index.md、MAINTENANCE.md 等）渲染为同级的 `<name>.html`，附带类 GitHub 的 CSS、MathJax（用于 `$...$` 和 `$$...$$` 数学公式）、Pygments 语法高亮和内联 SVG 图解；
- 将目录链接（`path/to/dir/`）重写为 `path/to/dir/README.html`，将 `.md` 链接重写为 `.html`，使模块间的导航保持在渲染查看器生态内；
- 使 PDF 和外部链接在新标签页中打开。

**依赖：** `pip install markdown pygments`（`markdown` 库；Pygments 通常已存在）。

### 何时重新运行
- 编辑**任一** `.md` 文件后（对应的 `.html` 会重新生成）。
- 新增模块后（运行一次以生成新的 `README.html`）。
- 新增模块引用的 SVG 后（`<img src>` 已经正确；仅当修改了其周围的 markdown 时才需重新渲染）。

### 交互式图谱 + 模态查看器

`assets/interactive-graph.html` 在**页面内模态 iframe** 中打开模块（点击节点 → "Open module (rendered)"）。该模态会加载模块的 `README.html`。如果你新增一个模块：
1. 将其节点添加到 `NODES` 数组，并将一条边添加到 `EDGES`；
2. 将其路径添加到 `moduleMap` 对象；
3. 重新运行 `python assets/build_rendered.py`，使 `README.html` 存在以供 iframe 加载。

### 落地页

`index.html`（仓库根目录）是面向人类的入口 —— 一个深色主题的网格，包含所有模块并链接到其渲染后的 `README.html`。它是手写的（非生成），当新增阶段或实验室时应予以更新。

## 模块模板（复制此结构）

```markdown
# <模型/论文名>

> **模块 X.Y** · <一句话定位：本模块是什么以及为何在此>

**论文（本地位于 `./papers/`）：**
- <作者> — *<标题>*，<年份>。ArXiv [<id>](https://arxiv.org/abs/<id>)
  本地：[`papers/<filename>.pdf`](./papers/<filename>.pdf)

> **溯源说明。** 本模块以逐字摘要为依据（写作前已完整阅读）。当摘要对某个细节避而不谈时，本模块会明确指出。

---

## TL;DR（据摘要）
<论文声称自己实现了什么，2–3 句话，归因到摘要>

## 它实现了什么（据摘要）
<条目化的声称，每条可追溯到摘要中的某句话>

## 工作原理（据摘要）
<被点名的机制，严格按照论文的描述。如果摘要未给出某个细节，就写"摘要未说明 X；请参阅 PDF" —— 切勿推断。>

## 架构差异
<表格：之前 → 之后，仅针对摘要/PDF 实际涉及的那些维度>

## 在课程中的位置
<指向相关模块的交叉引用，尤其是跨实验室采纳>

## 复现 / 验证说明
<哪些可验证、哪些是自述、哪些是开放权重>

## 本仓库中的相关内容
<指向前置模块和相邻模块的链接>
```

## 验证命令

```bash
# 检查所有内部 markdown 链接是否可达（应为 0 个断链）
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

# 验证所有 SVG 都是格式良好的 XML（应全部 OK）
for f in assets/svg/*.svg; do python -c "import xml.etree.ElementTree as ET; ET.parse('$f')" && echo "OK $f" || echo "BAD $f"; done

# 统计 PDF 数量（主镜像应与各模块副本数量相等）
echo "master: $(ls assets/papers/*.pdf | wc -l)"
echo "module: $(find . -path '*/papers/*.pdf' | wc -l)"
```

## 溯源约定

使用这些短语让溯源在文本中可见：

| 短语 | 何时使用 |
|---|---|
| *"据摘要"* | 声称直接见于论文摘要 |
| *"论文指出"* | 声称来自 PDF 正文 |
| *"摘要未说明 X；请参阅 PDF"* | 摘要中缺失该细节 —— 切勿推断 |
| *"实验室自述，未经论文验证"* | 声称来自模型卡 / 博客，无论文 |
| *"（经 arXiv API 验证）"* | ArXiv ID/标题已对照 API 确认 |
| **更正说明** | 修正先前错误的声称时（参见 GLM-4.5） |

## 不要做的事

- **不要推断论文未陈述的架构细节**（例如当摘要避而不谈时说"它可能用了 RoPE"）。应陈述这一空白。
- **不要凭记忆或二手来源信任 ArXiv ID** —— 始终通过 API 验证。
- **不要仅仅因为模型很新就添加** —— 门槛是*独特的架构或训练贡献*。"相同配方、更大规模"的模型只在谱系中占一行，而非一整个模块。
- **不要删除"复现 / 验证说明"章节** —— 它们是课程的诚信机制。
- **不要在没有归因的情况下呈现基准数字** —— 始终用"论文报告 X"或"自述（未经第三方验证）"，绝不使用光秃秃的"X%"。

## 节奏建议

- **每季度**评审：检查每个已收录实验室的 HuggingFace + arXiv 是否有新旗舰论文；按上述门槛新增模块/章节。
- **重大发布时**（新的 DeepSeek/Qwen/GLM/Kimi/Gemini 世代）：在 1–2 周内更新，遵循上述分步指南。**在同一窗口内兼顾英文与中文**（见"双语内容"），以免两种语言产生漂移。
- **每年**：重新验证所有 ArXiv ID（论文会被版本升级），重新检查"实验室自述"的声称是否已获得论文支持（若有则更新），并抽查若干中文模块与英文源是否出现翻译漂移。

## 课程的诚信契约

本课程之所以有用，*仅在于*其讲解忠实于论文。读者信任"论文指出 X"意味着论文确实指出了 X。每一处推断、空白或更正都必须可见。**有疑虑时，宁可少声称并标注空白。** 一个说"摘要未说明此点；请阅读 PDF"的模块，比一个瞎猜且猜错的模块更有价值。
