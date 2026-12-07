/* Module reader enhancements: TOC, heading anchors, prev/next, annotations. */
(function () {
  'use strict';
  const M = window.MLLM;
  const D = M && M.data;
  const article = document.getElementById('article');
  if (!article || !D) return;
  const $ = (s, el) => (el || document).querySelector(s);
  const $$ = (s, el) => Array.from((el || document).querySelectorAll(s));
  const lang = () => (M.state.lang === 'zh' ? 'zh' : 'en');

  /* ---------- target=_blank for external / PDF links ---------- */
  $$('a[href]', article).forEach((a) => {
    const href = a.getAttribute('href') || '';
    if (/^(https?:|mailto:)/.test(href) || /\.pdf($|\?)/i.test(href)) {
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
    }
  });

  /* ---------- heading IDs + permalinks ---------- */
  const used = new Set();
  function slug(text, i) {
    let s = String(text).toLowerCase().trim()
      .replace(/[^\w\u4e00-\u9fff]+/g, '-').replace(/^-+|-+$/g, '');
    if (!s) s = 'section-' + (i + 1);
    let base = s, n = 2;
    while (used.has(s)) s = base + '-' + n++;
    used.add(s);
    return s;
  }
  const headings = $$('h2, h3', article);
  headings.forEach((h, i) => {
    if (!h.id) h.id = slug(h.textContent, i);
    used.add(h.id);
    if (!h.querySelector('.heading-anchor')) {
      const a = document.createElement('a');
      a.className = 'heading-anchor'; a.href = '#' + h.id; a.textContent = '#';
      a.setAttribute('aria-label', 'Permalink to this section');
      h.appendChild(a);
    }
  });

  /* ---------- desktop TOC ---------- */
  const toc = document.getElementById('doc-toc');
  if (toc) {
    const label = lang() === 'zh' ? '本页目录' : 'On this page';
    toc.innerHTML = '<p class="toc-label">' + label + '</p>' + headings.map((h) =>
      '<a href="#' + h.id + '" class="' + (h.tagName === 'H3' ? 'h3' : '') + '" data-target="' + h.id + '">' + M.escapeHtml(h.textContent.replace(/#$/, '').trim()) + '</a>'
    ).join('');
    const links = $$('a', toc);
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver((entries) => {
        entries.forEach((en) => {
          if (!en.isIntersecting) return;
          links.forEach((a) => a.classList.toggle('active', a.dataset.target === en.target.id));
        });
      }, { rootMargin: '-80px 0px -68% 0px', threshold: 0 });
      headings.forEach((h) => io.observe(h));
    }
  }

  /* ---------- mobile TOC ---------- */
  if (headings.length) {
    const details = document.createElement('details');
    details.className = 'doc-toc-mobile';
    details.innerHTML = '<summary>' + (lang() === 'zh' ? '本页目录' : 'On this page') + '</summary><nav>' +
      headings.map((h) => '<a href="#' + h.id + '" class="' + (h.tagName === 'H3' ? 'h3' : '') + '">' + M.escapeHtml(h.textContent.replace(/#$/, '').trim()) + '</a>').join('') + '</nav>';
    article.parentNode.insertBefore(details, article);
  }

  /* ---------- prev / next module ---------- */
  const pager = document.getElementById('doc-pager');
  const modulePath = document.body.dataset.module || '';
  if (pager && modulePath) {
    const idx = D.modules.findIndex((m) => m.path === modulePath);
    if (idx >= 0) {
      const prev = D.modules[idx - 1], next = D.modules[idx + 1];
      const prevLabel = lang() === 'zh' ? '上一个' : 'Previous';
      const nextLabel = lang() === 'zh' ? '下一个' : 'Next';
      pager.innerHTML =
        (prev ? '<a href="' + M.moduleUrl(prev.path) + '" class="prev"><span class="dir">' + prevLabel + '</span><span class="title">' + M.escapeHtml(prev.id + ' · ' + prev.title) + '</span></a>' : '<span></span>') +
        (next ? '<a href="' + M.moduleUrl(next.path) + '" class="next"><span class="dir">' + nextLabel + '</span><span class="title">' + M.escapeHtml(next.id + ' · ' + next.title) + '</span></a>' : '<span></span>');
    }
  }

  /* ---------- innovation annotation engine ---------- */
  const blocked = 'a, code, pre, h1, h2, h3, h4, h5, h6, button, script, style, textarea, .badge, .ix-chip, .doc-crumbs, .doc-toc-mobile, .doc-pager';
  const terms = [];
  D.innovations.forEach((ix) => {
    const names = [ix.term].concat(ix.aliases || []);
    names.forEach((name) => {
      if (!name || name.length < 3) return;
      terms.push({ id: ix.id, name, lower: name.toLowerCase() });
    });
  });
  terms.sort((a, b) => b.name.length - a.name.length);
  const seen = new Set();
  let chipCount = 0;
  const MAX_CHIPS = 70;

  function regexFor(name) {
    const esc = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const pre = /^[A-Za-z0-9]/.test(name) ? '(?<![A-Za-z0-9])' : '';
    const post = /[A-Za-z0-9]$/.test(name) ? '(?![A-Za-z0-9])' : '';
    try { return new RegExp(pre + esc + post, 'i'); } catch (_) { return null; }
  }
  const termRegex = terms.map((t) => ({ ...t, re: regexFor(t.name) })).filter((t) => t.re);

  const walker = document.createTreeWalker(article, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      if (!node.nodeValue || !node.nodeValue.trim()) return NodeFilter.FILTER_REJECT;
      const p = node.parentElement;
      if (!p || p.closest(blocked)) return NodeFilter.FILTER_REJECT;
      return NodeFilter.FILTER_ACCEPT;
    }
  });
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);

  nodes.forEach((node) => {
    if (chipCount >= MAX_CHIPS) return;
    const text = node.nodeValue;
    let best = null;
    for (const t of termRegex) {
      if (seen.has(t.id)) continue;
      const m = t.re.exec(text);
      if (m && (!best || m.index < best.index || (m.index === best.index && m[0].length > best.match.length))) {
        best = { ...t, index: m.index, match: m[0] };
      }
    }
    if (!best) return;
    seen.add(best.id); chipCount++;
    const before = text.slice(0, best.index);
    const after = text.slice(best.index + best.match.length);
    const frag = document.createDocumentFragment();
    if (before) frag.appendChild(document.createTextNode(before));
    const btn = document.createElement('button');
    btn.type = 'button'; btn.className = 'ix-chip'; btn.dataset.ix = best.id;
    btn.textContent = best.match;
    btn.setAttribute('aria-label', M.ixById.get(best.id).term + ' — open explanation');
    frag.appendChild(btn);
    if (after) frag.appendChild(document.createTextNode(after));
    node.parentNode.replaceChild(frag, node);
  });

  let hoverTimer = 0;
  article.addEventListener('mouseover', (e) => {
    const chip = e.target.closest('.ix-chip');
    if (!chip) return;
    clearTimeout(hoverTimer);
    hoverTimer = setTimeout(() => { if (document.contains(chip)) M.openInnovation(chip.dataset.ix, chip); }, 120);
  });
  article.addEventListener('mouseout', (e) => {
    const chip = e.target.closest('.ix-chip');
    if (!chip) return;
    clearTimeout(hoverTimer);
    if (M.hidePopover) M.hidePopover();
  });
  article.addEventListener('click', (e) => {
    const chip = e.target.closest('.ix-chip');
    if (!chip) return;
    e.preventDefault();
    M.openInnovation(chip.dataset.ix, chip, { pinned: true, force: true });
  });
  article.addEventListener('focusin', (e) => {
    const chip = e.target.closest('.ix-chip');
    if (chip) M.openInnovation(chip.dataset.ix, chip);
  });
})();
