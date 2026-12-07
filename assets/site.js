/* ModernLLMLearning — shared site runtime.
 * Vanilla JS. Provides theme/language chrome, the innovation popover engine,
 * the command palette, reveal-on-scroll and small utilities.
 * Expects window.MLLM_DATA from assets/data/innovations.js.
 */
(function () {
  'use strict';
  const D = window.MLLM_DATA || { innovations: [], modules: [], labs: [], graph: { nodes: [], edges: [] } };
  const root = (document.body && document.body.dataset.root) || '';
  const $ = (s, el) => (el || document).querySelector(s);
  const $$ = (s, el) => Array.from((el || document).querySelectorAll(s));
  const escapeHtml = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const I18N = {
    en: {
      search: 'Search innovations, modules…', searchShort: 'Search',
      why: 'Why it matters', read: 'Read in module', explainer: 'Open explainer', moduleLink: 'Module', pin: 'Pin note', close: 'Close',
      related: 'Related', source: 'Source', all: 'All', noResults: 'No matches. Try a lab, model or concept.',
      innovation: 'Innovation', module: 'Module', copy: 'Copy', copied: 'Copied',
      openModule: 'Open module', theme: 'Toggle theme', lang: '中文', pinned: 'Pinned note',
      hint: '↑↓ to move · Enter to open · Esc to close', results: 'results'
    },
    zh: {
      search: '搜索创新、模块……', searchShort: '搜索',
      why: '为何重要', read: '在模块中阅读', explainer: '打开详解', moduleLink: '模块', pin: '钉住卡片', close: '关闭',
      related: '相关', source: '来源', all: '全部', noResults: '没有匹配项。试试实验室、模型或概念。',
      innovation: '创新', module: '模块', copy: '复制', copied: '已复制',
      openModule: '打开模块', theme: '切换主题', lang: 'EN', pinned: '已钉住',
      hint: '↑↓ 移动 · Enter 打开 · Esc 关闭', results: '条结果'
    }
  };

  const pageLang = document.documentElement.lang === 'zh-CN' ? 'zh' : 'en';
  const storedLang = localStorage.getItem('mllm_lang');
  const pageType = document.body && document.body.dataset.page;
  const state = {
    lang: (pageType === 'doc' || pageType === 'atlas' || pageType === 'innovation') ? pageLang : (storedLang === 'zh' ? 'zh' : (storedLang === 'en' ? 'en' : pageLang)),
    theme: localStorage.getItem('mllm_theme') || 'dark'
  };
  const t = (key) => I18N[state.lang][key] || I18N.en[key] || key;
  const L = (obj) => obj ? (obj[state.lang] || obj.en || '') : '';
  const ixById = new Map(D.innovations.map((x) => [x.id, x]));
  const moduleById = new Map(D.modules.map((x) => [x.path, x]));
  const sourceLabels = {
    'arxiv-abstract': { en: 'arXiv abstract', zh: 'arXiv 摘要' },
    'arxiv-pdf': { en: 'paper + PDF', zh: '论文 + PDF' },
    'technical-report-pdf': { en: 'technical report', zh: '技术报告' },
    'model-card': { en: 'model card', zh: '模型卡' },
    'documentation': { en: 'documentation', zh: '文档' }
  };

  function applyTheme(theme) {
    state.theme = theme || state.theme;
    document.documentElement.setAttribute('data-theme', state.theme);
    $$('[data-theme-toggle]').forEach((b) => {
      b.textContent = state.theme === 'dark' ? '☀' : '☾';
      b.setAttribute('aria-label', t('theme'));
      b.title = t('theme');
    });
  }
  function toggleTheme() {
    applyTheme(state.theme === 'dark' ? 'light' : 'dark');
    localStorage.setItem('mllm_theme', state.theme);
  }

  function updateLangChrome() {
    $$('[data-lang-toggle]').forEach((b) => {
      b.textContent = state.lang === 'zh' ? 'EN' : '中文';
      b.setAttribute('title', state.lang === 'zh' ? 'English' : '简体中文');
    });
    document.documentElement.lang = state.lang === 'zh' ? 'zh-CN' : 'en';
  }
  function toggleLang() {
    const target = document.body && document.body.dataset.langSwitch;
    if (target) { window.location.href = target; return; }
    state.lang = state.lang === 'zh' ? 'en' : 'zh';
    localStorage.setItem('mllm_lang', state.lang);
    updateLangChrome();
    document.dispatchEvent(new CustomEvent('mllm:lang', { detail: state.lang }));
  }

  function moduleUrl(path) {
    return root + String(path || '').replace(/\/+$/, '') + '/README' + (state.lang === 'zh' ? '.zh.html' : '.html');
  }
  function innovationUrl(ix) {
    const inInnovations = /\/innovations\//.test(window.location.pathname);
    const base = inInnovations ? '' : root + 'innovations/';
    return base + encodeURIComponent(ix.id) + (state.lang === 'zh' ? '.zh.html' : '.html');
  }
  function sourceBadge(source) {
    const label = sourceLabels[source] || sourceLabels.documentation;
    return '<span class="badge source-' + escapeHtml(source) + '">' + escapeHtml(L(label)) + '</span>';
  }

  const CATEGORY_LABELS = {
    attention: { en: 'Attention', zh: '注意力' },
    architecture: { en: 'Architecture', zh: '架构' },
    pretraining: { en: 'Pretraining', zh: '预训练' },
    position: { en: 'Position', zh: '位置编码' },
    moe: { en: 'MoE', zh: 'MoE' },
    efficiency: { en: 'Efficiency', zh: '效率' },
    scale: { en: 'Scale', zh: '规模' },
    multimodal: { en: 'Multimodal', zh: '多模态' },
    reasoning: { en: 'Reasoning', zh: '推理' },
    alignment: { en: 'Alignment', zh: '对齐' },
    agentic: { en: 'Agentic', zh: '智能体' },
    'post-training': { en: 'Post-training', zh: '后训练' },
    optimizer: { en: 'Optimizer', zh: '优化器' },
    rl: { en: 'RL', zh: '强化学习' },
    training: { en: 'Training', zh: '训练' },
    serving: { en: 'Serving', zh: '服务' }
  };
  function categoryLabel(cat) {
    const c = CATEGORY_LABELS[cat];
    return c ? (c[state.lang] || c.en) : (cat || '');
  }

  function labName(id) {
    const lab = D.labs.find((x) => x.id === id);
    return lab ? lab.name : escapeHtml(id || '');
  }

  /* ---------------- innovation popover ---------------- */
  let pop = null;
  let popIx = null;
  let popPinned = false;
  let hideTimer = 0;
  let lastAnchor = null;

  function ensurePop() {
    if (pop) return pop;
    pop = document.createElement('div');
    pop.className = 'ix-pop';
    pop.setAttribute('role', 'dialog');
    pop.setAttribute('aria-modal', 'false');
    pop.hidden = true;
    pop.addEventListener('mouseenter', () => clearTimeout(hideTimer));
    pop.addEventListener('mouseleave', () => { if (!popPinned) scheduleHide(); });
    pop.addEventListener('click', (e) => {
      const close = e.target.closest('.ix-close');
      if (close) { closePopover(); return; }
      const pin = e.target.closest('[data-pin]');
      if (pin) { popPinned = !popPinned; pop.classList.toggle('pinned', popPinned); pin.textContent = popPinned ? t('pinned') : t('pin'); return; }
      const rel = e.target.closest('[data-ix-related]');
      if (rel) { openInnovation(rel.dataset.ixRelated, lastAnchor, { pinned: true }); }
    });
    document.body.appendChild(pop);
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closePopover(); });
    document.addEventListener('pointerdown', (e) => {
      if (!pop || pop.hidden) return;
      if (pop.contains(e.target)) return;
      if (lastAnchor && lastAnchor.contains && lastAnchor.contains(e.target)) return;
      if (e.target.closest && e.target.closest('.ix-chip')) return;
      closePopover();
    }, true);
    window.addEventListener('resize', () => { if (pop && !pop.hidden) positionPop(lastAnchor); });
    return pop;
  }

  function fillPop(ix) {
    const p = ensurePop();
    const model = ix.model ? '<span class="tag lab">' + escapeHtml(ix.model) + '</span>' : '';
    const year = ix.year ? '<span class="tag">' + escapeHtml(ix.year) + '</span>' : '';
    const cats = ix.category ? '<span class="tag">' + escapeHtml(categoryLabel(ix.category)) + '</span>' : '';
    const related = (ix.related || []).filter((id) => ixById.has(id)).slice(0, 5)
      .map((id) => '<button type="button" data-ix-related="' + escapeHtml(id) + '">' + escapeHtml(ixById.get(id).term) + '</button>').join('');
    p.innerHTML =
      '<button class="ix-close" type="button" aria-label="' + escapeHtml(t('close')) + '">✕</button>' +
      '<div class="ix-term">' + escapeHtml(ix.term) + '</div>' +
      '<div class="ix-meta">' + model + year + cats + sourceBadge(ix.source) + '</div>' +
      '<p class="ix-line">' + escapeHtml(L(ix.oneLine)) + '</p>' +
      '<p class="ix-why"><strong>' + escapeHtml(t('why')) + '.</strong> ' + escapeHtml(L(ix.why)) + '</p>' +
      (related ? '<div class="ix-related">' + related + '</div>' : '') +
      '<div class="ix-actions">' +
        '<a class="btn btn-primary btn-sm" href="' + escapeHtml(innovationUrl(ix)) + '">' + escapeHtml(t('explainer')) + ' →</a>' +
        '<a class="btn btn-sm" href="' + escapeHtml(moduleUrl(ix.module)) + '">' + escapeHtml(t('moduleLink')) + '</a>' +
        '<button class="btn btn-sm" type="button" data-pin>' + escapeHtml(t('pin')) + '</button>' +
      '</div>';
    pop.classList.toggle('pinned', popPinned);
  }

  function positionPop(anchor) {
    if (!pop || !anchor) return;
    const r = anchor.getBoundingClientRect ? anchor.getBoundingClientRect() : { left: window.innerWidth / 2, right: window.innerWidth / 2, top: window.innerHeight / 2, bottom: window.innerHeight / 2, width: 0, height: 0 };
    const pr = pop.getBoundingClientRect();
    const gap = 10;
    const vw = window.innerWidth, vh = window.innerHeight;
    const mobile = vw <= 820;
    if (mobile) {
      pop.dataset.placement = 'sheet';
      pop.style.left = '12px'; pop.style.right = '12px'; pop.style.bottom = '12px'; pop.style.top = 'auto';
      return;
    }
    let left = r.left + r.width / 2 - pr.width / 2;
    left = Math.max(12, Math.min(left, vw - pr.width - 12));
    let top = r.top - pr.height - gap;
    let placement = 'above';
    if (top < 12) { top = r.bottom + gap; placement = 'below'; }
    if (top + pr.height > vh - 12) top = Math.max(12, vh - pr.height - 12);
    pop.dataset.placement = placement;
    pop.style.left = left + 'px'; pop.style.top = top + 'px'; pop.style.right = 'auto'; pop.style.bottom = 'auto';
    pop.style.setProperty('--arrow-left', Math.max(18, Math.min(pr.width - 28, r.left + r.width / 2 - left - 5)) + 'px');
  }

  function openInnovation(id, anchor, opts) {
    const ix = ixById.get(id);
    if (!ix) return;
    const p = ensurePop();
    if (popIx && popIx.id === id && !p.hidden && !(opts && opts.force)) { if (opts && opts.pinned) { popPinned = true; p.classList.add('pinned'); } return; }
    popIx = ix; lastAnchor = anchor || null;
    popPinned = !!(opts && opts.pinned);
    fillPop(ix);
    p.hidden = false;
    p.style.visibility = 'hidden';
    positionPop(anchor || document.body);
    p.style.visibility = '';
    $$('.ix-chip.active').forEach((c) => c.classList.remove('active'));
    if (anchor && anchor.classList) anchor.classList.add('active');
    document.dispatchEvent(new CustomEvent('mllm:ix-open', { detail: ix.id }));
  }
  function closePopover() {
    if (!pop) return;
    pop.hidden = true; popIx = null; popPinned = false;
    $$('.ix-chip.active').forEach((c) => c.classList.remove('active'));
    document.dispatchEvent(new CustomEvent('mllm:ix-close'));
  }
  function scheduleHide() {
    clearTimeout(hideTimer);
    hideTimer = setTimeout(() => { if (!popPinned) closePopover(); }, 220);
  }

  /* ---------------- command palette ---------------- */
  let palette = null, paletteInput = null, paletteResults = null, paletteItems = [], paletteIndex = 0;

  function searchIndex() {
    const rows = [];
    D.innovations.forEach((ix) => {
      rows.push({
        kind: 'innovation', id: ix.id, ix,
        title: ix.term, sub: [ix.model, categoryLabel(ix.category), String(ix.year)].filter(Boolean).join(' · '),
        hay: [ix.term, ix.model, ix.category, ix.year, L(ix.oneLine), L(ix.why), (ix.aliases || []).join(' '), labName(ix.lab)].join(' ').toLowerCase()
      });
    });
    D.modules.forEach((m) => {
      rows.push({
        kind: 'module', path: m.path,
        title: m.id + ' · ' + m.title, sub: L(m.desc),
        hay: [m.id, m.title, L(m.desc), m.path].join(' ').toLowerCase()
      });
    });
    return rows;
  }
  const SEARCH_ROWS = searchIndex();

  function ensurePalette() {
    if (palette) return palette;
    palette = document.createElement('div');
    palette.className = 'palette-backdrop';
    palette.innerHTML =
      '<div class="palette" role="dialog" aria-modal="true" aria-label="' + escapeHtml(t('search')) + '">' +
        '<input type="search" autocomplete="off" spellcheck="false" placeholder="' + escapeHtml(t('search')) + '">' +
        '<div class="palette-results"></div>' +
        '<div class="palette-hint"><span>' + escapeHtml(t('hint')) + '</span><span style="margin-left:auto">Esc</span></div>' +
      '</div>';
    document.body.appendChild(palette);
    paletteInput = $('input', palette); paletteResults = $('.palette-results', palette);
    palette.addEventListener('pointerdown', (e) => { if (e.target === palette) closePalette(); });
    paletteInput.addEventListener('input', () => renderPalette(paletteInput.value));
    paletteInput.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown') { e.preventDefault(); paletteIndex = Math.min(paletteIndex + 1, paletteItems.length - 1); paintPalette(); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); paletteIndex = Math.max(paletteIndex - 1, 0); paintPalette(); }
      else if (e.key === 'Enter') { e.preventDefault(); activatePalette(); }
      else if (e.key === 'Escape') { closePalette(); }
    });
    paletteResults.addEventListener('click', (e) => {
      const item = e.target.closest('.palette-item');
      if (!item) return;
      paletteIndex = Number(item.dataset.index) || 0;
      activatePalette();
    });
    return palette;
  }
  function renderPalette(q) {
    const query = (q || '').trim().toLowerCase();
    let rows = SEARCH_ROWS;
    if (query) {
      const terms = query.split(/\s+/).filter(Boolean);
      rows = rows.map((r) => {
        let score = 0;
        terms.forEach((term) => {
          if (r.title.toLowerCase().includes(term)) score += 6;
          if (r.hay.includes(term)) score += 2;
        });
        return { r, score };
      }).filter((x) => x.score > 0).sort((a, b) => b.score - a.score).map((x) => x.r);
    }
    paletteItems = rows.slice(0, 14); paletteIndex = 0;
    if (!paletteItems.length) {
      paletteResults.innerHTML = '<div class="palette-empty">' + escapeHtml(t('noResults')) + '</div>';
      return;
    }
    paletteResults.innerHTML = paletteItems.map((r, i) =>
      '<button class="palette-item' + (i === 0 ? ' active' : '') + '" type="button" data-index="' + i + '">' +
        '<span class="tag ' + (r.kind === 'innovation' ? 'lab' : '') + '">' + escapeHtml(r.kind === 'innovation' ? t('innovation') : t('module')) + '</span>' +
        '<span class="pi-main"><span class="pi-title">' + escapeHtml(r.title) + '</span><span class="pi-sub">' + escapeHtml(r.sub || '') + '</span></span>' +
        '<span class="arrow">↗</span>' +
      '</button>').join('');
  }
  function paintPalette() {
    $$('.palette-item', paletteResults).forEach((el, i) => el.classList.toggle('active', i === paletteIndex));
    const cur = $$('.palette-item', paletteResults)[paletteIndex];
    if (cur) cur.scrollIntoView({ block: 'nearest' });
  }
  function activatePalette() {
    const row = paletteItems[paletteIndex];
    if (!row) return;
    closePalette();
    if (row.kind === 'module') { window.location.href = moduleUrl(row.path); return; }
    if (row.ix) {
      if (document.body.dataset.page === 'doc') {
        // Prefer the module page that documents this innovation.
        window.location.href = innovationUrl(row.ix) + '?ix=' + encodeURIComponent(row.ix.id);
      } else {
        const anchor = { getBoundingClientRect: () => ({ left: window.innerWidth / 2, right: window.innerWidth / 2, top: window.innerHeight / 2, bottom: window.innerHeight / 2, width: 0, height: 0 }) };
        openInnovation(row.ix.id, anchor, { pinned: true, force: true });
      }
    }
  }
  function openPalette() {
    ensurePalette();
    palette.classList.add('open');
    paletteInput.value = '';
    renderPalette('');
    setTimeout(() => paletteInput.focus(), 20);
  }
  function closePalette() { if (palette) palette.classList.remove('open'); }

  /* ---------------- misc ---------------- */
  let toastEl = null;
  function toast(msg) {
    if (!toastEl) { toastEl = document.createElement('div'); toastEl.className = 'toast'; document.body.appendChild(toastEl); }
    toastEl.textContent = msg; toastEl.classList.add('show');
    clearTimeout(toastEl._t); toastEl._t = setTimeout(() => toastEl.classList.remove('show'), 1800);
  }

  function initChrome() {
    applyTheme(state.theme);
    updateLangChrome();
    $$('[data-theme-toggle]').forEach((b) => b.addEventListener('click', toggleTheme));
    $$('[data-lang-toggle]').forEach((b) => b.addEventListener('click', toggleLang));
    $$('[data-search-open]').forEach((b) => b.addEventListener('click', openPalette));
    document.addEventListener('keydown', (e) => {
      const tag = (e.target && e.target.tagName || '').toLowerCase();
      const typing = tag === 'input' || tag === 'textarea' || (e.target && e.target.isContentEditable);
      if ((e.key === 'k' || e.key === 'K') && (e.metaKey || e.ctrlKey)) { e.preventDefault(); openPalette(); }
      else if (e.key === '/' && !typing) { e.preventDefault(); openPalette(); }
    });
    const prog = $('.read-progress');
    if (prog) {
      const update = () => {
        const h = document.documentElement.scrollHeight - window.innerHeight;
        prog.style.width = (h > 0 ? Math.min(100, (window.scrollY / h) * 100) : 0) + '%';
      };
      window.addEventListener('scroll', update, { passive: true }); update();
    }
  }

  function initReveal() {
    const els = $$('.reveal');
    if (!els.length) return;
    if (!('IntersectionObserver' in window)) { els.forEach((e) => e.classList.add('in')); return; }
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => { if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); } });
    }, { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
    els.forEach((e) => io.observe(e));
  }

  function initCodeCopy() {
    $$('.doc pre').forEach((pre) => {
      if (pre.querySelector('.copy-code')) return;
      const btn = document.createElement('button');
      btn.className = 'copy-code'; btn.type = 'button'; btn.textContent = t('copy');
      btn.addEventListener('click', async () => {
        const code = pre.querySelector('code');
        try { await navigator.clipboard.writeText(code ? code.innerText : pre.innerText); btn.textContent = t('copied'); toast(t('copied')); }
        catch (_) { toast('Clipboard unavailable'); }
        setTimeout(() => { btn.textContent = t('copy'); }, 1400);
      });
      pre.appendChild(btn);
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    initChrome(); initReveal(); initCodeCopy();
    const params = new URLSearchParams(location.search);
    const ix = params.get('ix');
    if (ix && ixById.has(ix)) setTimeout(() => openInnovation(ix, document.body, { pinned: true, force: true }), 260);
  });

  window.MLLM = {
    data: D, state, t, L, escapeHtml, ixById, moduleById, sourceLabels, labName,
    applyTheme, toggleTheme, toggleLang, updateLangChrome,
    moduleUrl, innovationUrl, sourceBadge, categoryLabel,
    openInnovation, closePopover, hidePopover: scheduleHide, openPalette, closePalette, toast,
    initReveal
  };
})();
