/* Constellation graph — SVG, pan/zoom, filters, drawer, deep links. */
(function () {
  'use strict';
  const M = window.MLLM;
  const D = M && M.data;
  if (!D) return;
  const G = D.graph;
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.getElementById('graph-svg');
  const layer = document.getElementById('graph-layer');
  const drawer = document.getElementById('graph-drawer');
  const tip = document.getElementById('graph-tip');
  const search = document.getElementById('graph-search');
  const $ = (s, el) => (el || document).querySelector(s);
  const $$ = (s, el) => Array.from((el || document).querySelectorAll(s));
  const esc = M.escapeHtml;
  const lang = () => M.state.lang;

  const SHORT = {
    'deepseek-v2': 'V2', 'deepseek-v3': 'V3', 'deepseek-r1': 'R1', 'deepseek-v32': 'V3.2',
    'deepseek-v4': 'V4', 'deepseek-v41': 'V4.1-Flash', 'qwen3': 'Qwen3', 'qwen4': 'Qwen4',
    'nemotron-h': 'Nemotron-H', 'minimax-01': 'M-01', 'minimax-m3': 'M3', 'minimax-m4': 'M4',
    'glm45': 'GLM-4.5', 'glm5': 'GLM-5', 'kimi-k15': 'K1.5', 'kimi-k2': 'K2',
    'kimi-linear': 'Kimi Linear', 'kimi-k25': 'K2.5', 'kimi-k3': 'K3', 'kimi-k31': 'K3.1 Pro',
    'paged-attn': 'PagedAttn', 'radix-attn': 'RadixAttn', 'spec-decoding': 'SpecDecode',
    'gpt-clm': 'GPT / CLM', 'bert-mlm': 'BERT', 'rmsnorm': 'RMSNorm', 'swiglu': 'SwiGLU',
    'gqa': 'GQA', 'moe': 'MoE', 'mamba': 'Mamba', 'attention': 'Attention',
    'chinchilla': 'Chinchilla', 'rlhf': 'RLHF', 'dpo': 'DPO', 'cot': 'CoT'
  };
  const TYPE = {
    found: { color: '#fbbf24', r: 22, label: { en: 'Foundation', zh: '基础' } },
    arch: { color: '#34d399', r: 18, label: { en: 'Component', zh: '组件' } },
    lab: { color: '#f472b6', r: 25, label: { en: 'Lab model', zh: '实验室模型' } },
    train: { color: '#a78bfa', r: 20, label: { en: 'Training', zh: '训练' } },
    serving: { color: '#38bdf8', r: 20, label: { en: 'Serving', zh: '服务' } }
  };
  const LAB_COLOR = Object.fromEntries(D.labs.map((l) => [l.id, l.color]));
  const nodeById = new Map(G.nodes.map((n) => [n.id, n]));
  const ixById = M.ixById;
  const edges = G.edges.filter(([a, b]) => nodeById.has(a) && nodeById.has(b));
  const neighbors = new Map();
  G.nodes.forEach((n) => neighbors.set(n.id, new Set()));
  edges.forEach(([a, b]) => { neighbors.get(a).add(b); neighbors.get(b).add(a); });

  const VW = 1200, VH = 960;
  const transform = { x: 0, y: 100, k: 1 };
  let selected = null, hovered = null, filterLab = 'all', query = '';
  let moved = false;

  function colorOf(n) {
    const ix = ixById.get(n.id);
    if (n.type === 'lab' && ix && LAB_COLOR[ix.lab]) return LAB_COLOR[ix.lab];
    return (TYPE[n.type] || TYPE.arch).color;
  }
  function radiusOf(n) { return (TYPE[n.type] || TYPE.arch).r; }
  function labelOf(n) {
    const ix = ixById.get(n.id);
    return SHORT[n.id] || (ix ? ix.term : n.id);
  }
  function typeLabel(n) { return M.L((TYPE[n.type] || TYPE.arch).label); }
  function matches(n) {
    const ix = ixById.get(n.id);
    if (!ix) return true;
    if (filterLab !== 'all' && ix.lab !== filterLab) return false;
    if (query) {
      const hay = [ix.term, ix.model, ix.category, ix.year, M.L(ix.oneLine), (ix.aliases || []).join(' ')].join(' ').toLowerCase();
      if (!query.split(/\s+/).every((t) => hay.includes(t))) return false;
    }
    return true;
  }

  function buildDefs() {
    const defs = document.createElementNS(ns, 'defs');
    defs.innerHTML =
      '<marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">' +
        '<path d="M0,0 L6,3 L0,6 z" fill="rgba(148,163,184,.6)"></path>' +
      '</marker>' +
      '<filter id="softGlow" x="-60%" y="-60%" width="220%" height="220%">' +
        '<feGaussianBlur stdDeviation="4" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>' +
      '</filter>';
    svg.appendChild(defs);
  }

  function edgePath(a, b) {
    const dx = b.x - a.x, dy = b.y - a.y;
    const mx = (a.x + b.x) / 2 - dy * 0.08;
    const my = (a.y + b.y) / 2 + dx * 0.08;
    return `M ${a.x} ${a.y} Q ${mx} ${my} ${b.x} ${b.y}`;
  }

  function render() {
    buildDefs();
    layer.innerHTML = '';
    const edgeLayer = document.createElementNS(ns, 'g');
    const nodeLayer = document.createElementNS(ns, 'g');
    layer.appendChild(edgeLayer); layer.appendChild(nodeLayer);

    edges.forEach(([aId, bId]) => {
      const a = nodeById.get(aId), b = nodeById.get(bId);
      const p = document.createElementNS(ns, 'path');
      p.setAttribute('d', edgePath(a, b));
      p.setAttribute('class', 'edge');
      p.dataset.from = aId; p.dataset.to = bId;
      edgeLayer.appendChild(p);
    });

    G.nodes.forEach((n) => {
      const ix = ixById.get(n.id);
      const color = colorOf(n), r = radiusOf(n);
      const g = document.createElementNS(ns, 'g');
      g.setAttribute('class', 'node'); g.dataset.id = n.id;
      g.setAttribute('transform', `translate(${n.x},${n.y})`);
      g.setAttribute('tabindex', '0'); g.setAttribute('role', 'button');
      g.setAttribute('aria-label', (ix ? ix.term : n.id) + ' — open details');
      g.style.color = color;

      const halo = document.createElementNS(ns, 'circle');
      halo.setAttribute('class', 'halo'); halo.setAttribute('r', r + 9); halo.setAttribute('fill', color);
      const core = document.createElementNS(ns, 'circle');
      core.setAttribute('class', 'core'); core.setAttribute('r', r); core.setAttribute('fill', color);
      const glass = document.createElementNS(ns, 'circle');
      glass.setAttribute('r', Math.max(3, r * .22)); glass.setAttribute('fill', 'rgba(5,7,13,.5)'); glass.setAttribute('cx', -r * .28); glass.setAttribute('cy', -r * .28);
      const label = document.createElementNS(ns, 'text');
      label.setAttribute('text-anchor', 'middle'); label.setAttribute('y', r + 15);
      label.textContent = labelOf(n);
      g.appendChild(halo); g.appendChild(core); g.appendChild(glass); g.appendChild(label);
      nodeLayer.appendChild(g);

      g.addEventListener('click', (e) => { e.stopPropagation(); if (!moved) openDrawer(n.id); });
      g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openDrawer(n.id); } });
      g.addEventListener('pointerenter', (e) => { hover(n.id, e); });
      g.addEventListener('pointerleave', () => { unhover(); });
      g.addEventListener('pointermove', (e) => { if (tip.classList.contains('show')) placeTip(e.clientX, e.clientY); });
    });
    applyFilter();
    applyTransform();
    applyLang();
  }

  function applyTransform() {
    layer.setAttribute('transform', `translate(${transform.x},${transform.y}) scale(${transform.k})`);
  }

  function highlight(id) {
    const set = new Set(neighbors.get(id) || []);
    set.add(id);
    $$('.node', layer).forEach((g) => g.classList.toggle('dimmed', !set.has(g.dataset.id)));
    $$('.edge', layer).forEach((e) => {
      const on = e.dataset.from === id || e.dataset.to === id;
      e.classList.toggle('highlight', on); e.classList.toggle('dimmed', !on);
    });
  }
  function clearHighlight() {
    $$('.node', layer).forEach((g) => g.classList.remove('dimmed'));
    $$('.edge', layer).forEach((e) => { e.classList.remove('highlight', 'dimmed'); });
  }
  function applyFilter() {
    if (selected || hovered) return;
    $$('.node', layer).forEach((g) => {
      const n = nodeById.get(g.dataset.id);
      g.classList.toggle('dimmed', n ? !matches(n) : false);
    });
    $$('.edge', layer).forEach((e) => {
      const a = nodeById.get(e.dataset.from), b = nodeById.get(e.dataset.to);
      e.classList.toggle('dimmed', !(a && b && matches(a) && matches(b)));
    });
  }

  function placeTip(x, y) {
    const pad = 14;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let left = x + pad, top = y + pad;
    if (left + w > window.innerWidth - 10) left = x - w - pad;
    if (top + h > window.innerHeight - 10) top = y - h - pad;
    tip.style.left = left + 'px'; tip.style.top = top + 'px';
  }
  function hover(id, e) {
    hovered = id;
    highlight(id);
    const ix = ixById.get(id);
    if (ix) {
      tip.innerHTML = '<b>' + esc(ix.term) + '</b><span>' + esc(M.L(ix.oneLine)) + '</span>';
      tip.classList.add('show');
      placeTip(e.clientX, e.clientY);
    }
  }
  function unhover() {
    hovered = null; tip.classList.remove('show');
    if (selected) highlight(selected); else { clearHighlight(); applyFilter(); }
  }

  function openDrawer(id) {
    const ix = ixById.get(id);
    const n = nodeById.get(id);
    if (!ix || !n) return;
    selected = id;
    $$('.node.selected', layer).forEach((x) => x.classList.remove('selected'));
    const g = $$('.node', layer).find((x) => x.dataset.id === id);
    if (g) g.classList.add('selected');
    highlight(id);
    const lab = D.labs.find((l) => l.id === ix.lab);
    const related = (ix.related || []).filter((rid) => nodeById.has(rid)).slice(0, 6);
    drawer.innerHTML =
      '<div class="drawer-head"><div><div class="tag lab">' + esc(lab ? lab.name : typeLabel(n)) + '</div><h2>' + esc(ix.term) + '</h2></div>' +
        '<button class="drawer-close" type="button" aria-label="Close">✕</button></div>' +
      '<div class="drawer-meta"><span class="tag">' + esc(ix.year) + '</span><span class="tag">' + esc(M.categoryLabel(ix.category)) + '</span>' + M.sourceBadge(ix.source) + '</div>' +
      '<p class="drawer-desc">' + esc(M.L(ix.oneLine)) + '</p>' +
      '<p class="drawer-why"><b>' + esc(M.t('why')) + '.</b> ' + esc(M.L(ix.why)) + '</p>' +
      (related.length ? '<div class="drawer-links">' + related.map((rid) => '<button type="button" data-related="' + esc(rid) + '">' + esc(M.ixById.get(rid).term) + '</button>').join('') + '</div>' : '') +
      '<div class="drawer-actions"><a class="btn btn-primary btn-sm" href="' + esc(M.innovationUrl(ix)) + '">' + esc(M.t('explainer')) + ' →</a>' +
        '<a class="btn btn-sm" href="' + esc(M.moduleUrl(ix.module)) + '">' + esc(M.t('moduleLink')) + '</a>' +
        '<button class="btn btn-sm" type="button" data-close-drawer>' + esc(M.t('close')) + '</button></div>';
    drawer.classList.add('open');
    drawer.querySelector('.drawer-close').addEventListener('click', closeDrawer);
    drawer.querySelector('[data-close-drawer]').addEventListener('click', closeDrawer);
    $$('[data-related]', drawer).forEach((b) => b.addEventListener('click', () => openDrawer(b.dataset.related)));
    const url = new URL(location.href);
    url.searchParams.set('node', id);
    history.replaceState(null, '', url);
  }
  function closeDrawer() {
    selected = null; drawer.classList.remove('open');
    clearHighlight(); applyFilter();
    const url = new URL(location.href); url.searchParams.delete('node');
    history.replaceState(null, '', url);
  }

  /* ---------- pan / zoom ---------- */
  function svgPoint(clientX, clientY) {
    const r = svg.getBoundingClientRect();
    return { x: (clientX - r.left) * VW / r.width, y: (clientY - r.top) * VH / r.height };
  }
  function setupPanZoom() {
    const pointers = new Map();
    let start = null, pinch = null;
    svg.addEventListener('pointerdown', (e) => {
      if (e.target.closest('.node')) return;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      svg.setPointerCapture(e.pointerId);
      if (pointers.size === 1) {
        const p = svgPoint(e.clientX, e.clientY);
        start = { x: p.x, y: p.y, tx: transform.x, ty: transform.y }; moved = false;
        svg.classList.add('dragging');
      } else if (pointers.size === 2) {
        const pts = [...pointers.values()];
        pinch = { dist: Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y), k: transform.k, tx: transform.x, ty: transform.y };
      }
    });
    svg.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pointers.size === 2 && pinch) {
        const pts = [...pointers.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        const mid = { x: (pts[0].x + pts[1].x) / 2, y: (pts[0].y + pts[1].y) / 2 };
        const p = svgPoint(mid.x, mid.y);
        const k = Math.max(.45, Math.min(2.8, pinch.k * dist / Math.max(1, pinch.dist)));
        transform.x = p.x - (p.x - pinch.tx) * (k / pinch.k);
        transform.y = p.y - (p.y - pinch.ty) * (k / pinch.k);
        transform.k = k; applyTransform(); moved = true;
        return;
      }
      if (!start) return;
      const p = svgPoint(e.clientX, e.clientY);
      const dx = p.x - start.x, dy = p.y - start.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
      transform.x = start.tx + dx; transform.y = start.ty + dy; applyTransform();
    });
    const end = (e) => {
      pointers.delete(e.pointerId); if (pointers.size < 2) pinch = null;
      if (!pointers.size) { start = null; svg.classList.remove('dragging'); }
    };
    svg.addEventListener('pointerup', end);
    svg.addEventListener('pointercancel', end);
    svg.addEventListener('wheel', (e) => {
      e.preventDefault();
      const p = svgPoint(e.clientX, e.clientY);
      const k = Math.max(.45, Math.min(2.8, transform.k * Math.exp(-e.deltaY * 0.0012)));
      transform.x = p.x - (p.x - transform.x) * (k / transform.k);
      transform.y = p.y - (p.y - transform.y) * (k / transform.k);
      transform.k = k; applyTransform();
    }, { passive: false });
  }

  function fitView() {
    if (window.innerWidth <= 980) {
      const k = 2.0;
      transform.k = k;
      transform.x = 600 - 600 * k;
      transform.y = 470 - 470 * k;
    } else {
      transform.x = 0; transform.y = 100; transform.k = 1;
    }
    applyTransform();
  }
  function resetView() { fitView(); }

  /* ---------- controls / i18n ---------- */
  function buildLabChips() {
    const host = $('#graph-labs');
    if (!host) return;
    host.innerHTML = '<button class="chip" data-lab="all">' + esc(M.t('all')) + '</button>' +
      D.labs.map((l) => '<button class="chip" data-lab="' + esc(l.id) + '"><span class="dot" style="background:' + l.color + '"></span>' + esc(l.name) + '</button>').join('');
    $$('[data-lab]', host).forEach((b) => b.classList.toggle('active', b.dataset.lab === filterLab));
  }
  function buildLegend() {
    const host = $('#graph-legend');
    if (!host) return;
    host.innerHTML = Object.keys(TYPE).map((k) => '<span><i style="background:' + TYPE[k].color + '"></i>' + esc(M.L(TYPE[k].label)) + '</span>').join('');
  }
  function applyLang() {
    document.documentElement.lang = lang() === 'zh' ? 'zh-CN' : 'en';
    M.updateLangChrome();
    buildLabChips(); buildLegend();
    const empty = $('#drawer-empty');
    if (empty) empty.innerHTML = '<b>' + (lang() === 'zh' ? '点击一个节点' : 'Click a node') + '</b>' + (lang() === 'zh' ? '查看它是什么、为何重要，以及连接到什么。拖动平移，滚轮或双指缩放。' : 'See what it is, why it matters, and what it connects to. Drag to pan; scroll or pinch to zoom.');
    if (selected) openDrawer(selected);
    buildLegend();
  }

  document.addEventListener('DOMContentLoaded', () => {
    render();
    fitView();
    setupPanZoom();
    buildLabChips(); buildLegend(); applyLang();

    $('#graph-search')?.addEventListener('input', (e) => { query = e.target.value.trim().toLowerCase(); if (!selected) applyFilter(); });
    document.addEventListener('click', (e) => {
      const lab = e.target.closest('[data-lab]');
      if (lab) {
        filterLab = lab.dataset.lab;
        $$('[data-lab]').forEach((b) => b.classList.toggle('active', b === lab));
        if (!selected) applyFilter();
        return;
      }
      if (e.target.closest('#graph-reset')) { filterLab = 'all'; query = ''; if (search) search.value = ''; buildLabChips(); closeDrawer(); resetView(); applyFilter(); }
      if (e.target.closest('#graph-fit')) resetView();
    });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDrawer(); });
    document.addEventListener('mllm:lang', applyLang);
    const deep = new URLSearchParams(location.search).get('node');
    if (deep && nodeById.has(deep)) setTimeout(() => openDrawer(deep), 200);
  });
})();
