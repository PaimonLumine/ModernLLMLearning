/* Atlas landing page — renders the innovation explorer from MLLM_DATA. */
(function () {
  'use strict';
  const D = window.MLLM_DATA;
  if (!D) return;
  const M = window.MLLM;
  const $ = (s, el) => (el || document).querySelector(s);
  const $$ = (s, el) => Array.from((el || document).querySelectorAll(s));
  const L = (o) => M.L(o);
  const esc = M.escapeHtml;
  const state = { lab: 'all', year: 'all', type: 'all', q: '' };

  const typeLabel = {
    component: { en: 'Component', zh: '组件' },
    model: { en: 'Model', zh: '模型' },
    training: { en: 'Training', zh: '训练' },
    serving: { en: 'Serving', zh: '服务' }
  };

  function labOf(id) { return D.labs.find((l) => l.id === id); }
  function moduleOf(ix) { return D.modules.find((m) => m.path === ix.module); }
  function sourceLabel(s) { return L(M.sourceLabels[s] || M.sourceLabels.documentation); }

  function card(ix) {
    const lab = labOf(ix.lab);
    return '<article class="card ix-card reveal" data-ix="' + esc(ix.id) + '" tabindex="0" role="button" aria-label="' + esc(ix.term) + '">' +
      '<div class="meta">' +
        (lab ? '<span class="chip" style="color:' + lab.color + ';border-color:' + lab.color + '33"><span class="dot" style="background:' + lab.color + '"></span>' + esc(lab.name) + '</span>' : '') +
        '<span class="tag">' + esc(ix.year) + '</span>' +
        '<span class="badge source-' + esc(ix.source) + '">' + esc(sourceLabel(ix.source)) + '</span>' +
      '</div>' +
      '<h3 class="ix-name">' + esc(ix.term) + '</h3>' +
      '<p class="ix-desc">' + esc(L(ix.oneLine)) + '</p>' +
      '<div class="ix-foot">' +
        '<span class="tag">' + esc(L(typeLabel[ix.type] || typeLabel.component)) + '</span>' +
        '<a href="' + esc(M.innovationUrl(ix)) + '" data-module-link>' + (M.state.lang === 'zh' ? '详解 →' : 'Explainer →') + '</a>' +
      '</div>' +
    '</article>';
  }

  function renderFeatured() {
    const host = $('#frontier-grid');
    if (!host) return;
    const ids = ['deepseek-v41', 'qwen4', 'minimax-m4', 'kimi-k31'];
    host.innerHTML = ids.map((id) => {
      const ix = M.ixById.get(id);
      if (!ix) return '';
      const lab = labOf(ix.lab);
      return '<article class="card feature-card reveal" data-ix="' + esc(ix.id) + '" tabindex="0" role="button">' +
        '<div class="card-top"><span class="num">2026 · frontier</span><span class="badge source-' + esc(ix.source) + '">' + esc(sourceLabel(ix.source)) + '</span></div>' +
        '<h3 class="term">' + esc(ix.term) + '</h3>' +
        '<p class="one-line">' + esc(L(ix.oneLine)) + '</p>' +
        '<p class="why"><b>' + esc(M.t('why')) + '.</b> ' + esc(L(ix.why)) + '</p>' +
        '<div class="ix-foot"><span class="chip" style="color:' + (lab ? lab.color : 'var(--accent)') + '">' + esc(lab ? lab.name : '') + '</span><a href="' + esc(M.innovationUrl(ix)) + '" data-module-link style="font-size:11.5px;color:var(--muted)">' + (M.state.lang === 'zh' ? '详解 →' : 'Explainer →') + '</a></div>' +
      '</article>';
    }).join('');
    M.initReveal && M.initReveal();
  }

  function buildFilters() {
    const labs = $('#filter-labs');
    if (labs) labs.innerHTML = '<button class="chip active" data-filter="lab" data-value="all">' + esc(M.t('all')) + '</button>' +
      D.labs.map((l) => '<button class="chip" data-filter="lab" data-value="' + esc(l.id) + '" style="--c:' + l.color + '"><span class="dot" style="background:' + l.color + '"></span>' + esc(l.name) + '</button>').join('');

    const years = [...new Set(D.innovations.map((x) => x.year))].sort();
    const ys = $('#filter-years');
    if (ys) ys.innerHTML = '<button class="chip active" data-filter="year" data-value="all">' + esc(M.t('all')) + '</button>' +
      years.map((y) => '<button class="chip" data-filter="year" data-value="' + y + '">' + y + '</button>').join('');

    const types = $('#filter-types');
    if (types) types.innerHTML = '<button class="chip active" data-filter="type" data-value="all">' + esc(M.t('all')) + '</button>' +
      Object.keys(typeLabel).map((k) => '<button class="chip" data-filter="type" data-value="' + k + '">' + esc(L(typeLabel[k])) + '</button>').join('');
    buildActiveFilters();
  }

  function filtered() {
    const q = state.q.trim().toLowerCase();
    return D.innovations.filter((ix) => {
      if (state.lab !== 'all' && ix.lab !== state.lab) return false;
      if (state.year !== 'all' && String(ix.year) !== String(state.year)) return false;
      if (state.type !== 'all' && ix.type !== state.type) return false;
      if (!q) return true;
      const hay = [ix.term, ix.model, ix.category, ix.year, L(ix.oneLine), L(ix.why), (ix.aliases || []).join(' '), ix.lab].join(' ').toLowerCase();
      return q.split(/\s+/).every((t) => hay.includes(t));
    });
  }

  function renderGrid() {
    const host = $('#ix-grid');
    if (!host) return;
    const rows = filtered();
    const count = $('#explorer-count');
    if (count) count.textContent = rows.length + ' / ' + D.innovations.length + ' ' + M.t('results');
    if (!rows.length) {
      host.innerHTML = '<div class="empty-state">' + esc(M.t('noResults')) + '</div>';
      return;
    }
    host.innerHTML = rows.map(card).join('');
    M.initReveal && M.initReveal();
  }

  function renderTimeline() {
    const host = $('#timeline-track');
    if (!host) return;
    const years = [...new Set(D.innovations.map((x) => x.year))].sort();
    host.innerHTML = years.map((y) => {
      const items = D.innovations.filter((x) => x.year === y);
      return '<button class="timeline-item' + (String(state.year) === String(y) ? ' active' : '') + '" data-year="' + y + '">' +
        '<span class="year">' + y + '</span>' +
        '<span class="count">' + items.length + '</span>' +
        '<span class="label">' + esc(items.slice(0, 2).map((x) => x.term).join(' · ')) + '</span>' +
      '</button>';
    }).join('');
  }

  function renderLabs() {
    const host = $('#labs-grid');
    if (!host) return;
    host.innerHTML = D.labs.map((l) => {
      const count = D.innovations.filter((x) => x.lab === l.id).length;
      const models = (l.models || []).slice(0, 6).map((id) => M.ixById.get(id)).filter(Boolean);
      return '<article class="card lab-card reveal" data-lab-card="' + esc(l.id) + '" tabindex="0" role="button">' +
        '<div class="card-top"><h3><span class="lab-dot" style="background:' + l.color + '"></span>' + esc(l.name) + '</h3><span class="years">' + esc(l.years) + '</span></div>' +
        '<p>' + esc(L(l.desc)) + '</p>' +
        '<div class="lab-models">' + models.map((m) => '<span>' + esc(m.term) + '</span>').join('') + '</div>' +
        '<div class="ix-foot" style="margin-top:auto;padding-top:8px"><span class="tag">' + count + ' ' + esc(M.t('innovation')) + '</span><span class="arrow">→</span></div>' +
      '</article>';
    }).join('');
    M.initReveal && M.initReveal();
  }

  function renderPath() {
    const host = $('#path-grid');
    if (!host) return;
    const phases = [
      { n: 1, en: 'Foundations', zh: '基础' },
      { n: 2, en: 'Architecture', zh: '架构' },
      { n: 3, en: 'Lab assembly', zh: '实验室组装' },
      { n: 4, en: 'Training & alignment', zh: '训练与对齐' },
      { n: 5, en: 'Inference & serving', zh: '推理与服务' }
    ];
    host.innerHTML = phases.map((p) => {
      const mods = D.modules.filter((m) => m.phase === p.n);
      return '<article class="card path-card reveal">' +
        '<div class="phase">Phase ' + p.n + ' · ' + mods.length + ' modules</div>' +
        '<h3>' + esc(M.state.lang === 'zh' ? p.zh : p.en) + '</h3>' +
        '<div class="mod-list">' + mods.map((m) => '<a href="' + esc(M.moduleUrl(m.path)) + '"><span class="mid">' + esc(m.id) + '</span><span>' + esc(m.title) + '</span></a>').join('') + '</div>' +
      '</article>';
    }).join('');
    M.initReveal && M.initReveal();
  }

  function bind() {
    document.addEventListener('click', (e) => {
      const filter = e.target.closest('[data-filter]');
      if (filter) {
        state[filter.dataset.filter] = filter.dataset.value;
        const group = filter.closest('.filter-group');
        if (group) $$('.chip', group).forEach((c) => c.classList.toggle('active', c === filter));
        renderGrid(); renderTimeline();
        return;
      }
      const year = e.target.closest('[data-year]');
      if (year) { state.year = year.dataset.year; renderTimeline(); renderGrid(); scrollToExplore(); return; }
      const lab = e.target.closest('[data-lab-card]');
      if (lab) { state.lab = lab.dataset.labCard; buildActiveFilters(); renderGrid(); scrollToExplore(); return; }
      const card = e.target.closest('[data-ix]');
      if (card && !e.target.closest('[data-module-link]')) {
        e.preventDefault();
        M.openInnovation(card.dataset.ix, card, { pinned: true, force: true });
        return;
      }
    });
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const card = e.target.closest('[data-ix], [data-lab-card]');
      if (!card) return;
      if (e.target.closest('[data-module-link]')) return;
      e.preventDefault(); card.click();
    });
    const input = $('#explorer-search');
    if (input) input.addEventListener('input', () => { state.q = input.value; renderGrid(); });
  }

  function buildActiveFilters() {
    $$('[data-filter]').forEach((c) => {
      const key = c.dataset.filter;
      c.classList.toggle('active', state[key] === c.dataset.value || (state[key] === 'all' && c.dataset.value === 'all'));
    });
  }
  function scrollToExplore() {
    const el = $('#explore');
    if (el) window.scrollTo({ top: el.offsetTop - 80, behavior: 'smooth' });
  }

  document.addEventListener('DOMContentLoaded', () => {
    buildFilters(); renderFeatured(); renderGrid(); renderTimeline(); renderLabs(); renderPath(); bind();
    document.addEventListener('mllm:lang', () => { buildFilters(); renderFeatured(); renderGrid(); renderTimeline(); renderLabs(); renderPath(); });
  });
})();
