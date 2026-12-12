/**
 * ZIG OLYMPICS // Verified Corpus — the living dataset view.
 * Reads docs/data/corpus/{manifest,growth,index}.json written by `zig build corpus`
 * and lazily fetches source shards. Vanilla ES2022, zero dependencies.
 */

const PAGE_SIZE = 40;
const TIER_CLASS = { S: 'badge-emerald', A: 'badge-cyan', B: 'badge-amber' };

const cs = {
  h: null, // helpers handed over by app.js
  manifest: null,
  rows: [], // decoded index rows
  houses: [],
  batches: [],
  filtered: [],
  page: 0,
  tier: '',
  house: '',
  search: '',
  sort: 'kill',
  selected: null,
  shardCache: new Map(),
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function decodeIndex(idx) {
  const f = Array.isArray(idx?.fields) ? idx.fields : [];
  const at = (name) => f.indexOf(name);
  const k = {
    sha: at('sha256'), id: at('id'), tier: at('tier'), house: at('house'), athlete: at('athlete'),
    task: at('task'), tokens: at('approx_tokens'), lines: at('lines'), kill: at('kill'),
    purity: at('purity'), jaccard: at('jaccard'), batch: at('batch'), shard: at('shard'),
  };
  cs.houses = Array.isArray(idx?.houses) ? idx.houses : [];
  cs.batches = Array.isArray(idx?.batches) ? idx.batches : [];
  const rows = Array.isArray(idx?.rows) ? idx.rows : [];
  return rows
    .filter((r) => Array.isArray(r) && typeof r[k.sha] === 'string' && /^[0-9a-f]{64}$/.test(r[k.sha]))
    .map((r, order) => {
      const house = cs.houses[r[k.house]] || ['unknown', ''];
      const row = {
        order,
        sha: r[k.sha],
        id: String(r[k.id] ?? ''),
        tier: String(r[k.tier] ?? ''),
        house: String(house[0] ?? ''),
        model: String(house[1] ?? ''),
        athlete: String(r[k.athlete] ?? ''),
        task: String(r[k.task] ?? ''),
        tokens: Number(r[k.tokens]) || 0,
        lines: Number(r[k.lines]) || 0,
        kill: Number(r[k.kill]) || 0,
        purity: Number(r[k.purity]) || 0,
        jaccard: Number(r[k.jaccard]) || 0,
        batchIdx: Number(r[k.batch]) || 0,
        shard: Number(r[k.shard]) || 0,
      };
      row.batch = String(cs.batches[row.batchIdx] ?? '');
      row.hay = `${row.task} ${row.athlete} ${row.house} ${row.model} ${row.id} ${row.sha}`.toLowerCase();
      return row;
    });
}

/* ------------------------------ summary views ------------------------------ */

function renderSummary() {
  const { fmtInt, fmtCompact, fmtTimestamp } = cs.h;
  const m = cs.manifest;
  const t = m.totals || {};
  const total = Number(t.modules) || 0;
  $('#corpus-updated').textContent = `UPDATED ${fmtTimestamp(m.generated_at)}`;
  $('#corpus-batches').textContent = `${fmtInt((m.batches || []).length)} batches`;
  $('#corpus-modules').textContent = fmtInt(total);
  $('#corpus-tokens').textContent = fmtCompact(t.approx_tokens);
  $('#corpus-houses').textContent = `${fmtInt((m.houses || []).length)} · ${fmtInt(m.athletes_total)}`;
  $('#corpus-kill').textContent = Number.isFinite(Number(t.mean_kill)) ? Number(t.mean_kill).toFixed(3) : '--';
  $('#corpus-banner-text').textContent = `${fmtInt(total)} re-judged Zig modules · ~${fmtCompact(t.approx_tokens)} tokens · ${fmtInt((m.batches || []).length)} batches`;
  $('#corpus-banner').hidden = false;

  const tiers = ['S', 'A', 'B'].map((k) => ({ k, n: Number(t[k]) || 0 }));
  $('#corpus-tier-bar').innerHTML = tiers
    .filter((x) => x.n > 0)
    .map((x) => `<span class="tier-seg tier-${x.k}" style="flex-grow:${x.n}" title="Tier ${x.k}: ${fmtInt(x.n)}"></span>`)
    .join('');
  $('#corpus-tier-legend').innerHTML = tiers
    .map((x) => `<span><i class="tier-dot tier-${x.k}"></i>Tier ${x.k} <strong>${fmtInt(x.n)}</strong> <span class="text-muted">${total ? ((x.n / total) * 100).toFixed(1) : '0.0'}%</span></span>`)
    .join('');

  const w = m.site_window || {};
  const shown = Number(w.modules) || 0;
  const parts = [
    `Totals count every module that passed the independent judge, across all imported batches.`,
    shown < total
      ? `This page carries ${fmtInt(shown)} of them as readable source (tier S first, every house represented, best mutant kill first); the rest lives in the full dataset.`
      : `All ${fmtInt(shown)} are readable below.`,
    `Token counts are estimates: ${m.token_estimate || 'bytes / 4'}.`,
  ];
  if (Number(m.duplicates_skipped) > 0) parts.push(`${fmtInt(m.duplicates_skipped)} duplicate submissions were counted once.`);
  $('#corpus-note').textContent = parts.join(' ');
}

function renderGrowth(points) {
  const host = $('#corpus-growth');
  const { fmtInt, fmtCompact, escapeHtml } = cs.h;
  const pts = (Array.isArray(points) ? points : []).filter((p) => /^\d{4}-\d{2}-\d{2}$/.test(p?.date));
  if (pts.length === 0) {
    host.innerHTML = '<div class="empty-state mono">No growth points yet.</div>';
    return;
  }
  const W = 520;
  const H = 170;
  const P = { l: 46, r: 12, t: 14, b: 26 };
  const maxV = Math.max(1, ...pts.map((p) => Number(p.modules) || 0));
  const x = (i) => (pts.length === 1 ? (P.l + W - P.r) / 2 : P.l + (i * (W - P.l - P.r)) / (pts.length - 1));
  const y = (v) => H - P.b - ((Number(v) || 0) / maxV) * (H - P.t - P.b);
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.modules).toFixed(1)}`).join(' ');
  const area = `${line} L${x(pts.length - 1).toFixed(1)},${H - P.b} L${x(0).toFixed(1)},${H - P.b} Z`;
  const last = pts[pts.length - 1];
  const dots = pts
    .map((p, i) => `<circle cx="${x(i).toFixed(1)}" cy="${y(p.modules).toFixed(1)}" r="3"><title>${escapeHtml(p.date)}: ${fmtInt(p.modules)} modules, ~${fmtCompact(p.approx_tokens)} tokens</title></circle>`)
    .join('');
  host.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" class="growth-svg" role="img" aria-label="Verified modules over time">
      <line x1="${P.l}" y1="${H - P.b}" x2="${W - P.r}" y2="${H - P.b}" class="axis"/>
      <text x="${P.l - 6}" y="${P.t + 4}" class="tick" text-anchor="end">${fmtCompact(maxV)}</text>
      <text x="${P.l - 6}" y="${H - P.b}" class="tick" text-anchor="end">0</text>
      <text x="${P.l}" y="${H - 8}" class="tick">${escapeHtml(pts[0].date)}</text>
      <text x="${W - P.r}" y="${H - 8}" class="tick" text-anchor="end">${escapeHtml(last.date)}</text>
      ${pts.length > 1 ? `<path d="${area}" class="area"/><path d="${line}" class="line"/>` : ''}
      ${dots}
    </svg>`;
  $('#corpus-growth-label').textContent = `${fmtInt(last.modules)} modules · ~${fmtCompact(last.approx_tokens)} tokens on ${last.date}`;
}

function renderTables() {
  const { fmtInt, fmtCompact, escapeHtml } = cs.h;
  const houses = [...(cs.manifest.houses || [])].sort((a, b) => (b.modules || 0) - (a.modules || 0));
  $('#tbl-corpus-houses tbody').innerHTML = houses
    .map((h) => `<tr><td><strong>${escapeHtml(h.house)}</strong></td><td class="text-muted mono">${escapeHtml(h.model)}</td>
      <td class="num">${fmtInt(h.modules)}</td><td class="num">${fmtInt(h.S)}</td><td class="num">${fmtInt(h.A)}</td><td class="num">${fmtInt(h.B)}</td>
      <td class="num">${fmtCompact(h.approx_tokens)}</td><td class="num">${Number(h.mean_kill || 0).toFixed(2)}</td></tr>`)
    .join('');
  const batches = [...(cs.manifest.batches || [])].reverse();
  $('#tbl-corpus-batches tbody').innerHTML = batches
    .map((b) => `<tr><td class="mono">${escapeHtml(b.batch)}</td><td class="mono text-muted" title="Mutant style the judge used for this batch">${escapeHtml(b.mutant_style || '--')}</td><td class="num">${fmtInt(b.modules)}</td>
      <td class="num">${fmtInt(b.S)}</td><td class="num">${fmtInt(b.A)}</td><td class="num">${fmtInt(b.B)}</td><td class="num">${fmtCompact(b.approx_tokens)}</td></tr>`)
    .join('');

  const sel = $('#corpus-house-filter');
  const names = [...new Set(cs.rows.map((r) => r.house))].sort();
  sel.innerHTML = '<option value="">All Houses</option>' + names.map((n) => `<option value="${escapeHtml(n)}">${escapeHtml(n)}</option>`).join('');
}

/* --------------------------------- browser --------------------------------- */

function applyFilters() {
  const q = cs.search.trim().toLowerCase();
  let out = cs.rows.filter((r) => (!cs.tier || r.tier === cs.tier) && (!cs.house || r.house === cs.house) && (!q || r.hay.includes(q)));
  if (cs.sort === 'tokens') out = out.sort((a, b) => b.tokens - a.tokens || a.order - b.order);
  else if (cs.sort === 'recent') out = out.sort((a, b) => b.batchIdx - a.batchIdx || a.order - b.order);
  else out = out.sort((a, b) => a.order - b.order); // index order = tier, then best kill
  cs.filtered = out;
  cs.page = 0;
  renderList();
}

function renderList() {
  const { fmtInt, fmtCompact, escapeHtml } = cs.h;
  const pages = Math.max(1, Math.ceil(cs.filtered.length / PAGE_SIZE));
  cs.page = Math.min(cs.page, pages - 1);
  const slice = cs.filtered.slice(cs.page * PAGE_SIZE, (cs.page + 1) * PAGE_SIZE);
  $('#corpus-count').textContent = `${fmtInt(cs.filtered.length)} of ${fmtInt(cs.rows.length)} readable modules`;
  $('#corpus-page').textContent = `${cs.page + 1} / ${pages}`;
  $('#corpus-prev').disabled = cs.page === 0;
  $('#corpus-next').disabled = cs.page >= pages - 1;
  $('#corpus-list').innerHTML = slice.length
    ? slice
        .map((r) => `<li><button type="button" class="corpus-item${cs.selected === r.sha ? ' active' : ''}" data-corpus-sha="${r.sha}">
          <span class="badge ${TIER_CLASS[r.tier] || 'badge-muted'} mono">${escapeHtml(r.tier)}</span>
          <span class="corpus-item-main"><span class="corpus-item-task">${escapeHtml(r.task || r.id)}</span>
          <span class="corpus-item-sub mono">${escapeHtml(r.house)} · ${escapeHtml(r.athlete)} · ${fmtInt(r.lines)} lines · ~${fmtCompact(r.tokens)} tok</span></span>
          <span class="corpus-item-kill mono" title="Mutant kill">${r.kill.toFixed(2)}</span></button></li>`)
        .join('')
    : '<li class="empty-state mono">No modules match.</li>';
}

async function loadShard(n) {
  if (cs.shardCache.has(n)) return cs.shardCache.get(n);
  const file = `data/corpus/shards/${String(n).padStart(4, '0')}.json`;
  const p = cs.h.fetchJsonSafe(file).then((j) => {
    const map = new Map();
    for (const row of Array.isArray(j?.rows) ? j.rows : []) {
      if (typeof row?.sha256 === 'string' && typeof row?.source === 'string') map.set(row.sha256, row.source);
    }
    return map;
  });
  cs.shardCache.set(n, p);
  return p;
}

async function openModule(sha, { updateHash = false } = {}) {
  const { fmtInt, fmtCompact, escapeHtml, renderZigCodeHtml } = cs.h;
  const r = cs.rows.find((x) => x.sha === sha || x.sha.startsWith(sha));
  if (!r) return false;
  cs.selected = r.sha;
  $$('.corpus-item').forEach((b) => b.classList.toggle('active', b.dataset.corpusSha === r.sha));
  $('#corpus-file').textContent = `${r.id || r.sha.slice(0, 12)}.zig`;
  $('#corpus-meta').innerHTML = [
    `<span class="badge ${TIER_CLASS[r.tier] || 'badge-muted'}">TIER ${escapeHtml(r.tier)}</span>`,
    `<span>KILL <strong>${r.kill.toFixed(3)}</strong></span>`,
    `<span>PURITY <strong>${r.purity.toFixed(3)}</strong></span>`,
    `<span>MAX JACCARD <strong>${r.jaccard.toFixed(3)}</strong></span>`,
    `<span>HOUSE <strong>${escapeHtml(r.house)}</strong></span>`,
    `<span>MODEL <strong>${escapeHtml(r.model)}</strong></span>`,
    `<span>ATHLETE <strong>${escapeHtml(r.athlete)}</strong></span>`,
    `<span>BATCH <strong>${escapeHtml(r.batch)}</strong></span>`,
    `<span>${fmtInt(r.lines)} LINES · ~${fmtCompact(r.tokens)} TOK</span>`,
    `<span title="${r.sha}">SHA256 <strong>${r.sha.slice(0, 12)}</strong></span>`,
  ].join('');
  const code = $('#corpus-code');
  code.innerHTML = '<div class="empty-state mono">Loading verified Zig 0.17 source...</div>';
  $('#corpus-copy').disabled = true;
  $('#corpus-link').disabled = false;
  if (updateHash) history.replaceState(null, '', `#corpus:${r.sha.slice(0, 12)}`);
  const shard = await loadShard(r.shard);
  if (cs.selected !== r.sha) return true;
  const src = shard.get(r.sha);
  if (typeof src !== 'string') {
    code.innerHTML = '<div class="empty-state mono">Source shard unavailable.</div>';
    return true;
  }
  code.innerHTML = renderZigCodeHtml(src, true);
  $('#corpus-copy').disabled = false;
  $('#corpus-copy').dataset.copySrc = src;
  return true;
}

function handleHash() {
  const m = /^#corpus:([0-9a-f]{8,64})$/.exec(window.location.hash);
  if (!m) return;
  const row = cs.rows.find((x) => x.sha.startsWith(m[1]));
  if (!row) return;
  const pos = cs.filtered.findIndex((x) => x.sha === row.sha);
  if (pos >= 0) {
    cs.page = Math.floor(pos / PAGE_SIZE);
    renderList();
  }
  openModule(row.sha);
  $('#sec-corpus').scrollIntoView({ block: 'start' });
}

function initEvents() {
  $('#corpus-search').addEventListener('input', (e) => {
    cs.search = e.target.value;
    applyFilters();
  });
  $$('[data-corpus-tier]').forEach((btn) => btn.addEventListener('click', () => {
    cs.tier = btn.dataset.corpusTier;
    $$('[data-corpus-tier]').forEach((b) => b.classList.toggle('active', b === btn));
    applyFilters();
  }));
  $('#corpus-house-filter').addEventListener('change', (e) => {
    cs.house = e.target.value;
    applyFilters();
  });
  $('#corpus-sort').addEventListener('change', (e) => {
    cs.sort = e.target.value;
    applyFilters();
  });
  $('#corpus-prev').addEventListener('click', () => { cs.page -= 1; renderList(); });
  $('#corpus-next').addEventListener('click', () => { cs.page += 1; renderList(); });
  $('#corpus-list').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-corpus-sha]');
    if (btn) openModule(btn.dataset.corpusSha, { updateHash: true });
  });
  $('#corpus-copy').addEventListener('click', (e) => cs.h.copyText(e.currentTarget.dataset.copySrc || '', e.currentTarget, 'Copied!'));
  $('#corpus-link').addEventListener('click', (e) => {
    if (!cs.selected) return;
    const url = `${window.location.origin}${window.location.pathname}#corpus:${cs.selected.slice(0, 12)}`;
    cs.h.copyText(url, e.currentTarget, 'Link copied');
  });
  window.addEventListener('hashchange', handleHash);
}

export async function initCorpus(helpers) {
  cs.h = helpers;
  const [manifest, growth, index] = await Promise.all([
    helpers.fetchJsonSafe('data/corpus/manifest.json'),
    helpers.fetchJsonSafe('data/corpus/growth.json'),
    helpers.fetchJsonSafe('data/corpus/index.json'),
  ]);
  if (!manifest || !manifest.totals) {
    $('#corpus-empty').hidden = false;
    return;
  }
  cs.manifest = manifest;
  cs.rows = decodeIndex(index);
  $('#corpus-body').hidden = false;
  renderSummary();
  renderGrowth(growth);
  renderTables();
  initEvents();
  applyFilters();
  handleHash();
}
