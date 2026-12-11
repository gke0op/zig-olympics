/**
 * ZIG OLYMPICS // Grand Calibration Hall Live Arena UI
 * Pure Vanilla ES2022, Zero Dependencies, Zero Build Steps.
 */

import { ArgusExhibitHost, runShowcaseWasmTest } from './wasm_arena.js';
import { initCorpus } from './corpus.js';

/* ==========================================================================
   STATE
   ========================================================================== */

const state = {
  leaderboard: null,
  history: null,
  exhibits: [],
  showcase: [],
  episodes: [],

  // Live WASM stage
  host: null,
  activeExhibitIdx: -1,
  modalSourceKind: 'ingot',
  sourceCache: new Map(),

  // Leaderboards
  activeLbTab: 'constructors',
  lbSearch: '',
  lbTrack: 'ALL',
  lbSortKey: 'rank',
  lbSortDir: 'asc',
  gladSearch: '',
  gladHouse: '',
  gladSortKey: 'rank',
  gladSortDir: 'asc',

  // Heatmap
  heatmapMetric: 'pass_rate',

  // Perfect 1.00 Vault
  vaultSearch: '',
  vaultHouse: '',
  vaultDomain: '',
  vaultWasmOnly: false,
  selectedIngotId: null,
  wasmTestResults: new Map(), // id -> result object
  batchRunning: false,
  batchAbort: false,

  // Broadcast Booth
  episodeSearch: '',
  activeEpisodeId: null,

  // Dataset
  activeSnippet: 'python',
};

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

/* ==========================================================================
   SAFETY & FORMATTING UTILITIES
   ========================================================================== */

const HTML_ESC = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
};

function escapeHtml(value) {
  if (value === null || value === undefined) return '';
  return String(value).replace(/[&<>"']/g, (ch) => HTML_ESC[ch]);
}

function safeRelUrl(url) {
  if (typeof url !== 'string') return '';
  const trimmed = url.trim();
  if (!trimmed || /[\u0000-\u001f\u007f\\]/.test(trimmed)) return '';

  const hasScheme = /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed);
  const isProtoRelative = trimmed.startsWith('//');
  if (hasScheme || isProtoRelative) {
    const loc =
      (typeof window !== 'undefined' && window.location) ||
      (typeof globalThis !== 'undefined' && globalThis.location);
    if (!loc || !loc.href || !loc.origin || loc.origin === 'null') return '';
    try {
      const parsed = new URL(trimmed, loc.href);
      if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.origin !== loc.origin) {
        return '';
      }
      return trimmed;
    } catch {
      return '';
    }
  }
  return trimmed;
}

function numVal(v, fallback = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function fmtInt(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '--';
  return Math.round(n).toLocaleString('en-US');
}

function fmtCompact(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '--';
  const abs = Math.abs(n);
  if (abs >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (abs >= 1e4) return `${(n / 1e3).toFixed(1)}K`;
  return Math.round(n).toLocaleString('en-US');
}

function normalizePercent(raw, passes = null, fails = null) {
  const n = Number(raw);
  if (!Number.isFinite(n)) {
    if (passes !== null && fails !== null) {
      const denom = numVal(passes) + numVal(fails);
      return denom > 0 ? (numVal(passes) / denom) * 100 : 0;
    }
    return 0;
  }
  if (n > 0 && n <= 1 && passes !== null && fails !== null) {
    const denom = numVal(passes) + numVal(fails);
    if (denom > 0) {
      const expected = (numVal(passes) / denom) * 100;
      if (Math.abs(n * 100 - expected) < Math.abs(n - expected)) {
        return n * 100;
      }
    }
  }
  return n;
}

function fmtPct(v, decimals = 1) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '--';
  return `${n.toFixed(decimals)}%`;
}

function fmtScore(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '--';
  const normalized = n > 1.001 && n <= 100 ? n / 100 : n;
  return normalized.toFixed(2);
}

function fmtDec(v, decimals = 1) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '--';
  return n.toFixed(decimals);
}

function fmtKB(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return '-- KB';
  const kb = n / 1024;
  return kb >= 100 ? `${Math.round(kb).toLocaleString('en-US')} KB` : `${kb.toFixed(1)} KB`;
}

function shortSha(sha, len = 8) {
  if (typeof sha !== 'string' || !sha.trim()) return '--------';
  return sha.trim().slice(0, len);
}

function normalizeTrack(t) {
  const s = String(t || '').trim().toUpperCase();
  if (s === 'A' || s.includes('TRACK_A') || s.includes('TRACK A')) return 'A';
  if (s === 'B' || s.includes('TRACK_B') || s.includes('TRACK B')) return 'B';
  return s || '?';
}

function fmtTimestamp(iso) {
  if (!iso) return '--';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
}

async function fetchJsonSafe(url) {
  try {
    const resp = await fetch(url, { cache: 'no-cache' });
    if (!resp.ok) return null;
    const text = await resp.text();
    if (!text.trim()) return null;
    return JSON.parse(text);
  } catch {
    return null;
  }
}

async function fetchTextCached(url) {
  const safe = safeRelUrl(url);
  if (!safe) return null;
  if (state.sourceCache.has(safe)) return state.sourceCache.get(safe);
  try {
    const resp = await fetch(safe, { cache: 'no-cache' });
    if (!resp.ok) return null;
    const text = await resp.text();
    state.sourceCache.set(safe, text);
    return text;
  } catch {
    return null;
  }
}

async function copyText(text, buttonEl, doneLabel = 'Copied') {
  if (!text) return;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    if (buttonEl) {
      const prev = buttonEl.textContent;
      buttonEl.textContent = doneLabel;
      setTimeout(() => {
        buttonEl.textContent = prev;
      }, 1400);
    }
  } catch {
    // Silent fallback if clipboard blocked
  }
}

/* ==========================================================================
   ZERO-DEPENDENCY ZIG 0.17.0 SYNTAX HIGHLIGHTER (SINGLE-PASS LINE LEXER)
   ========================================================================== */

const ZIG_KEYWORDS = new Set([
  'addrspace', 'align', 'allowzero', 'and', 'anyframe', 'anytype', 'asm', 'async',
  'await', 'break', 'callconv', 'catch', 'comptime', 'const', 'continue', 'defer',
  'else', 'enum', 'errdefer', 'error', 'export', 'extern', 'fn', 'for', 'if',
  'inline', 'linksection', 'noalias', 'noinline', 'nosuspend', 'opaque', 'or',
  'orelse', 'packed', 'pub', 'resume', 'return', 'struct', 'suspend', 'switch',
  'test', 'threadlocal', 'try', 'union', 'unreachable', 'usingnamespace', 'var',
  'volatile', 'while', 'true', 'false', 'null', 'undefined',
]);

const ZIG_TYPES = new Set([
  'bool', 'void', 'noreturn', 'type', 'anyerror', 'anyopaque',
  'comptime_int', 'comptime_float', 'usize', 'isize',
  'f16', 'f32', 'f64', 'f80', 'f128',
  'c_char', 'c_short', 'c_ushort', 'c_int', 'c_uint',
  'c_long', 'c_ulong', 'c_longlong', 'c_ulonglong', 'c_longdouble',
]);

function isZigTypeIdent(word) {
  if (ZIG_TYPES.has(word)) return true;
  if (/^[ui](?:[1-9]\d{0,4}|0)$/.test(word)) {
    const bits = Number(word.slice(1));
    return bits >= 0 && bits <= 65535;
  }
  return false;
}

function highlightZigLine(line) {
  let out = '';
  let i = 0;
  const n = line.length;
  let expectFnName = false;

  while (i < n) {
    const ch = line[i];

    // Comments: //, ///, //!
    if (ch === '/' && i + 1 < n && line[i + 1] === '/') {
      out += `<span class="zig-cmt">${escapeHtml(line.slice(i))}</span>`;
      break;
    }

    // Multiline string literal line: \\...
    if (ch === '\\' && i + 1 < n && line[i + 1] === '\\') {
      out += `<span class="zig-str">${escapeHtml(line.slice(i))}</span>`;
      break;
    }

    // Double-quoted string literal
    if (ch === '"') {
      let j = i + 1;
      while (j < n) {
        if (line[j] === '\\' && j + 1 < n) {
          j += 2;
        } else if (line[j] === '"') {
          j += 1;
          break;
        } else {
          j += 1;
        }
      }
      out += `<span class="zig-str">${escapeHtml(line.slice(i, j))}</span>`;
      i = j;
      expectFnName = false;
      continue;
    }

    // Character literal
    if (ch === "'") {
      let j = i + 1;
      while (j < n) {
        if (line[j] === '\\' && j + 1 < n) {
          j += 2;
        } else if (line[j] === "'") {
          j += 1;
          break;
        } else {
          j += 1;
        }
      }
      out += `<span class="zig-str">${escapeHtml(line.slice(i, j))}</span>`;
      i = j;
      expectFnName = false;
      continue;
    }

    // Builtin: @ident
    if (ch === '@' && i + 1 < n && /[A-Za-z_]/.test(line[i + 1])) {
      let j = i + 2;
      while (j < n && /[A-Za-z0-9_]/.test(line[j])) j += 1;
      out += `<span class="zig-builtin">${escapeHtml(line.slice(i, j))}</span>`;
      i = j;
      expectFnName = false;
      continue;
    }

    // Number literal
    if (/[0-9]/.test(ch)) {
      let j = i;
      if (ch === '0' && i + 1 < n && /[xXbBoO]/.test(line[i + 1])) {
        j += 2;
        while (j < n && /[0-9a-fA-F_.]/.test(line[j])) j += 1;
        if (j < n && /[pP]/.test(line[j])) {
          j += 1;
          if (j < n && /[+-]/.test(line[j])) j += 1;
          while (j < n && /[0-9_]/.test(line[j])) j += 1;
        }
      } else {
        while (j < n && /[0-9_]/.test(line[j])) j += 1;
        if (j < n && line[j] === '.' && j + 1 < n && /[0-9]/.test(line[j + 1])) {
          j += 1;
          while (j < n && /[0-9_]/.test(line[j])) j += 1;
        }
        if (j < n && /[eE]/.test(line[j])) {
          j += 1;
          if (j < n && /[+-]/.test(line[j])) j += 1;
          while (j < n && /[0-9_]/.test(line[j])) j += 1;
        }
      }
      out += `<span class="zig-num">${escapeHtml(line.slice(i, j))}</span>`;
      i = j;
      expectFnName = false;
      continue;
    }

    // Identifier / keyword / type
    if (/[A-Za-z_]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[A-Za-z0-9_]/.test(line[j])) j += 1;
      const word = line.slice(i, j);
      if (expectFnName && !ZIG_KEYWORDS.has(word)) {
        out += `<span class="zig-fn">${escapeHtml(word)}</span>`;
        expectFnName = false;
      } else if (ZIG_KEYWORDS.has(word)) {
        out += `<span class="zig-kw">${escapeHtml(word)}</span>`;
        expectFnName = word === 'fn';
      } else if (isZigTypeIdent(word)) {
        out += `<span class="zig-type">${escapeHtml(word)}</span>`;
        expectFnName = false;
      } else {
        out += escapeHtml(word);
        expectFnName = false;
      }
      i = j;
      continue;
    }

    // Whitespace preserves expectFnName; punctuation resets it
    if (ch !== ' ' && ch !== '\t') {
      expectFnName = false;
    }
    out += escapeHtml(ch);
    i += 1;
  }

  return out;
}

function renderZigCodeHtml(sourceText, withLineNumbers = true) {
  const lines = String(sourceText || '').replace(/\r\n/g, '\n').split('\n');
  if (!withLineNumbers) {
    return `<div class="zig-code-lines">${lines
      .map((line) => `<div class="zig-line"><span class="zig-src">${highlightZigLine(line) || ' '}</span></div>`)
      .join('')}</div>`;
  }
  const rows = new Array(lines.length);
  for (let idx = 0; idx < lines.length; idx += 1) {
    const highlighted = highlightZigLine(lines[idx]);
    rows[idx] = `<div class="zig-line"><span class="zig-ln">${idx + 1}</span><span class="zig-src">${highlighted || ' '}</span></div>`;
  }
  return `<div class="zig-code-lines">${rows.join('')}</div>`;
}

/* ==========================================================================
   SAFE LIGHTWEIGHT MARKDOWN RENDERER (BROADCAST BOOTH)
   ========================================================================== */

function formatInlineMarkdown(rawText) {
  // 0. Strip NUL bytes so \u0000 is a collision-free internal placeholder sentinel
  const cleaned = String(rawText || '').replace(/\u0000/g, '');
  const codeSlots = [];
  const tokenSlots = [];

  const pushToken = (html) => {
    const token = `\u0000TOK${tokenSlots.length}\u0000`;
    tokenSlots.push(html);
    return token;
  };

  const formatEmphasis = (text) => {
    let out = text;
    out = out.replace(/\*\*\*([^*\n]+)\*\*\*/g, '<strong><em>$1</em></strong>');
    out = out.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    out = out.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;:!?]|$)/g, '$1<em>$2</em>');
    return out;
  };

  // 1. Protect inline code spans before escaping/formatting
  const withCodePlaceholders = cleaned.replace(/`([^`\n]+)`/g, (_, code) => {
    const token = `\u0000CODE${codeSlots.length}\u0000`;
    codeSlots.push(`<code class="md-inline">${escapeHtml(code)}</code>`);
    return token;
  });

  // 2. Escape ALL HTML entities first (XSS-proof)
  let s = escapeHtml(withCodePlaceholders);

  // 3. Markdown links to #showcase:<id> (tokenized before emphasis/bare linkifiers)
  s = s.replace(/\[([^\[\]\n]+)\]\(#showcase:([A-Za-z0-9._-]+)\)/g, (full, label, id) => {
    if (label.includes('\u0000TOK')) return full;
    return pushToken(
      `<a class="showcase-jump-link" href="#showcase:${id}" data-showcase-jump="${id}">${formatEmphasis(label)}</a>`
    );
  });

  // 4. Safe external HTTPS Markdown links (reject embedded tokens, quotes, angle brackets, backticks)
  s = s.replace(/\[([^\[\]\n]+)\]\((https:\/\/[^\s)\u0000`]+)\)/g, (full, label, url) => {
    if (label.includes('\u0000TOK') || /&(?:quot|#39|lt|gt);/i.test(url)) return full;
    return pushToken(
      `<a href="${url}" target="_blank" rel="noopener noreferrer">${formatEmphasis(label)}</a>`
    );
  });

  // 5. Bare HTTPS URLs (tokenized before bare #showcase: and emphasis)
  s = s.replace(/(^|[\s(])(https:\/\/[^\s<>)`]+)/g, (full, lead, rawUrl) => {
    if (rawUrl.includes('\u0000')) return full;
    let url = rawUrl;
    let trail = '';
    while (/[.,;:!?]$/.test(url)) {
      trail = url.slice(-1) + trail;
      url = url.slice(0, -1);
    }
    if (url.length <= 'https://'.length || /&(?:quot|#39|lt|gt);/i.test(url)) return full;
    return `${lead}${pushToken(`<a href="${url}" target="_blank" rel="noopener noreferrer">${url}</a>`)}${trail}`;
  });

  // 6. Bare #showcase:<id> references (tokenized before emphasis; cannot enter earlier href attributes)
  s = s.replace(/(^|[\s(,:;])#showcase:([A-Za-z0-9._-]+)/g, (_, lead, id) => {
    return `${lead}${pushToken(
      `<a class="showcase-jump-link" href="#showcase:${id}" data-showcase-jump="${id}">#showcase:${id}</a>`
    )}`;
  });

  // 7. Bold & italic on remaining non-token text
  s = formatEmphasis(s);

  // 8. Restore link tokens first, then inline code spans
  s = s.replace(/\u0000TOK(\d+)\u0000/g, (_, idx) => tokenSlots[Number(idx)] || '');
  s = s.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSlots[Number(idx)] || '');
  return s;
}

const MD_HR_RE = /^\s*(?:---+|\*\*\*+|___+)\s*$/;
const MD_HEADING_RE = /^(#{1,4})\s+(.+)$/;
const MD_QUOTE_RE = /^\s*>/;
const MD_UL_RE = /^[-*]\s+/;
const MD_OL_RE = /^\d+\.\s+/;

function isMarkdownBlockBoundary(trimmed) {
  return (
    MD_HR_RE.test(trimmed) ||
    MD_HEADING_RE.test(trimmed) ||
    MD_QUOTE_RE.test(trimmed) ||
    MD_UL_RE.test(trimmed) ||
    MD_OL_RE.test(trimmed)
  );
}

function renderSafeMarkdown(markdown) {
  if (!markdown || !String(markdown).trim()) return '';
  const src = String(markdown).replace(/\r\n/g, '\n');

  // Split around fenced code blocks
  const parts = src.split(/(```[A-Za-z0-9_-]*\n[\s\S]*?```)/g);
  const htmlChunks = [];

  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith('```') && part.endsWith('```')) {
      const nl = part.indexOf('\n');
      const lang = nl > 3 ? part.slice(3, nl).trim().toLowerCase() : '';
      const code = nl >= 0 ? part.slice(nl + 1, -3) : part.slice(3, -3);
      if (!lang || lang === 'zig') {
        htmlChunks.push(`<div class="md-code-block mono">${renderZigCodeHtml(code.replace(/\n$/, ''), false)}</div>`);
      } else {
        htmlChunks.push(`<pre class="md-code-block mono" style="padding:12px 14px;">${escapeHtml(code.replace(/\n$/, ''))}</pre>`);
      }
      continue;
    }

    const lines = part.split('\n');
    let i = 0;
    while (i < lines.length) {
      const startI = i;
      const line = lines[i];
      const trimmed = line.trim();

      if (!trimmed) {
        i += 1;
        continue;
      }

      if (MD_HR_RE.test(trimmed)) {
        htmlChunks.push('<hr>');
        i += 1;
        continue;
      }

      const heading = trimmed.match(MD_HEADING_RE);
      if (heading) {
        const lvl = heading[1].length;
        htmlChunks.push(`<h${lvl}>${formatInlineMarkdown(heading[2])}</h${lvl}>`);
        i += 1;
        continue;
      }

      if (MD_QUOTE_RE.test(trimmed)) {
        const quoteLines = [];
        while (i < lines.length && MD_QUOTE_RE.test(lines[i].trim())) {
          quoteLines.push(formatInlineMarkdown(lines[i].trim().replace(/^>\s*/, '')));
          i += 1;
        }
        htmlChunks.push(`<blockquote>${quoteLines.join('<br>')}</blockquote>`);
        continue;
      }

      if (MD_UL_RE.test(trimmed)) {
        const items = [];
        while (i < lines.length && MD_UL_RE.test(lines[i].trim())) {
          items.push(`<li>${formatInlineMarkdown(lines[i].trim().replace(MD_UL_RE, ''))}</li>`);
          i += 1;
        }
        htmlChunks.push(`<ul>${items.join('')}</ul>`);
        continue;
      }

      if (MD_OL_RE.test(trimmed)) {
        const items = [];
        while (i < lines.length && MD_OL_RE.test(lines[i].trim())) {
          items.push(`<li>${formatInlineMarkdown(lines[i].trim().replace(MD_OL_RE, ''))}</li>`);
          i += 1;
        }
        htmlChunks.push(`<ol>${items.join('')}</ol>`);
        continue;
      }

      // Paragraph accumulation (always consumes at least 1 line; stops only on handled block boundaries)
      const paraLines = [];
      while (i < lines.length) {
        const t = lines[i].trim();
        if (!t || (paraLines.length > 0 && isMarkdownBlockBoundary(t))) break;
        paraLines.push(formatInlineMarkdown(t));
        i += 1;
      }
      if (paraLines.length) {
        htmlChunks.push(`<p>${paraLines.join(' ')}</p>`);
      }

      // Unconditional monotonicity guard: i can never stall on any input
      if (i <= startI) {
        i = startI + 1;
      }
    }
  }

  return htmlChunks.join('\n');
}

/* ==========================================================================
   FLOATING TOOLTIP CONTROLLER
   ========================================================================== */

const tooltipEl = $('#floating-tooltip');

function showTooltip(clientX, clientY, html) {
  if (!tooltipEl) return;
  tooltipEl.innerHTML = html;
  tooltipEl.hidden = false;

  const pad = 14;
  const rect = tooltipEl.getBoundingClientRect();
  let left = clientX + pad;
  let top = clientY + pad;
  if (left + rect.width + 8 > window.innerWidth) {
    left = Math.max(8, clientX - rect.width - pad);
  }
  if (top + rect.height + 8 > window.innerHeight) {
    top = Math.max(8, clientY - rect.height - pad);
  }
  tooltipEl.style.left = `${Math.round(left)}px`;
  tooltipEl.style.top = `${Math.round(top)}px`;
}

function hideTooltip() {
  if (tooltipEl) tooltipEl.hidden = true;
}

/* ==========================================================================
   HEADER & HERO KPI RENDERER
   ========================================================================== */

function renderHeaderAndKpis() {
  const lb = state.leaderboard;
  if (!lb) return;

  const zigVer = lb.zig_version || '0.17.0';
  $('#header-zig-version').textContent = `Pure Zig ${zigVer}`;
  $('#header-timestamp').textContent = fmtTimestamp(lb.generated_at);
  $('#header-elapsed').textContent = lb.elapsed_hours !== undefined
    ? `${fmtDec(lb.elapsed_hours, 1)}h`
    : '--';

  const t = lb.totals || {};
  const passes = numVal(t.passes);
  const fails = numVal(t.fails);
  const cuts = numVal(t.cuts);
  const passRate = normalizePercent(t.pass_rate, passes, fails);
  const verifiedTok = numVal(t.verified_tokens);
  const perfect = numVal(t.perfect_100);
  const meanMut = numVal(t.mean_mutation);
  const housesPassing = numVal(t.houses_passing);
  const housesTotal = numVal(t.houses_total);
  const topicCards = numVal(t.topic_cards);

  $('#kpi-tokens').textContent = fmtCompact(verifiedTok);
  $('#kpi-tokens-sub').textContent = `${fmtInt(verifiedTok)} exact Zig ${zigVer} tokens`;

  $('#kpi-passes').textContent = `${fmtInt(passes)} (${fmtPct(passRate, 1)})`;
  $('#kpi-passes-sub').textContent = `${fmtInt(fails)} fails · ${fmtInt(cuts)} cut-offs`;

  const perfectShare = passes > 0 ? (perfect / passes) * 100 : 0;
  $('#kpi-perfect').textContent = fmtInt(perfect);
  $('#kpi-perfect-sub').textContent = `${fmtPct(perfectShare, 1)} of passes · 12/12 killed`;

  $('#kpi-mutation').textContent = fmtScore(meanMut);
  $('#kpi-mutation-sub').textContent = '12-mutant AST kill ratio (0.00–1.00)';

  $('#kpi-houses').textContent = `${fmtInt(housesPassing)}/${fmtInt(housesTotal)} · ${fmtInt(topicCards)}`;
  $('#kpi-houses-sub').textContent = `${fmtInt(housesPassing)} passing houses · ${fmtInt(topicCards)} cards`;
}

/* ==========================================================================
   SECTION 1: LIVE WASM EXHIBITS STAGE (TIER 2 ARGUS HOST)
   ========================================================================== */

function initWasmStage() {
  const canvas = $('#exhibit-canvas');
  const hudDot = $('#hud-dot');
  const hudStatusText = $('#hud-status-text');
  const hudPerf = $('#hud-perf');
  const hudWasmSize = $('#hud-wasm-size');
  const overlay = $('#stage-overlay');
  const overlayText = $('#stage-overlay-text');
  const toggleBtn = $('#btn-stage-toggle');
  const toggleIcon = $('#btn-stage-toggle-icon');
  const toggleLabel = $('#btn-stage-toggle-label');

  state.host = new ArgusExhibitHost({
    canvas,
    width: 480,
    height: 320,
    onMetrics: ({ frameMs, fps, wasmBytes }) => {
      hudPerf.textContent = `${frameMs.toFixed(2)} ms · ${Math.round(fps)} FPS`;
      if (wasmBytes > 0) hudWasmSize.textContent = fmtKB(wasmBytes);
    },
    onStatus: (status, detail) => {
      hudDot.className = `hud-dot ${status}`;
      hudStatusText.textContent = status.toUpperCase();

      if (status === 'loading') {
        overlay.hidden = false;
        overlayText.textContent = detail || 'Loading WASM module...';
      } else if (status === 'error') {
        overlay.hidden = false;
        overlayText.textContent = detail || 'Unable to execute exhibit WASM.';
      } else {
        overlay.hidden = true;
      }

      const isPaused = status === 'paused';
      toggleIcon.textContent = isPaused ? '\u25B6' : '\u275A\u275A';
      toggleLabel.textContent = isPaused ? 'Resume' : 'Pause';
    },
  });

  // Slider wiring
  [0, 1].forEach((idx) => {
    const slider = $(`#stage-param-${idx}`);
    const valEl = $(`#param-val-${idx}`);
    slider.addEventListener('input', () => {
      const v = Number(slider.value);
      valEl.textContent = v.toFixed(2);
      state.host.setParam(idx, v);
    });
  });

  toggleBtn.addEventListener('click', () => {
    state.host.togglePause();
  });

  $('#btn-stage-reseed').addEventListener('click', () => {
    const newSeed = state.host.reseed();
    $('#stage-seed').textContent = `SEED 0x${newSeed.toString(16).toUpperCase().padStart(8, '0')}`;
  });

  $('#btn-inspect-ingot').addEventListener('click', () => openExhibitSourceModal('ingot'));
  $('#btn-inspect-wrapper').addEventListener('click', () => openExhibitSourceModal('wrapper'));
}

function renderExhibitRail() {
  const listEl = $('#exhibit-list');
  const countEl = $('#exhibit-count');
  const exhibits = state.exhibits;
  countEl.textContent = String(exhibits.length);

  if (!exhibits.length) {
    listEl.innerHTML = '<div class="empty-state mono">No compiled WASM exhibits found in data/exhibits.json yet.</div>';
    $('#stage-title').textContent = 'Awaiting Compiled WASM Exhibits';
    $('#stage-subtitle').textContent = 'Run the Zig Olympics build pipeline to populate docs/wasm/exhibits/*.wasm.';
    return;
  }

  listEl.innerHTML = exhibits.map((ex, idx) => {
    const mut = numVal(ex.mutation);
    const mutClass = mut >= 0.999 ? 'badge-emerald' : mut >= 0.8 ? 'badge-amber' : 'badge-muted';
    const activeClass = idx === state.activeExhibitIdx ? ' active' : '';
    const numStr = String(idx + 1).padStart(2, '0');
    return `
      <button type="button" class="exhibit-card${activeClass}" data-exhibit-idx="${idx}" role="option" aria-selected="${idx === state.activeExhibitIdx}">
        <div class="exhibit-card-top">
          <div class="exhibit-card-title">
            <span class="exhibit-card-idx mono">${numStr}</span>${escapeHtml(ex.title || ex.slug)}
          </div>
          <span class="badge ${mutClass} mono">${fmtScore(mut)}</span>
        </div>
        <div class="exhibit-card-sub">${escapeHtml(ex.subtitle || ex.task || '')}</div>
        <div class="exhibit-card-meta mono">
          <span class="badge badge-amber">${escapeHtml(ex.house || 'Unknown')}</span>
          <span>${fmtKB(ex.wasm_bytes)}</span>
          <span>&middot;</span>
          <span>sha256:${escapeHtml(shortSha(ex.sha256, 7))}</span>
        </div>
      </button>
    `;
  }).join('');

  listEl.onclick = (e) => {
    const btn = e.target.closest('[data-exhibit-idx]');
    if (!btn) return;
    selectExhibit(Number(btn.dataset.exhibitIdx));
  };
}

async function selectExhibit(idx) {
  const ex = state.exhibits[idx];
  if (!ex || !state.host) return;
  state.activeExhibitIdx = idx;

  // Update active card highlight
  $$('.exhibit-card', $('#exhibit-list')).forEach((el, i) => {
    const isAct = i === idx;
    el.classList.toggle('active', isAct);
    el.setAttribute('aria-selected', String(isAct));
  });

  // Populate console metadata
  const mut = numVal(ex.mutation);
  const mutBadge = $('#stage-mutation');
  mutBadge.textContent = `MUT ${fmtScore(mut)}`;
  mutBadge.className = `badge mono ${mut >= 0.999 ? 'badge-emerald' : 'badge-amber'}`;

  $('#stage-title').textContent = ex.title || ex.slug;
  $('#stage-subtitle').textContent = ex.subtitle || ex.task || '';
  $('#stage-house').textContent = ex.house || 'House';
  $('#stage-model').textContent = ex.model || ex.task || '--';
  $('#stage-tokens').textContent = `${fmtInt(ex.tokens)} tok`;
  $('#hud-wasm-size').textContent = fmtKB(ex.wasm_bytes);
  $('#hud-sha').textContent = `sha256:${shortSha(ex.sha256, 8)}`;
  $('#stage-hint').textContent = ex.interaction_hint || 'Move or drag across the framebuffer to interact in real time.';

  // Configure parameter sliders
  const params = Array.isArray(ex.params) ? ex.params : [];
  [0, 1].forEach((slot) => {
    const p = params.find((item) => Number(item.idx) === slot) || params[slot];
    const group = $(`#param-group-${slot}`);
    const label = $(`#param-label-${slot}`);
    const slider = $(`#stage-param-${slot}`);
    const valEl = $(`#param-val-${slot}`);
    if (p) {
      group.hidden = false;
      const def = Math.max(0, Math.min(1, Number(p.default ?? 0.5)));
      label.textContent = p.label || `Parameter ${slot}`;
      slider.value = def.toFixed(2);
      valEl.textContent = def.toFixed(2);
    } else {
      group.hidden = true;
    }
  });

  // Enable buttons
  $('#btn-stage-toggle').disabled = false;
  $('#btn-stage-reseed').disabled = false;
  $('#btn-inspect-ingot').disabled = !ex.source_ingot;
  $('#btn-inspect-wrapper').disabled = !ex.source_wrapper;

  const loaded = await state.host.load(ex);
  if (loaded) {
    $('#stage-seed').textContent = `SEED 0x${loaded.seed.toString(16).toUpperCase().padStart(8, '0')}`;
  }
}

/* Exhibit Source Inspector Modal */
async function openExhibitSourceModal(kind) {
  const ex = state.exhibits[state.activeExhibitIdx];
  if (!ex) return;
  state.modalSourceKind = kind;

  const modal = $('#source-modal');
  modal.hidden = false;
  document.body.style.overflow = 'hidden';
  await renderModalSource(ex, kind);
}

async function renderModalSource(ex, kind) {
  const isIngot = kind === 'ingot';
  const url = isIngot ? ex.source_ingot : ex.source_wrapper;
  $('#modal-kicker').textContent = isIngot
    ? 'UNMODIFIED GATE-VERIFIED ZIG 0.17.0 INGOT'
    : 'ARGUS WASM32 FRAMEBUFFER WRAPPER';
  $('#modal-title').textContent = `${ex.title || ex.slug} — ${url ? url.split('/').pop() : 'source.zig'}`;

  $$('[data-modal-src]', $('#modal-tab-group')).forEach((btn) => {
    const active = btn.dataset.modalSrc === kind;
    btn.classList.toggle('active', active);
    if (btn.dataset.modalSrc === 'ingot') btn.disabled = !ex.source_ingot;
    if (btn.dataset.modalSrc === 'wrapper') btn.disabled = !ex.source_wrapper;
  });

  $('#modal-meta').innerHTML = `
    <span>HOUSE <strong>${escapeHtml(ex.house || '--')}</strong></span>
    <span>MODEL <strong>${escapeHtml(ex.model || '--')}</strong></span>
    <span>MUTATION <strong class="text-emerald">${fmtScore(ex.mutation)}</strong></span>
    <span>SHA-256 <strong>${escapeHtml(shortSha(ex.sha256, 16))}</strong></span>
    <span>PATH <strong>${escapeHtml(url || '--')}</strong></span>
  `;

  const codeHost = $('#modal-code');
  codeHost.innerHTML = '<div class="empty-state mono">Loading Zig source...</div>';

  const src = await fetchTextCached(url);
  if (src === null) {
    codeHost.innerHTML = `<div class="empty-state mono">Source file unavailable at <code>${escapeHtml(url || '(none)')}</code>.</div>`;
    $('#btn-modal-copy').dataset.copySrc = '';
    return;
  }

  codeHost.innerHTML = renderZigCodeHtml(src, true);
  $('#btn-modal-copy').dataset.copySrc = src;
}

function closeSourceModal() {
  const modal = $('#source-modal');
  if (modal.hidden) return;
  modal.hidden = true;
  document.body.style.overflow = '';
}

function initSourceModalEvents() {
  const modal = $('#source-modal');
  $('#btn-modal-close').addEventListener('click', closeSourceModal);
  modal.addEventListener('click', (e) => {
    if (e.target === modal) closeSourceModal();
  });

  $('#modal-tab-group').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-modal-src]');
    if (!btn || btn.disabled) return;
    const ex = state.exhibits[state.activeExhibitIdx];
    if (!ex) return;
    state.modalSourceKind = btn.dataset.modalSrc;
    renderModalSource(ex, state.modalSourceKind);
  });

  $('#btn-modal-copy').addEventListener('click', (e) => {
    copyText(e.currentTarget.dataset.copySrc || '', e.currentTarget, 'Copied!');
  });
}

/* ==========================================================================
   SECTION 2: CHAMPIONSHIP LEADERBOARDS (3 ORTHOGONAL VIEWS)
   ========================================================================== */

function mutationBarHtml(score) {
  const n = Number(score);
  if (!Number.isFinite(n)) return '<span class="text-muted">--</span>';
  const norm = n > 1.001 && n <= 100 ? n / 100 : Math.max(0, Math.min(1, n));
  const pct = Math.round(norm * 100);
  const tier = norm >= 0.88 ? 'high' : norm >= 0.65 ? 'mid' : 'low';
  return `
    <div class="mut-cell mono">
      <div class="mut-bar-track"><div class="mut-bar-fill ${tier}" style="width:${pct}%"></div></div>
      <span>${norm.toFixed(2)}</span>
    </div>
  `;
}

function trackBadgeHtml(track) {
  const t = normalizeTrack(track);
  if (t === 'A') return '<span class="badge badge-amber mono">TRACK A</span>';
  if (t === 'B') return '<span class="badge badge-cyan mono">TRACK B</span>';
  return `<span class="badge badge-muted mono">${escapeHtml(t)}</span>`;
}

function renderConstructorsTable() {
  const tbody = $('#tbody-constructors');
  const rows = Array.isArray(state.leaderboard?.constructors) ? state.leaderboard.constructors : [];

  const q = state.lbSearch.trim().toLowerCase();
  let filtered = rows.filter((r) => {
    if (state.lbTrack !== 'ALL' && normalizeTrack(r.track) !== state.lbTrack) return false;
    if (!q) return true;
    const hay = `${r.house || ''} ${r.model || ''} ${r.provider || ''}`.toLowerCase();
    return hay.includes(q);
  });

  const key = state.lbSortKey;
  const dir = state.lbSortDir === 'asc' ? 1 : -1;
  filtered = [...filtered].sort((a, b) => {
    const va = a[key];
    const vb = b[key];
    if (typeof va === 'string' || typeof vb === 'string') {
      return String(va || '').localeCompare(String(vb || '')) * dir;
    }
    return (numVal(va, -Infinity) - numVal(vb, -Infinity)) * dir;
  });

  $('#lb-constructors-count').textContent = `${filtered.length} of ${rows.length} houses`;

  // Update header sort indicators
  $$('#tbl-constructors th.sortable').forEach((th) => {
    const isAct = th.dataset.sort === key;
    th.classList.toggle('sort-active', isAct);
    const oldArrow = $('.sort-arrow', th);
    if (oldArrow) oldArrow.remove();
    if (isAct) {
      const span = document.createElement('span');
      span.className = 'sort-arrow';
      span.textContent = dir === 1 ? '\u25B2' : '\u25BC';
      th.appendChild(span);
    }
  });

  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="14" class="empty-cell mono">No constructor records match the current filter.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered.map((r) => {
    const rank = numVal(r.rank);
    const rankClass = rank <= 3 && rank >= 1 ? ` rank-${rank}` : '';
    const passRate = normalizePercent(r.pass_rate, r.passes, r.fails);
    const cutRate = normalizePercent(r.cut_rate);
    return `
      <tr>
        <td class="num"><span class="rank-num${rankClass}">${rank || '--'}</span></td>
        <td>
          <div class="house-cell">
            <span class="house-name">${escapeHtml(r.house || '--')}</span>
            <span class="house-model mono">${escapeHtml(r.model || '')}${r.provider ? ` · ${escapeHtml(r.provider)}` : ''}</span>
          </div>
        </td>
        <td>${trackBadgeHtml(r.track)}</td>
        <td class="num text-emerald"><strong>${fmtInt(r.passes)}</strong></td>
        <td class="num text-crimson">${fmtInt(r.fails)}</td>
        <td class="num text-muted">${fmtInt(r.cuts)}</td>
        <td class="num">${fmtPct(passRate, 1)}</td>
        <td class="num text-muted">${fmtPct(cutRate, 1)}</td>
        <td class="num">${mutationBarHtml(r.mean_mutation)}</td>
        <td class="num text-emerald">${fmtInt(r.perfect_100)}</td>
        <td class="num text-amber">${fmtCompact(r.verified_tokens)}</td>
        <td class="num">${fmtInt(r.avg_tok_per_pass)}</td>
        <td class="num">${fmtDec(r.avg_tests, 1)}</td>
        <td class="num text-muted">${fmtDec(r.avg_secs, 1)}s</td>
      </tr>
    `;
  }).join('');
}

function renderHeadToHead() {
  const h2h = state.leaderboard?.head_to_head || {};
  const minAtt = h2h.min_attempts ?? 3;
  $('#h2h-min-attempts').textContent = `Qualification threshold: >= ${minAtt} completed attempts`;

  const renderTrack = (list, tbodyId, countId) => {
    const arr = Array.isArray(list) ? list : [];
    $(countId).textContent = `${arr.length} qualified`;
    const tbody = $(tbodyId);
    if (!arr.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-cell mono">No qualified houses in this track yet.</td></tr>';
      return;
    }
    tbody.innerHTML = arr.map((r, idx) => {
      const rank = numVal(r.rank, idx + 1);
      const rankClass = rank <= 3 ? ` rank-${rank}` : '';
      const passRate = normalizePercent(r.completed_pass_rate ?? r.pass_rate, r.passes, r.fails);
      const cutRate = normalizePercent(r.cut_rate);
      return `
        <tr>
          <td class="num"><span class="rank-num${rankClass}">${rank}</span></td>
          <td>
            <div class="house-cell">
              <span class="house-name">${escapeHtml(r.house || '--')}</span>
              <span class="house-model mono">${escapeHtml(r.model || '')}</span>
            </div>
          </td>
          <td class="num text-emerald"><strong>${fmtInt(r.passes)}</strong></td>
          <td class="num"><strong>${fmtPct(passRate, 1)}</strong></td>
          <td class="num text-muted">${fmtPct(cutRate, 1)}</td>
          <td class="num">${mutationBarHtml(r.mean_mutation)}</td>
          <td class="num text-amber">${fmtInt(r.avg_tok_per_pass)}</td>
        </tr>
      `;
    }).join('');
  };

  renderTrack(h2h.track_a, '#tbody-h2h-a', '#h2h-a-count');
  renderTrack(h2h.track_b, '#tbody-h2h-b', '#h2h-b-count');
}

function populateGladiatorHouseFilter() {
  const glads = Array.isArray(state.leaderboard?.gladiators) ? state.leaderboard.gladiators : [];
  const houses = [...new Set(glads.map((g) => g.house).filter(Boolean))].sort();
  const sel = $('#glad-house-filter');
  sel.innerHTML = '<option value="">All Houses</option>' +
    houses.map((h) => `<option value="${escapeHtml(h)}">${escapeHtml(h)}</option>`).join('');
}

function renderGladiatorsTable() {
  const tbody = $('#tbody-gladiators');
  const raw = Array.isArray(state.leaderboard?.gladiators) ? state.leaderboard.gladiators : [];

  const enriched = raw.map((g, i) => {
    const p = numVal(g.passes);
    const f = numVal(g.fails);
    const pr = p + f > 0 ? (p / (p + f)) * 100 : 0;
    return { ...g, rank: numVal(g.rank, i + 1), pass_rate: pr };
  });

  const q = state.gladSearch.trim().toLowerCase();
  let filtered = enriched.filter((g) => {
    if (state.gladHouse && g.house !== state.gladHouse) return false;
    if (!q) return true;
    return `${g.name || ''} ${g.id || ''} ${g.house || ''}`.toLowerCase().includes(q);
  });

  const key = state.gladSortKey;
  const dir = state.gladSortDir === 'asc' ? 1 : -1;
  filtered.sort((a, b) => {
    const va = a[key];
    const vb = b[key];
    if (typeof va === 'string' || typeof vb === 'string') {
      return String(va || '').localeCompare(String(vb || '')) * dir;
    }
    return (numVal(va, -Infinity) - numVal(vb, -Infinity)) * dir;
  });

  $('#glad-count').textContent = `${filtered.length} of ${raw.length} gladiators`;

  $$('#tbl-gladiators th.sortable').forEach((th) => {
    const isAct = th.dataset.gladSort === key;
    th.classList.toggle('sort-active', isAct);
    const oldArrow = $('.sort-arrow', th);
    if (oldArrow) oldArrow.remove();
    if (isAct) {
      const span = document.createElement('span');
      span.className = 'sort-arrow';
      span.textContent = dir === 1 ? '\u25B2' : '\u25BC';
      th.appendChild(span);
    }
  });

  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="empty-cell mono">No gladiators match the current filter.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered.map((g) => {
    const rankClass = g.rank <= 3 ? ` rank-${g.rank}` : '';
    return `
      <tr>
        <td class="num"><span class="rank-num${rankClass}">${g.rank}</span></td>
        <td>
          <div class="house-cell">
            <span class="house-name">${escapeHtml(g.name || g.id || '--')}</span>
            <span class="house-model mono">${escapeHtml(g.id || '')}</span>
          </div>
        </td>
        <td><span class="badge badge-muted">${escapeHtml(g.house || '--')}</span></td>
        <td class="num text-emerald"><strong>${fmtInt(g.passes)}</strong></td>
        <td class="num text-crimson">${fmtInt(g.fails)}</td>
        <td class="num text-muted">${fmtInt(g.cuts)}</td>
        <td class="num">${fmtPct(g.pass_rate, 1)}</td>
        <td class="num text-amber">${fmtCompact(g.verified_tokens)}</td>
      </tr>
    `;
  }).join('');
}

function initLeaderboardEvents() {
  // Sub-tabs
  $$('[data-lb-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.lbTab;
      state.activeLbTab = tab;
      $$('[data-lb-tab]').forEach((b) => {
        const on = b.dataset.lbTab === tab;
        b.classList.toggle('active', on);
        b.setAttribute('aria-selected', String(on));
      });
      $('#lb-view-constructors').hidden = tab !== 'constructors';
      $('#lb-view-h2h').hidden = tab !== 'h2h';
      $('#lb-view-gladiators').hidden = tab !== 'gladiators';
    });
  });

  // Constructor filters & sorting
  $('#lb-search').addEventListener('input', (e) => {
    state.lbSearch = e.target.value;
    renderConstructorsTable();
  });

  $('#lb-track-filter').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-track]');
    if (!btn) return;
    state.lbTrack = btn.dataset.track;
    $$('[data-track]', $('#lb-track-filter')).forEach((b) => {
      b.classList.toggle('active', b === btn);
    });
    renderConstructorsTable();
  });

  $$('#tbl-constructors th.sortable').forEach((th) => {
    th.addEventListener('click', () => {
      const k = th.dataset.sort;
      if (state.lbSortKey === k) {
        state.lbSortDir = state.lbSortDir === 'asc' ? 'desc' : 'asc';
      } else {
        state.lbSortKey = k;
        state.lbSortDir = k === 'rank' || k === 'house' || k === 'track' ? 'asc' : 'desc';
      }
      renderConstructorsTable();
    });
  });

  // Gladiator filters & sorting
  $('#glad-search').addEventListener('input', (e) => {
    state.gladSearch = e.target.value;
    renderGladiatorsTable();
  });

  $('#glad-house-filter').addEventListener('change', (e) => {
    state.gladHouse = e.target.value;
    renderGladiatorsTable();
  });

  $$('#tbl-gladiators th.sortable').forEach((th) => {
    th.addEventListener('click', () => {
      const k = th.dataset.gladSort;
      if (state.gladSortKey === k) {
        state.gladSortDir = state.gladSortDir === 'asc' ? 'desc' : 'asc';
      } else {
        state.gladSortKey = k;
        state.gladSortDir = k === 'rank' || k === 'name' || k === 'house' ? 'asc' : 'desc';
      }
      renderGladiatorsTable();
    });
  });
}

/* ==========================================================================
   SECTION 3: 16-DAY HISTORICAL TELEMETRY (100% PURE INLINE SVG)
   ========================================================================== */

function niceCeiling(maxVal, steps = 4) {
  if (!Number.isFinite(maxVal) || maxVal <= 0) return steps;
  const rawStep = maxVal / steps;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const nice = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
  return nice * mag * steps;
}

function shortDate(d) {
  const s = String(d || '');
  return s.length >= 10 ? s.slice(5, 10) : s;
}

function renderHistoryCharts() {
  const days = Array.isArray(state.history?.days) ? state.history.days : [];
  const summaryEl = $('#telemetry-summary');
  const hostCum = $('#chart-cum-tokens');
  const hostDaily = $('#chart-daily-passes');

  if (!days.length) {
    summaryEl.innerHTML = '';
    hostCum.innerHTML = '<div class="empty-state mono">No historical daily snapshots found in data/history/index.json.</div>';
    hostDaily.innerHTML = '<div class="empty-state mono">No historical daily snapshots found in data/history/index.json.</div>';
    return;
  }

  // Summary badges
  const totalTrackA = days.reduce((acc, d) => acc + numVal(d.track_a_passes), 0);
  const totalTrackB = days.reduce((acc, d) => acc + numVal(d.track_b_passes), 0);
  const peakDay = days.reduce((best, d) => (numVal(d.passes) > numVal(best.passes) ? d : best), days[0]);
  summaryEl.innerHTML = `
    <span class="badge badge-muted">${days.length} DAYS</span>
    <span class="badge badge-amber">TRACK A ${fmtInt(totalTrackA)} PASS</span>
    <span class="badge badge-cyan">TRACK B ${fmtInt(totalTrackB)} PASS</span>
    <span class="badge badge-emerald">PEAK ${escapeHtml(shortDate(peakDay.date))}: ${fmtInt(peakDay.passes)} PASS</span>
  `;

  renderCumTokensSvg(hostCum, days);
  renderDailyPassesSvg(hostDaily, days);
}

function renderCumTokensSvg(host, days) {
  const W = 640;
  const H = 276;
  const padL = 56;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxCum = niceCeiling(Math.max(...days.map((d) => numVal(d.cum_tokens)), 1), 4);
  const xAt = (i) => (days.length === 1 ? padL + plotW / 2 : padL + (i / (days.length - 1)) * plotW);
  const yAt = (val) => padT + plotH - (Math.max(0, numVal(val)) / maxCum) * plotH;

  // Gridlines & Y ticks
  const gridHtml = [];
  for (let s = 0; s <= 4; s += 1) {
    const val = (maxCum / 4) * s;
    const y = yAt(val);
    gridHtml.push(`<line class="chart-grid-line" x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}"/>`);
    gridHtml.push(`<text class="chart-axis-text" x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${fmtCompact(val)}</text>`);
  }

  // X ticks (up to ~7 evenly spaced)
  const stride = Math.max(1, Math.ceil(days.length / 7));
  const xTicksHtml = [];
  days.forEach((d, i) => {
    if (i % stride === 0 || i === days.length - 1) {
      const x = xAt(i);
      xTicksHtml.push(`<text class="chart-axis-text" x="${x.toFixed(1)}" y="${H - 10}" text-anchor="middle">${escapeHtml(shortDate(d.date))}</text>`);
    }
  });

  // Polyline & Area path
  const pts = days.map((d, i) => ({ x: xAt(i), y: yAt(d.cum_tokens) }));
  const linePath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
  const baseY = padT + plotH;
  const areaPath = days.length === 1
    ? `M${(pts[0].x - 16).toFixed(1)},${baseY} L${(pts[0].x - 16).toFixed(1)},${pts[0].y.toFixed(1)} L${(pts[0].x + 16).toFixed(1)},${pts[0].y.toFixed(1)} L${(pts[0].x + 16).toFixed(1)},${baseY} Z`
    : `${linePath} L${pts[pts.length - 1].x.toFixed(1)},${baseY} L${pts[0].x.toFixed(1)},${baseY} Z`;

  const dotsHtml = pts.map((p, i) =>
    `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.2" fill="#07090e" stroke="#fbbf24" stroke-width="1.8" data-pt-idx="${i}"/>`
  ).join('');

  const slotW = days.length === 1 ? plotW : plotW / (days.length - 1);
  const hitsHtml = days.map((_, i) => {
    const x = days.length === 1 ? padL : Math.max(padL, xAt(i) - slotW / 2);
    const w = days.length === 1 ? plotW : Math.min(W - padR - x, slotW);
    return `<rect class="chart-hit" x="${x.toFixed(1)}" y="${padT}" width="${Math.max(6, w).toFixed(1)}" height="${plotH}" data-day-idx="${i}"/>`;
  }).join('');

  host.innerHTML = `
    <svg class="telemetry-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Cumulative verified Zig 0.17.0 tokens chart">
      <defs>
        <linearGradient id="grad-amber-area" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#f59e0b" stop-opacity="0.34"/>
          <stop offset="100%" stop-color="#f59e0b" stop-opacity="0.01"/>
        </linearGradient>
      </defs>
      ${gridHtml.join('')}
      <path d="${areaPath}" fill="url(#grad-amber-area)"/>
      <path d="${linePath}" fill="none" stroke="#f59e0b" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>
      <line class="chart-crosshair" id="cum-crosshair" x1="0" y1="${padT}" x2="0" y2="${baseY}"/>
      ${dotsHtml}
      <circle id="cum-focus-dot" cx="-20" cy="-20" r="5.5" fill="#fbbf24" stroke="#07090e" stroke-width="2" opacity="0"/>
      ${xTicksHtml.join('')}
      ${hitsHtml}
    </svg>
  `;

  const svg = $('svg', host);
  const crosshair = $('#cum-crosshair', svg);
  const focusDot = $('#cum-focus-dot', svg);

  svg.addEventListener('mousemove', (e) => {
    const hit = e.target.closest('[data-day-idx]');
    if (!hit) return;
    const idx = Number(hit.dataset.dayIdx);
    const d = days[idx];
    const p = pts[idx];
    if (!d || !p) return;

    crosshair.setAttribute('x1', p.x.toFixed(1));
    crosshair.setAttribute('x2', p.x.toFixed(1));
    crosshair.classList.add('visible');
    focusDot.setAttribute('cx', p.x.toFixed(1));
    focusDot.setAttribute('cy', p.y.toFixed(1));
    focusDot.setAttribute('opacity', '1');

    showTooltip(e.clientX, e.clientY, `
      <div class="tt-title">${escapeHtml(d.date)}</div>
      <div class="tt-row"><span class="tt-key">Cum. Tokens</span><span class="tt-val text-amber">${fmtInt(d.cum_tokens)}</span></div>
      <div class="tt-row"><span class="tt-key">Daily Tokens</span><span class="tt-val">+${fmtInt(d.tokens)}</span></div>
      <div class="tt-row"><span class="tt-key">Cum. Passes</span><span class="tt-val text-emerald">${fmtInt(d.cum_passes)}</span></div>
      <div class="tt-row"><span class="tt-key">Mean Mutation</span><span class="tt-val">${fmtScore(d.mean_mutation)}</span></div>
    `);
  });

  svg.addEventListener('mouseleave', () => {
    crosshair.classList.remove('visible');
    focusDot.setAttribute('opacity', '0');
    hideTooltip();
  });
}

function renderDailyPassesSvg(host, days) {
  const W = 640;
  const H = 276;
  const padL = 46;
  const padR = 44;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baseY = padT + plotH;

  const totals = days.map((d) => {
    const a = numVal(d.track_a_passes);
    const b = numVal(d.track_b_passes);
    return Math.max(numVal(d.passes), a + b);
  });
  const maxPasses = niceCeiling(Math.max(...totals, 1), 4);

  const slotW = plotW / Math.max(1, days.length);
  const barW = Math.max(6, Math.min(28, slotW * 0.62));
  const cxAt = (i) => padL + slotW * (i + 0.5);
  const yPass = (v) => padT + plotH - (Math.max(0, numVal(v)) / maxPasses) * plotH;
  const yPct = (p) => padT + plotH - (Math.max(0, Math.min(100, numVal(p))) / 100) * plotH;

  // Horizontal grid + left (passes) & right (pass %) axis ticks
  const gridHtml = [];
  for (let s = 0; s <= 4; s += 1) {
    const frac = s / 4;
    const y = padT + plotH * (1 - frac);
    const pVal = Math.round(maxPasses * frac);
    const pctVal = Math.round(100 * frac);
    gridHtml.push(`<line class="chart-grid-line" x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}"/>`);
    gridHtml.push(`<text class="chart-axis-text" x="${padL - 7}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${fmtInt(pVal)}</text>`);
    gridHtml.push(`<text class="chart-axis-text" x="${W - padR + 7}" y="${(y + 3.5).toFixed(1)}" text-anchor="start" fill="#34d399">${pctVal}%</text>`);
  }

  const stride = Math.max(1, Math.ceil(days.length / 7));
  const xTicksHtml = [];
  const barsHtml = [];
  const pctPts = [];

  days.forEach((d, i) => {
    const cx = cxAt(i);
    const bx = cx - barW / 2;
    const ta = numVal(d.track_a_passes);
    const tb = numVal(d.track_b_passes);
    const fallbackTotal = ta + tb > 0 ? 0 : numVal(d.passes);

    // Track A bottom (Amber), Track B stacked above (Cyan)
    const aH = ((ta + fallbackTotal) / maxPasses) * plotH;
    const bH = (tb / maxPasses) * plotH;
    const aY = baseY - aH;
    const bY = aY - bH;

    if (aH > 0.2) {
      barsHtml.push(`<rect class="chart-bar-a" x="${bx.toFixed(1)}" y="${aY.toFixed(1)}" width="${barW.toFixed(1)}" height="${aH.toFixed(1)}" rx="1.5" fill="#f59e0b" fill-opacity="0.88" data-bar-day="${i}"/>`);
    }
    if (bH > 0.2) {
      barsHtml.push(`<rect class="chart-bar-b" x="${bx.toFixed(1)}" y="${bY.toFixed(1)}" width="${barW.toFixed(1)}" height="${bH.toFixed(1)}" rx="1.5" fill="#22d3ee" fill-opacity="0.85" data-bar-day="${i}"/>`);
    }

    const pr = normalizePercent(d.pass_rate, d.passes, d.fails);
    pctPts.push({ x: cx, y: yPct(pr), pr });

    if (i % stride === 0 || i === days.length - 1) {
      xTicksHtml.push(`<text class="chart-axis-text" x="${cx.toFixed(1)}" y="${H - 10}" text-anchor="middle">${escapeHtml(shortDate(d.date))}</text>`);
    }
  });

  const trendPath = pctPts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
  const trendDots = pctPts.map((p) =>
    `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="2.9" fill="#07090e" stroke="#34d399" stroke-width="1.7"/>`
  ).join('');

  const hitsHtml = days.map((_, i) => {
    const x = padL + slotW * i;
    return `<rect class="chart-hit" x="${x.toFixed(1)}" y="${padT}" width="${slotW.toFixed(1)}" height="${plotH}" data-day-idx="${i}"/>`;
  }).join('');

  host.innerHTML = `
    <svg class="telemetry-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Daily Track A and Track B passes and pass rate trend">
      ${gridHtml.join('')}
      <line class="chart-crosshair" id="daily-crosshair" x1="0" y1="${padT}" x2="0" y2="${baseY}"/>
      ${barsHtml.join('')}
      <path d="${trendPath}" fill="none" stroke="#34d399" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
      ${trendDots}
      <circle id="daily-focus-dot" cx="-20" cy="-20" r="5" fill="#34d399" stroke="#07090e" stroke-width="2" opacity="0"/>
      ${xTicksHtml.join('')}
      ${hitsHtml}
    </svg>
  `;

  const svg = $('svg', host);
  const crosshair = $('#daily-crosshair', svg);
  const focusDot = $('#daily-focus-dot', svg);

  svg.addEventListener('mousemove', (e) => {
    const hit = e.target.closest('[data-day-idx]');
    if (!hit) return;
    const idx = Number(hit.dataset.dayIdx);
    const d = days[idx];
    const pt = pctPts[idx];
    if (!d || !pt) return;

    crosshair.setAttribute('x1', pt.x.toFixed(1));
    crosshair.setAttribute('x2', pt.x.toFixed(1));
    crosshair.classList.add('visible');
    focusDot.setAttribute('cx', pt.x.toFixed(1));
    focusDot.setAttribute('cy', pt.y.toFixed(1));
    focusDot.setAttribute('opacity', '1');

    showTooltip(e.clientX, e.clientY, `
      <div class="tt-title">${escapeHtml(d.date)}</div>
      <div class="tt-row"><span class="tt-key">Total Passes</span><span class="tt-val text-emerald">${fmtInt(d.passes)} (${fmtPct(pt.pr, 1)})</span></div>
      <div class="tt-row"><span class="tt-key">Track A (P / F)</span><span class="tt-val text-amber">${fmtInt(d.track_a_passes)} / ${fmtInt(d.track_a_fails)}</span></div>
      <div class="tt-row"><span class="tt-key">Track B (P / F)</span><span class="tt-val text-cyan">${fmtInt(d.track_b_passes)} / ${fmtInt(d.track_b_fails)}</span></div>
      <div class="tt-row"><span class="tt-key">Perfect 1.00</span><span class="tt-val">${fmtInt(d.perfect_100)}</span></div>
      <div class="tt-row"><span class="tt-key">Daily Tokens</span><span class="tt-val">${fmtCompact(d.tokens)}</span></div>
    `);
  });

  svg.addEventListener('mouseleave', () => {
    crosshair.classList.remove('visible');
    focusDot.setAttribute('opacity', '0');
    hideTooltip();
  });
}

/* ==========================================================================
   SECTION 4: DOMAIN MASTERY HEATMAP (TOP HOUSES x 15 DOMAINS)
   ========================================================================== */

function heatCellBackground(metric, cell, maxPasses) {
  if (!cell || (numVal(cell.passes) === 0 && numVal(cell.fails) === 0)) {
    return null;
  }
  let intensity = 0;
  if (metric === 'pass_rate') {
    intensity = Math.max(0, Math.min(1, normalizePercent(cell.pass_rate, cell.passes, cell.fails) / 100));
  } else if (metric === 'passes') {
    intensity = maxPasses > 0 ? Math.max(0, Math.min(1, Math.sqrt(numVal(cell.passes) / maxPasses))) : 0;
  } else {
    const m = numVal(cell.mean_mutation);
    intensity = Math.max(0, Math.min(1, m > 1.001 ? m / 100 : m));
  }

  // Smooth Obsidian -> Crimson (low) -> Molten Amber (mid) -> Emerald (high)
  if (metric === 'passes') {
    const a = (0.14 + intensity * 0.68).toFixed(2);
    return `rgba(245, 158, 11, ${a})`;
  }
  if (intensity < 0.35) {
    const a = (0.18 + (0.35 - intensity) * 0.65).toFixed(2);
    return `rgba(239, 68, 68, ${a})`;
  }
  if (intensity < 0.68) {
    const u = (intensity - 0.35) / 0.33;
    const a = (0.2 + u * 0.42).toFixed(2);
    return `rgba(245, 158, 11, ${a})`;
  }
  const u = (intensity - 0.68) / 0.32;
  const a = (0.28 + u * 0.54).toFixed(2);
  return `rgba(16, 185, 129, ${a})`;
}

function renderDomainHeatmap() {
  const host = $('#heatmap-container');
  const domains = Array.isArray(state.leaderboard?.domains) ? state.leaderboard.domains : [];
  if (!domains.length) {
    host.innerHTML = '<div class="empty-state mono">No domain matrix data available yet.</div>';
    return;
  }

  // Determine Top Houses (up to 14 passing houses ranked by overall passes)
  const houseTotals = new Map();
  const constructors = Array.isArray(state.leaderboard?.constructors) ? state.leaderboard.constructors : [];
  constructors.forEach((c) => {
    if (!c.house) return;
    houseTotals.set(c.house, (houseTotals.get(c.house) || 0) + numVal(c.passes));
  });

  // Also ensure houses present in domains.by_house are counted
  const lookup = new Map(); // `${house}::${domain}` -> cell
  let maxCellPasses = 1;

  domains.forEach((dom) => {
    const byHouse = Array.isArray(dom.by_house) ? dom.by_house : [];
    byHouse.forEach((bh) => {
      if (!bh.house) return;
      lookup.set(`${bh.house}::${dom.domain}`, bh);
      if (numVal(bh.passes) > maxCellPasses) maxCellPasses = numVal(bh.passes);
      if (!houseTotals.has(bh.house)) {
        houseTotals.set(bh.house, numVal(bh.passes));
      }
    });
  });

  const topHouses = [...houseTotals.entries()]
    .filter(([, p]) => p > 0)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 14)
    .map(([house]) => house);

  if (!topHouses.length) {
    host.innerHTML = '<div class="empty-state mono">No houses with passing domain attempts yet.</div>';
    return;
  }

  const metric = state.heatmapMetric;
  $('#heatmap-meta').textContent = `${topHouses.length} top houses × ${domains.length} domains · Hover any cell for exact telemetry`;

  const headCols = domains.map((d) =>
    `<th title="${escapeHtml(d.domain)} (${fmtInt(d.passes)} passes)"><span class="hm-domain-hdr">${escapeHtml(d.domain)}</span></th>`
  ).join('');

  const bodyRows = topHouses.map((house) => {
    const cells = domains.map((dom, dIdx) => {
      const cell = lookup.get(`${house}::${dom.domain}`);
      const bg = heatCellBackground(metric, cell, maxCellPasses);
      if (!cell || !bg) {
        return `<td class="hm-cell hm-cell-empty">&mdash;</td>`;
      }
      const p = numVal(cell.passes);
      const f = numVal(cell.fails);
      const pr = normalizePercent(cell.pass_rate, p, f);
      let mainTxt = `${Math.round(pr)}%`;
      let subTxt = `${p}/${p + f}`;
      if (metric === 'passes') {
        mainTxt = `${p}`;
        subTxt = `${Math.round(pr)}%`;
      } else if (metric === 'mean_mutation') {
        mainTxt = fmtScore(cell.mean_mutation);
        subTxt = `${p}P`;
      }
      return `
        <td class="hm-cell" tabindex="0" style="background:${bg};" data-hm-house="${escapeHtml(house)}" data-hm-dom-idx="${dIdx}">
          <span class="hm-val-main">${mainTxt}</span>
          <span class="hm-val-sub">${subTxt}</span>
        </td>
      `;
    }).join('');
    return `<tr><td class="hm-row-house">${escapeHtml(house)}</td>${cells}</tr>`;
  }).join('');

  const summaryCols = domains.map((dom) => {
    const pr = normalizePercent(dom.pass_rate, dom.passes, dom.fails);
    return `
      <td class="hm-cell" title="Domain aggregate: ${escapeHtml(dom.domain)} · Top house: ${escapeHtml(dom.top_house || '--')}">
        <span class="hm-val-main">${Math.round(pr)}%</span>
        <span class="hm-val-sub">${fmtInt(dom.passes)}P</span>
      </td>
    `;
  }).join('');

  host.innerHTML = `
    <table class="heatmap-table">
      <thead>
        <tr>
          <th class="hm-house-col">HOUSE \\ DOMAIN</th>
          ${headCols}
        </tr>
      </thead>
      <tbody>
        ${bodyRows}
        <tr class="hm-summary-row">
          <td class="hm-row-house">ALL HOUSES</td>
          ${summaryCols}
        </tr>
      </tbody>
    </table>
  `;

  // Event delegation for rich cell tooltip
  const showCellTip = (el, clientX, clientY) => {
    const house = el.dataset.hmHouse;
    const dom = domains[Number(el.dataset.hmDomIdx)];
    if (!house || !dom) return;
    const cell = lookup.get(`${house}::${dom.domain}`);
    if (!cell) return;
    const pr = normalizePercent(cell.pass_rate, cell.passes, cell.fails);
    const isTop = dom.top_house && dom.top_house === house;
    showTooltip(clientX, clientY, `
      <div class="tt-title">${escapeHtml(house)} &middot; ${escapeHtml(dom.domain)}${isTop ? ' ★' : ''}</div>
      <div class="tt-row"><span class="tt-key">Passes / Fails</span><span class="tt-val text-emerald">${fmtInt(cell.passes)} / ${fmtInt(cell.fails)}</span></div>
      <div class="tt-row"><span class="tt-key">Pass Rate</span><span class="tt-val">${fmtPct(pr, 1)}</span></div>
      <div class="tt-row"><span class="tt-key">Mean Mutation</span><span class="tt-val text-amber">${fmtScore(cell.mean_mutation)}</span></div>
      <div class="tt-row"><span class="tt-key">Verified Tokens</span><span class="tt-val">${fmtCompact(cell.tokens)}</span></div>
      ${dom.top_house ? `<div class="tt-row"><span class="tt-key">Domain Leader</span><span class="tt-val text-cyan">${escapeHtml(dom.top_house)}</span></div>` : ''}
    `);
  };

  host.onmousemove = (e) => {
    const cell = e.target.closest('[data-hm-house]');
    if (!cell) {
      hideTooltip();
      return;
    }
    showCellTip(cell, e.clientX, e.clientY);
  };
  host.onmouseleave = hideTooltip;
  host.onfocusin = (e) => {
    const cell = e.target.closest('[data-hm-house]');
    if (!cell) return;
    const r = cell.getBoundingClientRect();
    showCellTip(cell, r.right, r.top);
  };
  host.onfocusout = hideTooltip;
}

function initHeatmapEvents() {
  $('#heatmap-metric-toggle').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-hm-metric]');
    if (!btn) return;
    state.heatmapMetric = btn.dataset.hmMetric;
    $$('[data-hm-metric]', $('#heatmap-metric-toggle')).forEach((b) => {
      b.classList.toggle('active', b === btn);
    });
    renderDomainHeatmap();
  });
}

/* ==========================================================================
   SECTION 5: PERFECT 1.00 (12/12) SHOWCASE VAULT & TIER 1 WASM RUNNER
   ========================================================================== */

function populateVaultFilters() {
  const items = state.showcase;
  const houses = [...new Set(items.map((x) => x.house).filter(Boolean))].sort();
  const domains = [...new Set(items.map((x) => x.domain).filter(Boolean))].sort();

  $('#vault-house-filter').innerHTML = '<option value="">All Houses</option>' +
    houses.map((h) => `<option value="${escapeHtml(h)}">${escapeHtml(h)}</option>`).join('');
  $('#vault-domain-filter').innerHTML = '<option value="">All Domains</option>' +
    domains.map((d) => `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`).join('');

  const runnableCount = items.filter((x) => Boolean(x.wasm_test)).length;
  const batchBtn = $('#btn-run-all-wasm');
  batchBtn.disabled = runnableCount === 0;
  batchBtn.innerHTML = `<span class="btn-icon">&#9654;</span> Run All WASM Benchmarks (${runnableCount})`;
}

function getFilteredVaultItems() {
  const q = state.vaultSearch.trim().toLowerCase();
  return state.showcase.filter((item) => {
    if (state.vaultHouse && item.house !== state.vaultHouse) return false;
    if (state.vaultDomain && item.domain !== state.vaultDomain) return false;
    if (state.vaultWasmOnly && !item.wasm_test) return false;
    if (!q) return true;
    const hay = `${item.title || ''} ${item.task || ''} ${item.id || ''} ${item.athlete || ''} ${item.house || ''} ${item.domain || ''}`.toLowerCase();
    return hay.includes(q);
  });
}

function renderVaultGrid() {
  const grid = $('#vault-grid');
  const filtered = getFilteredVaultItems();
  const runnable = state.showcase.filter((x) => Boolean(x.wasm_test)).length;
  $('#vault-count').textContent = `${filtered.length} of ${state.showcase.length} ingots · ${runnable} WASM runnable`;

  if (!filtered.length) {
    grid.innerHTML = '<div class="empty-state mono">No Perfect 1.00 ingots match your filter.</div>';
    return;
  }

  grid.innerHTML = filtered.map((item) => {
    const selected = item.id === state.selectedIngotId ? ' selected' : '';
    const testRes = state.wasmTestResults.get(item.id);
    let wasmBadge = '<span class="badge badge-muted mono">NATIVE ONLY</span>';
    if (testRes) {
      wasmBadge = testRes.ok
        ? `<span class="badge badge-emerald mono">PASS ${testRes.passed}/${testRes.total} · ${testRes.elapsedMs.toFixed(1)}ms</span>`
        : `<span class="badge badge-crimson mono">FAIL ${testRes.passed}/${testRes.total}</span>`;
    } else if (item.wasm_test) {
      wasmBadge = '<span class="badge badge-cyan mono">WASM READY</span>';
    }

    return `
      <button type="button" class="vault-card${selected}" data-ingot-id="${escapeHtml(item.id)}">
        <div class="vault-card-head">
          <div>
            <div class="vault-card-title">${escapeHtml(item.title || item.task || item.id)}</div>
            <div class="vault-card-task mono">${escapeHtml(item.task || item.id)}</div>
          </div>
          <span class="badge badge-emerald mono">${fmtScore(item.mutation)} (${fmtInt(item.mutants || 12)}/${fmtInt(item.mutants || 12)})</span>
        </div>
        <div class="vault-card-tags mono">
          <span class="badge badge-amber">${escapeHtml(item.house || '--')}</span>
          ${trackBadgeHtml(item.track)}
          <span class="badge badge-muted">${escapeHtml(item.domain || '--')}</span>
          ${wasmBadge}
        </div>
        <div class="vault-card-stats mono">
          <span>${fmtInt(item.tests)} tests · ${fmtInt(item.asserts)} asserts</span>
          <span>${fmtInt(item.lines)}L · ${fmtCompact(item.tokens)} tok</span>
        </div>
      </button>
    `;
  }).join('');
}

async function openVaultIngot(id, { updateHash = true, scrollIntoView = true } = {}) {
  const item = state.showcase.find((x) => x.id === id) ||
               state.showcase.find((x) => x.task === id);
  if (!item) return false;

  state.selectedIngotId = item.id;
  renderVaultGrid();

  if (updateHash) {
    const targetHash = `#showcase:${encodeURIComponent(item.id)}`;
    if (window.location.hash !== targetHash) {
      history.replaceState(null, '', targetHash);
    }
  }

  const inspector = $('#vault-inspector');
  inspector.hidden = false;

  $('#insp-kicker').textContent = `PERFECT 1.00 VAULT // ID: ${item.id}`;
  $('#insp-title').textContent = item.title || item.task || item.id;
  $('#insp-badges').innerHTML = `
    <span class="badge badge-emerald">MUTATION ${fmtScore(item.mutation)} (${fmtInt(item.mutants || 12)}/${fmtInt(item.mutants || 12)})</span>
    <span class="badge badge-amber">${escapeHtml(item.house || '--')}</span>
    ${trackBadgeHtml(item.track)}
    <span class="badge badge-muted">${escapeHtml(item.domain || '--')}</span>
    ${item.model ? `<span class="badge badge-muted">${escapeHtml(item.model)}</span>` : ''}
  `;

  $('#insp-metrics').innerHTML = `
    <span>ATHLETE <strong>${escapeHtml(item.athlete || '--')}</strong></span>
    <span>DATE <strong>${escapeHtml(item.date || '--')}</strong></span>
    <span>TESTS <strong>${fmtInt(item.tests)}</strong></span>
    <span>ASSERTS <strong>${fmtInt(item.asserts)}</strong></span>
    <span>LINES <strong>${fmtInt(item.lines)}</strong></span>
    <span>TOKENS <strong>${fmtInt(item.tokens)}</strong></span>
    <span>ZLIB <strong>${item.zlib_ratio !== undefined ? fmtDec(item.zlib_ratio, 3) : '--'}</strong></span>
    <span>SHA-256 <strong>${escapeHtml(shortSha(item.sha256, 12))}</strong></span>
  `;

  // Prev / Next availability
  const list = getFilteredVaultItems();
  const pos = list.findIndex((x) => x.id === item.id);
  $('#btn-insp-prev').disabled = pos <= 0;
  $('#btn-insp-next').disabled = pos < 0 || pos >= list.length - 1;

  // Configure WASM Runner Pane
  const runBtn = $('#btn-run-single-wasm');
  const wasmBadge = $('#insp-wasm-badge');
  const wasmNote = $('#insp-wasm-note');
  const wasmSummary = $('#insp-wasm-summary');
  const terminal = $('#insp-terminal');

  if (item.wasm_test) {
    runBtn.disabled = false;
    runBtn.innerHTML = '<span class="btn-icon">&#9654;</span> Run Zig 0.17.0 Tests in Browser (WASM)';
    wasmNote.innerHTML = `Executes <code>${escapeHtml(item.wasm_test)}</code> compiled with Zig 0.17.0 directly in WebAssembly.`;
    const prevResult = state.wasmTestResults.get(item.id);
    if (prevResult) {
      renderSingleWasmResult(item, prevResult);
    } else {
      wasmBadge.className = 'badge badge-cyan';
      wasmBadge.textContent = 'WASM READY';
      wasmSummary.hidden = true;
      terminal.innerHTML = '<div class="term-placeholder">Ready. Click &ldquo;Run Zig 0.17.0 Tests in Browser (WASM)&rdquo; to execute live assertions in your browser VM.</div>';
    }
  } else {
    runBtn.disabled = true;
    runBtn.innerHTML = '<span class="btn-icon">&#9888;</span> Native OS Target (No WASM Test Binary)';
    wasmBadge.className = 'badge badge-muted';
    wasmBadge.textContent = 'NATIVE ONLY';
    wasmNote.textContent = 'This ingot depends on native OS/POSIX or non-freestanding APIs and is verified natively on the Zig 0.17.0 host bench.';
    wasmSummary.hidden = true;
    terminal.innerHTML = '<div class="term-placeholder">Native-only ingot — verified by the 6 mechanical host gates &amp; 12-mutant AST engine.</div>';
  }

  // Load & highlight Zig source
  const fileName = item.file ? item.file.split('/').pop() : `${item.id}.zig`;
  $('#insp-filename').textContent = fileName;
  const codeEl = $('#insp-code');
  codeEl.innerHTML = '<div class="empty-state mono">Loading verified Zig 0.17.0 source...</div>';
  $('#btn-insp-copy').dataset.copySrc = '';

  if (scrollIntoView) {
    inspector.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  const src = await fetchTextCached(item.file);
  if (state.selectedIngotId !== item.id) return true; // User switched while loading

  if (src === null) {
    codeEl.innerHTML = `<div class="empty-state mono">Source unavailable at <code>${escapeHtml(item.file || '(none)')}</code>.</div>`;
  } else {
    codeEl.innerHTML = renderZigCodeHtml(src, true);
    $('#btn-insp-copy').dataset.copySrc = src;
  }

  return true;
}

function renderTerminalLines(logText) {
  const lines = String(logText || '').replace(/\r\n/g, '\n').split('\n');
  return lines.map((line) => {
    let cls = 'term-line';
    if (/^\s*\[PASS\]|\bPASS\b/i.test(line)) cls += ' term-pass';
    else if (/^\s*\[(?:FAIL|TRAP|ERROR)\]|\bFAIL\b/i.test(line)) cls += ' term-fail';
    else if (/^\s*\[(?:INFO|TEST|RUN)\]/i.test(line)) cls += ' term-info';
    return `<div class="${cls}">${escapeHtml(line) || '&nbsp;'}</div>`;
  }).join('');
}

function renderSingleWasmResult(item, res) {
  const badge = $('#insp-wasm-badge');
  const summary = $('#insp-wasm-summary');
  const terminal = $('#insp-terminal');

  badge.className = `badge ${res.ok ? 'badge-emerald' : 'badge-crimson'}`;
  badge.textContent = res.ok ? 'VERIFIED PASS' : 'FAILED';

  summary.hidden = false;
  summary.innerHTML = `
    <div class="wasm-stat">
      <span class="wasm-stat-label">TESTS PASSED</span>
      <span class="wasm-stat-val ${res.ok ? 'text-emerald' : 'text-crimson'}">${fmtInt(res.passed)} / ${fmtInt(res.total)}</span>
    </div>
    <div class="wasm-stat">
      <span class="wasm-stat-label">ELAPSED</span>
      <span class="wasm-stat-val text-amber">${res.elapsedMs.toFixed(2)} ms</span>
    </div>
    <div class="wasm-stat">
      <span class="wasm-stat-label">WASM BINARY</span>
      <span class="wasm-stat-val text-cyan">${fmtKB(res.wasmBytes)}</span>
    </div>
  `;

  const cmdHeader = `<div class="term-cmd">$ wasm32-run ${escapeHtml(item.wasm_test)}</div>`;
  const body = res.log
    ? renderTerminalLines(res.log)
    : `<div class="term-line ${res.ok ? 'term-pass' : 'term-fail'}">[${res.ok ? 'PASS' : 'FAIL'}] ${res.passed}/${res.total} assertions in ${res.elapsedMs.toFixed(2)} ms</div>`;

  terminal.innerHTML = cmdHeader + body;
}

async function runActiveIngotWasm() {
  const item = state.showcase.find((x) => x.id === state.selectedIngotId);
  if (!item || !item.wasm_test) return;

  const btn = $('#btn-run-single-wasm');
  const badge = $('#insp-wasm-badge');
  const terminal = $('#insp-terminal');

  btn.disabled = true;
  btn.textContent = 'Running WASM Test Suite...';
  badge.className = 'badge badge-amber';
  badge.textContent = 'EXECUTING';
  terminal.innerHTML = `<div class="term-cmd">$ wasm32-run ${escapeHtml(item.wasm_test)}</div><div class="term-info">Instantiating compiled Zig 0.17.0 WebAssembly...</div>`;

  try {
    const res = await runShowcaseWasmTest(item.wasm_test);
    state.wasmTestResults.set(item.id, res);
    if (state.selectedIngotId === item.id) {
      renderSingleWasmResult(item, res);
    }
    renderVaultGrid();
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const failRes = {
      ok: false,
      total: 0,
      passed: 0,
      failed: 1,
      elapsedMs: 0,
      log: `[ERROR] ${msg}`,
      wasmBytes: 0,
      error: msg,
    };
    state.wasmTestResults.set(item.id, failRes);
    if (state.selectedIngotId === item.id) {
      renderSingleWasmResult(item, failRes);
    }
    renderVaultGrid();
  } finally {
    if (state.selectedIngotId === item.id) {
      btn.disabled = false;
      btn.innerHTML = '<span class="btn-icon">&#9654;</span> Re-Run Zig 0.17.0 Tests in Browser (WASM)';
    }
  }
}

async function runAllWasmBenchmarks() {
  const btn = $('#btn-run-all-wasm');
  if (state.batchRunning) {
    state.batchAbort = true;
    return;
  }

  const targets = state.showcase.filter((x) => Boolean(x.wasm_test));
  if (!targets.length) return;

  state.batchRunning = true;
  state.batchAbort = false;

  const banner = $('#batch-banner');
  const headline = $('#batch-headline');
  const stats = $('#batch-stats');
  const fill = $('#batch-progress-fill');
  const logEl = $('#batch-log');
  const dot = $('#batch-dot');

  banner.hidden = false;
  dot.className = 'pulse-dot pulse-cyan';
  logEl.innerHTML = '';
  fill.style.width = '0%';
  btn.textContent = 'Stop Batch Run';

  let suitesDone = 0;
  let suitesPassed = 0;
  let totalTests = 0;
  let totalPassed = 0;
  let totalMs = 0;

  for (const item of targets) {
    if (state.batchAbort) break;
    headline.textContent = `Running ${suitesDone + 1}/${targets.length}: ${item.task || item.id}`;
    stats.textContent = `${suitesPassed}/${suitesDone} suites · ${totalPassed}/${totalTests} tests`;

    let res;
    try {
      res = await runShowcaseWasmTest(item.wasm_test);
    } catch (err) {
      res = {
        ok: false,
        total: 0,
        passed: 0,
        failed: 1,
        elapsedMs: 0,
        log: `[ERROR] ${err instanceof Error ? err.message : String(err)}`,
        wasmBytes: 0,
      };
    }

    state.wasmTestResults.set(item.id, res);
    suitesDone += 1;
    if (res.ok) suitesPassed += 1;
    totalTests += res.total;
    totalPassed += res.passed;
    totalMs += res.elapsedMs;

    fill.style.width = `${Math.round((suitesDone / targets.length) * 100)}%`;

    const row = document.createElement('div');
    row.className = res.ok ? 'term-pass' : 'term-fail';
    row.textContent = `[${res.ok ? 'PASS' : 'FAIL'}] ${item.task || item.id} — ${res.passed}/${res.total} tests · ${res.elapsedMs.toFixed(2)} ms · ${fmtKB(res.wasmBytes)}`;
    logEl.appendChild(row);
    logEl.scrollTop = logEl.scrollHeight;

    if (state.selectedIngotId === item.id) {
      renderSingleWasmResult(item, res);
    }
    renderVaultGrid();
  }

  state.batchRunning = false;
  const allOk = suitesPassed === suitesDone && !state.batchAbort;
  dot.className = allOk ? 'pulse-dot' : 'hud-dot error';
  headline.textContent = state.batchAbort
    ? `Batch stopped at ${suitesDone}/${targets.length} suites.`
    : allOk
      ? `ALL ${suitesPassed}/${targets.length} WASM SUITES VERIFIED LIVE IN BROWSER`
      : `Batch finished: ${suitesPassed}/${suitesDone} suites passed`;
  stats.textContent = `${totalPassed}/${totalTests} tests passed · ${totalMs.toFixed(2)} ms total`;
  btn.innerHTML = `<span class="btn-icon">&#9654;</span> Run All WASM Benchmarks (${targets.length})`;
}

function closeVaultInspector() {
  state.selectedIngotId = null;
  $('#vault-inspector').hidden = true;
  renderVaultGrid();
  if (window.location.hash.startsWith('#showcase:')) {
    history.replaceState(null, '', '#sec-vault');
  }
}

function initVaultEvents() {
  $('#vault-search').addEventListener('input', (e) => {
    state.vaultSearch = e.target.value;
    renderVaultGrid();
  });
  $('#vault-house-filter').addEventListener('change', (e) => {
    state.vaultHouse = e.target.value;
    renderVaultGrid();
  });
  $('#vault-domain-filter').addEventListener('change', (e) => {
    state.vaultDomain = e.target.value;
    renderVaultGrid();
  });
  $('#vault-wasm-only').addEventListener('change', (e) => {
    state.vaultWasmOnly = e.target.checked;
    renderVaultGrid();
  });

  $('#vault-grid').addEventListener('click', (e) => {
    const card = e.target.closest('[data-ingot-id]');
    if (!card) return;
    openVaultIngot(card.dataset.ingotId, { updateHash: true, scrollIntoView: true });
  });

  $('#btn-insp-close').addEventListener('click', closeVaultInspector);
  $('#btn-insp-copy').addEventListener('click', (e) => {
    copyText(e.currentTarget.dataset.copySrc || '', e.currentTarget, 'Copied!');
  });
  $('#btn-insp-permalink').addEventListener('click', (e) => {
    if (!state.selectedIngotId) return;
    const url = `${window.location.origin}${window.location.pathname}#showcase:${encodeURIComponent(state.selectedIngotId)}`;
    copyText(url, e.currentTarget, 'Link Copied');
  });

  $('#btn-insp-prev').addEventListener('click', () => {
    const list = getFilteredVaultItems();
    const idx = list.findIndex((x) => x.id === state.selectedIngotId);
    if (idx > 0) openVaultIngot(list[idx - 1].id, { updateHash: true, scrollIntoView: false });
  });
  $('#btn-insp-next').addEventListener('click', () => {
    const list = getFilteredVaultItems();
    const idx = list.findIndex((x) => x.id === state.selectedIngotId);
    if (idx >= 0 && idx < list.length - 1) openVaultIngot(list[idx + 1].id, { updateHash: true, scrollIntoView: false });
  });

  $('#btn-run-single-wasm').addEventListener('click', runActiveIngotWasm);
  $('#btn-run-all-wasm').addEventListener('click', runAllWasmBenchmarks);
}

function decodeShowcaseHash(hash) {
  if (typeof hash !== 'string' || !hash.startsWith('#showcase:')) return null;
  try {
    return decodeURIComponent(hash.slice('#showcase:'.length));
  } catch {
    return null;
  }
}

/* Deep-link handling for #showcase:<id> */
function handleDeepLinkHash() {
  const rawId = decodeShowcaseHash(window.location.hash || '');
  if (!rawId || !state.showcase.length) return;

  // Ensure filters do not hide the deep-linked ingot
  const match = state.showcase.find((x) => x.id === rawId) || state.showcase.find((x) => x.task === rawId);
  if (!match) return;

  const filtered = getFilteredVaultItems();
  if (!filtered.some((x) => x.id === match.id)) {
    state.vaultSearch = '';
    state.vaultHouse = '';
    state.vaultDomain = '';
    state.vaultWasmOnly = false;
    $('#vault-search').value = '';
    $('#vault-house-filter').value = '';
    $('#vault-domain-filter').value = '';
    $('#vault-wasm-only').checked = false;
  }

  openVaultIngot(match.id, { updateHash: false, scrollIntoView: true });
}

/* ==========================================================================
   SECTION 6: BROADCAST BOOTH (MAXIMUS & DR. VESPERA)
   ========================================================================== */

function getFilteredEpisodes() {
  const q = state.episodeSearch.trim().toLowerCase();
  return state.episodes.filter((ep) => {
    if (!q) return true;
    const hay = `${ep.title || ''} ${ep.maximus || ''} ${ep.vespera || ''} ${ep.body || ''} ${ep.timestamp || ''}`.toLowerCase();
    return hay.includes(q);
  });
}

function renderBroadcastList() {
  const listEl = $('#episode-list');
  const filtered = getFilteredEpisodes();
  $('#broadcast-count').textContent = String(filtered.length);

  if (!filtered.length) {
    listEl.innerHTML = '<div class="empty-state mono">No broadcast episodes match your search.</div>';
    if (!state.episodes.length) {
      $('#broadcast-reader').innerHTML = '<div class="empty-state mono">Awaiting Broadcast Booth episodes in commentary.json.</div>';
    }
    return;
  }

  if (state.activeEpisodeId === null || !filtered.some((e) => String(e.id) === String(state.activeEpisodeId))) {
    state.activeEpisodeId = filtered[0].id;
  }

  listEl.innerHTML = filtered.map((ep, idx) => {
    const isAct = String(ep.id) === String(state.activeEpisodeId);
    const epNum = ep.id !== undefined ? `EP ${String(ep.id).padStart(2, '0')}` : `EP ${idx + 1}`;
    return `
      <button type="button" class="episode-item${isAct ? ' active' : ''}" data-ep-id="${escapeHtml(ep.id)}">
        <div class="episode-item-meta mono">
          <span class="text-amber">${escapeHtml(epNum)}</span>
          <span>${escapeHtml(shortDate(ep.timestamp || ep.date || ''))}</span>
        </div>
        <div class="episode-item-title">${escapeHtml(ep.title || 'Arena Dispatch')}</div>
      </button>
    `;
  }).join('');

  renderActiveEpisode();
}

function renderActiveEpisode() {
  const reader = $('#broadcast-reader');
  const ep = state.episodes.find((e) => String(e.id) === String(state.activeEpisodeId));
  if (!ep) {
    reader.innerHTML = '<div class="empty-state mono">Select an episode to read arena commentary.</div>';
    return;
  }

  const blocks = [];
  if (ep.maximus && String(ep.maximus).trim()) {
    blocks.push(`
      <div class="speaker-card speaker-maximus">
        <div class="speaker-tag mono">MAXIMUS &lsquo;COMPTIME&rsquo; SPLAT // PLAY-BY-PLAY</div>
        <div class="md-body">${renderSafeMarkdown(ep.maximus)}</div>
      </div>
    `);
  }
  if (ep.vespera && String(ep.vespera).trim()) {
    blocks.push(`
      <div class="speaker-card speaker-vespera">
        <div class="speaker-tag mono">DR. VESPERA &lsquo;SIMD&rsquo; VANCE // SILICON AUTOPSY</div>
        <div class="md-body">${renderSafeMarkdown(ep.vespera)}</div>
      </div>
    `);
  }
  if (blocks.length === 0 && ep.body && String(ep.body).trim()) {
    blocks.push(`<div class="md-body">${renderSafeMarkdown(ep.body)}</div>`);
  }

  reader.innerHTML = `
    <header class="ep-header">
      <div class="ep-meta-row mono">
        <span class="badge badge-amber">EPISODE ${escapeHtml(String(ep.id ?? ''))}</span>
        <span>${escapeHtml(fmtTimestamp(ep.timestamp || ep.date))}</span>
      </div>
      <h3 class="ep-title">${escapeHtml(ep.title || 'Broadcast Dispatch')}</h3>
    </header>
    ${blocks.join('\n') || '<div class="empty-state mono">Episode transcript empty.</div>'}
  `;
}

function initBroadcastEvents() {
  $('#broadcast-search').addEventListener('input', (e) => {
    state.episodeSearch = e.target.value;
    renderBroadcastList();
  });

  $('#episode-list').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-ep-id]');
    if (!btn) return;
    state.activeEpisodeId = btn.dataset.epId;
    renderBroadcastList();
  });

  // Intercept #showcase:<id> clicks inside rendered commentary
  $('#broadcast-reader').addEventListener('click', (e) => {
    const link = e.target.closest('[data-showcase-jump]');
    if (!link) return;
    e.preventDefault();
    const id = link.dataset.showcaseJump;
    if (id) openVaultIngot(id, { updateHash: true, scrollIntoView: true });
  });
}

/* ==========================================================================
   SECTION 7: DATASET SECTION & HUGGING FACE PROBE
   ========================================================================== */

function getDatasetInfo() {
  const ds = state.leaderboard?.dataset || {};
  const totals = state.leaderboard?.totals || {};
  return {
    name: ds.name || 'ingot-zig-olympics',
    repo: ds.huggingface_repo || 'ego0op/ingot-zig-olympics',
    ingots: ds.ingots_count ?? totals.passes ?? 0,
    verdicts: ds.verdicts_count ?? (numVal(totals.passes) + numVal(totals.fails)),
  };
}

function renderDatasetSection() {
  const info = getDatasetInfo();
  $('#ds-name').textContent = info.name;
  $('#ds-repo-badge').textContent = info.repo;
  $('#ds-repo-inline').textContent = info.repo;
  $('#ds-ingots').textContent = fmtInt(info.ingots);
  $('#ds-verdicts').textContent = fmtInt(info.verdicts);
  $('#link-hf-repo').href = `https://huggingface.co/datasets/${encodeURI(info.repo)}`;
  renderDatasetSnippet(state.activeSnippet);
}

function buildDatasetSnippet(kind) {
  const { repo } = getDatasetInfo();
  if (kind === 'python') {
    return `from datasets import load_dataset

# Stream verified Zig 0.17.0 ingots (all 6 mechanical gates + 12-mutant AST audit)
ds = load_dataset("${repo}", split="train", streaming=True)
perfect = (row for row in ds if row.get("mutation", 0.0) >= 1.0 and not row.get("topic_override", False))
row = next(perfect)
print(row["task"], row["title"])`;
  }
  if (kind === 'zig') {
    return `const std = @import("std");

const Ingot = struct {
    task: []const u8,
    title: []const u8,
    mutation: f64 = 0.0,
};

pub fn main(init: std.process.Init) !void {
    // Parse local JSONL corpus snapshot downloaded from ${repo}
    const io = init.io;
    const gpa = init.gpa;

    const data = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "ingot-zig-olympics/ingots.jsonl",
        gpa,
        .limited(128 * 1024 * 1024),
    );
    defer gpa.free(data);

    var total: usize = 0;
    var perfect: usize = 0;
    var it = std.mem.splitScalar(u8, data, '\\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\\r");
        if (line.len == 0) continue;
        const parsed = try std.json.parseFromSlice(Ingot, gpa, line, .{
            .ignore_unknown_fields = true,
        });
        defer parsed.deinit();
        total += 1;
        if (parsed.value.mutation >= 1.0) {
            perfect += 1;
            if (perfect == 1) {
                std.debug.print("First 1.00 ingot: {s} - {s}\\n", .{ parsed.value.task, parsed.value.title });
            }
        }
    }
    std.debug.print("Verified Zig 0.17.0 ingots: {d} (Perfect 1.00: {d})\\n", .{ total, perfect });
}`;
  }
  return `# Inspect or download via Hugging Face CLI
pip install -U huggingface_hub
hf download ${repo} --repo-type dataset --local-dir ./ingot-zig-olympics`;
}

function renderDatasetSnippet(kind) {
  state.activeSnippet = kind;
  $$('[data-snippet]').forEach((b) => {
    b.classList.toggle('active', b.dataset.snippet === kind);
  });
  const code = buildDatasetSnippet(kind);
  const el = $('#dataset-snippet-code');
  el.textContent = code;
  $('#btn-copy-snippet').dataset.copySrc = code;
}

async function probeHuggingFaceDataset() {
  const info = getDatasetInfo();
  const out = $('#hf-probe-output');
  const btn = $('#btn-probe-hf');
  out.hidden = false;
  out.textContent = `Probing Hugging Face Hub API for ${info.repo}...`;
  btn.disabled = true;

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 7000);

  try {
    const apiUrl = `https://huggingface.co/api/datasets/${encodeURI(info.repo)}`;
    const resp = await fetch(apiUrl, { signal: ctrl.signal, headers: { Accept: 'application/json' } });

    if (resp.ok) {
      const meta = await resp.json();
      const updated = meta.lastModified ? fmtTimestamp(meta.lastModified) : '--';
      const downloads = meta.downloads !== undefined ? fmtInt(meta.downloads) : '--';
      const likes = meta.likes !== undefined ? fmtInt(meta.likes) : '--';
      const files = Array.isArray(meta.siblings) ? meta.siblings.length : '--';
      out.textContent = [
        `STATUS     : LIVE ON HUGGING FACE HUB`,
        `REPO       : ${meta.id || info.repo}`,
        `UPDATED    : ${updated}`,
        `DOWNLOADS  : ${downloads}  |  LIKES: ${likes}  |  FILES: ${files}`,
      ].join('\n');
    } else if (resp.status === 404 || resp.status === 401 || resp.status === 403) {
      out.textContent = [
        `STATUS     : LOCAL STAGING / NOT YET PUBLISHED (HTTP ${resp.status})`,
        `REPO       : ${info.repo}`,
        `SNAPSHOT   : ${fmtInt(info.ingots)} verified ingots · ${fmtInt(info.verdicts)} verdicts bundled locally.`,
        `NOTE       : Push the exported Parquet/JSONL snapshot to Hugging Face Hub to enable remote streaming.`,
      ].join('\n');
    } else {
      out.textContent = `STATUS     : HUB RETURNED HTTP ${resp.status} for ${info.repo}. Local snapshot active (${fmtInt(info.ingots)} ingots).`;
    }
  } catch (err) {
    const reason = err && err.name === 'AbortError' ? 'Request timed out (7s)' : 'Offline / network blocked';
    out.textContent = [
      `STATUS     : UNREACHABLE (${reason})`,
      `REPO       : ${info.repo}`,
      `SNAPSHOT   : Running 100% offline against local verified telemetry (${fmtInt(info.ingots)} ingots, ${fmtInt(info.verdicts)} verdicts).`,
    ].join('\n');
  } finally {
    clearTimeout(timer);
    btn.disabled = false;
  }
}

function initDatasetEvents() {
  $$('[data-snippet]').forEach((btn) => {
    btn.addEventListener('click', () => renderDatasetSnippet(btn.dataset.snippet));
  });
  $('#btn-copy-snippet').addEventListener('click', (e) => {
    copyText(e.currentTarget.dataset.copySrc || '', e.currentTarget, 'Copied!');
  });
  $('#btn-probe-hf').addEventListener('click', probeHuggingFaceDataset);
}

/* ==========================================================================
   STICKY NAVIGATION SCROLL-SPY & GLOBAL KEYBOARD SHORTCUTS
   ========================================================================== */

function initNavigationAndShortcuts() {
  const tabs = $$('#nav-tabs .nav-tab');
  const sections = tabs
    .map((t) => document.getElementById(t.dataset.section))
    .filter(Boolean);

  if ('IntersectionObserver' in window && sections.length) {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (!visible.length) return;
        const activeId = visible[0].target.id;
        tabs.forEach((t) => t.classList.toggle('active', t.dataset.section === activeId));
      },
      { rootMargin: '-18% 0px -65% 0px', threshold: [0.05, 0.25, 0.5] }
    );
    sections.forEach((sec) => observer.observe(sec));
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (!$('#source-modal').hidden) {
        closeSourceModal();
      } else if (!$('#vault-inspector').hidden) {
        closeVaultInspector();
      }
    }
  });

  window.addEventListener('hashchange', handleDeepLinkHash);
}

/* ==========================================================================
   BOOTSTRAP
   ========================================================================== */

async function bootstrap() {
  initWasmStage();
  initSourceModalEvents();
  initLeaderboardEvents();
  initHeatmapEvents();
  initVaultEvents();
  initBroadcastEvents();
  initDatasetEvents();
  initNavigationAndShortcuts();

  const [lbRes, histRes, exRes, scRes, commRes] = await Promise.allSettled([
    fetchJsonSafe('data/leaderboard.json'),
    fetchJsonSafe('data/history/index.json'),
    fetchJsonSafe('data/exhibits.json'),
    fetchJsonSafe('data/showcase/index.json'),
    fetchJsonSafe('commentary.json'),
  ]);

  state.leaderboard = lbRes.status === 'fulfilled' ? lbRes.value : null;
  state.history = histRes.status === 'fulfilled' ? histRes.value : null;
  state.exhibits = exRes.status === 'fulfilled' && Array.isArray(exRes.value?.exhibits) ? exRes.value.exhibits : [];
  state.showcase = scRes.status === 'fulfilled' && Array.isArray(scRes.value?.items) ? scRes.value.items : [];
  state.episodes = commRes.status === 'fulfilled' && Array.isArray(commRes.value?.episodes) ? commRes.value.episodes : [];

  // Render all telemetry views
  renderHeaderAndKpis();
  renderExhibitRail();
  if (state.exhibits.length > 0) {
    selectExhibit(0);
  }

  renderConstructorsTable();
  renderHeadToHead();
  populateGladiatorHouseFilter();
  renderGladiatorsTable();

  renderHistoryCharts();
  renderDomainHeatmap();

  populateVaultFilters();
  renderVaultGrid();

  renderBroadcastList();
  renderDatasetSection();
  initCorpus({ escapeHtml, fmtInt, fmtCompact, fmtTimestamp, fetchJsonSafe, copyText, renderZigCodeHtml });

  // Process any initial #showcase:<id> deep-link
  handleDeepLinkHash();
}

bootstrap();
