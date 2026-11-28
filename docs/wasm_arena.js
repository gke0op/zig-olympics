/**
 * ZIG OLYMPICS // Bare-Metal WebAssembly Host (ES2022, Zero Dependencies)
 * - Tier 2: ArgusExhibitHost (CPU RGBA8888 framebuffer exhibits via rAF)
 * - Tier 1: runShowcaseWasmTest (compiled Zig 0.17.0 wasm32-freestanding test suites)
 */

const textDecoder = new TextDecoder('utf-8', { fatal: false });

/**
 * Validate a relative or same-origin URL before fetching.
 * Rejects cross-origin http(s), protocol-relative //, control characters/backslashes,
 * and dangerous schemes (javascript:, data:, vbscript:, file:, etc.).
 * @param {string} url
 * @returns {string}
 */
export function assertSafeWasmUrl(url) {
  if (typeof url !== 'string' || !url.trim()) {
    throw new Error('Missing WASM binary URL.');
  }
  const trimmed = url.trim();
  if (/[\u0000-\u001f\u007f\\]/.test(trimmed)) {
    throw new Error('Blocked unsafe WASM URL characters.');
  }

  const hasScheme = /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(trimmed);
  const isProtoRelative = trimmed.startsWith('//');
  if (hasScheme || isProtoRelative) {
    const loc =
      (typeof window !== 'undefined' && window.location) ||
      (typeof globalThis !== 'undefined' && globalThis.location);
    if (!loc || !loc.href || !loc.origin || loc.origin === 'null') {
      throw new Error('Blocked cross-origin or absolute WASM URL.');
    }
    let parsed;
    try {
      parsed = new URL(trimmed, loc.href);
    } catch {
      throw new Error('Blocked malformed WASM URL.');
    }
    if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || parsed.origin !== loc.origin) {
      throw new Error(`Blocked cross-origin or unsafe WASM URL: ${trimmed}`);
    }
    return trimmed;
  }

  return trimmed;
}

/**
 * Instantiate a WASM module using instantiateStreaming with graceful arrayBuffer fallback.
 * @param {string} url
 * @param {WebAssembly.Imports} [imports]
 * @returns {Promise<{ instance: WebAssembly.Instance, module: WebAssembly.Module, exports: Record<string, any>, wasmBytes: number }>}
 */
export async function instantiateWasm(url, imports = { env: {} }) {
  const safeUrl = assertSafeWasmUrl(url);
  const resp = await fetch(safeUrl, { cache: 'no-cache' });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} while fetching ${safeUrl}`);
  }

  const contentLength = Number(resp.headers.get('content-length')) || 0;
  const contentType = (resp.headers.get('content-type') || '').toLowerCase();
  let result;
  let wasmBytes = contentLength;

  if (typeof WebAssembly.instantiateStreaming === 'function' && contentType.includes('application/wasm')) {
    const clone = resp.clone();
    try {
      result = await WebAssembly.instantiateStreaming(resp, imports);
      if (!wasmBytes) {
        const buf = await clone.arrayBuffer();
        wasmBytes = buf.byteLength;
      } else if (clone.body && typeof clone.body.cancel === 'function') {
        clone.body.cancel().catch(() => {});
      }
    } catch {
      const buf = await clone.arrayBuffer();
      wasmBytes = buf.byteLength;
      result = await WebAssembly.instantiate(buf, imports);
    }
  } else {
    const buf = await resp.arrayBuffer();
    wasmBytes = buf.byteLength;
    result = await WebAssembly.instantiate(buf, imports);
  }

  return {
    instance: result.instance,
    module: result.module,
    exports: result.instance.exports,
    wasmBytes,
  };
}

/**
 * Deterministic 32-bit FNV-1a seed from an exhibit slug so first load starts cleanly.
 * @param {string} str
 * @returns {number}
 */
function hashSeed(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0) || 0x5a160142;
}

/**
 * Generate a fresh non-zero u32 RNG seed.
 * @returns {number}
 */
function randomU32Seed() {
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    const arr = new Uint32Array(1);
    crypto.getRandomValues(arr);
    return (arr[0] >>> 0) || 0x1337c0de;
  }
  return ((Math.floor(Math.random() * 0xffffffff) >>> 0) || 0x1337c0de);
}

/**
 * Tier 2 Interactive Exhibit Host for Argus-compatible Zig WASM32 exhibits.
 */
export class ArgusExhibitHost {
  /**
   * @param {object} opts
   * @param {HTMLCanvasElement} opts.canvas
   * @param {number} [opts.width=480]
   * @param {number} [opts.height=320]
   * @param {(metrics: { frameMs: number, fps: number, wasmBytes: number, width: number, height: number }) => void} [opts.onMetrics]
   * @param {(status: 'idle'|'loading'|'live'|'paused'|'error', detail?: string) => void} [opts.onStatus]
   */
  constructor({ canvas, width = 480, height = 320, onMetrics = null, onStatus = null }) {
    if (!canvas) throw new Error('ArgusExhibitHost requires a <canvas> element.');
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false, desynchronized: true }) || canvas.getContext('2d');
    this.targetWidth = Math.max(64, Math.min(640, width | 0));
    this.targetHeight = Math.max(64, Math.min(420, height | 0));
    this.width = this.targetWidth;
    this.height = this.targetHeight;

    this.onMetrics = onMetrics;
    this.onStatus = onStatus;

    this.exports = null;
    this.wasmBytes = 0;
    this.exhibit = null;
    this.seed = 0x5a160142;
    this.imageData = null;

    this.paused = false;
    this.rafId = 0;
    this.loadSeq = 0;
    this.timeS = 0;
    this.lastRafTs = 0;

    this.params = [0.5, 0.5];
    this._pendingParams = null;
    this.pointerDown = false;
    this.pointerX = 0.5;
    this.pointerY = 0.5;

    // Rolling 30-frame telemetry ring buffers
    this._frameTimes = new Float64Array(30);
    this._frameIntervals = new Float64Array(30);
    this._ringIdx = 0;
    this._ringCount = 0;
    this._lastMetricEmit = 0;

    this._onPointerDown = this._handlePointer.bind(this, 'down');
    this._onPointerMove = this._handlePointer.bind(this, 'move');
    this._onPointerUp = this._handlePointer.bind(this, 'up');
    this._onPointerLeave = this._handlePointer.bind(this, 'leave');
    this._onVisibilityChange = this._handleVisibilityChange.bind(this);
    this._tick = this._loop.bind(this);

    this._attachListeners();
  }

  _attachListeners() {
    this.canvas.addEventListener('pointerdown', this._onPointerDown);
    this.canvas.addEventListener('pointermove', this._onPointerMove);
    this.canvas.addEventListener('pointerup', this._onPointerUp);
    this.canvas.addEventListener('pointercancel', this._onPointerUp);
    this.canvas.addEventListener('pointerleave', this._onPointerLeave);
    document.addEventListener('visibilitychange', this._onVisibilityChange);
  }

  _detachListeners() {
    this.canvas.removeEventListener('pointerdown', this._onPointerDown);
    this.canvas.removeEventListener('pointermove', this._onPointerMove);
    this.canvas.removeEventListener('pointerup', this._onPointerUp);
    this.canvas.removeEventListener('pointercancel', this._onPointerUp);
    this.canvas.removeEventListener('pointerleave', this._onPointerLeave);
    document.removeEventListener('visibilitychange', this._onVisibilityChange);
  }

  /**
   * Load and start an Argus WASM exhibit.
   * @param {object} exhibitMeta
   */
  async load(exhibitMeta) {
    const seq = ++this.loadSeq;
    this._stopLoop();
    this.exports = null;
    this.exhibit = exhibitMeta;
    this.params = [0.5, 0.5];
    this._pendingParams = new Map();
    this._resetTelemetry();

    if (this.onStatus) this.onStatus('loading', `Loading ${exhibitMeta.title || exhibitMeta.slug}...`);

    try {
      const { exports, wasmBytes } = await instantiateWasm(exhibitMeta.wasm, { env: {} });
      if (seq !== this.loadSeq) return null; // Superseded by a newer selection

      const required = ['memory', 'argus_init', 'argus_step', 'argus_draw', 'argus_pixels'];
      for (const name of required) {
        if (!exports[name]) {
          throw new Error(`Exhibit WASM missing required export "${name}".`);
        }
      }

      this.exports = exports;
      this.wasmBytes = wasmBytes || Number(exhibitMeta.wasm_bytes) || 0;
      this.seed = hashSeed(String(exhibitMeta.slug || exhibitMeta.title || 'zig-olympics'));
      this.timeS = 0;
      this.paused = false;

      // Initialize exhibit framebuffer & simulation state
      exports.argus_init(this.targetWidth >>> 0, this.targetHeight >>> 0, this.seed >>> 0);

      const actualW = typeof exports.argus_width === 'function' ? (exports.argus_width() >>> 0) : this.targetWidth;
      const actualH = typeof exports.argus_height === 'function' ? (exports.argus_height() >>> 0) : this.targetHeight;
      this.width = actualW > 0 ? actualW : this.targetWidth;
      this.height = actualH > 0 ? actualH : this.targetHeight;

      if (this.canvas.width !== this.width || this.canvas.height !== this.height) {
        this.canvas.width = this.width;
        this.canvas.height = this.height;
      }
      this.imageData = this.ctx.createImageData(this.width, this.height);

      // Apply manifest defaults while preserving any setParam() calls made during async load()
      const pending = this._pendingParams;
      this._pendingParams = null;
      const appliedIndices = new Set();
      if (Array.isArray(exhibitMeta.params)) {
        for (const p of exhibitMeta.params) {
          const idx = Number(p.idx) | 0;
          const val =
            pending && pending.has(idx)
              ? pending.get(idx)
              : Math.max(0, Math.min(1, Number(p.default ?? 0.5)));
          this.params[idx] = val;
          appliedIndices.add(idx);
          if (typeof exports.argus_param === 'function') {
            exports.argus_param(idx >>> 0, val);
          }
        }
      }
      if (pending) {
        for (const [idx, val] of pending.entries()) {
          if (appliedIndices.has(idx)) continue;
          this.params[idx] = val;
          if (typeof exports.argus_param === 'function') {
            exports.argus_param(idx >>> 0, val);
          }
        }
      }

      // Render an immediate first frame
      const t0 = performance.now();
      exports.argus_step(1 / 60);
      exports.argus_draw(0.0);
      this._blit();
      const t1 = performance.now();
      this._recordSample(t1 - t0, 16.67);
      this._emitMetrics(t1);

      if (!document.hidden) {
        if (this.onStatus) this.onStatus('live');
        this._startLoop();
      } else if (this.onStatus) {
        this.onStatus('paused', 'Tab hidden');
      }

      return {
        wasmBytes: this.wasmBytes,
        width: this.width,
        height: this.height,
        seed: this.seed,
      };
    } catch (err) {
      if (seq !== this.loadSeq) return null;
      this.exports = null;
      this._pendingParams = null;
      const message = err instanceof Error ? err.message : String(err);
      if (this.onStatus) this.onStatus('error', message);
      return null;
    }
  }

  /**
   * Update a normalized [0..1] exhibit parameter.
   * @param {number} idx
   * @param {number} val
   */
  setParam(idx, val) {
    const slot = idx | 0;
    const clamped = Math.max(0, Math.min(1, Number(val) || 0));
    this.params[slot] = clamped;
    if (this._pendingParams) {
      this._pendingParams.set(slot, clamped);
    }
    if (!this.exports) return;
    try {
      if (typeof this.exports.argus_param === 'function') {
        this.exports.argus_param(slot >>> 0, clamped);
      }
      if (this.paused) {
        this.exports.argus_draw(this.timeS);
        this._blit();
      }
    } catch (err) {
      this._handleRuntimeTrap(err);
    }
  }

  /**
   * Re-initialize the active exhibit with a fresh random seed.
   * @returns {number}
   */
  reseed() {
    this.seed = randomU32Seed();
    if (!this.exports) return this.seed;
    try {
      this.timeS = 0;
      this.exports.argus_init(this.width >>> 0, this.height >>> 0, this.seed >>> 0);
      if (typeof this.exports.argus_param === 'function') {
        for (let i = 0; i < this.params.length; i += 1) {
          if (typeof this.params[i] === 'number') {
            this.exports.argus_param(i >>> 0, this.params[i]);
          }
        }
      }
      this.exports.argus_step(1 / 60);
      this.exports.argus_draw(0.0);
      this._blit();
    } catch (err) {
      this._handleRuntimeTrap(err);
    }
    return this.seed;
  }

  /**
   * Toggle simulation pause state.
   * @returns {boolean} New paused state
   */
  togglePause() {
    this.setPaused(!this.paused);
    return this.paused;
  }

  /**
   * Explicitly set pause state.
   * @param {boolean} shouldPause
   */
  setPaused(shouldPause) {
    this.paused = Boolean(shouldPause);
    if (!this.exports) return;
    if (this.paused) {
      this._stopLoop();
      if (this.onStatus) this.onStatus('paused');
    } else if (!document.hidden) {
      if (this.onStatus) this.onStatus('live');
      this._startLoop();
    }
  }

  _handlePointer(kind, event) {
    if (!this.exports || typeof this.exports.argus_pointer !== 'function') return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const nx = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
    this.pointerX = nx;
    this.pointerY = ny;

    if (kind === 'down') {
      this.pointerDown = true;
      try {
        if (typeof this.canvas.setPointerCapture === 'function') {
          this.canvas.setPointerCapture(event.pointerId);
        }
      } catch {
        // Ignore capture failures on synthetic events
      }
    } else if (kind === 'up') {
      this.pointerDown = false;
      try {
        if (
          typeof this.canvas.hasPointerCapture === 'function' &&
          typeof this.canvas.releasePointerCapture === 'function' &&
          this.canvas.hasPointerCapture(event.pointerId)
        ) {
          this.canvas.releasePointerCapture(event.pointerId);
        }
      } catch {
        // Ignore release failures on synthetic events
      }
    } else if (kind === 'leave') {
      let hasCapture = false;
      try {
        hasCapture =
          typeof this.canvas.hasPointerCapture === 'function' &&
          this.canvas.hasPointerCapture(event.pointerId);
      } catch {
        hasCapture = false;
      }
      if (!hasCapture) {
        this.pointerDown = false;
      }
    }

    try {
      this.exports.argus_pointer(nx, ny, this.pointerDown ? 1 : 0);
      if (this.paused) {
        this.exports.argus_draw(this.timeS);
        this._blit();
      }
    } catch (err) {
      this._handleRuntimeTrap(err);
    }
  }

  _handleVisibilityChange() {
    if (!this.exports) return;
    if (document.hidden) {
      this._stopLoop();
    } else if (!this.paused) {
      this.lastRafTs = 0;
      if (this.onStatus) this.onStatus('live');
      this._startLoop();
    }
  }

  _startLoop() {
    if (this.rafId || !this.exports || this.paused || document.hidden) return;
    this.lastRafTs = 0;
    this.rafId = requestAnimationFrame(this._tick);
  }

  _stopLoop() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
  }

  _loop(now) {
    this.rafId = 0;
    if (!this.exports || this.paused || document.hidden) return;

    const rawDeltaMs = this.lastRafTs ? (now - this.lastRafTs) : 16.67;
    this.lastRafTs = now;
    const dt = Math.max(0.001, Math.min(0.05, rawDeltaMs / 1000));
    this.timeS += dt;

    try {
      const t0 = performance.now();
      this.exports.argus_step(dt);
      this.exports.argus_draw(this.timeS);
      this._blit();
      const t1 = performance.now();

      this._recordSample(t1 - t0, rawDeltaMs);
      if (now - this._lastMetricEmit >= 160) {
        this._emitMetrics(now);
      }
    } catch (err) {
      this._handleRuntimeTrap(err);
      return;
    }

    this.rafId = requestAnimationFrame(this._tick);
  }

  _blit() {
    const exports = this.exports;
    if (!exports || !this.imageData) return;

    const ptr = exports.argus_pixels() >>> 0;
    const byteLen = this.width * this.height * 4;
    const buf = exports.memory.buffer;
    if (ptr + byteLen > buf.byteLength) {
      throw new Error(`Framebuffer pointer 0x${ptr.toString(16)} exceeds linear memory (${buf.byteLength} bytes).`);
    }

    const src = new Uint8ClampedArray(buf, ptr, byteLen);
    this.imageData.data.set(src);
    this.ctx.putImageData(this.imageData, 0, 0);
  }

  _resetTelemetry() {
    this._ringIdx = 0;
    this._ringCount = 0;
    this._lastMetricEmit = 0;
  }

  _recordSample(frameMs, intervalMs) {
    const safeFrameMs = Number.isFinite(frameMs) ? Math.max(0, frameMs) : 0;
    if (!Number.isFinite(intervalMs) || (intervalMs > 250 && safeFrameMs < 250)) {
      // Skip tab-suspend / resume gap spikes so rolling FPS HUD stays accurate
      if (this._ringCount === 0) {
        this._frameTimes[0] = safeFrameMs;
        this._frameIntervals[0] = 16.67;
        this._ringIdx = 1 % this._frameTimes.length;
        this._ringCount = 1;
      }
      return;
    }
    this._frameTimes[this._ringIdx] = safeFrameMs;
    this._frameIntervals[this._ringIdx] = Math.max(1, Math.min(250, intervalMs));
    this._ringIdx = (this._ringIdx + 1) % this._frameTimes.length;
    if (this._ringCount < this._frameTimes.length) this._ringCount += 1;
  }

  _emitMetrics(now) {
    this._lastMetricEmit = now;
    if (!this.onMetrics || this._ringCount === 0) return;

    let sumMs = 0;
    let sumInt = 0;
    for (let i = 0; i < this._ringCount; i += 1) {
      sumMs += this._frameTimes[i];
      sumInt += this._frameIntervals[i];
    }
    const avgMs = sumMs / this._ringCount;
    const avgInterval = sumInt / this._ringCount;
    const fps = avgInterval > 0 ? Math.min(240, 1000 / avgInterval) : 60;

    this.onMetrics({
      frameMs: avgMs,
      fps,
      wasmBytes: this.wasmBytes,
      width: this.width,
      height: this.height,
    });
  }

  _handleRuntimeTrap(err) {
    this._stopLoop();
    const message = err instanceof Error ? err.message : String(err);
    if (this.onStatus) this.onStatus('error', `WASM trap: ${message}`);
  }

  destroy() {
    this.loadSeq += 1;
    this._stopLoop();
    this._detachListeners();
    this.exports = null;
    this.imageData = null;
    this._pendingParams = null;
  }
}

/**
 * Safely extract test counters and UTF-8 log buffer from a Tier 1 showcase test WASM instance.
 * Works both on clean completion and immediately after a WebAssembly.RuntimeError trap.
 * @param {Record<string, any>} exports
 */
function readTestExports(exports) {
  const safeCall = (name) => {
    if (typeof exports[name] !== 'function') return 0;
    try {
      return exports[name]() >>> 0;
    } catch {
      return 0;
    }
  };

  const total = safeCall('get_total');
  const passed = safeCall('get_passed');
  const failed = safeCall('get_failed');

  let log = '';
  if (exports.memory && typeof exports.get_log_ptr === 'function' && typeof exports.get_log_len === 'function') {
    const ptr = safeCall('get_log_ptr');
    const len = safeCall('get_log_len');
    const buf = exports.memory.buffer;
    if (len > 0 && ptr < buf.byteLength) {
      const clampedLen = Math.min(len, buf.byteLength - ptr);
      log = textDecoder.decode(new Uint8Array(buf, ptr, clampedLen));
    }
  }

  return { total, passed, failed, log };
}

/**
 * Tier 1 Live WASM Test Runner.
 * Instantiates a compiled Zig 0.17.0 wasm32-freestanding test suite, executes run_all_tests(),
 * and returns verified counts, timing, binary size, and decoded UTF-8 log.
 *
 * @param {string} wasmUrl
 * @returns {Promise<{ ok: boolean, total: number, passed: number, failed: number, elapsedMs: number, log: string, wasmBytes: number, error: string|null }>}
 */
export async function runShowcaseWasmTest(wasmUrl) {
  const { exports, wasmBytes } = await instantiateWasm(wasmUrl, { env: {} });

  if (typeof exports.run_all_tests !== 'function') {
    throw new Error('WASM test binary missing required export "run_all_tests".');
  }

  let trapError = null;
  let returnCode = 0;
  const t0 = performance.now();
  try {
    const res = exports.run_all_tests();
    if (typeof res === 'number') returnCode = res;
  } catch (err) {
    trapError = err instanceof Error ? err.message : String(err);
  }
  const t1 = performance.now();

  const state = readTestExports(exports);
  let { total, passed, failed, log } = state;

  if (trapError) {
    failed = Math.max(failed, 1);
    if (total < passed + failed) total = passed + failed;
    const trapLine = `[TRAP] WebAssembly RuntimeError: ${trapError}`;
    log = log ? `${log.trimEnd()}\n${trapLine}` : trapLine;
  }

  const ok = !trapError && failed === 0 && (total > 0 ? passed === total : returnCode === 0);

  return {
    ok,
    total,
    passed,
    failed,
    elapsedMs: Math.max(0, t1 - t0),
    log,
    wasmBytes,
    error: trapError,
  };
}
