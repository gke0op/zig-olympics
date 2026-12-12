# Zig Olympics — Bare-Metal Zig `0.17.0` LLM Code-Synthesis Benchmark

[![Zig 0.17.0](https://img.shields.io/badge/Zig-0.17.0-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/)
[![Verified Tokens](https://img.shields.io/badge/Verified_Tokens-112,626,905-0ea5e9)](https://gke0op.github.io/zig-olympics/)
[![Verified Passes](https://img.shields.io/badge/Verified_Passes-22,452-10b981)](https://gke0op.github.io/zig-olympics/)
[![Perfect 1.00 Kills](https://img.shields.io/badge/Perfect_1.00_Kills-1427-f59e0b)](data/showcase/index.json)
[![HF Dataset](https://img.shields.io/badge/HuggingFace-ingot--zig--olympics-ffd21e)](https://huggingface.co/datasets/ego0op/ingot-zig-olympics)

> **Live Interactive Arena (WASM32 Exhibits + In-Browser Zig Test Runner):** https://gke0op.github.io/zig-olympics/
> **Verified Ingots Dataset:** https://huggingface.co/datasets/ego0op/ingot-zig-olympics (`22,452` passing Zig `0.17.0` ingots)
> **Last Snapshot Sync:** `2026-12-10T18:30:16Z`

**Zig Olympics** is a 100% Pure Zig `0.17.0` mechanical benchmark and continuous tournament evaluating frontier and open-weights LLMs on standalone bare-metal systems, compilers, SIMD/linear algebra, cryptography, coding theory, and neural-kernel synthesis. Every submission is graded mechanically with **zero LLM-as-a-judge**.

## Snapshot Totals

| Verified Tokens | Verified Passes | Overall Pass % | Mean 12-Mutant Kill | Perfect `1.00` (12/12) | Houses (Passing / Total) | Benchmark Cards |
| ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **112,626,905** | **22,452** | **38.6%** | **0.788** | **1427** | **28 / 58** | **14,024** |

## Mechanical Verification Methodology (6 Gates + 12-Mutant AST Engine)

Every candidate submission must clear six deterministic gates in `src/grader.zig`:
1. **Anti-Boilerplate & Static API Gate:** `flate`/zlib compression ratio `>= 0.12`, minimum density limits, and a Zig-lexer banned-API gate blocking `@cImport`, FFI `extern fn`, inline `asm`, non-top-level `@import`, and `std` host OS/FS/net/process namespaces *(note: static lexer gate + kernel process timeout — run untrusted third-party submissions inside an OS container/VM)*.
2. **Formatting & AST Gate:** Strict `zig fmt --check` and `zig ast-check` on Zig `0.17.0`.
3. **Two-Stage Compile & Isolated Execution:** `zig test --test-no-exec` followed by leaf binary execution under kernel hard timeouts and leak-checked `std.testing.allocator`.
4. **Test & Assertion Density:** `>= max(5, ceil(lines / 60))` tests and `>= 2` assertions per test.
5. **12-Mutant Behavioral Kill Engine:** Deterministic `Sha256`-seeded AST mutations (operator flips, boundary shifts, constant perturbations); requires `>= 0.60` kill rate (`1.00` = 12/12 mutants killed).
6. **Originality Gate:** Optional `Blake2b(64)` 13-gram corpus & cross-submission Jaccard `< 0.50` check (`--corpus-grams <path>`).

Two evaluation harnesses run in parallel:
- **Track A (`4-Turn Stateless SEARCH/REPLACE`):** Single-shot + compiler-guided diff patching across OpenRouter, Gemini, Groq, and NVIDIA endpoints.
- **Track B (`15-Turn Agentic Tool Loop`):** Interactive multi-turn `zig test` iteration via sharded OpenCode runners.

---

## 1. Overall Constructors' Championship (Endurance & Throughput)

Ranked by **Total Verified Zig `0.17.0` Tokens** (all passing Houses shown; 58 total Houses tracked in [`data/leaderboard.json`](data/leaderboard.json)).

| Rank | House | Track | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Verified Tokens | Avg Tok/Pass |
| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OR-Muse-Ember-1.1** | A | 16734 | 27242 | 38.1% | 0.786 | 968 | 89,537,256 | 5,351 |
| 2 | **OR-Particle-1** | A | 2147 | 925 | 69.9% | 0.794 | 175 | 7,400,726 | 3,447 |
| 3 | **OR-Tinsel-Alpha** | A | 1340 | 301 | 81.7% | 0.805 | 118 | 7,370,194 | 5,500 |
| 4 | **NV-Direct-Super-120B** | A | 488 | 3374 | 12.6% | 0.789 | 37 | 1,605,543 | 3,290 |
| 5 | **GM-Gemini-3.1-Lite** | A | 438 | 1265 | 25.7% | 0.792 | 42 | 1,430,990 | 3,267 |
| 6 | **GM-Gemini-3.5-Lite** | A | 460 | 1396 | 24.8% | 0.754 | 16 | 1,155,070 | 2,511 |
| 7 | **DeepSeek-V4.1** | B | 165 | 27 | 85.9% | 0.816 | 11 | 1,055,294 | 6,396 |
| 8 | **NV-Inkling-2** | A | 266 | 125 | 68.0% | 0.783 | 15 | 909,968 | 3,421 |
| 9 | **Tinsel-Alpha** | B | 39 | 17 | 69.6% | 0.838 | 6 | 413,736 | 10,609 |
| 10 | **SubQ-Savant-1.4** | B | 63 | 10 | 86.3% | 0.830 | 8 | 325,689 | 5,170 |
| 11 | **Iceman** | B | 50 | 11 | 82.0% | 0.790 | 4 | 282,869 | 5,657 |
| 12 | **Beam** | B | 46 | 6 | 88.5% | 0.846 | 8 | 261,515 | 5,685 |
| 13 | **OR-Flint-1.0** | A | 69 | 137 | 33.5% | 0.789 | 6 | 231,825 | 3,360 |
| 14 | **GM-Gemini-3-Flash** | A | 22 | 74 | 22.9% | 0.752 | 3 | 87,702 | 3,986 |
| 15 | **GM-Gemini-4-Hydrogen** | A | 20 | 3 | 87.0% | 0.818 | 3 | 83,564 | 4,178 |
| 16 | **NV-Step-5-Preview** | A | 21 | 40 | 34.4% | 0.786 | 2 | 73,743 | 3,512 |
| 17 | **GM-Gemini-3.5-Flash** | A | 16 | 21 | 43.2% | 0.787 | 2 | 63,849 | 3,991 |
| 18 | **GM-Gemini-3.6-Flash** | A | 17 | 18 | 48.6% | 0.788 | 0 | 63,184 | 3,717 |
| 19 | **Inkling-2** | B | 8 | 0 | 100.0% | 0.874 | 2 | 48,054 | 6,007 |
| 20 | **BigPickle** | B | 9 | 2 | 81.8% | 0.797 | 0 | 46,788 | 5,199 |
| 21 | **GM-Gemini-3.8-Flash** | A | 11 | 3 | 78.6% | 0.714 | 0 | 45,975 | 4,180 |
| 22 | **NV-Nemotron-Super** | A | 7 | 175 | 3.8% | 0.740 | 0 | 43,022 | 6,146 |
| 23 | **GLM-5.3** | B | 5 | 1 | 83.3% | 0.800 | 0 | 26,514 | 5,303 |
| 24 | **NV-Nemotron-550B** | A | 4 | 226 | 1.7% | 0.773 | 1 | 18,203 | 4,551 |
| 25 | **GM-Gemini-3.7-Flash** | A | 3 | 4 | 42.9% | 0.777 | 0 | 15,274 | 5,091 |
| 26 | **MiniMax-M3.1** | B | 1 | 1 | 50.0% | 0.920 | 0 | 12,134 | 12,134 |
| 27 | **OR-Dots-3** | A | 2 | 47 | 4.1% | 0.750 | 0 | 9,705 | 4,853 |
| 28 | **NV-Nemotron-Ltn** | A | 1 | 100 | 1.0% | 0.670 | 0 | 8,519 | 8,519 |

---

## 2. Normalized Per-Attempt Head-to-Head Quality (Min 3 Attempts)

Ranked by **Pass %** then **Mean 12-Mutant Kill Score**, separating stateless and agentic tracks for apples-to-apples comparison.

### Track A — 4-Turn Stateless `SEARCH/REPLACE`

| Rank | House | Provider | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Avg Tok/Pass |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **GM-Gemini-4-Hydrogen** | `gemini` | 20 | 3 | 87.0% | 0.818 | 3 | 4,178 |
| 2 | **OR-Tinsel-Alpha** | `openrouter` | 1340 | 301 | 81.7% | 0.805 | 118 | 5,500 |
| 3 | **GM-Gemini-3.8-Flash** | `gemini` | 11 | 3 | 78.6% | 0.714 | 0 | 4,180 |
| 4 | **OR-Particle-1** | `openrouter` | 2147 | 925 | 69.9% | 0.794 | 175 | 3,447 |
| 5 | **NV-Inkling-2** | `nvidia` | 266 | 125 | 68.0% | 0.783 | 15 | 3,421 |
| 6 | **GM-Gemini-3.6-Flash** | `gemini` | 17 | 18 | 48.6% | 0.788 | 0 | 3,717 |
| 7 | **GM-Gemini-3.5-Flash** | `gemini` | 16 | 21 | 43.2% | 0.787 | 2 | 3,991 |
| 8 | **GM-Gemini-3.7-Flash** | `gemini` | 3 | 4 | 42.9% | 0.777 | 0 | 5,091 |
| 9 | **OR-Muse-Ember-1.1** | `openrouter` | 16734 | 27242 | 38.1% | 0.786 | 968 | 5,351 |
| 10 | **NV-Step-5-Preview** | `nvidia` | 21 | 40 | 34.4% | 0.786 | 2 | 3,512 |
| 11 | **OR-Flint-1.0** | `openrouter` | 69 | 137 | 33.5% | 0.789 | 6 | 3,360 |
| 12 | **GM-Gemini-3.1-Lite** | `gemini` | 438 | 1265 | 25.7% | 0.792 | 42 | 3,267 |
| 13 | **GM-Gemini-3.5-Lite** | `gemini` | 460 | 1396 | 24.8% | 0.754 | 16 | 2,511 |
| 14 | **GM-Gemini-3-Flash** | `gemini` | 22 | 74 | 22.9% | 0.752 | 3 | 3,986 |
| 15 | **NV-Direct-Super-120B** | `nvidia` | 488 | 3374 | 12.6% | 0.789 | 37 | 3,290 |
| 16 | **OR-Dots-3** | `openrouter` | 2 | 47 | 4.1% | 0.750 | 0 | 4,853 |
| 17 | **NV-Nemotron-Super** | `openrouter` | 7 | 175 | 3.8% | 0.740 | 0 | 6,146 |
| 18 | **NV-Nemotron-550B** | `openrouter` | 4 | 226 | 1.7% | 0.773 | 1 | 4,551 |
| 19 | **NV-Nemotron-Ltn** | `openrouter` | 1 | 100 | 1.0% | 0.670 | 0 | 8,519 |

### Track B — 15-Turn Interactive Agentic Tool Loop

| Rank | House | Passes | Fails | Cuts | Pass % | Mean Mut | `1.00` Kills | Avg Tok/Pass |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **Inkling-2** | 8 | 0 | 13 | 100.0% | 0.874 | 2 | 6,007 |
| 2 | **Beam** | 46 | 6 | 121 | 88.5% | 0.846 | 8 | 5,685 |
| 3 | **SubQ-Savant-1.4** | 63 | 10 | 15 | 86.3% | 0.830 | 8 | 5,170 |
| 4 | **DeepSeek-V4.1** | 165 | 27 | 166 | 85.9% | 0.816 | 11 | 6,396 |
| 5 | **GLM-5.3** | 5 | 1 | 10 | 83.3% | 0.800 | 0 | 5,303 |
| 6 | **Iceman** | 50 | 11 | 121 | 82.0% | 0.790 | 4 | 5,657 |
| 7 | **BigPickle** | 9 | 2 | 23 | 81.8% | 0.797 | 0 | 5,199 |
| 8 | **Tinsel-Alpha** | 39 | 17 | 11 | 69.6% | 0.838 | 6 | 10,609 |

---

## 3. Domain Mastery Matrix & Perfect `1.00` Showcase Highlights

### Domain Breakdown

| Domain | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Verified Tokens | Top House |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| ml and neural nets | 2598 | 3190 | 44.9% | 0.786 | 159 | 12,450,313 | OR-Muse-Ember-1.1 |
| symbolic and abstract math | 2434 | 3656 | 40.0% | 0.789 | 137 | 11,545,502 | OR-Muse-Ember-1.1 |
| tensors and linear algebra | 2412 | 4253 | 36.2% | 0.793 | 166 | 11,534,166 | OR-Muse-Ember-1.1 |
| information and coding theory | 2345 | 3549 | 39.8% | 0.803 | 218 | 11,099,164 | OR-Muse-Ember-1.1 |
| probabilistic and bayesian | 2227 | 3937 | 36.1% | 0.769 | 89 | 11,027,208 | OR-Muse-Ember-1.1 |
| systems and comptime | 1992 | 2456 | 44.8% | 0.786 | 119 | 10,137,825 | OR-Muse-Ember-1.1 |
| compilers and languages | 1572 | 2493 | 38.7% | 0.788 | 96 | 8,419,858 | OR-Muse-Ember-1.1 |
| generative and creative | 1277 | 2571 | 33.2% | 0.782 | 73 | 6,616,280 | OR-Muse-Ember-1.1 |
| topological and lattice geometry | 823 | 1185 | 41.0% | 0.783 | 41 | 4,602,078 | OR-Muse-Ember-1.1 |
| differential and non-euclidean geometry | 602 | 955 | 38.7% | 0.793 | 38 | 3,344,096 | OR-Muse-Ember-1.1 |
| databases and query engines | 426 | 482 | 46.9% | 0.784 | 26 | 2,306,490 | OR-Muse-Ember-1.1 |
| bioinformatics and computational biology | 385 | 694 | 35.7% | 0.781 | 20 | 2,096,318 | OR-Muse-Ember-1.1 |
| security and binary analysis | 382 | 548 | 41.1% | 0.796 | 28 | 2,185,560 | OR-Muse-Ember-1.1 |
| retro emulators and virtual machines | 371 | 725 | 33.9% | 0.805 | 30 | 2,099,481 | OR-Muse-Ember-1.1 |
| physics and orbital mechanics | 344 | 716 | 32.5% | 0.786 | 24 | 1,893,598 | OR-Muse-Ember-1.1 |
| cryptography and zero knowledge | 310 | 537 | 36.6% | 0.819 | 38 | 1,536,779 | OR-Muse-Ember-1.1 |
| robotics and control | 303 | 752 | 28.7% | 0.791 | 16 | 1,780,703 | OR-Muse-Ember-1.1 |
| cad, mesh and solid geometry | 294 | 866 | 25.3% | 0.776 | 9 | 1,800,731 | OR-Muse-Ember-1.1 |
| game ai and board engines | 286 | 740 | 27.9% | 0.786 | 21 | 1,716,416 | OR-Muse-Ember-1.1 |
| computational and discrete geometry | 255 | 545 | 31.9% | 0.769 | 8 | 1,355,659 | OR-Muse-Ember-1.1 |
| numerics | 204 | 198 | 50.7% | 0.799 | 22 | 700,214 | OR-Particle-1 |
| algorithms | 165 | 132 | 55.6% | 0.794 | 9 | 584,125 | OR-Particle-1 |
| data structures | 153 | 105 | 59.3% | 0.795 | 12 | 611,155 | OR-Particle-1 |
| parsers and formats | 127 | 130 | 49.4% | 0.798 | 10 | 574,369 | OR-Particle-1 |
| cryptography and codecs | 79 | 90 | 46.7% | 0.824 | 13 | 270,556 | OR-Particle-1 |
| markets | 71 | 110 | 39.2% | 0.790 | 3 | 284,785 | OR-Particle-1 |
| ml and nets | 1 | 0 | 100.0% | 0.750 | 0 | 5,267 | OR-Muse-Ember-1.1 |
| differential and non-evenclidean geometry | 1 | 0 | 100.0% | 0.670 | 0 | 4,822 | OR-Muse-Ember-1.1 |
| systems/physics | 1 | 0 | 100.0% | 0.830 | 0 | 4,699 | OR-Tinsel-Alpha |
| color-science | 1 | 0 | 100.0% | 0.750 | 0 | 4,352 | GM-Gemini-3.1-Lite |
| graph-layout | 1 | 0 | 100.0% | 0.750 | 0 | 4,331 | OR-Particle-1 |
| graph layout | 1 | 0 | 100.0% | 0.830 | 0 | 4,198 | OR-Particle-1 |
| spline interpolation | 1 | 0 | 100.0% | 0.670 | 0 | 3,423 | GM-Gemini-3.1-Lite |
| linear algebra | 1 | 1 | 50.0% | 1.000 | 1 | 3,350 | GM-Gemini-3.1-Lite |
| color science | 1 | 0 | 100.0% | 1.000 | 1 | 3,265 | GM-Gemini-3.1-Lite |
| systems and comptio | 1 | 0 | 100.0% | 0.750 | 0 | 3,071 | NV-Direct-Super-120B |
| computer vision | 1 | 3 | 25.0% | 0.670 | 0 | 3,029 | GM-Gemini-3.1-Lite |
| systems and comptime / geometry | 1 | 0 | 100.0% | 0.670 | 0 | 2,678 | GM-Gemini-3.5-Lite |
| scientific computing | 1 | 0 | 100.0% | 0.750 | 0 | 2,454 | NV-Direct-Super-120B |
| interpolation | 1 | 0 | 100.0% | 0.750 | 0 | 2,401 | GM-Gemini-3.1-Lite |
| DSP | 1 | 0 | 100.0% | 0.920 | 0 | 2,136 | OR-Particle-1 |
| DSP/Systems | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| ai planning | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| ai-planning | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| audio processing | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| audio synthesis | 0 | 2 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| computational fluid dynamics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| computer graphics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| computer graphics / spherical harmonics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| fractal geometry | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| geometry and approximation | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| geometry and graphics | 0 | 2 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| geometry and mesh processing | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| geometry and numerical mesh processing | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| graph algorithms | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.5-Lite |
| graphics and math | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| graphics/simulation | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| mathematics | 0 | 3 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3-Flash |
| ml and compilers | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| ml and linear algebra | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| ml and robotics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| music theory | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| music theory and algorithmic composition | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| navigation-mesh | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| physical simulation | 0 | 3 | 0.0% | 0.000 | 0 | 0 | OR-Particle-1 |
| procedural generation | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| signal processing | 0 | 3 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| soft-body physics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| systems and abstract math | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| systems and dsp | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.5-Lite |
| systems and generative modeling | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| systems and mathematics | 0 | 2 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| systems and physical modeling | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| systems and physics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |

### Perfect `1.00` (12/12) Mutant-Slayer Showcase

`25` curated ingots in [`data/showcase/`](data/showcase/index.json) cover every House with a clean `1.00` kill, and **`23` of `25`** compile directly to zero-import in-browser WebAssembly test modules in the Arena.

| Ingot | House | Domain | Tests / Asserts | Tokens | Source |
| :--- | :--- | :--- | :---: | ---: | :--- |
| Symbolic differentiation + CSE (Common Subexpression Elimination) straight-line codegen | **DeepSeek-V4.1** | symbolic and abstract math | 27 / 87 | 12,000 | [`1cb87c6138_ath10.zig`](data/showcase/1cb87c6138_ath10.zig) |
| MVCC Snapshot-Isolation Visibility-Horizon & SSI Antidependency Checker | **OR-Tinsel-Alpha** | systems and comptime | 23 / 322 | 12,000 | [`625d5664b0_or04.zig`](data/showcase/625d5664b0_or04.zig) |
| Preconditioned MINRES solver for symmetric indefinite sparse linear systems | **Tinsel-Alpha** | tensors and linear algebra | 30 / 141 | 12,000 | [`aa12db5c60_ath06.zig`](data/showcase/aa12db5c60_ath06.zig) |
| Algebraic Multigrid (AMG) two-grid V-cycle coarsening and Gauss-Seidel smoother | **Tinsel-Alpha** | tensors and linear algebra | 30 / 128 | 12,000 | [`c126f59692_ath08.zig`](data/showcase/c126f59692_ath08.zig) |
| Bloom-Filter Kirsch-Mitzenmacher + Quotient-Filter Rank-Select Metadata | **OR-Tinsel-Alpha** | information and coding theory | 19 / 324 | 12,000 | [`e68f168dc6_or06.zig`](data/showcase/e68f168dc6_or06.zig) |
| Roaring Bitmap 16-bit container hybrid | **OR-Muse-Ember-1.1** | information and coding theory | 18 / 119 | 11,534 | [`d79a55a3df_or664.zig`](data/showcase/d79a55a3df_or664.zig) |
| Moggi-Computational-Lambda-Calculus-Monadic-Translation | **OR-Muse-Ember-1.1** | compilers and languages | 19 / 99 | 11,450 | [`e4308168fe_or914.zig`](data/showcase/e4308168fe_or914.zig) |
| Hindley-Milner Algorithm W type inference with let-polymorphism and occurs check | **DeepSeek-V4.1** | compilers and languages | 26 / 85 | 10,347 | [`8656634a83_ath05.zig`](data/showcase/8656634a83_ath05.zig) |
| GRPO advantage normalizer and clipped KL objective | **Beam** | ml and neural nets | 27 / 112 | 8,401 | [`73d542a225_ath08.zig`](data/showcase/73d542a225_ath08.zig) |
| Contrastive Sigmoid Loss (SigLIP) chunked pairwise logit accumulator | **Inkling-2** | ml and neural nets | 17 / 58 | 7,238 | [`bb4a17f1e2_ath21.zig`](data/showcase/bb4a17f1e2_ath21.zig) |
| Sparse Cholesky Supernodal Up-Looking Symbolic + Numeric Factorization CSR Engine | **GM-Gemini-4-Hydrogen** | tensors and linear algebra | 11 / 39 | 6,515 | [`f3ed887046_or03.zig`](data/showcase/f3ed887046_or03.zig) |
| Binary decision pattern compiler into switch-cascade decision DAG | **Iceman** | compilers and languages | 11 / 67 | 6,471 | [`5aae222f9f_ath28.zig`](data/showcase/5aae222f9f_ath28.zig) |

---

## Quickstart (Pure Zig `0.17.0`, Zero Python / Zero Node)

```sh
# Build all native ReleaseFast tools (`grader`, `forge`, `radar`, `sync_site`, `serve`)
zig build -Doptimize=ReleaseFast

# Run full unit test suite (grader, mutant engine, sanitizer, SIMD leak detector)
zig build test

# Sync a read-only tournament snapshot, compile WASM tests, package dataset & audit leaks
zig build sync -- --source /path/to/tournament

# Import Hellanodikai-verified batches (tiers/tier_{S,A,B}.jsonl) into the Arena's living
# Verified Corpus: full totals for every module, a bounded readable window of source on the page
zig build corpus -- --verified /path/to/judged-batch [--verified /path/to/next-batch ...]
# or import every batch folder under one root (e.g. a copy of the Drive verified/ folder);
# gzipped tiers and chunk.sh parts are checked against their .parts.sha256 and unpacked automatically
zig build corpus -- --verified-root /path/to/verified

# Launch the local GitHub Pages Arena + WASM test runner preview server
zig build serve
```

## License

MIT — see [`LICENSE`](LICENSE).
