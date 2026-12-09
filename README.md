# Zig Olympics — Bare-Metal Zig `0.17.0` LLM Code-Synthesis Benchmark

[![Zig 0.17.0](https://img.shields.io/badge/Zig-0.17.0-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/)
[![Verified Tokens](https://img.shields.io/badge/Verified_Tokens-23,326,930-0ea5e9)](https://gke0op.github.io/zig-olympics/)
[![Verified Passes](https://img.shields.io/badge/Verified_Passes-5,702-10b981)](https://gke0op.github.io/zig-olympics/)
[![Perfect 1.00 Kills](https://img.shields.io/badge/Perfect_1.00_Kills-446-f59e0b)](data/showcase/index.json)
[![HF Dataset](https://img.shields.io/badge/HuggingFace-ingot--zig--olympics-ffd21e)](https://huggingface.co/datasets/ego0op/ingot-zig-olympics)

> **Live Interactive Arena (WASM32 Exhibits + In-Browser Zig Test Runner):** https://gke0op.github.io/zig-olympics/
> **Verified Ingots Dataset:** https://huggingface.co/datasets/ego0op/ingot-zig-olympics (`5,702` passing Zig `0.17.0` ingots)
> **Last Snapshot Sync:** `2026-12-09T00:30:02Z`

**Zig Olympics** is a 100% Pure Zig `0.17.0` mechanical benchmark and continuous tournament evaluating frontier and open-weights LLMs on standalone bare-metal systems, compilers, SIMD/linear algebra, cryptography, coding theory, and neural-kernel synthesis. Every submission is graded mechanically with **zero LLM-as-a-judge**.

## Snapshot Totals

| Verified Tokens | Verified Passes | Overall Pass % | Mean 12-Mutant Kill | Perfect `1.00` (12/12) | Houses (Passing / Total) | Benchmark Cards |
| ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **23,326,930** | **5,702** | **41.6%** | **0.793** | **446** | **28 / 57** | **4,773** |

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

Ranked by **Total Verified Zig `0.17.0` Tokens** (all passing Houses shown; 57 total Houses tracked in [`data/leaderboard.json`](data/leaderboard.json)).

| Rank | House | Track | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Verified Tokens | Avg Tok/Pass |
| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OR-Particle-1** | A | 2147 | 925 | 69.9% | 0.794 | 175 | 7,400,726 | 3,447 |
| 2 | **OR-Tinsel-Alpha** | A | 1340 | 301 | 81.7% | 0.805 | 118 | 7,370,194 | 5,500 |
| 3 | **NV-Direct-Super-120B** | A | 458 | 3137 | 12.7% | 0.787 | 33 | 1,514,484 | 3,307 |
| 4 | **GM-Gemini-3.1-Lite** | A | 399 | 1169 | 25.4% | 0.790 | 37 | 1,311,309 | 3,286 |
| 5 | **GM-Gemini-3.5-Lite** | A | 400 | 1193 | 25.1% | 0.757 | 14 | 1,016,710 | 2,542 |
| 6 | **DeepSeek-V4.1** | B | 155 | 26 | 85.6% | 0.813 | 11 | 1,006,090 | 6,491 |
| 7 | **NV-Inkling-2** | A | 264 | 124 | 68.0% | 0.783 | 15 | 904,626 | 3,427 |
| 8 | **OR-Muse-Ember-1.1** | A | 144 | 129 | 52.7% | 0.770 | 1 | 721,625 | 5,011 |
| 9 | **Tinsel-Alpha** | B | 39 | 17 | 69.6% | 0.838 | 6 | 413,736 | 10,609 |
| 10 | **SubQ-Savant-1.4** | B | 56 | 10 | 84.8% | 0.828 | 6 | 289,034 | 5,161 |
| 11 | **Iceman** | B | 50 | 11 | 82.0% | 0.790 | 4 | 282,869 | 5,657 |
| 12 | **Beam** | B | 46 | 6 | 88.5% | 0.846 | 8 | 261,515 | 5,685 |
| 13 | **OR-Flint-1.0** | A | 69 | 137 | 33.5% | 0.789 | 6 | 231,825 | 3,360 |
| 14 | **GM-Gemini-3-Flash** | A | 22 | 69 | 24.2% | 0.752 | 3 | 87,702 | 3,986 |
| 15 | **GM-Gemini-4-Hydrogen** | A | 17 | 3 | 85.0% | 0.800 | 2 | 72,458 | 4,262 |
| 16 | **NV-Step-5-Preview** | A | 19 | 34 | 35.8% | 0.786 | 2 | 67,624 | 3,559 |
| 17 | **GM-Gemini-3.5-Flash** | A | 15 | 17 | 46.9% | 0.784 | 2 | 59,804 | 3,987 |
| 18 | **GM-Gemini-3.6-Flash** | A | 14 | 16 | 46.7% | 0.784 | 0 | 53,136 | 3,795 |
| 19 | **Inkling-2** | B | 8 | 0 | 100.0% | 0.874 | 2 | 48,054 | 6,007 |
| 20 | **BigPickle** | B | 9 | 2 | 81.8% | 0.797 | 0 | 46,788 | 5,199 |
| 21 | **NV-Nemotron-Super** | A | 7 | 175 | 3.8% | 0.740 | 0 | 43,022 | 6,146 |
| 22 | **GM-Gemini-3.8-Flash** | A | 9 | 3 | 75.0% | 0.688 | 0 | 38,211 | 4,246 |
| 23 | **GLM-5.3** | B | 5 | 1 | 83.3% | 0.800 | 0 | 26,514 | 5,303 |
| 24 | **NV-Nemotron-550B** | A | 4 | 226 | 1.7% | 0.773 | 1 | 18,203 | 4,551 |
| 25 | **MiniMax-M3.1** | B | 1 | 1 | 50.0% | 0.920 | 0 | 12,134 | 12,134 |
| 26 | **GM-Gemini-3.7-Flash** | A | 2 | 4 | 33.3% | 0.750 | 0 | 10,313 | 5,157 |
| 27 | **OR-Dots-3** | A | 2 | 47 | 4.1% | 0.750 | 0 | 9,705 | 4,853 |
| 28 | **NV-Nemotron-Ltn** | A | 1 | 100 | 1.0% | 0.670 | 0 | 8,519 | 8,519 |

---

## 2. Normalized Per-Attempt Head-to-Head Quality (Min 3 Attempts)

Ranked by **Pass %** then **Mean 12-Mutant Kill Score**, separating stateless and agentic tracks for apples-to-apples comparison.

### Track A — 4-Turn Stateless `SEARCH/REPLACE`

| Rank | House | Provider | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Avg Tok/Pass |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **GM-Gemini-4-Hydrogen** | `gemini` | 17 | 3 | 85.0% | 0.800 | 2 | 4,262 |
| 2 | **OR-Tinsel-Alpha** | `openrouter` | 1340 | 301 | 81.7% | 0.805 | 118 | 5,500 |
| 3 | **GM-Gemini-3.8-Flash** | `gemini` | 9 | 3 | 75.0% | 0.688 | 0 | 4,246 |
| 4 | **OR-Particle-1** | `openrouter` | 2147 | 925 | 69.9% | 0.794 | 175 | 3,447 |
| 5 | **NV-Inkling-2** | `nvidia` | 264 | 124 | 68.0% | 0.783 | 15 | 3,427 |
| 6 | **OR-Muse-Ember-1.1** | `openrouter` | 144 | 129 | 52.7% | 0.770 | 1 | 5,011 |
| 7 | **GM-Gemini-3.5-Flash** | `gemini` | 15 | 17 | 46.9% | 0.784 | 2 | 3,987 |
| 8 | **GM-Gemini-3.6-Flash** | `gemini` | 14 | 16 | 46.7% | 0.784 | 0 | 3,795 |
| 9 | **NV-Step-5-Preview** | `nvidia` | 19 | 34 | 35.8% | 0.786 | 2 | 3,559 |
| 10 | **OR-Flint-1.0** | `openrouter` | 69 | 137 | 33.5% | 0.789 | 6 | 3,360 |
| 11 | **GM-Gemini-3.7-Flash** | `gemini` | 2 | 4 | 33.3% | 0.750 | 0 | 5,157 |
| 12 | **GM-Gemini-3.1-Lite** | `gemini` | 399 | 1169 | 25.4% | 0.790 | 37 | 3,286 |
| 13 | **GM-Gemini-3.5-Lite** | `gemini` | 400 | 1193 | 25.1% | 0.757 | 14 | 2,542 |
| 14 | **GM-Gemini-3-Flash** | `gemini` | 22 | 69 | 24.2% | 0.752 | 3 | 3,986 |
| 15 | **NV-Direct-Super-120B** | `nvidia` | 458 | 3137 | 12.7% | 0.787 | 33 | 3,307 |
| 16 | **OR-Dots-3** | `openrouter` | 2 | 47 | 4.1% | 0.750 | 0 | 4,853 |
| 17 | **NV-Nemotron-Super** | `openrouter` | 7 | 175 | 3.8% | 0.740 | 0 | 6,146 |
| 18 | **NV-Nemotron-550B** | `openrouter` | 4 | 226 | 1.7% | 0.773 | 1 | 4,551 |
| 19 | **NV-Nemotron-Ltn** | `openrouter` | 1 | 100 | 1.0% | 0.670 | 0 | 8,519 |

### Track B — 15-Turn Interactive Agentic Tool Loop

| Rank | House | Passes | Fails | Cuts | Pass % | Mean Mut | `1.00` Kills | Avg Tok/Pass |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **Inkling-2** | 8 | 0 | 13 | 100.0% | 0.874 | 2 | 6,007 |
| 2 | **Beam** | 46 | 6 | 121 | 88.5% | 0.846 | 8 | 5,685 |
| 3 | **DeepSeek-V4.1** | 155 | 26 | 162 | 85.6% | 0.813 | 11 | 6,491 |
| 4 | **SubQ-Savant-1.4** | 56 | 10 | 11 | 84.8% | 0.828 | 6 | 5,161 |
| 5 | **GLM-5.3** | 5 | 1 | 10 | 83.3% | 0.800 | 0 | 5,303 |
| 6 | **Iceman** | 50 | 11 | 121 | 82.0% | 0.790 | 4 | 5,657 |
| 7 | **BigPickle** | 9 | 2 | 23 | 81.8% | 0.797 | 0 | 5,199 |
| 8 | **Tinsel-Alpha** | 39 | 17 | 11 | 69.6% | 0.838 | 6 | 10,609 |

---

## 3. Domain Mastery Matrix & Perfect `1.00` Showcase Highlights

### Domain Breakdown

| Domain | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Verified Tokens | Top House |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| ml and neural nets | 844 | 947 | 47.1% | 0.791 | 74 | 3,365,220 | OR-Particle-1 |
| symbolic and abstract math | 799 | 1191 | 40.2% | 0.799 | 58 | 3,330,410 | OR-Tinsel-Alpha |
| tensors and linear algebra | 796 | 1469 | 35.1% | 0.795 | 60 | 3,242,653 | OR-Particle-1 |
| information and coding theory | 707 | 1061 | 40.0% | 0.802 | 70 | 2,846,415 | OR-Particle-1 |
| systems and comptime | 607 | 622 | 49.4% | 0.790 | 37 | 2,710,192 | OR-Particle-1 |
| probabilistic and bayesian | 576 | 1129 | 33.8% | 0.782 | 37 | 2,295,571 | OR-Particle-1 |
| compilers and languages | 471 | 631 | 42.7% | 0.785 | 34 | 2,234,963 | OR-Particle-1 |
| generative and creative | 316 | 483 | 39.5% | 0.784 | 22 | 1,385,674 | OR-Particle-1 |
| numerics | 146 | 110 | 57.0% | 0.799 | 18 | 422,258 | OR-Particle-1 |
| algorithms | 120 | 78 | 60.6% | 0.795 | 8 | 366,947 | OR-Particle-1 |
| data structures | 111 | 57 | 66.1% | 0.800 | 9 | 389,774 | OR-Particle-1 |
| parsers and formats | 97 | 65 | 59.9% | 0.803 | 6 | 389,736 | OR-Particle-1 |
| cryptography and codecs | 55 | 46 | 54.5% | 0.827 | 9 | 161,825 | OR-Particle-1 |
| markets | 44 | 61 | 41.9% | 0.779 | 2 | 141,905 | OR-Particle-1 |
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
| audio synthesis | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Inkling-2 |
| computational fluid dynamics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| computer graphics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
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
| signal processing | 0 | 2 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| soft-body physics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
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
| Hindley-Milner Algorithm W type inference with let-polymorphism and occurs check | **DeepSeek-V4.1** | compilers and languages | 26 / 85 | 10,347 | [`8656634a83_ath05.zig`](data/showcase/8656634a83_ath05.zig) |
| GRPO advantage normalizer and clipped KL objective | **Beam** | ml and neural nets | 27 / 112 | 8,401 | [`73d542a225_ath08.zig`](data/showcase/73d542a225_ath08.zig) |
| Contrastive Sigmoid Loss (SigLIP) chunked pairwise logit accumulator | **Inkling-2** | ml and neural nets | 17 / 58 | 7,238 | [`bb4a17f1e2_ath21.zig`](data/showcase/bb4a17f1e2_ath21.zig) |
| Sparse Cholesky Supernodal Up-Looking Symbolic + Numeric Factorization CSR Engine | **GM-Gemini-4-Hydrogen** | tensors and linear algebra | 11 / 39 | 6,515 | [`f3ed887046_or03.zig`](data/showcase/f3ed887046_or03.zig) |
| Binary decision pattern compiler into switch-cascade decision DAG | **Iceman** | compilers and languages | 11 / 67 | 6,471 | [`5aae222f9f_ath28.zig`](data/showcase/5aae222f9f_ath28.zig) |
| Bidirectional FM-Index BWT Forward-Backward Search for Error-Tolerant Pattern Matching | **NV-Inkling-2** | information and coding theory | 20 / 72 | 6,412 | [`75a8d40e22_or05.zig`](data/showcase/75a8d40e22_or05.zig) |
| Disjoint Sparse Table and Segment Tree with lazy affine Beats updates | **SubQ-Savant-1.4** | systems and comptime | 10 / 46 | 6,406 | [`aa02084c44_ath11.zig`](data/showcase/aa02084c44_ath11.zig) |

---

## Quickstart (Pure Zig `0.17.0`, Zero Python / Zero Node)

```sh
# Build all native ReleaseFast tools (`grader`, `forge`, `radar`, `sync_site`, `serve`)
zig build -Doptimize=ReleaseFast

# Run full unit test suite (grader, mutant engine, sanitizer, SIMD leak detector)
zig build test

# Sync a read-only tournament snapshot, compile WASM tests, package dataset & audit leaks
zig build sync -- --source /path/to/tournament

# Launch the local GitHub Pages Arena + WASM test runner preview server
zig build serve
```

## License

MIT — see [`LICENSE`](LICENSE).
