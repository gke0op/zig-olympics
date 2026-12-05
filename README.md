# Zig Olympics — Bare-Metal Zig `0.17.0` LLM Code-Synthesis Benchmark

[![Zig 0.17.0](https://img.shields.io/badge/Zig-0.17.0-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/)
[![Verified Tokens](https://img.shields.io/badge/Verified_Tokens-13,022,566-0ea5e9)](https://gke0op.github.io/zig-olympics/)
[![Verified Passes](https://img.shields.io/badge/Verified_Passes-3,659-10b981)](https://gke0op.github.io/zig-olympics/)
[![Perfect 1.00 Kills](https://img.shields.io/badge/Perfect_1.00_Kills-282-f59e0b)](data/showcase/index.json)
[![HF Dataset](https://img.shields.io/badge/HuggingFace-ingot--zig--olympics-ffd21e)](https://huggingface.co/datasets/ego0op/ingot-zig-olympics)

> **Live Interactive Arena (WASM32 Exhibits + In-Browser Zig Test Runner):** https://gke0op.github.io/zig-olympics/
> **Verified Ingots Dataset:** https://huggingface.co/datasets/ego0op/ingot-zig-olympics (`3,659` passing Zig `0.17.0` ingots)
> **Last Snapshot Sync:** `2026-12-05T06:30:02Z`

**Zig Olympics** is a 100% Pure Zig `0.17.0` mechanical benchmark and continuous tournament evaluating frontier and open-weights LLMs on standalone bare-metal systems, compilers, SIMD/linear algebra, cryptography, coding theory, and neural-kernel synthesis. Every submission is graded mechanically with **zero LLM-as-a-judge**.

## Snapshot Totals

| Verified Tokens | Verified Passes | Overall Pass % | Mean 12-Mutant Kill | Perfect `1.00` (12/12) | Houses (Passing / Total) | Benchmark Cards |
| ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **13,022,566** | **3,659** | **38.7%** | **0.791** | **282** | **23 / 52** | **3,373** |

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

Ranked by **Total Verified Zig `0.17.0` Tokens** (all passing Houses shown; 52 total Houses tracked in [`data/leaderboard.json`](data/leaderboard.json)).

| Rank | House | Track | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Verified Tokens | Avg Tok/Pass |
| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **OR-Particle-1** | A | 2147 | 925 | 69.9% | 0.794 | 175 | 7,400,726 | 3,447 |
| 2 | **NV-Direct-Super-120B** | A | 308 | 2174 | 12.4% | 0.785 | 20 | 1,028,960 | 3,341 |
| 3 | **GM-Gemini-3.1-Lite** | A | 310 | 861 | 26.5% | 0.792 | 27 | 1,007,497 | 3,250 |
| 4 | **DeepSeek-V4.1** | B | 133 | 20 | 86.9% | 0.810 | 8 | 869,085 | 6,534 |
| 5 | **NV-Inkling-2** | A | 221 | 102 | 68.4% | 0.780 | 13 | 766,634 | 3,469 |
| 6 | **GM-Gemini-3.5-Lite** | A | 280 | 806 | 25.8% | 0.760 | 9 | 728,091 | 2,600 |
| 7 | **Iceman** | B | 50 | 11 | 82.0% | 0.790 | 4 | 282,869 | 5,657 |
| 8 | **Beam** | B | 46 | 6 | 88.5% | 0.846 | 8 | 261,515 | 5,685 |
| 9 | **OR-Flint-1.0** | A | 69 | 137 | 33.5% | 0.789 | 6 | 231,825 | 3,360 |
| 10 | **GM-Gemini-4-Hydrogen** | A | 13 | 2 | 86.7% | 0.809 | 2 | 57,291 | 4,407 |
| 11 | **GM-Gemini-3-Flash** | A | 14 | 52 | 21.2% | 0.776 | 3 | 52,930 | 3,781 |
| 12 | **Inkling-2** | B | 8 | 0 | 100.0% | 0.874 | 2 | 48,054 | 6,007 |
| 13 | **BigPickle** | B | 9 | 2 | 81.8% | 0.797 | 0 | 46,788 | 5,199 |
| 14 | **NV-Nemotron-Super** | A | 7 | 175 | 3.8% | 0.740 | 0 | 43,022 | 6,146 |
| 15 | **GM-Gemini-3.6-Flash** | A | 9 | 11 | 45.0% | 0.788 | 0 | 35,221 | 3,913 |
| 16 | **GM-Gemini-3.5-Flash** | A | 8 | 10 | 44.4% | 0.814 | 2 | 33,715 | 4,214 |
| 17 | **NV-Step-5-Preview** | A | 9 | 18 | 33.3% | 0.807 | 2 | 31,739 | 3,527 |
| 18 | **GLM-5.3** | B | 5 | 1 | 83.3% | 0.800 | 0 | 26,514 | 5,303 |
| 19 | **GM-Gemini-3.8-Flash** | A | 5 | 0 | 100.0% | 0.686 | 0 | 21,529 | 4,306 |
| 20 | **NV-Nemotron-550B** | A | 4 | 226 | 1.7% | 0.773 | 1 | 18,203 | 4,551 |
| 21 | **MiniMax-M3.1** | B | 1 | 1 | 50.0% | 0.920 | 0 | 12,134 | 12,134 |
| 22 | **OR-Dots-3** | A | 2 | 47 | 4.1% | 0.750 | 0 | 9,705 | 4,853 |
| 23 | **NV-Nemotron-Ltn** | A | 1 | 100 | 1.0% | 0.670 | 0 | 8,519 | 8,519 |

---

## 2. Normalized Per-Attempt Head-to-Head Quality (Min 3 Attempts)

Ranked by **Pass %** then **Mean 12-Mutant Kill Score**, separating stateless and agentic tracks for apples-to-apples comparison.

### Track A — 4-Turn Stateless `SEARCH/REPLACE`

| Rank | House | Provider | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Avg Tok/Pass |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **GM-Gemini-3.8-Flash** | `gemini` | 5 | 0 | 100.0% | 0.686 | 0 | 4,306 |
| 2 | **GM-Gemini-4-Hydrogen** | `gemini` | 13 | 2 | 86.7% | 0.809 | 2 | 4,407 |
| 3 | **OR-Particle-1** | `openrouter` | 2147 | 925 | 69.9% | 0.794 | 175 | 3,447 |
| 4 | **NV-Inkling-2** | `nvidia` | 221 | 102 | 68.4% | 0.780 | 13 | 3,469 |
| 5 | **GM-Gemini-3.6-Flash** | `gemini` | 9 | 11 | 45.0% | 0.788 | 0 | 3,913 |
| 6 | **GM-Gemini-3.5-Flash** | `gemini` | 8 | 10 | 44.4% | 0.814 | 2 | 4,214 |
| 7 | **OR-Flint-1.0** | `openrouter` | 69 | 137 | 33.5% | 0.789 | 6 | 3,360 |
| 8 | **NV-Step-5-Preview** | `nvidia` | 9 | 18 | 33.3% | 0.807 | 2 | 3,527 |
| 9 | **GM-Gemini-3.1-Lite** | `gemini` | 310 | 861 | 26.5% | 0.792 | 27 | 3,250 |
| 10 | **GM-Gemini-3.5-Lite** | `gemini` | 280 | 806 | 25.8% | 0.760 | 9 | 2,600 |
| 11 | **GM-Gemini-3-Flash** | `gemini` | 14 | 52 | 21.2% | 0.776 | 3 | 3,781 |
| 12 | **NV-Direct-Super-120B** | `nvidia` | 308 | 2174 | 12.4% | 0.785 | 20 | 3,341 |
| 13 | **OR-Dots-3** | `openrouter` | 2 | 47 | 4.1% | 0.750 | 0 | 4,853 |
| 14 | **NV-Nemotron-Super** | `openrouter` | 7 | 175 | 3.8% | 0.740 | 0 | 6,146 |
| 15 | **NV-Nemotron-550B** | `openrouter` | 4 | 226 | 1.7% | 0.773 | 1 | 4,551 |
| 16 | **NV-Nemotron-Ltn** | `openrouter` | 1 | 100 | 1.0% | 0.670 | 0 | 8,519 |

### Track B — 15-Turn Interactive Agentic Tool Loop

| Rank | House | Passes | Fails | Cuts | Pass % | Mean Mut | `1.00` Kills | Avg Tok/Pass |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **Inkling-2** | 8 | 0 | 13 | 100.0% | 0.874 | 2 | 6,007 |
| 2 | **Beam** | 46 | 6 | 121 | 88.5% | 0.846 | 8 | 5,685 |
| 3 | **DeepSeek-V4.1** | 133 | 20 | 158 | 86.9% | 0.810 | 8 | 6,534 |
| 4 | **GLM-5.3** | 5 | 1 | 10 | 83.3% | 0.800 | 0 | 5,303 |
| 5 | **Iceman** | 50 | 11 | 121 | 82.0% | 0.790 | 4 | 5,657 |
| 6 | **BigPickle** | 9 | 2 | 23 | 81.8% | 0.797 | 0 | 5,199 |

---

## 3. Domain Mastery Matrix & Perfect `1.00` Showcase Highlights

### Domain Breakdown

| Domain | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Verified Tokens | Top House |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| ml and neural nets | 542 | 688 | 44.1% | 0.789 | 47 | 1,872,368 | OR-Particle-1 |
| tensors and linear algebra | 506 | 1059 | 32.3% | 0.798 | 39 | 1,825,170 | OR-Particle-1 |
| symbolic and abstract math | 435 | 830 | 34.4% | 0.795 | 30 | 1,564,859 | OR-Particle-1 |
| information and coding theory | 413 | 772 | 34.9% | 0.795 | 41 | 1,465,538 | OR-Particle-1 |
| probabilistic and bayesian | 359 | 781 | 31.5% | 0.779 | 20 | 1,249,395 | OR-Particle-1 |
| systems and comptime | 356 | 424 | 45.6% | 0.789 | 20 | 1,263,687 | OR-Particle-1 |
| compilers and languages | 299 | 455 | 39.7% | 0.779 | 21 | 1,251,542 | OR-Particle-1 |
| generative and creative | 168 | 339 | 33.1% | 0.771 | 11 | 631,655 | OR-Particle-1 |
| numerics | 146 | 109 | 57.3% | 0.799 | 18 | 422,258 | OR-Particle-1 |
| algorithms | 120 | 78 | 60.6% | 0.795 | 8 | 366,947 | OR-Particle-1 |
| data structures | 111 | 57 | 66.1% | 0.800 | 9 | 389,774 | OR-Particle-1 |
| parsers and formats | 97 | 65 | 59.9% | 0.803 | 6 | 389,736 | OR-Particle-1 |
| cryptography and codecs | 55 | 46 | 54.5% | 0.827 | 9 | 161,825 | OR-Particle-1 |
| markets | 44 | 61 | 41.9% | 0.779 | 2 | 141,905 | OR-Particle-1 |
| graph-layout | 1 | 0 | 100.0% | 0.750 | 0 | 4,331 | OR-Particle-1 |
| graph layout | 1 | 0 | 100.0% | 0.830 | 0 | 4,198 | OR-Particle-1 |
| spline interpolation | 1 | 0 | 100.0% | 0.670 | 0 | 3,423 | GM-Gemini-3.1-Lite |
| color science | 1 | 0 | 100.0% | 1.000 | 1 | 3,265 | GM-Gemini-3.1-Lite |
| systems and comptio | 1 | 0 | 100.0% | 0.750 | 0 | 3,071 | NV-Direct-Super-120B |
| computer vision | 1 | 3 | 25.0% | 0.670 | 0 | 3,029 | GM-Gemini-3.1-Lite |
| scientific computing | 1 | 0 | 100.0% | 0.750 | 0 | 2,454 | NV-Direct-Super-120B |
| DSP | 1 | 0 | 100.0% | 0.920 | 0 | 2,136 | OR-Particle-1 |
| ai planning | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| ai-planning | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| audio processing | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| audio synthesis | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Inkling-2 |
| computer graphics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| fractal geometry | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| geometry and approximation | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| geometry and graphics | 0 | 2 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| geometry and mesh processing | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| geometry and numerical mesh processing | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| graph algorithms | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.5-Lite |
| graphics and math | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| graphics/simulation | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| mathematics | 0 | 2 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| ml and robotics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| music theory | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| music theory and algorithmic composition | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| navigation-mesh | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| physical simulation | 0 | 3 | 0.0% | 0.000 | 0 | 0 | OR-Particle-1 |
| procedural generation | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| signal processing | 0 | 2 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| systems and dsp | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.5-Lite |
| systems and generative modeling | 0 | 1 | 0.0% | 0.000 | 0 | 0 | NV-Direct-Super-120B |
| systems and mathematics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| systems and physical modeling | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |
| systems and physics | 0 | 1 | 0.0% | 0.000 | 0 | 0 | GM-Gemini-3.1-Lite |

### Perfect `1.00` (12/12) Mutant-Slayer Showcase

`25` curated ingots in [`data/showcase/`](data/showcase/index.json) cover every House with a clean `1.00` kill, and **`24` of `25`** compile directly to zero-import in-browser WebAssembly test modules in the Arena.

| Ingot | House | Domain | Tests / Asserts | Tokens | Source |
| :--- | :--- | :--- | :---: | ---: | :--- |
| Symbolic differentiation + CSE (Common Subexpression Elimination) straight-line codegen | **DeepSeek-V4.1** | symbolic and abstract math | 27 / 87 | 12,000 | [`1cb87c6138_ath10.zig`](data/showcase/1cb87c6138_ath10.zig) |
| Hindley-Milner Algorithm W type inference with let-polymorphism and occurs check | **DeepSeek-V4.1** | compilers and languages | 26 / 85 | 10,347 | [`8656634a83_ath05.zig`](data/showcase/8656634a83_ath05.zig) |
| GRPO advantage normalizer and clipped KL objective | **Beam** | ml and neural nets | 27 / 112 | 8,401 | [`73d542a225_ath08.zig`](data/showcase/73d542a225_ath08.zig) |
| Contrastive Sigmoid Loss (SigLIP) chunked pairwise logit accumulator | **Inkling-2** | ml and neural nets | 17 / 58 | 7,238 | [`bb4a17f1e2_ath21.zig`](data/showcase/bb4a17f1e2_ath21.zig) |
| Sparse Cholesky Supernodal Up-Looking Symbolic + Numeric Factorization CSR Engine | **GM-Gemini-4-Hydrogen** | tensors and linear algebra | 11 / 39 | 6,515 | [`f3ed887046_or03.zig`](data/showcase/f3ed887046_or03.zig) |
| Binary decision pattern compiler into switch-cascade decision DAG | **Iceman** | compilers and languages | 11 / 67 | 6,471 | [`5aae222f9f_ath28.zig`](data/showcase/5aae222f9f_ath28.zig) |
| Bidirectional FM-Index BWT Forward-Backward Search for Error-Tolerant Pattern Matching | **NV-Inkling-2** | information and coding theory | 20 / 72 | 6,412 | [`75a8d40e22_or05.zig`](data/showcase/75a8d40e22_or05.zig) |
| Golub-Kahan bidiagonalization and secular equation SVD step. | **Beam** | tensors and linear algebra | 13 / 44 | 5,815 | [`981a69cf22_ath03.zig`](data/showcase/981a69cf22_ath03.zig) |
| Multi-Head Latent Attention (MLA) with low-rank KV compression and decoupled RoPE | **OR-Particle-1** | ml and neural nets | 16 / 41 | 5,742 | [`d463086eb9_or01.zig`](data/showcase/d463086eb9_or01.zig) |
| Red-Black Tree Map with CLRS insert/delete fixups | **OR-Particle-1** | data structures | 10 / 64 | 5,726 | [`6123b7ec8b_or01.zig`](data/showcase/6123b7ec8b_or01.zig) |
| xLSTM exponential gating with matrix memory covariance state cell | **Iceman** | ml and neural nets | 14 / 79 | 5,364 | [`91caf5ba6e_ath24.zig`](data/showcase/91caf5ba6e_ath24.zig) |
| Verifiable Reed-Solomon KZG-style polynomial evaluation commitment over toy prime field | **OR-Flint-1.0** | information and coding theory | 17 / 59 | 5,278 | [`7ce28f4bbb_or01.zig`](data/showcase/7ce28f4bbb_or01.zig) |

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
