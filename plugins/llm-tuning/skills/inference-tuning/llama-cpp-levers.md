# llama.cpp levers, measured

Measured on an i9-12900 (8P+8E, 65 W), dual-channel DDR4-3200 and an RTX 3060 Ti 8 GB (PCIe Gen4,
WDDM). The model was a 20 GB Q4_K_M hybrid MoE: 40 blocks, 256 experts with 8 routed, and 39 expert
layers on the CPU. The build was llama.cpp b11026. **The directions transfer to similar setups; the
magnitudes do not. Re-measure.**

## Where the time goes (MoE with experts on the CPU)

- **Decode:** ~91% of the time went to the CPU expert layers, at ~0.87 ms per layer, and those layers
  stream from DRAM. Each layer moved to the GPU bought ~2.4% for ~470 MiB of VRAM.
- **Each CPU↔GPU split boundary** cost ~27 µs, ~6% of a token in total.
- **Prefill was PCIe-bound:** every ubatch re-uploads the experts it uses, and with mmap the copies
  and the compute run one after the other.
- **The CPU expert phase hit the DRAM ceiling.** A faster CPU kernel gains nothing; only moving fewer
  bytes (more cache hits) helps.

## Stock flags

| lever | effect | caveat |
|---|---|---|
| `--load-mode none` (pinned host memory instead of mmap) | prefill ×2.1, decode +1%, bit-identical output | +~20 GB committed RAM; load 4 → 12 s |
| `-ub 2048` (pass `-b` too: `-ub` is capped by `-b`) | prefill ×2.7 alone, **×5.3 with pinned memory** | +504 MiB VRAM; KLD at the ubatch floor (passes) |
| `-b/-ub 4096` | +32% prefill over 2048 | +~0.9 GiB compute buffer |
| `-C FFFF --cpu-strict 1` (P-cores and their HT siblings) | decode +2–2.6%, token-identical | — |
| `-t 24` (adds E-cores) | decode −5% | barriers wait for the slowest thread |
| `-t 12` vs `-t 16` | +5% once the CPU is power-capped; −1% with turbo headroom | depends on the regime: measure sustained |
| `-ctk q8_0 -ctv q8_0` | −588 MiB VRAM, KLD inside the floor | **on Ampere it turns off the GQA MMA flash-attention kernel**, so decode collapses at 120K context |
| `-ctk q4_0 -ctv q4_0` / `q8_0 + q4_0` | — | **fails KLD** (0.0171, PPL +1.4%) |
| `GGML_CUDA_DISABLE_GRAPHS=1` | decode −15% | keep CUDA graphs on |
| `GGML_OPENMP=OFF` build (ggml threadpool) | −30% | keep OpenMP; with OpenMP, `--poll` does nothing |
| `--load-mode none --no-host` (repacked CPU experts) | decode −8%, prefill −35% | rejected |
| `-bs` backend sampling | chat prompt processing −12% | experimental upstream |

## What patches bought (custom branches, decode vs stock)

These are ideas to look for upstream, not flags you can set.

- **An adaptive hot-expert cache in VRAM:** re-rank every 8 tokens on normalized counts with decay,
  displacing an expert only when a challenger scores 25% higher. It buys ~3× more per GiB than whole
  layers. Placing it in the idle part of the big-ubatch compute buffer, and in unused KV cells, made it
  cost almost no extra VRAM.
- **Skip the CPU work for cached slots** (id −1 writes a zero row): +12%. Masked duplicates still cost
  the full dequantize-and-dot.
- **Prefetch whole expert weights on a second CUDA stream** during prefill: +32% prefill.
- **Async CPU↔GPU copies, an early D2H cut so the GPU and CPU experts overlap, and pre-launching the
  next GPU split from a launcher thread:** about +6% each. Inline launching deadlocks.
- **Bundled exact GPU fusions and deferred cache uploads:** +10%, super-additive.
- **Rejected after measuring:**
  - cross-layer expert prediction and prefetch: the L3 is non-inclusive and the DRAM is not idle
  - per-layer cache sizes
  - GPU reads of cold experts over PCIe: DRAM saturates at ~29 GB/s whoever reads
  - an upload pump
- **Net result: 26 → 72 tok/s decode, 236 → 2,230 tok/s prefill, chat TTFT 5.1 → 1.0 s.** The VRAM
  budget was production + 1 GiB.

## Second round (2026-12): b12977, a 35B-A3B MoE with sparse attention, and two others

Same machine. Qwen4-35B-A3B UD-Q4_K_M: 41 routed-expert blocks all in RAM, 16 Q / 2 KV heads (GQA 8),
10 sparse-attention (QSA) layers with an indexer that picks ~2K cells per token, an 11.5–20 GB
per-layer n-gram embedding table, one MTP block. Decode is DRAM-bound on the CPU expert reads. Ratios
below are within-sweep, mode-matched, on top of the production stack of the time.

| lever | effect | gate / caveat | kept |
|---|---|---|---|
| `-lm none` (pinned RAM instead of mmap) | decode ×1.09–1.10, prefill ×1.81 | exact; +~20 GB private RAM | yes |
| `--moe-cache-mib 1000` (upstream GPU hot-expert cache) | +24% vs a fast-mode start, +50% vs a slow one; removed most of the slow mode | KLD at the floor's edge (judgement call) | yes |
| `--moe-cache-cpu-share` 0.6 → 0.8 (more misses computed on the CPU, fewer uploads) | +0.8–2.5% | KLD inside | yes |
| **KV tier** patch: expert cache borrows KV cells a chat has not reached, evicts and zeroes them before the cache grows in | +21–23% short, +16–21% at 8–32K, prefill −2%, no VRAM | KLD below the previous config | yes |
| **GQA vec flash-attention** patch: one block per group of Q heads sharing a KV head | +10% / +17–23% at 32K / 64K; group 4 beat 8 (register pressure at head size 256) | `test-backend-ops` 4,638/4,638; KLD inside | yes |
| **QSA sparse rows**: pass the indexer's cells as `kv_rows` instead of a −∞ mask over the whole cache | +4–5% / +7–9% / +20–21% at 32K / 64K / 128K; kernel 689 → 35 µs per layer at 160K | KLD better than dense | yes |
| KV q8_0 (from f16) | frees 1.3 GB; alone −9% at 32K | KLD inside; an enabler for cache and context | yes |
| KV q5_0/q5_0 (needs a rebuilt `ggml-cuda` with that FA pair, else silent f16 fallback) | 160K → 224K in the same VRAM (~16.5 → ~11.9 KiB/token); −2.5% short | KLD inside; q4_0 V fails (V at 4 bits does the damage) | yes, later traded back to 160K for MTP |
| `GGML_CUDA_NO_VMM=ON` build | speed = A/A, +52 MiB | fixes the VMM-pool crash near the VRAM ceiling under CPU saturation | yes |
| Q8_0 n-gram table (`--ple`, lazy-read from SSD) instead of IQ4_NL | speed ~1.00 | KLD vs Q8_0 0.0303 → 0.0268 (a quality gain) | yes |
| MTP, updated head, `--spec-draft-n-max 2` | +22% decode, prefill −5%, +~890 MiB | texts differ (rule waived by the user) | yes, at 160K |
| MTP 1 or 3 drafts / old head | +8–13%, unsteady across passes | — | no |
| n-gram drafting (`ngram-mod` / `ngram-simple`) | −5–7% on ordinary text, −7–15% at depth; +9% / +25% on copy-heavy edits | ngram-simple changes the text | no |
| projector on CPU + 2 GB cache | +47% short decode | images 5–8× slower | no (user's call) |
| `-b/-ub 2048` | prefill ×2.7 | +902 MiB VRAM that context uses | no |
| shared-expert-first reorder, `GGML_CUDA_GRAPH_OPT=1`, `-tb 16`, newer builds | inside the A/A | — | no |
| `-tb 24`, `-t 8` one per P-core, `-t 16 -C FFFF` | −6% / −17% / −2–3% | — | no |
| large pages as a cure for the slow mode | still 42% slow starts | hypothesis rejected | no |
| IQ3 GSQ-RCO expert quants | +10% decode, +17% prefill, −7 GB RAM | KLD 0.07–0.09, same top 91–92%: fail | no |

Others on the same machine:
- **Bonsai 2.5 27B ternary, all on GPU (GQA 6):** decode fell 66.7 → 31.0 tok/s from short to 48K;
  the GQA vec-FA patch at group 3 gave +10% / +34% / +47% at 8K / 32K / 48K, −0.4% short, KLD below
  the floor. Group 3 (a divisor of 6) beat 2 and 6. No speed modes, A/A under 0.3%.
- **Inkling-2-Mini on a closed engine:** depth collapse came from only ~5.6K tokens of KV on the GPU and
  the rest read over PCIe each token. fp8 KV gave +27% / +44% at 8K / 32K but failed KLD (1.66× the
  floor). A VRAM-experts flag was a silent no-op in server mode.

**What this round says in general:** at depth, attention kernels that read more than they need are
the lever (GQA grouping, sparse rows); at short context, more experts cached on the GPU is the lever,
and unused KV cells are free VRAM for it. Every VRAM saving gets spent on either cache or context,
so those trade against each other, and the user picks.

## Machine traps seen

- **Bandwidth shifted.** The streaming read rate moved from 26 to 40 GiB/s between sessions with no
  config change. Measure bandwidth before every sweep.
- **Two speed modes per process.** Server instances split into ~64.6 and ~71.8 tok/s for life,
  first blamed on page size or placement of the pinned buffer. *Traced later on the same PC to a machine-wide
  memory state (see the 95B lever file); large pages had not helped.*
- **The DLL loader also searches the current directory.** A stray `ggml-cpu-*.dll` there was loaded
  with a mismatched build and crashed. Start the server from its own folder.
- **The decode rate right after a long prefill is not steady-state** (cache tiers are still being
  placed). Measure a window well into the generation.
- **Per-process speed modes recur on every engine tried here** (llama.cpp ~5–22% apart, a closed engine
  ~7%); ~40% of starts landed slow on one model. Mode-match the scoring.
- **Near the VRAM ceiling the CUDA VMM pool aborts instead of degrading.** WDDM returned `NOT_READY`,
  then `OUT_OF_MEMORY`, from `cuMemSetAccess`; VMM memory cannot use the driver's shared-memory fallback.
- **The official release and a local build can use different CUDA versions** (13.5 vs 12.8). Ship the
  matching runtime DLLs beside a patched `ggml-cuda.dll`, and run a "patched, switch off" arm.
- **Changing tensor placement can change numerics.** Moving any tensor out of the compute buffer
  reshuffles the allocator, which flips kernel fusions. Check with `GGML_CUDA_DISABLE_FUSION=1`
  before blaming your change.
