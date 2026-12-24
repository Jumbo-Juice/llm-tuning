# Levers for a 95B MoE on an 8 GB GPU, two engines (2026-12)

**Machine:** i9-12900 (8P+8E, 65 W, AVX2), 64 GB dual-channel DDR4-3200, RTX 3060 Ti 8 GB (PCIe 4, ~24 GB/s
pinned copies), Windows 11. **Model:** NemoChonk-Nano-95B-A7B: 28 expert layers, 512 experts with 10 used per
token, 32 recurrent (DeltaNet) and 8 sparse-attention layers. All experts sit in RAM. Context 96K, KV as noted.

**How to read the numbers:** ratios are within one sweep. "3 passes" means interleaved, reversed on alternate
passes, with A/A twins. **"1 pass" is a screen**: good enough to drop an idea, not to prove a gain. The "8K"
prompt held ~6.6K tokens. Temperature 1.0 unless noted. Re-measure on your machine.

## Strata 0.2.41, its own 38 GB "Compact" file

Bound: PCIe copies of missed experts. 426 of 14,336 experts fit on the GPU, and ~32% of lookups hit them.

| lever | effect | evidence | kept |
|---|---|---|---|
| **0.2.35 → 0.2.41** (context memory mapped only as a chat grows, so ~425 experts on the GPU instead of 66) | decode 25.0-25.6 → 32.8-35.1 tok/s; prefill 427-463 → 1,635-1,796 | 3 runs each, greedy, 7-38K prompts, the same background download in all | yes |
| **`NCX_CPU_MAX_PINNED=3`**: the CPU computes up to 3 missed experts per layer while the rest are copied | decode ×1.10, ×1.13 at 8K, prefill ×0.99 | 6 runs in 3 passes; A/A 0.93-1.00; ×1.106 mode-matched; KL 0.0030 one token at a time, against 0.0035-0.0049 for harmless block-size changes (2,046 positions, top 64 tokens only, so a lower bound) | yes |
| the same with 2 / 4 | ×1.01 (1 pass) / ×1.06-1.08 | 4: 3 passes; one slow start left out | no |
| `NCX_KV_TYPE=q8_0` (from bf16) | prefill ×0.78-0.84; decode ×1.09, then ×1.01 | 2 passes; the ×1.09 was a fast start against a slow one | no |
| `NCX_WDDM_RESERVE_MIB=384` (564 expert slots instead of 426) | ×0.97 / ×0.96 / ×1.03 over the CPU-share setup | 3 passes, two in slow mode; costs safety margin | no |
| `NCX_SCHED=spin` | nothing beyond the slow mode | 3 passes | no |
| DMTP-5 drafter, forced on | decode ×0.94, prefill ×0.80; 300 slots instead of 426 | 1 pass | no |
| `NCX_OVERLAP=1`, `NCX_ADMIT_MARGIN=1.25`, 8 or 16 CPU-expert threads, `NCX_SPEC_SAMPLED=1` | inside the A/A spread | 1 pass each | no |
| `NCX_PP_CHUNK=8192` | clamped to 4,928; prefill not faster | 1 pass | no |
| `NCX_TMAX=1024` | expert slots 426 → 363, decode −2%, prefill unchanged | 1 pass | no |

**Why CPU sharing was off by default:** at start the engine times 3 experts on the CPU (~310 µs) against 3
copies (~212 µs) and disables the slower path. That asks which is faster *alone*. Run side by side, the
slower path still takes work off the bottleneck.

## ik_llama.cpp 42998ef (MSVC, CUDA 12.8), IQ3_S file, 44 GB

Starting point: `-cmoe -ngl 999 -t 8 -ub 512`, KV and indexer q8_0, mmap: 20.2 tok/s decode, 94.5 prefill.

| lever | effect | evidence | kept |
|---|---|---|---|
| **all kept levers together**: `-t 12 -ub 2048 -rtr`, 36.5 GiB pinned, 8 P-cores + 4 of their siblings | decode ×1.48 (30.0 tok/s), ×1.44 at 8K, prefill ×3.57 (338 tok/s) | 3 passes; A/A 0.99-1.06 decode, 1.01 prefill | yes |
| `-t 12` / `-t 16` (from 8) | decode ×1.19 / ×1.18 | 1 pass | 12 |
| **`-rtr`** (repack the CPU experts at load) | decode ×1.24-1.28, prefill ×1.26, against unmapped weights without it | 1 pass | yes |
| **`-ub 2048`** | prefill ×2.06 | 1 pass; compute buffer 2.2 GiB, 7.9 GiB VRAM peak | yes |
| **pinned weights** (`GGML_CUDA_PINNED_CAP_GIB`, `GGML_CUDA_HOST_CHUNK_GIB=4`) | prefill ×1.91 on top of that | 1 pass; 36.5 GiB pinned on a 64 GB PC | yes |
| `-ub 1024` with a lowered offload threshold | 8-10% less decode, 29% less prefill than `-ub 2048`, 0.7 GiB less VRAM | 3 passes | fallback |
| `--moe-cache-mib 1500`, `--moe-cache-cpu-share 0.7` | 26.0 tok/s without `-rtr`; **7.5 with it** | 1 pass each | no |
| `-ncmoe 27` (one expert layer on the GPU) | decode ×0.95, +1 GiB VRAM | 1 pass | no |
| `-no-ooae` | decode ×0.90, prefill ×0.94 | 1 pass | no |

- **Experts reach the GPU in prefill only from a batch size on**: 32 × experts ÷ experts used, here 1,639
  tokens. Below it, prefill runs on the CPU. `-cuda offload-batch-size=N` lowers the 32.
- **Repacking has a price**: 12 of the 56 expert tensors had no CUDA kernel in the repacked type and stayed on
  the CPU in prefill (338 tok/s against 467 without `-rtr`). Weigh the two by the tokens your work reads and writes.
- **Levers can break each other**: `-rtr` and the expert cache each worked alone and collapsed together.

## Settings that did nothing, and how it showed

| setting | why | found by |
|---|---|---|
| `--cpu-affinity`, `-cm`, `-cr` in this fork on Windows | the affinity function is a stub there; set the process affinity instead | source |
| `NCX_SPIN` | compiled only for AMD; `NCX_SCHED=spin` is the general switch | source |
| `NCX_RESERVE_GIB=0.25` on Windows | a 0.75 GiB floor replaces it; `NCX_WDDM_RESERVE_MIB` moves the floor | source |
| `NCX_CPU_ADMIT` | acts only while CPU experts are on | source |
| drafter argument given to the launcher | dropped by the wrapper; expert slots stayed at 426, and a loaded drafter leaves 300 | expert count |
| drafter loaded correctly | the engine turns drafting off below 40% of experts on the GPU | engine log |
| top-level `reasoning_effort` | this fork reads `chat_template_kwargs`; its template defaults to `high` | rendered prompt |

## Faults and traps

- **A crash that depends on prompt length modulo the block size** (Strata 0.2.35). It read prompts in blocks of
  512. A last block of 8 tokens or fewer took the decode path, which needed a GPU slot for every expert it used
  (up to 80) with 66 available. An ~8-token first message was enough. Lowering the context had looked like a
  fix after one clean run. An aimed test of 21 prompt lengths crashed 4 of 4 starts, 0 of 4 with
  `NCX_POOL_OVERLAP=0` (about 13% slower), and 0 of 4 on 0.2.41.
- **Follow-ups re-read everything.** With `-ctx-ckpt 0`, recurrent layers cannot roll back when the client drops
  earlier reasoning: 88 s to the first token on a 29.8K-token document. `-ctx-ckpt 16` gave 0.6-0.8 s (1 run).
- **Two speed modes per process.** On Strata 6 of 21 starts in one sweep and 5 of 6 in the next were 4-7%
  slower in decode. The slow ones also loaded in 27 s instead of 25 s and read prompts slightly slower, so mode
  can be classified without looking at the decode score.
- **Temperature 0 and 1.0** take different code paths in Strata, yet the default setup read within 1% on both. It
  matters for drafting arms; measure both rather than assume.
- **A rare bad reply:** one 22-token stub appeared with the new setting. 80 seeds each gave 1 flagged reply with
  it and 1 without.

## Final comparison of the two engines

Scored with `task-benchmark`: 26 tasks (12 one-shot, 6 on one document of ~30K to 60K tokens, 8 small repositories with hidden
tests) x 3 passes, alternating order, temperature 1.0, low reasoning effort. Each engine ran its own model file, so
this compares bundles and names no cause.

| | Strata 0.2.41 + Compact (38 GB) | ik_llama.cpp + IQ3_S (44 GB) |
|---|---|---|
| tasks completed | 77 of 78 | 76 of 78 |
| **seconds per completed task** | **65.4** | 84.5 |
| one-shot / document / repositories | 33.8 / 13.6 / 149.4 s | 34.4 / 36.1 / 192.0 s |
| decode over all requests | 39.8 tok/s | 27.2 tok/s |
| tokens written per task | 2,461 | 1,963 |
| VRAM peak | 7.1 GB | 7.9 GB |

- **Strata wins on time**: ik_llama.cpp needed x1.29 as long per completed task (95% interval 1.11 to 1.52).
  Quality was **not separated** (discordant pairs 2 and 1, p = 1.0), which is not proof that it is equal.
- **A x1.46 lead in tok/s became x1.29 in time per task**, because the faster setup wrote 25% more tokens on the same tasks
  (cause unknown). On one-shot tasks the two took the same time. This is why tok/s alone should not pick the winner.
- The slower engine's file had 2.5% lower perplexity on the same text (4.588 against 4.705, better in 11 of 12
  chunks). It did not show in the tasks.
- One correct answer per engine had been marked wrong ("Carla (36,300 baht)", "8 incidents") and was regraded by one
  rule applied to both.
