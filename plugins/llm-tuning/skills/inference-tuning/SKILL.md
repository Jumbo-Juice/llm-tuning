---
name: inference-tuning
description: Use when tuning local LLM inference speed (llama.cpp, llama-server, ik_llama.cpp, Strata, GGUF, MoE expert offload, --n-cpu-moe, expert caches, threads, -ub/-b, KV cache type or KV quantization, context-vs-VRAM trade-offs, speculative decoding such as MTP or n-gram drafts, custom kernels, patched DLLs or builds), comparing configs or builds by tok/s, deciding whether an output change after a speed change is harmless, deciding whether a tuned config is ready for a production server, or when a tuned server crashes, slows down or behaves differently from the benchmark.
---

# Inference tuning

For a rough speed-up in ~20 minutes with no KLD gate, soak or stability suite, use `quick-tuning`.
Its winner is a candidate to bring here, not evidence for shipping. To choose between engines, models or
quants, tune each here, then compare the finalists with `task-benchmark`. For several agents on one job, see
`tuning-team`.

## Overview

On a desktop, most tok/s differences under ~5% come from noise and machine state, not from the config.
Most "output still looks fine" verdicts are untested. **A change counts only when it is scored against
an A/A twin inside the same interleaved sweep, and passes a KLD gate whenever its arithmetic changed.**

**One-variable rule:** two arms of a comparison differ in one thing, or the report says plainly that
they differ in several and names no cause (section 1b).

**Iron law:** no flag, build or patch ships on a single run, on an absolute number from another
session, or on "the text looked fine / looked different". If the user wants it shipped tonight, the
answer is what the evidence supports tonight. Unmeasured items stay out.

## 1. Find the bound before building anything

- Write a **per-token time budget** first. Use a ladder (change one placement knob in steps and fit
  ms/token linearly), per-op host timers, and nsys for the GPU timeline.
- Name the bound: DRAM bandwidth, PCIe, CPU power limit, GPU kernels, or sync/launch latency.
- **Measure the ceiling in situ**: bytes the op reads, divided by its time inside the real run, against
  a measured streaming-bandwidth test. A microbenchmark that runs from cache shows compute headroom
  that decode can never use.
- **Estimate the payoff in ms/token before writing code.** Build only above the noise floor (~3–5%).
  Then measure anyway: estimates have been wrong in both directions. Several small exact items can be
  super-additive, so measure a bundle together.
- **Look for work the engine does but does not need.** The biggest wins here were kernels reading data
  they then discard: a vec attention kernel reading each KV head once per Q head (GQA 8:1), and a sparse
  attention reading the whole cache through a −∞ mask when the indexer had picked ~2K cells. Check
  whether the engine already has the cheaper path (a `kv_rows` mode existed but was passed `nullptr`).
- **A simulator fitted to measured data is a good guide to which resource is the lever** (it said
  expert-cache capacity, and a cache that borrowed unused KV cells then gave +21%). Fit it within a
  few % of a real run before trusting it.
- **Question the engine's own calibration.** It may ask which path is faster *alone* when the gain comes from
  running both. One engine timed 3 missed experts on the CPU (~310 µs) against copying them (~212 µs) and
  turned the CPU off; giving the CPU 3 misses per layer while the rest were copied gave ×1.10 decode.
- **Try the current engine release before tuning an old one.** One update gave about a third more decode
  and almost 4× prefill, more than every flag tuned on it afterwards.
- **Port the idea, not the code.** A patch stack from an older build mostly did not port: some pieces
  were already upstream, some fixed a mechanism upstream no longer has. Check each piece against the
  new build's source before estimating it.

## 1b. Change one variable at a time

A comparison says something about a cause only if exactly one thing differs between the two arms.
When two things differ, the gap is the sum of both and no analysis can split it afterwards. A
quant-vs-quant speed test whose arms also differed in draft layer and routing env produced a 34.5 vs 46
tok/s gap that nobody could attribute, and the confound was only caught after the numbers were
reported.

**Before any run, write the diff of the two arms and read it.** List every difference, not only the
ones you chose:
- the thing under test (quant, flag, build, patch, model)
- **settings the engine picks for you**: a draft or MTP layer dropped for lack of VRAM, cache slot
  counts, context or batch sizes, KV type, placement of layers or experts, thread count, backend
- **defaults that depend on the model, family or setup script**: env variables, routing or skip
  switches, sampler defaults, chat template, `--jinja`, vision on or off
- the files around the model: tokenizer, mmproj, drafter, template
- **the prompt each engine renders.** Compare the text or the prompt token count. With "reasoning off" one
  engine added an empty think block, while the other wrote `"none"` into the prompt and the model reasoned
  anyway. An omitted or ignored effort setting can default to high.
- **the toolchain**: a patched DLL built with another CUDA version is two changes. Add an arm with the
  patched build and its switch off; it isolates the toolchain from the patch.
- machine state: other processes, RAM and VRAM free, the memory-bandwidth mode, process priority

Get the real values from the load logs and the effective config of each arm, not from what you meant
to set. Engines change things silently, so a config you "kept the same" can still differ.

Then:
1. **One difference: run it.** That is the only arm pair whose gap you may attribute to the change.
2. **More than one difference, and you can remove one: remove it.** Pin the extras to the same value
   in both arms, even if that is not the production setting. Force the drafter on or off in both, set
   the same env, same context.
3. **More than one difference that cannot be removed** (two quants are different files; a patch changes
   two ops): say so in the report, in the table itself, and **do not state a cause**. Add a matched
   control: a third arm that changes only one of the variables, or split into steps that each change
   one thing. Report each step's ratio on its own.
4. **Production-vs-candidate is allowed to differ in several things** when the question is "which setup
   do I run". Then label it a bundle comparison, not a test of the thing the bundle is named after.
5. **If a result is later found confounded, mark it so in the notes** (strike the cause, keep the
   numbers) and rerun with the diff fixed.

**Measure each candidate on top of current production, not on stock.** Levers that share a resource
interact: a prelaunch patch gave +2.3% without the expert cache and −1.5% with it; KV q5_0 freed VRAM
but shrank the KV cells the expert cache borrowed, so it cost 6–11% at the same context. A lever's
ratio is only valid for the stack it was measured on.

## 2. Measurement protocol

1. **Interleaved passes**: run every config in each pass, reverse the order on alternate passes, use
   at least 3 passes, put a cooldown between runs and add an excluded settle case first.
2. **Run an A/A twin of the baseline in every sweep.** Its spread is your noise floor; a difference
   inside it is "no result".
3. **Score ratios within a pass.** Never compare absolute numbers across sessions. Run a
   memory-bandwidth test before and after each pass, and flag any shift.
4. **Exclude a disturbed pass, and say so.** A pass whose bandwidth test moved, or which overlapped
   other work (a service restart, a build, a test run), is not evidence. One such pass made every arm
   look +16–26% better against its depressed baseline; a −7% "loss" that coincided with a bandwidth
   drop did not reproduce. When a result rests on one pass, rerun before believing it.
5. **Use a realistic workload**: real prompts through the chat template, `cache_prompt: false`, a fixed
   number of tokens, and generated ids saved per run. **Decode at the sampling settings people really use**,
   and add a temperature 0 row: engines switch code paths there (one drafts from its history only at
   temperature 0). Greedy alone is for token-identity checks and can credit a drafter that live use skips.
   Include short chats, decode with 8K/32K/longer filled, prefill and images if the model takes them,
   because levers often help at depth and cost on short chats. **Not `llama-bench`**: its prompts are unseeded random token ids,
   and repeated-token prompts read ~1.8× faster than real text.
6. **Give each run a clean environment**: build a fresh env per subprocess. Never mutate `os.environ`
   in a loop, because leaked variables silently invalidate later configs. Run sweeps at the same
   process priority as production (a Task Scheduler job at priority 7 got low memory and I/O priority
   and read slow).
7. **Verify the config applied.** Check VRAM, the load log and the graph splits. Repeated flags can
   merge: two `--n-cpu-moe` flags gave their union. **Flags can be silent no-ops**: one server mode
   ignored a VRAM-experts flag (every arm loaded the same 693 GPU experts). **Unsupported combinations
   can fall back silently**: a KV type pair with no compiled flash-attention kernel converted the whole
   cache to f16 every token, with one warning line. Grep the server log for fallback warnings, and
   check that the knob moved the number it should (expert count, buffer size, child env). Others were a
   stub on this OS, compiled only for another GPU backend, overridden by a floor, or dropped by the launcher
   or the harness. **An arm that equals the baseline is "not applied" until a log line or a count proves
   otherwise.**
8. **Restart the server across runs, and check for two speed modes.** The same config can run ~5–22%
   slower for the life of one process. On the one PC where the cause was traced, **the memory itself flipped between a
   fast and a slow state every few seconds while idle, and any steady load froze it**, so a server kept the
   state it started in. Before a sweep, run [scripts/memory_state.py](scripts/memory_state.py) `watch 60` with
   nothing loaded. If it reports two states, start every arm behind `hold fast`. That removed the modes
   (6 of 6 starts as chosen, ×1.08 apart on a 95B MoE, ×1.13 on a 35B MoE on another engine) and is worth
   doing in production too: see "In production" in [moe-95b-8gb-levers.md](moe-95b-8gb-levers.md).
   For runs already recorded, **score mode-matched**: classify each run by a marker other than the
   score (load time, prefill) and take ratios against same-mode baselines. Matching cut the A/A spread
   from ±9% to ±1%, and a lever that had read 0.98 to 1.05 then read ×1.03 to ×1.05 in every pass.
9. **Watch the power limit.** A 65 W CPU boosts for ~15–20 s and then throttles. Compare sustained
   speed by skipping the first ~25 s, or say which regime you measured.
10. **When speed depends on the text** (an expert cache, speculative decoding), free-running greedy
    chat compares *different* text once outputs diverge. A/B on identical tokens instead, e.g.
    teacher-forced `llama-perplexity -ub 1` on a fixed file.
11. **Run sweeps detached** from the session (a queue runner that survives a session restart), log
    every run to an append-only file, and make the scorer read that file. A session ending mid-sweep
    otherwise loses the queue.
12. **Give a clock-time ETA** when a sweep starts, and update it at each progress check.

## 3. Correctness gate

- **Greedy token identity proves correctness only for changes that leave the arithmetic alone**:
  threads, affinity, pinned memory, async copies, scheduling, a memory-pool change.
- **Changes to placement, ubatch size, quant, kernels or fusion change the last bits.** MoE routing
  amplifies them, so greedy text diverges within a few dozen tokens. Divergence is not corruption, and
  coherence is not correctness.
- **Gate on KLD against saved baseline logits** on the same text
  (`llama-perplexity --kl-divergence-base`, then `--kl-divergence`).
  - First measure the **floor**: KLD from changes known to be harmless (another ubatch size, CPU vs
    GPU path). It was ~0.012–0.023 here depending on model, with the same top token ~95–96%. On another
    engine and model it was 0.0035–0.0049, so never reuse a floor from elsewhere.
  - Pass = inside the floor. q4_0 KV read 0.0171, with PPL +1.4% at only 2K context: **fail**, even
    though its answers "looked fine". The user may set a floor of their own (e.g. same top ≥ 95.5%);
    use theirs when they do.
  - **"At the floor's edge" is a judgement call, not a pass.** Report it to the user as one, with p99,
    same-top and PPL beside the KLD.
  - To compare quants, use a higher-precision reference (a Q8_0 of the same model), not the current
    production quant.
- PPL differences under ~0.7% are noise; KLD decides. **A task A/B that scores at the ceiling
  (56/56 vs 55/56) cannot separate two configs**; KLD decides there too.
- **Test the path you changed, at the live batch size, and prove how much of it ran.** A cap of 3 CPU experts
  *per layer per batch* covered ~30% of the experts in live decode but ~4% in a gate that scored 8 tokens at a
  time. Compare the gate's speed-up with the live one: +2% against +10% gave it away.
  Decode uses single-token ubatches (`-ub 1`). Buffers sized by batch
  need server-side teacher-forced decode. After state reuse or eviction, check for NaN. **Patches gated
  by a length threshold** (on only above N cells) must be gated with the threshold forced to 0, or
  the scored text never reaches them.
- **Kernel patches:** run `test-backend-ops` for that op, CUDA against CPU, at every setting of the
  switch, plus its perf mode for in-situ kernel time. Add test cases in the model's real shapes.
- **Mechanism exactness first:** if a patch can be run in a mode where it should change nothing (a
  cache tier with every expert on the GPU), check that mode is bit-identical before gating the rest.
- **Speculative decoding** (MTP, n-gram drafts): exact verification should give the same text as
  non-speculative decoding; when it does not, that is an arithmetic change and fails the
  "speculative output must match" rule unless the user waives it. Its speed depends on the text and
  on the draft count: sweep the draft count, and include ordinary text, JSON, code and a copy-heavy
  edit. Here n-gram drafting cost ~6% on ordinary text even when it drafted nothing and paid only on
  edits; an MTP head with 2 drafts gave +22% where 3 (the default) gave +8%. Check its VRAM cost
  against the context it displaces.
- **Rates of rare bad outputs** (loops, degenerate soak replies): one flagged reply in 12 is not a
  result. Extend the samples until a test can separate them (4/7 vs 1/7 became 7/18 vs 6/18, Fisher
  p = 1.0), and **capture the text** of every flagged reply so it can be read.

## 4. Before production

- **Run a stability suite with the real production flags** (template, API key, sampler preset, web
  UI). Cover auth, multi-turn prefix reuse, editing an earlier turn (cache rollback), tool calls,
  streaming with cancel and concurrent requests, a long-context needle, and a ≥20-min soak with
  VRAM/RAM flat. A plateau from the prompt cache or pinned weights is not a leak.
- **Sweep prompt lengths across the block size**: n × block + r, for r from 1 to ~16 and just below the block,
  as a first message and as a follow-up. One engine crashed only when the last block held 8 tokens or fewer.
  A crash that "went away" with a smaller context, after one clean run, had not.
- **Check that follow-ups reuse the cache**: read the cached-token count and the time to first token on turn 2,
  with a client that strips earlier reasoning. Models with recurrent layers cannot roll back without context
  checkpoints and re-read everything (88 s against under 1 s on a 30K document).
- **Take ~0.5-0.8 GB of VRAM with another program after the start**, then run a long chat.
- **Test the edges of the machine, not only the middle:** fill the context to the production ceiling
  with real text plus an image and read the VRAM peak (that gives KiB per token and the real ceiling);
  run once with every CPU core saturated. A config with ~190 MiB of VRAM left crashed under a
  saturated CPU when the CUDA VMM pool could not grow (`CUDA error: device not ready` in
  `cuMemSetAccess`); a build with `GGML_CUDA_NO_VMM=ON` survived because `cudaMalloc` can fall back to
  shared memory. Near the VRAM ceiling, prefer the allocator that degrades over the one that aborts.
- **Check the harness before blaming the server.** A FAIL came from the harness redirecting its own
  stdout into the server log it grepped. Read the failing evidence before reporting it.
- **Keep a one-switch rollback** to the old binaries and flags. Every patch is off unless its env
  variable is set, so a build with none set behaves like stock. Keep the replaced file beside the new
  one (`*.official-<build>`), and verify with a dry run that the rollback switch reproduces the old
  command line and environment exactly. **Warn before deleting a rollback file**: once it is gone,
  rolling back means a re-download.
- **Re-verify the build you install.** A rebuild is not the binary you tested. Record its hash.
- **Live check through the real start path** (the service or launcher users use, not a hand-started
  server): every flag present, the child's environment holds the switches, the DLL hash matches, auth
  rejects a missing key, one decode and one image, VRAM back to 0 after stop. One process is
  indicative only; the sweep is the evidence.
- **Deploying is the user's decision.** Present the ratios, VRAM/RAM cost and KLD; don't apply it.
  A standing instruction ("deploy whatever passes the gate") covers only what passes the gate. When the
  user waives a rule, record that it was waived and what gate was skipped.
- Log every experiment: the exact change, how to revert it, the result, and whether it was kept.
  Strike superseded results with a date rather than deleting them.

## Rationalizations

| Excuse | Reality |
|---|---|
| "One run each, but the gap is clear" | Identical configs differed 4% run to run, and a block-sequential A/A differed 59%. |
| "Ship it as a mild preference; interleave later" | An unmeasured change stays out. Later never comes. |
| "Output looks coherent, so it's fine" | Eyeballing passed q4_0 KV, which failed KLD. |
| "Greedy output changed, so it's broken" | Expected for any arithmetic change. KLD decides. |
| "The microbench says 2× faster" | Decode was DRAM-bound with 3.4–4.5× compute headroom. Time the op in situ. |
| "Theory says it can't / must work" | A prefetch estimated at +8–13% measured 0. Estimate, then measure. |
| "Same settings in both, I only swapped the quant" | The engine dropped the drafter on one and a model-specific env default differed. Read each arm's load log and diff the effective configs. |
| "A matched control is overkill, the gap is big" | A 34% gap was mostly two other differences. Size says nothing about cause. |
| "Yesterday's baseline was X" | The same binary ran 29% faster overnight. Only ratios within a pass count. |
| "Pass 0 shows +24%, that's the result" | Its baseline overlapped a service restart. Passes 1–2 read 1.00. |
| "The gate passed, so the change is safe" | The gate ran ~4% of the changed path. Show what share it drove. |
| "The flag is set, so it's applied" | One flag was ignored by the server mode; one KV pair fell back to f16 silently. Check the log and the numbers it should move. |
| "It gained alone, so it gains in production" | +2.3% alone became −1.5% on top of the expert cache. Measure on the production stack. |
| "The defaults are tuned" | MTP's default 3 drafts gave +8%; 2 gave +22%. Sweep the count. |
| "It survived the benchmark, it's stable" | It crashed under a saturated CPU near the VRAM ceiling. Test the edges. |

**Red flags — stop:** two arms with no written diff, a second variable you noticed only after the
numbers came in, a cause named for a gap between arms that differ in more than one thing, a single run
per config, no A/A row, absolute numbers from another day, a pass with a bandwidth shift kept in the
score, `llama-bench`, judging output by eye, a threshold-gated patch scored on text that never reaches
the threshold, "ship now, verify later".

Levers measured on a hybrid CPU + 8 GB GPU with MoE offload, across several models and builds:
[llama-cpp-levers.md](llama-cpp-levers.md).
A 95B MoE on the same machine under Strata and ik_llama.cpp, with the dropped ideas and the settings that did
nothing: [moe-95b-8gb-levers.md](moe-95b-8gb-levers.md).
