---
name: tuning-team
description: Use when two or more agents or models work on the same inference-tuning or benchmarking job, share one GPU, review each other's experiments, or when deciding whether a second agent is worth adding to a tuning job. Also use when parallel agents spoil each other's measurements or repeat each other's experiments.
---

# Tuning team

**A second agent pays off as an attacker of evidence more than as a source of ideas.** Point it at the
harness, graders and gates first, then at the ideas.

The method for the measurements themselves is in `inference-tuning` and `task-benchmark`. This skill covers
only the teamwork.

## When it is worth it

Worth it when experiments are expensive (GPU hours, a scored final), the search space spans unfamiliar
source code, or a wrong conclusion would be shipped.

Work alone when the job is a flag sweep (`quick-tuning`), one lever with a known test, or when nobody will
read the objections. One GPU means agents take turns: a team adds review, not benchmark throughput.

## Roles

- **One lead** owns the ledger, the decision rule and every "kept" or "dropped". The lead alone talks to
  the user and touches production.
- **Every file has one owner.** Others read it and send objections. Each agent writes in its own folder.
- **Facts already settled go on one board**, with the dropped ideas, so that nobody re-tests them.

## The rounds

1. **Ideas, blind.** Each agent writes its file before opening the other's: a time budget per token, then at
   most ~12 ideas. Each idea has the one change, the expected gain in ms per token, the source line it rests
   on, what it could break, and the result that would prove it wrong.
2. **Attack, no GPU.** Each agent attacks the other's ideas **and the shared harness, graders and decision
   rule**. An objection cites a source line, a log line or a raw result. "No objection" is a valid answer;
   invented faults cost time. Done when every idea and every shared script has a verdict.
3. **Answer.** The owner marks each objection upheld or wrong, and fixes or drops the item. An objection that
   reading cannot settle becomes the cheapest run that can.
4. **Experiments**, in turns on the GPU. Screen once, confirm survivors with the full protocol. Ideas both
   agents had independently go first.
5. **Attack the results**, before they enter the final. Hand the critic the **primary evidence**: raw result
   lines, engine logs, scripts, source. A critic who gets the summary can only check its wording.

## One GPU

- One lock with the holder's name and start time. Acquire it before any model start, build or large copy;
  release it after ~30-45 minutes. Delete only your own lock.
- **A free lock does not mean the run is over**: a sweep may release it between arms. Name the log line that
  marks the end, and have everyone wait for that.
- While someone measures, others read and write code. Builds and searches spoil CPU and memory numbers.
- Bundle short screens into one turn; waiting for the lock was the main friction.

## The log

One shared, append-only file, **one row per objection or run**, with an id that never changes:

`time, round, event, proposed_by, run_by, id, result, gpu_minutes, evidence`

Events: idea, objection, objection_upheld, objection_wrong, run, kept, dropped, error_found. Close every
objection. Log your own misses as `error_found`. Separate logs per agent recorded some events twice, grouped
them differently and left several objections without an outcome, so they had to be merged by hand.

## Rules for critics and owners

- **Cite the code that runs, not its help text.** The one objection logged as wrong rested on a help text.
- **Being right about the test is not being right about the number.** A critic showed that a KLD gate drove
  only ~4% of the changed path and predicted a KL of 0.010-0.020. The repeat, at the live batch size, gave
  0.0030 and passed. Fix the test, then run it.
- **Read the raw rows.** A summary said A/A ±2.4%; the rows held 0.93 to 1.00, which exposed a slow mode.
- **Killing your own idea early is a good result.** Estimate in ms per token first and stop if it cannot pay.
- Engine changes sit behind a switch that is off by default, so that others' baselines stay valid.

## Handing out engine work

What worked for changes to the engine itself, with one lead and one agent per job:

- **Build first, and prove the build.** An unmodified local build whose raw logits were byte-identical to the
  shipped engine made every later difference attributable to a patch.
- **Record real decisions, then simulate.** One agent logged which experts real tasks used and reproduced all 277,495
  evictions of the engine. Another searched swapping rules on that log without touching the GPU.
- **A calibrated simulator still flatters.** Its cost model matched eight measured setups to 0.7% on average, then
  predicted ×1.08 for a new rule that measured ×1.00-1.06. Set the bar for a patch before the run.
- **Ask each agent for the free test first.** The kernel agent found that a stock switch gave nearly all of
  what its own kernel would have, and the lead shelved the kernel.
- **Search the team's own notes before a new diagnosis.** The lead diagnosed a "new" slow mode that the
  notes had described for months, and repeated two tests already done. The user pointed it out.
- **Detach long runs from the agent's app**, and check that they survive it: a restart killed the queue and
  left the GPU idle for three hours.

## What it caught, once

One afternoon, two agents from different vendors (Claude and Gemini), two engines, one 95B MoE on an 8 GB
GPU. Counted from both logs, duplicates merged. **There was no single-agent control**, so this shows what the
team did, not how much better it was.

| | count |
|---|---|
| ideas | 30 (27 blind in round 1, 3 later) |
| topics both had independently in round 1 | 7; **5 were kept** (4 speed levers, 1 prompt fix) |
| speed ideas only one agent had that reached a finalist | 0 (several were not run) |
| objections logged as upheld | 22; 20 settled by reading, 2 by a run |
| ... of those, faults in the harness, graders, gate or decision rule | 13 |
| objections logged as wrong | 1 |
| own errors found by their author | 8 |
| GPU time logged before the final | ~4.4 hours |

Worth the most: tied "gold" answers and other grader faults, found before a scored run; flags that did
nothing on this platform; a quality gate that hardly touched the changed path; a wrapper that dropped a
setting for one engine only.
