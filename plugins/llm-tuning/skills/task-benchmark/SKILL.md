---
name: task-benchmark
description: Use when deciding which local LLM setup to actually use (engine against engine, model against model, one quant or sampling preset against another), when tok/s and quality point in different directions, when a faster setup may need more tokens or fail more often, or when building, fixing or interpreting a benchmark with graded tasks, hidden tests or pass rates. For flags on one engine with one model file, use inference-tuning.
---

# Task benchmark

**Measure seconds per correctly completed task: all time spent, failures included, divided by the tasks
completed. Quality decides first; time decides between setups whose quality is not separated.**

tok/s misses what users wait for: tokens spent thinking, retries, re-read prompts, wrong answers.

**Where tok/s is the better measure:** variants of one engine with the same model file that passed the
KLD gate. Their token counts have the same distribution, so tok/s answers the same question with far less
noise. Use `inference-tuning` to pick one finalist per engine, then bring only the finalists here.

## 1. Write the decision rule before the first result

Save it as a dated file. Append later changes with the time, the reason and **which setup each change
favours**. The rule states:

- **the main number**, and what the clock includes (server loading out, crashes during a task in)
- **when quality rules a setup out**, e.g. an exact sign test on paired tasks at p < 0.05, or 8 or more
  percentage points behind after all passes
- **when time decides**, e.g. the 95% interval of the ratio excludes 1.0
- **passes**: at least 3, a maximum, and what a tie means (the simpler setup wins)
- **what a finalist must survive first**: a long prompt with hidden numbers, crash tests, peak VRAM, tool
  calls, pictures if used
- **what is being compared**. Two engines that each need their own file are a bundle comparison: it
  answers "what should I run" and names no cause.

## 2. Build three kinds of work

| kind | what | what it exposes |
|---|---|---|
| repositories | small repos with a bug or a missing feature; the model works through tools (list, read, edit, run tests); **hidden tests it never sees** grade the result | many turns, tool calls, prefix reuse, long generations |
| one long document | ~30K+ tokens, then ~6 questions **in the same chat**, exact answers | prefill, long-context recall, whether follow-ups re-read everything |
| one-shot tasks | extraction, a table, dates, logic, SQL, short functions; checkable answers | everyday quality at short context |

- **Draw values from the repetition's seed**, the same for every setup in that repetition, with a separate
  generator per task. With one shared generator, running a subset produced a different document.
- Tasks whose prompt never changes are repeated samples of one task, not new tasks. Say how many vary.
- Reset the repository for each run, and keep the hidden tests' run time off the clock.

## 3. Give every setup the same conditions

- **Live settings**: the sampling, reasoning effort, context and prompt caching people will really use.
  A prompt-echo fault with reasoning off showed on both engines tested, and on neither at the live
  setting (6 of 6 long prompts each).
- **The same rendered prompt.** Compare the text or token count each engine builds. One engine ignored a
  top-level `reasoning_effort: low`, and its template would have used `high`.
- **Limits that judge by time, not by cut-off.** Set the time and token limits from an unscored smoke run
  of the slowest setup. Here one task took 553 s against a 600 s limit, so any slower engine would have
  "failed" it; the limit became 1,200 s. The reply limit went from 6,000 to 12,000 tokens after a cut-off.

## 4. Test the graders without a model

Adapt [scripts/grader_kit.py](scripts/grader_kit.py) (`python grader_kit.py` runs its own examples) and
run its self-test over **every seed you will score**. It must show:

- each right answer passes **in the forms models write**: with units, bold, a reason after it, ` ```SQL `
- near misses, hedges ("Ada or Ben") and the empty reply fail
- **one right answer exists.** `max()` silently picks one of several tied winners; a self-test that repeats
  the same `max()` cannot see it. Three of six seeds had a tie in one question.
- every rule in the prompt is checked (a ban on `eval` was not)
- the untouched repository **fails** the hidden tests

Then have someone else, or another agent, attack the tasks, graders and rule. Here that found 10 faults
that the author and the first self-test had missed. Done when the self-test is clean and each objection has an answer.

## 5. Run

Smoke-run one setup and discard it. Then one repetition per setup in each pass, order reversed on
alternate passes, one JSON line per task written at once (`kind, task, rep, ok, s, note`), and full replies
saved so they can be regraded.

## 6. Read every failure, then score

Read each failed reply **before** looking at the comparison, and sort it: model wrong, grader wrong, limit,
or harness.
- **A grader fix applies to every setup**: change the grader, rerun it over all saved replies, and record
  which setup gained. (A right name followed by its amount had been marked wrong.)
- Sample some passes too. Reading failures alone finds only the errors that cost points.
- **The same task failing twice is a question, not a result.** Fix a rule, then run that task on ~20 fresh
  seeds per setup in alternating blocks. A task that had failed 2 of 3 times in the new setup and never
  elsewhere came out at 20 of 20, against 18 of 20 for the old setup.
- **Aim extra seeds at the task a change is most likely to hurt.** A thinking limit looked free on 32 mixed
  pairs (31 passes against 30). On the one task that needed more thinking than the limit it fell from 20 of 20 to 8 of 20.

```
python scripts/score_tasks.py current="runs/current-*.jsonl" new="runs/new-*.jsonl"
```

It prints results per kind, every failure, the sign test, and a paired bootstrap **inside each kind of
work**. Drawing from all tasks at once mixes 10-second and 500-second tasks and widens the interval. The
first interval covers these tasks; the second, which draws whole tasks, covers tasks like these.

## What three passes can show

With 26 tasks, three passes give 78 pairs. Simulated with independent pairs and the exact sign test:

| true pass rates | chance to detect, 78 pairs | 156 pairs |
|---|---|---|
| 93% and 97% | 10% | 29% |
| 90% and 97% | 30% | 64% |
| 80% and 95% | 78% | 98% |

- With no loss on the other side, 6 wins are the least that reaches p < 0.05 (5-0 gives 0.063).
- So three passes find a setup that is broken at something, not a small quality edge. "Not separated" is
  the finding; "equal quality" is not. If a small edge matters, use harder tasks before more passes.
- Few tasks dominate the time: in one smoke run the 8 repositories took 79% and a single task 27%. Report
  per kind, and spend extra passes on the kinds that hold the time and the failures.

## Report

Per setup: completed tasks and seconds per completed task, in total and per kind. Per comparison: ratio with
interval, discordant pairs, p. Then regrades with who gained, what was not tested, and the verdict in the
rule's own words. A partial run is progress, not a verdict.
