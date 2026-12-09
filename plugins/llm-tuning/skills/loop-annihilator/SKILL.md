---
name: loop-annihilator
description: Use when an AI model or agent loops and has to be configured not to. Examples include an LLM repeating the same paragraph or block inside its thinking or answer, a model that keeps calling tools instead of answering, an agent stuck re-running the same step, a chat that never stops generating, or "it got stuck", "it keeps repeating itself", "it went in circles", "it spun for minutes and produced nothing". Covers llama.cpp / llama-server, Ollama, vLLM, Open WebUI, the llama.cpp web UI, and coding agents such as pi on local models like Qwen. Use it even when the user only pastes a transcript or chat export and asks why it got stuck, or asks for sampler, penalty, DRY, max-turn, max-token or thinking-budget settings to stop repetition.
---

# Loop annihilator

Most loop "fixes" are guesses: raise the repetition penalty, lower the temperature, add "do not
repeat yourself" to the prompt. They rarely work, they often hurt quality somewhere else, and nobody
measures them. **Name the loop from evidence, bound it so it can never run forever, then break it
precisely. Show each step worked by measuring it, not by "it looked fine".**

## 1. Get the evidence first

Ask for, or find, the actual transcript: a chat export, server log, agent session file, or replay
JSONL. Without one you are tuning blind. Then run the bundled detector:

```
python -I <this skill>/scripts/loop_stats.py <export.json | output.txt | runs.jsonl>
```

It reads Open WebUI exports, plain text and JSON Lines. For each block it reports whether a verbatim
loop exists, its **period** (characters between copies), the number of copies, where a breaker would
have fired, and how much it would have saved. The period matters. It decides which mitigations can
even see the loop (see §3).

Also record: the engine and version, the client (web UI, Open WebUI, agent harness), sampler settings
actually in force, whether thinking was on, whether tools were offered, and whether the loop ended by
itself.

## 2. Classify the loop

Different loops need different fixes. Treating one as another wastes the effort.

| Type | What it looks like | Usual cause |
|---|---|---|
| **A. Tool-call loop** | every turn ends in a tool call; the answer is never written (often drafted in thinking, then thrown away) | the client offers a tool whose result baits another call; no turn cap; an agentic finetune that over-calls |
| **B. Reasoning repetition** | one turn; `<think>` repeats a block verbatim, sometimes with one line slowly mutating | degenerate sampling; repetition penalty window shorter than the period; nothing bounding thinking |
| **C. Answer repetition** | same as B, in the visible answer | as B, plus no `max_tokens` |
| **D. Agent no-progress loop** | an agent re-runs the same command/edit/read with the same result | the harness feeds back an error the model cannot act on; no step or repeat limit |
| **E. Never stops** | no repetition, just endless text | missing or wrong stop token / chat template; `max_tokens` unset or -1 |

Check E first when output doesn't repeat: a template mismatch looks like a loop and no sampler
will fix it.

## 3. Know what your knobs actually do

Sampler parameters with the same name behave differently across engines. Getting this wrong is the
most common reason a "fix" does nothing. Read [references/engines.md](references/engines.md) for the
engine in use before recommending any number. The two traps that matter most:

- **llama.cpp and Ollama apply repetition/presence penalties over only the last 64 tokens by
  default.** A loop with a period longer than ~64 tokens (~250 characters) is invisible to them,
  whatever the penalty strength. Model cards often quote a presence penalty tuned on vLLM, which
  penalises the whole generated output. The same number in llama.cpp only stops short stutters.
- **Widening the window in llama.cpp also penalises the prompt.** The server feeds the whole prompt
  through the sampler, so a large `repeat_last_n` with a strong penalty pushes the model away from
  the system prompt and any retrieved sources. Don't reach for that.

## 4. Mitigation ladder

Apply in this order, cheapest and safest first. Each rung covers a gap the one before leaves.

1. **Bound it (always).** A loop that cannot run forever is an annoyance, not an outage.
   - Thinking budget for B: llama.cpp `--reasoning-budget N` plus `--reasoning-budget-message`. At
     the cap the message and the end-of-thinking tag are forced, and the model then answers. Pick N
     above the longest legitimate thinking you have observed: measure it, don't guess.
   - `max_tokens` or `num_predict` for C and E, set on the client or as the server default. Many
     clients (Open WebUI included) send none.
   - A turn cap for A and a step cap for D, set in the client or harness. Check how the client
     parses the value: the llama.cpp web UI reads `agenticMaxTurns` 0 as 100.
2. **Remove the bait (A, D).** Find what the model keeps calling and why. A tool description or
   result that tells it to try something else ("tell the user to launch with --agent") is an
   instruction to an agentic model. Remove the tool, or replace it with a harmless decoy that
   answers "not available, answer the user directly". Don't hand out dangerous capabilities (shell,
   file write) just to make the bait go away.
3. **Break it precisely (B, C).** Detect the loop while it streams and end it: llama.cpp's
   `reasoning_control` flag plus `POST /v1/chat/completions/control {"id", "action":
   "reasoning_end"}`, called from a client filter (Open WebUI filter stream hook) or a proxy. This
   cuts a loop at its second copy instead of at the budget. Use the same span and line rules as
   `loop_stats.py`, and tune them on saved transcripts so ordinary output (tables, code, rules of
   dashes) does not trigger them.
4. **Sampler changes (B, C), scoped narrowly.** DRY penalises extending any sequence already in its
   window, the right tool for verbatim loops. It also penalises legitimate verbatim copying: code
   edits, quoting a URL from a tool result, an answer that restates its thinking. So scope it to
   the client that loops (per model in Open WebUI, per request), never as a server default shared
   with a coding agent. Treat lower temperature as a last resort: it often makes repetition *more*
   likely, and on some models it measurably hurts quality.
5. **Prompt changes, last.** "Do not repeat yourself" rarely moves a sampling-level loop. Prompt
   changes help with type A and D bait (e.g. "use the workspace only when asked"), and tool names
   matter more than instructions there.

## 5. Verify, honestly

- **Replay the failing conversation.** Rebuild the request from the export (system prompt, user
  turn, tool calls and full tool results) and re-sample the failing turn N times at production
  settings. Count loops with `loop_stats.py`. If the project already has a replay harness, adapt it
  rather than writing a new one; write results as JSON Lines so `loop_stats.py` reads them directly.
- **Loops are often rare.** 0 loops in N runs means the per-turn rate is likely below ~3/N (rule of
  three), not that the loop is gone. Report it that way. If the loop won't reproduce, suspect a
  difference between your replay and the real client request (injected RAG context, extra tools,
  memory) and say so. When a loop can't be triggered on demand, prefilling the thinking with the
  start of a verbatim copy is a reliable way to test a breaker. Asking the model to loop does not
  work.
- **Prove the mitigation fires and that it doesn't fire falsely.** For a cap, force a tiny budget
  once and check the forced message and a coherent answer. For a breaker, run it on the real loop
  transcript (it must fire) and on every saved normal transcript plus ~10 varied fresh prompts with
  tables and code (it must not).
- **Check the change applied.** Inspect the actual command line (dry run) or the request body; check
  that a client passes custom fields through. Note anything that only takes effect at the next server
  start.

## 6. Before changing anything shared

- Read the project's decision log and constraints first if it has them. Many obvious knobs were
  already measured and rejected. If the machine has its own notes (a `CLAUDE.md` routing table, a
  vault, a runbook), start where they route loop and sampler questions.
- A server default affects every client of that server, including coding agents that send no
  sampler settings. Prefer per-client or per-request scope for anything that changes text.
- Record what you did and what you measured, including what didn't work, where the next person
  will look (the project's notes on loops or tool settings), keeping any `verified:` dates.

## Report format

End with a short report:

```
Loop type: <A–E>, period <n> chars / <copies> copies, <ended by itself | ran to cap | still running>
Root cause: <one or two sentences, with the evidence>
Changes made: <setting -> value, where, when it takes effect>
Verified: <what was measured, with numbers>
Not verified / limits: <honest gaps>
Not done, and why: <rejected knobs with reasons>
```
