# Loop-relevant knobs by engine and client

Defaults change between versions. **Confirm each one against the installed build** (`--help`, the
server README, or the source) before quoting a number to the user. Items marked *verified* were
read from source or measured on llama.cpp b11026 on 2026-10-15.

## llama.cpp / llama-server

| Knob | CLI / request field | Default | Notes |
|---|---|---|---|
| repetition window | `--repeat-last-n` / `repeat_last_n` | **64** *(verified)* | covers `repeat_penalty`, `presence_penalty`, `frequency_penalty` |
| presence penalty | `--presence-penalty` / `presence_penalty` | 0 | flat penalty per token type in the window; blind to loops longer than the window |
| prompt in the window | n/a | **yes** *(verified)* | `init_sampler` in `tools/server/server-context.cpp` accepts every prompt token into the sampler chain before generating, so penalties and DRY see the end of the prompt |
| DRY | `--dry-multiplier`, `--dry-base` (1.75), `--dry-allowed-length` (2), `--dry-penalty-last-n` (64 on CLI; request field `dry_penalty_last_n`), `--dry-sequence-breaker` | multiplier 0 = off | penalty = multiplier × base^(match − allowed). Default breakers are `\n`, `:`, `"`, `*`, so matches do not cross newlines. A typical setting is 0.8 / 1.75 / 2–3. It is in the default sampler chain, so setting the multiplier turns it on |
| thinking budget | `--reasoning-budget N`, `--reasoning-budget-message MSG`; per request `thinking_budget_tokens` / `reasoning_budget_tokens` | -1 (unlimited) | *verified*: at the cap it forces MSG then the end-of-thinking tag; the model then answers. Per-request `-1` means "use the server default", not unlimited. Only active when the template has thinking tags |
| realtime end of thinking | request `"reasoning_control": true`, then `POST /v1/chat/completions/control {"id": "<chatcmpl id>", "action": "reasoning_end"}` | off | *verified*. Acts on the live slot mid-stream. The id is the `id` streamed in each chunk. Returns `{success, message}` |
| max tokens | `-n` / `--n-predict`, request `max_tokens` / `n_predict` | -1 (until context fills) | a loop with no cap runs to the end of the context |
| PowerShell arg with newlines | n/a | n/a | PowerShell 5.1 passes `` "`n" `` inside an argument array element intact to a native exe *(verified)* |

### llama.cpp web UI (built into llama-server)

- It offers tools even with no `--tools`/`--agent`: an unconditional `get_datetime` and, when the
  server has no `get_info`, a browser-only `get_info` stub. The stub's text tells the model to ask
  for `--agent`, which baits agentic models into a tool loop (type A).
- `agenticMaxTurns` default is 10, and **0 means 100** (`Number(x) || 100`). Seed it via
  `--ui-config-file` (first visit only, keyed on `localStorage['LlamaUi.config']` being absent).
- Tools can only be disabled per browser (Settings → Tools, or `localStorage` key
  `LlamaUi.disabledToolCategories`). There is no server flag for that.
- A server-side tool named `get_info` (e.g. an MCP decoy returning fixed text) suppresses the stub.

## Ollama

- `repeat_last_n` default **64**, `repeat_penalty` ~1.1 (llama.cpp sampler underneath). The same
  window trap applies.
- `num_predict` default **-1 (infinite)**: set it in the Modelfile or per request to bound type C/E.
- `num_ctx` defaults are small on many versions. A long chat silently truncates the start of the
  context, which can drop the system prompt and look like a behaviour change or a loop.
- Thinking models: check `think` support and whether the version has any thinking budget before
  promising one.

## vLLM

- `presence_penalty` / `frequency_penalty` apply over **generated tokens only** (OpenAI
  semantics), the whole output so far. A model card's presence penalty tuned here is much stronger
  than the same number in llama.cpp.
- `repetition_penalty` (multiplicative) considers prompt **and** output tokens.
- `max_tokens` bounds C/E. A thinking budget depends on version and reasoning parser: check the
  docs for the installed release.

## Open WebUI

- Sends **no `max_tokens`** unless set in the model's Advanced Params.
- **Custom parameters pass through** to OpenAI-compatible connections. That is how `chat_template_kwargs`,
  `dry_*`, `thinking_budget_tokens` or `reasoning_control` reach llama-server, scoped to one model.
- **Native function calling** runs the tool loop server-side in Open WebUI. Each tool round is a
  separate completion request, so a per-request thinking budget applies per round.
- **Filter functions**: `inlet(body)` can add request fields; `stream(event)` sees every raw upstream
  chunk (including `delta.reasoning_content` and `id`) before Open WebUI processes it. That is the hook
  for a streaming loop detector.
- Built-in tool categories add thousands of prompt tokens and extra loop bait; enable only what is
  used.

## Agent harnesses (pi, Qwen Code, OpenCode, and similar)

- Most send **no sampler parameters**, so they inherit server defaults. Any server-wide sampler
  change (DRY, penalties) hits coding, which needs verbatim copying for edits.
- Type D loops are usually a harness/tooling problem: an error message the model can't act on, a
  tool that silently no-ops, or a missing step limit. Fix the feedback, not the sampler.
