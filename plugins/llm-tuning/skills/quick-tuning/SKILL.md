---
name: quick-tuning
description: Use when the user wants quick or rough llama-server speed numbers, or faster settings for a local GGUF model in minutes, without a soak test, stability test or KLD gate. Examples include "quick tune this model", "just find me fast flags" and "rough tok/s, skip the soak". For deciding whether a config is ready for production, or testing a patch, a build or a lower quant, use inference-tuning.
---

# Quick tuning

Find faster llama-server settings in about 15-20 minutes. The bundled script **screens** each setting
once, keeps what helps, then **confirms** the winner against the baseline in 3 alternating pairs. The
result is a **candidate**: good enough to try, not cleared for production.

Screening alone is not a result. On the script's first real run a setting screened at 1.15× and
confirmed at 0.96×.

## 1. Collect the baseline

- **Server and model**: absolute paths to `llama-server` and the GGUF.
- **Context**: the smallest the user needs. Ask if they have not said; it stays fixed for the sweep,
  because a smaller context frees VRAM and looks like a speed-up.
- **Baseline flags**: the user's current command, if there is one. Otherwise `-m`, `-c` and `-np 1`.
- **Machine**: GPU and free VRAM (`llama-server --list-devices`), free RAM, physical cores, P/E-core
  split, and whether the model is MoE.
- **A quiet machine**: look for other model servers and heavy jobs. Ask the user to close them; they
  are not yours to stop.

Done when you can write the baseline command in full, with an explicit `-c`.

## 2. Write the plan

Pick groups from this table, top first, and drop those that do not apply. Each arm costs one server
start, so aim for **6-10 arms in total**. Order matters: each group is measured on top of the winners
before it, and when time runs out the last groups are dropped.

| group | arms to try | when |
|---|---|---|
| placement | dense: `-ngl 99`, or the most layers that fit. MoE: `-ngl 99` with 2-3 values of `--n-cpu-moe` | the model does not already sit fully on the GPU |
| memory | `--load-mode none` (older builds: `--no-mmap`) | weights in system RAM, and free RAM exceeds the model size |
| batch | `-b 2048 -ub 1024`, `-b 2048 -ub 2048` | always; it costs VRAM |
| expert cache | `--moe-cache-mib` at 1-2 sizes that fit; then `--moe-cache-cpu-share 0.8` as its own group | MoE with experts on the CPU |
| threads | physical P-core count; on Intel hybrids also that count pinned with `-C <mask> --cpu-strict 1` | some layers or experts run on the CPU |
| drafting | `--spec-type draft-mtp` with `--spec-draft-n-max` 1, 2 and 3 | the model has an MTP head |
| KV type | `-ctk q8_0 -ctv q8_0` | VRAM is the limit; pair it in the same arm with what the freed VRAM buys |

Keep to these levers and others that leave quality alone. The script rejects KV types below q8_0 and
arms that change the model or context; a smaller quant or a patched build needs `inference-tuning`.
Measured effects and traps per lever: [llama-cpp-levers.md](../inference-tuning/llama-cpp-levers.md).

```json
{
  "server": "C:/llama/llama-server.exe",
  "base": "-m C:/models/model.gguf -c 16384 -np 1",
  "groups": {
    "placement": {"ncmoe30": "-ngl 99 --n-cpu-moe 30", "ncmoe26": "-ngl 99 --n-cpu-moe 26"},
    "batch": {"ub1024": "-b 2048 -ub 1024", "ub2048": "-b 2048 -ub 2048"}
  }
}
```

An arm's flag replaces the same flag in the baseline, under any spelling. Optional keys:
- `objective`: `total` (default: time to read and answer one short and one ~3K-token prompt), `decode`
  or `prefill`. Use the user's words: "faster replies" is `decode`, "slow on long documents" is
  `prefill`.
- `budget_min` (default 20), `env`, `prompt_file` (text closer to the user's own work) and
  `prompt_chars`.

## 3. Run it

```
python -I <this skill>/scripts/quick_sweep.py plan.json --check
python -I <this skill>/scripts/quick_sweep.py plan.json --out <folder>
```

`--check` prints every command and what was left out without starting a server. Read it: each arm
should differ from the baseline only in its own flags. Then run the sweep **in the background**, since
it outlasts most command timeouts, and pass on the finish time it prints after the baseline.

The script uses its own port and drops `--host`, `--port` and API-key flags, plus any `LLAMA_*`
environment variables, which it names. Put back the ones the user needs in the final command.

## 4. Read the result

The folder holds `report.md`, `runs.jsonl` and one server log per run.

- **faster**: the median of the 3 pairs is at least 1.05× and every pair agrees.
- **no clear difference**: the user keeps their baseline. This is a normal outcome, so report it as is.
- **not confirmed**: a confirmation run failed. Read its log.
- **Noisy machine** in the report: the baseline differed from itself by over 10%. Say so beside the
  result, and offer a rerun on a quieter machine.

Before reporting, check that the winner's flags applied: its log should show the offloaded layers and
buffer sizes you expect, and any line under "Server warnings" may be a silent fallback.

## 5. Report

Give the user, in this order:
1. The command to use, and the confirmed speed-up with its range over the 3 pairs.
2. Decode, prefill, time to first token and VRAM for baseline and winner, from the confirmation pairs.
3. The label **"quick numbers, not production-checked"** and what was skipped: KLD, soak, stability
   suite, saturated CPU, and VRAM with the context full. If the winner leaves under ~500 MiB of VRAM
   free, warn that it may crash when the context fills.
   If drafting is in the winner, add that the script decodes at temperature 0, where some engines draft more
   than in live use.
4. `inference-tuning` as the next step if this is going on a server people rely on.

Name the speed-up as the whole bundle's. One screening run per setting cannot say how much each flag
contributed. Leave the user's running server and its config as they are; applying the result is their
call.
