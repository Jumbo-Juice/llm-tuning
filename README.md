# llm-tuning

A [Claude Code](https://claude.com/claude-code) plugin marketplace with skills for running local LLMs
well: measuring inference speed honestly, gating changes for correctness, comparing setups on real
tasks, and stopping models that loop.

The rules in these skills come from tuning llama.cpp, ik_llama.cpp and Strata on a desktop with
hybrid CPU and GPU MoE offload (an 8 GB GPU with the experts in system RAM). Each rule exists because
of a measured mistake or result.

## Skills

| Skill | Use it when |
|---|---|
| `inference-tuning` | tuning llama.cpp / llama-server speed (expert offload and caches, threads, batch sizes, KV cache type, speculative decoding, custom kernels or patched builds), comparing configs by tok/s, deciding whether an output change is harmless, or whether a tuned config is ready for production |
| `quick-tuning` | you want faster llama-server settings in about 15-20 minutes and can skip the KLD gate, soak and stability tests for now |
| `task-benchmark` | you must choose between engines, models, quants or sampling presets by practical value: correct tasks and the time they take, not tok/s |
| `tuning-team` | two or more agents tune or review the same setup, or you wonder whether a second agent is worth it |
| `loop-annihilator` | a model repeats itself in its thinking or answer, keeps calling tools instead of answering, an agent re-runs the same step, or generation never stops |

`inference-tuning` covers:
- the measurement protocol: interleaved passes, an A/A twin in every sweep, ratios within a pass,
  one variable per comparison
- the correctness gate: KL divergence against saved logits instead of judging output by eye
- the checks to run before production
- a tool that finds and holds a PC's fast memory state, `scripts/memory_state.py`
- reference tables of levers measured on real hardware, with the ideas that were dropped

`quick-tuning` covers:
- a bundled sweep script, `scripts/quick_sweep.py`: one screening run per setting, then 3 alternating
  pairs of winner against baseline
- which settings to try first, limited to ones that should not need a quality check
- a report labelled as quick numbers, with the skipped checks listed

`task-benchmark` covers:
- a decision rule written before the first result, and three kinds of work to build
- a grader kit with a self-test, `scripts/grader_kit.py`
- a scorer with a paired bootstrap and a sign test, `scripts/score_tasks.py`
- what three passes can and cannot separate

`tuning-team` covers:
- blind ideas, attacks backed by source lines, then experiments
- sharing one GPU, one log and one ledger
- handing out engine work: local builds, recorded decisions, simulators
- what it caught in one real session, with counts

`loop-annihilator` covers:
- classifying the loop from evidence
- what sampler knobs really do on each engine
- a ladder of fixes, from cheapest to most invasive
- a bundled loop detector, `scripts/loop_stats.py`

## Install

In Claude Code:

```
/plugin marketplace add Jumbo-Juice/llm-tuning
/plugin install llm-tuning@llm-tuning
```

Or from a shell:

```bash
claude plugin marketplace add Jumbo-Juice/llm-tuning
claude plugin install llm-tuning@llm-tuning
```

The skills load on their own when a task matches. They show up as `llm-tuning:inference-tuning`,
`llm-tuning:quick-tuning`, `llm-tuning:task-benchmark`, `llm-tuning:tuning-team` and
`llm-tuning:loop-annihilator`.

To update after new commits:

```bash
claude plugin marketplace update llm-tuning
```

## Layout

```
.claude-plugin/marketplace.json        marketplace manifest
plugins/llm-tuning/
  .claude-plugin/plugin.json           plugin manifest
  skills/inference-tuning/             SKILL.md + 2 lever tables
  skills/quick-tuning/                 SKILL.md + scripts/
  skills/task-benchmark/               SKILL.md + scripts/
  skills/tuning-team/                  SKILL.md
  skills/loop-annihilator/             SKILL.md + references/ + scripts/
```

## Caveats

The measured numbers come from one machine: an i9-12900, dual-channel DDR4 and an RTX 3060 Ti 8 GB.
The directions transfer to similar setups, but the magnitudes do not, so re-measure on yours.

## License

[MIT](LICENSE)
