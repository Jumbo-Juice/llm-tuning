#!/usr/bin/env python3
"""Quick llama-server sweep: screen settings one group at a time, then confirm the winner.

    python -I quick_sweep.py plan.json [--out DIR] [--check]

plan.json:
    {
      "server": "C:/llama/llama-server.exe",
      "base": "-m C:/models/model.gguf -c 16384 -np 1",
      "groups": {
        "batch":   {"ub1024": "-b 2048 -ub 1024", "ub2048": "-b 2048 -ub 2048"},
        "threads": {"t8": "-t 8"}
      }
    }

Optional keys: "env" (object, added to every run), "objective" ("total" | "decode" | "prefill"),
"budget_min" (default 20), "prompt_file" (real text for the long prompt), "prompt_chars"
(default 12000). Flag strings may also be JSON arrays, for values with spaces.

Every run is a fresh server on a free local port. Only servers started here are stopped.
Standard library only.
"""
import argparse
import json
import os
import re
import shlex
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

THRESHOLD = 1.05  # a smaller gain is inside the run-to-run noise of a quick sweep
NOISY = 0.10  # identical baseline runs further apart than this make the verdict weak
PAIRS = 3
N_PREDICT = 256
LOAD_TIMEOUT = 600
REQUEST_TIMEOUT = 900
SAFE_KV = {"f32", "f16", "bf16", "q8_0"}
# An arm that changes one of these is not the same workload or the same model.
FIXED = ["--model", "--hf-repo", "--hf-file", "--model-url", "--ctx-size", "--parallel",
         "--lora", "--override-kv"]
OWNED = ["--host", "--port", "--api-key", "--api-key-file"]
SHORT_PROMPT = ("Explain how a bicycle stays upright while it is moving, then describe how you would "
                "teach an adult to ride one. Write at least six full paragraphs.")
LONG_TASK = "\n\n---\nSummarise the text above section by section. Write at least six full paragraphs."


class RunFailed(Exception):
    pass


# ---------- flags ----------

def parse_aliases(help_text):
    """Map every spelling of a flag to one name, so an override replaces instead of repeating it."""
    aliases = {}
    for line in help_text.splitlines():
        if not line.startswith("-"):
            continue
        names = []
        for part in line.split(","):
            m = re.match(r"\s*(--?[A-Za-z][\w-]*)(?=\s|$)", part)
            if not m:
                break
            names.append(m.group(1))
        if names:
            canon = next((aliases[n] for n in names if n in aliases), names[-1])
            for n in names:
                aliases[n] = canon
    return aliases


def to_tokens(flags):
    if isinstance(flags, list):
        return [str(t) for t in flags]
    lex = shlex.shlex(flags, posix=True, punctuation_chars=False)
    lex.whitespace_split = True
    lex.escape = ""  # keep Windows backslashes
    lex.commenters = ""
    return list(lex)


def to_flags(flags, aliases):
    """Return [(canonical name, [tokens])]."""
    out = []
    for tok in to_tokens(flags):
        if re.match(r"--?[A-Za-z]", tok):
            name, eq, value = tok.partition("=")
            if eq and name in aliases:
                out.append((aliases[name], [name, value]))
                continue
            if tok not in aliases:
                raise ValueError(f"this llama-server has no flag {tok}")
            out.append((aliases[tok], [tok]))
        elif out:
            out[-1][1].append(os.path.abspath(tok) if os.path.isfile(tok) else tok)
        else:
            raise ValueError(f"expected a flag, got {tok!r}")
    return out


def merge(base, override):
    replaced = {name for name, _ in override}
    return [f for f in base if f[0] not in replaced] + override


def names_of(flags, aliases):
    return {aliases.get(f, f) for f in flags}


def check_arm(flags, aliases):
    fixed = names_of(FIXED, aliases)
    kv = names_of(["--cache-type-k", "--cache-type-v"], aliases)
    for name, toks in flags:
        if name in fixed:
            raise ValueError(f"{toks[0]} must stay the same in every run; set it in base")
        if name in kv and toks[-1].lower() not in SAFE_KV:
            raise ValueError(f"{' '.join(toks)} needs a KLD check; use inference-tuning")


def command_line(server, flags):
    toks = [server] + [t for _, part in flags for t in part]
    return subprocess.list2cmdline(toks) if os.name == "nt" else shlex.join(toks)


# ---------- measuring ----------

def free_vram(server):
    """MiB free on each GPU, as llama.cpp reports it. Empty when it cannot tell."""
    try:
        r = subprocess.run([server, "--list-devices"], capture_output=True, text=True,
                           errors="replace", timeout=60, cwd=os.path.dirname(server))
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [int(x) for x in re.findall(r"(\d+) MiB free\)", r.stdout + r.stderr)]


def get_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def chat(url, prompt, n_predict):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n_predict,
            "temperature": 0, "cache_prompt": False, "stream": True}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start, ttft, timings = time.perf_counter(), None, None
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            msg = json.loads(line[5:])
            if "error" in msg:
                raise RunFailed(f"server error: {msg['error']}")
            for choice in msg.get("choices") or []:
                delta = choice.get("delta") or {}
                if ttft is None and (delta.get("content") or delta.get("reasoning_content")):
                    ttft = time.perf_counter() - start
            timings = msg.get("timings") or timings
    if not timings or not timings.get("predicted_ms") or timings.get("predicted_n", 0) < 2:
        raise RunFailed("the server returned no usable timings")
    return {"ttft_s": ttft, "prompt_n": timings["prompt_n"], "predicted_n": timings["predicted_n"],
            "prefill_tps": timings["prompt_n"] / timings["prompt_ms"] * 1000,
            "decode_tps": timings["predicted_n"] / timings["predicted_ms"] * 1000}


def log_errors(path):
    """The lines that explain a dead server: the last error lines, else the end of the log."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [line.strip() for line in f if line.strip()]
    errors = [line for line in lines if re.search(r"error|failed|abort|out of memory", line, re.I)]
    return "\n".join((errors or lines)[-5:])


def log_vram(path):
    """MiB of GPU buffers in the load log. The fallback where the driver hides other processes."""
    total, compute = 0.0, {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"(\S+)\s+(\w+) buffer size\s*=\s*([\d.]+) MiB", line)
            if not m or re.search(r"CPU|Host", m.group(1)):
                continue
            if m.group(2) == "compute":  # printed again on every re-reserve
                compute[m.group(1)] = float(m.group(3))
            else:
                total += float(m.group(3))
    return round(total + sum(compute.values()))


def log_warnings(path):
    pat = re.compile(r"fall(ing)?[ -]?back|not supported|unsupported|will be ignored|has no effect", re.I)
    seen = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()[:200]
            if pat.search(line) and line not in seen:
                seen.append(line)
    return seen


class Sweep:
    def __init__(self, plan, out, aliases):
        self.server, self.aliases, self.out = plan["server"], aliases, out
        self.objective = plan.get("objective", "total")
        self.long_prompt = plan["long_text"] + LONG_TASK
        dropped = sorted(k for k in os.environ if k.startswith("LLAMA_"))
        if dropped:
            print("Ignoring environment variables (put them in the plan's env if you need them): "
                  + ", ".join(dropped))
        self.env = {k: v for k, v in os.environ.items() if k not in dropped}
        self.env.update({k: str(v) for k, v in plan.get("env", {}).items()})
        self.count, self.ctx, self.last_s = 0, None, 0.0

    def measure(self, label, flags):
        self.count += 1
        t0 = time.monotonic()
        rec = {"run": self.count, "label": label, "command": command_line(self.server, flags),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        path = os.path.join(self.out, f"{self.count:02d}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', label)}.log")
        try:
            rec.update(self._serve(flags, path))
            rec["score_s"] = self.score(rec)
        except (RunFailed, OSError, ValueError) as e:
            rec["error"] = f"{type(e).__name__}: {e}" if not isinstance(e, RunFailed) else str(e)
        self.last_s = time.monotonic() - t0
        rec["took_s"] = round(self.last_s, 1)
        with open(os.path.join(self.out, "runs.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(describe(rec), flush=True)
        return rec

    def score(self, rec):
        """Seconds of work: lower is better. Token counts are fixed so early stops cannot win."""
        total = 0.0
        for r in (rec["short"], rec["long"]):
            if self.objective != "decode":
                total += r["prompt_n"] / r["prefill_tps"]
            if self.objective != "prefill":
                total += N_PREDICT / r["decode_tps"]
        return total

    def _serve(self, flags, path):
        before = free_vram(self.server)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        cmd = [self.server] + [t for _, part in flags for t in part]
        cmd += ["--host", "127.0.0.1", "--port", str(port)]
        if "--verbosity" in self.aliases and self.aliases["--verbosity"] not in {n for n, _ in flags}:
            cmd += ["--verbosity", "4"]  # the load log then shows offload and buffer sizes
        with open(path, "wb") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    env=self.env, cwd=os.path.dirname(self.server))
            try:
                deadline = time.monotonic() + LOAD_TIMEOUT
                while True:
                    if proc.poll() is not None:
                        raise RunFailed(f"server exited with {proc.returncode}: {log_errors(path)}")
                    if time.monotonic() > deadline:
                        raise RunFailed("server did not load in time")
                    try:
                        get_json(url + "/health")
                        break
                    except (OSError, ValueError):
                        time.sleep(0.5)
                ctx = get_json(url + "/props", 30).get("default_generation_settings", {}).get("n_ctx")
                if self.ctx is None:
                    self.ctx = ctx
                elif ctx != self.ctx:
                    raise RunFailed(f"context changed from {self.ctx} to {ctx}, so this is not comparable")
                chat(url, "Write a short story about a lighthouse keeper.", 64)  # unscored warm-up
                short = chat(url, SHORT_PROMPT, N_PREDICT)
                long = chat(url, self.long_prompt, N_PREDICT)
                after = free_vram(self.server)
            except Exception as e:
                if proc.poll() is not None and not isinstance(e, RunFailed):
                    raise RunFailed(f"server died during the run: {log_errors(path)}") from e
                raise
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        time.sleep(2)  # let the driver release memory before the next free-VRAM reading
        vram = sum(before) - sum(after) if before and len(before) == len(after) else None
        if not vram or vram <= 0:
            vram = log_vram(path) or None
        return {"short": short, "long": long, "n_ctx": ctx, "vram_mib": vram, "warnings": log_warnings(path)}


# ---------- reporting ----------

def describe(rec):
    head = f"[{rec['run']:02d}] {rec['label']}"
    if "error" in rec:
        return f"{head}: FAILED, {rec['error']}"
    s, l = rec["short"], rec["long"]
    return (f"{head}: decode {s['decode_tps']:.1f} short / {l['decode_tps']:.1f} long tok/s, "
            f"prefill {l['prefill_tps']:.0f} tok/s, score {rec['score_s']:.2f} s, "
            f"run took {rec['took_s']:.0f} s")


def table(rows):
    """rows: (label, record, speed-up text)"""
    out = ["| setting | decode short | decode long | prefill | TTFT long | VRAM | speed-up |",
           "|---|---|---|---|---|---|---|"]
    for label, r, ratio in rows:
        if "error" in r:
            reason = r["error"].splitlines()[0].replace("|", "/")
            out.append(f"| {label} | - | - | - | - | - | failed: {reason} |")
            continue
        s, l = r["short"], r["long"]
        ttft = f"{l['ttft_s']:.2f} s" if l["ttft_s"] is not None else "?"
        vram = f"{r['vram_mib']} MiB" if r["vram_mib"] else "?"
        out.append(f"| {label} | {s['decode_tps']:.1f} | {l['decode_tps']:.1f} | {l['prefill_tps']:.0f} "
                   f"| {ttft} | {vram} | {ratio} |")
    return "\n".join(out)


def verdict(ratios):
    """Faster only when the median clears the threshold and every pair agrees."""
    if len(ratios) < PAIRS:
        return "not confirmed"
    return "faster" if statistics.median(ratios) >= THRESHOLD and min(ratios) > 1 else "no clear difference"


def run(plan, sweep, base, groups):
    start = time.monotonic()
    budget = plan.get("budget_min", 20) * 60

    settle = sweep.measure("settle (not scored)", base)
    if "error" in settle:
        raise SystemExit("The baseline does not run; fix it before sweeping.\n" + settle["error"])
    baseline = best = sweep.measure("baseline", base)
    if "error" in baseline:
        raise SystemExit("The baseline does not run reliably.\n" + baseline["error"])
    per_run = sweep.last_s
    total = sum(len(g) for g in groups.values()) + 2 * PAIRS
    eta = min(total * per_run, max(0, budget - (time.monotonic() - start)))
    print(f"Up to {total} more runs at about {per_run:.0f} s each; done by about "
          f"{time.strftime('%H:%M', time.localtime(time.time() + eta))}.", flush=True)

    current, kept, rows, skipped = base, [], [("baseline", baseline, "1.00")], []
    for gname, arms in groups.items():
        winner = None
        incumbent = best
        for aname, flags in arms.items():
            label = f"{gname}: {aname}"
            # Always leave room for the confirmation pairs.
            if time.monotonic() - start + per_run * (1 + 2 * PAIRS) > budget:
                skipped.append(label)
                continue
            rec = sweep.measure(label, merge(current, flags))
            if "error" in rec:
                rows.append((label, rec, ""))
                continue
            per_run = max(per_run, sweep.last_s)
            rows.append((label, rec, f"{incumbent['score_s'] / rec['score_s']:.2f}"))
            if incumbent["score_s"] / rec["score_s"] >= THRESHOLD and rec["score_s"] < best["score_s"]:
                best, winner = rec, (label, flags)
        if winner:
            current = merge(current, winner[1])
            kept.append(winner[0])

    ratios, spread, confirm_rows, failed = [], None, [], None
    if kept:
        a_scores = []
        for i in range(PAIRS):
            pair = {}
            for side in ("AB" if i % 2 == 0 else "BA"):
                pair[side] = sweep.measure(f"confirm {i + 1} {'baseline' if side == 'A' else 'winner'}",
                                           base if side == "A" else current)
            for side, name in (("A", "baseline"), ("B", "winner")):
                failed = failed or pair[side].get("error")
                confirm_rows.append((f"pair {i + 1} {name}", pair[side], ""))
            if failed:
                break
            ratios.append(pair["A"]["score_s"] / pair["B"]["score_s"])
            confirm_rows[-1] = (f"pair {i + 1} winner", pair["B"], f"{ratios[-1]:.2f}")
            a_scores.append(pair["A"]["score_s"])
        if len(a_scores) > 1:
            spread = max(a_scores) / min(a_scores) - 1

    out = ["# Quick numbers, not production-checked", "",
           f"Objective: {sweep.objective}. Context: {sweep.ctx} tokens per slot. "
           f"Took {(time.monotonic() - start) / 60:.0f} min.", "",
           "## Screening (one run each)", "",
           "Speed-up is against the settings kept so far, not always against the baseline.", "", table(rows), ""]
    if skipped:
        out += ["Not run, out of time: " + ", ".join(skipped), ""]
    result = "no clear difference"
    if kept:
        result = verdict(ratios)
        out += ["## Confirmation (winner against baseline)", "", "Kept: " + ", ".join(kept), "",
                table(confirm_rows), ""]
        if ratios:
            line = f"Median speed-up {statistics.median(ratios):.2f}, pairs {min(ratios):.2f}-{max(ratios):.2f}."
            if spread is not None:
                line += f" The baseline alone varied by {spread:.1%}."
            out += [line, ""]
        if spread is not None and spread > NOISY:
            out += ["**Noisy machine: do not trust the size of any gain, and treat a small one as unknown.** "
                    "Close other work and rerun.", ""]
        if failed:
            out += ["A confirmation run failed: " + failed.splitlines()[0], ""]
    warnings = sorted({w for _, r, _ in rows for w in r.get("warnings", [])})
    if warnings:
        out += ["## Server warnings to read", ""] + [f"- `{w}`" for w in warnings[:10]] + [""]
    out += [f"## Result: {result}", "", "```", command_line(sweep.server, current if result == "faster" else base),
            "```", "",
            "Skipped: KLD quality check, soak, stability suite, saturated-CPU run, full-context VRAM peak.", ""]
    text = "\n".join(out)
    with open(os.path.join(sweep.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    return result


def long_text(plan):
    path = plan.get("prompt_file")
    if not path:
        import pydoc_data  # ships with Python: real English prose, the same on every run
        path = os.path.join(os.path.dirname(pydoc_data.__file__ or ""), "topics.py")
    if not os.path.isfile(path):
        raise ValueError("no text for the long prompt; set prompt_file in the plan")
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()[:int(plan.get("prompt_chars", 12000))]


def prepare(plan, help_text):
    aliases = parse_aliases(help_text)
    if not aliases:
        raise ValueError("could not read the flag list from llama-server --help")
    base = to_flags(plan["base"], aliases)
    owned = names_of(OWNED, aliases)
    base = [f for f in base if f[0] not in owned]
    if aliases.get("--ctx-size", "--ctx-size") not in {n for n, _ in base}:
        raise ValueError("base needs an explicit -c, or the engine may pick a different context per run")
    if plan.get("objective", "total") not in ("total", "decode", "prefill"):
        raise ValueError("objective must be total, decode or prefill")
    groups, rejected = {}, []
    for gname, arms in plan["groups"].items():
        for aname, flags in arms.items():
            try:
                parsed = to_flags(flags, aliases)
                check_arm(parsed, aliases)
                groups.setdefault(gname, {})[aname] = parsed
            except ValueError as e:
                rejected.append(f"{gname}: {aname}: {e}")
    return aliases, base, groups, rejected


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--out", help="folder for logs and the report (default: quick-tuning-<time>)")
    ap.add_argument("--check", action="store_true", help="validate the plan and print each command, run nothing")
    args = ap.parse_args()
    try:
        with open(args.plan, encoding="utf-8-sig") as f:
            plan = json.load(f)
        plan["server"] = os.path.abspath(plan["server"])
        r = subprocess.run([plan["server"], "--help"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=60)
        aliases, base, groups, rejected = prepare(plan, r.stdout + r.stderr)
        plan["long_text"] = long_text(plan)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as e:
        raise SystemExit(f"Bad plan: {type(e).__name__}: {e}")
    for line in rejected:
        print("Left out: " + line)
    if args.check:
        print("baseline: " + command_line(plan["server"], base))
        for gname, arms in groups.items():
            for aname, flags in arms.items():
                print(f"{gname}: {aname}: " + command_line(plan["server"], merge(base, flags)))
        return
    out = os.path.abspath(args.out or time.strftime("quick-tuning-%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    print(f"Logs and report: {out}", flush=True)
    run(plan, Sweep(plan, out, aliases), base, groups)


if __name__ == "__main__":
    main()
